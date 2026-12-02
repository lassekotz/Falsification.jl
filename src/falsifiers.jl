abstract type AbstractFalsifier end

"""
    propose(prob, alg, state, rng, diag) -> (d::DecisionVariables, rationale)

The next decision variables `d` to run on SuT, and the rationale behind them (stored as-is
in `sol.s`; may be `nothing`). Required for every falsifier.
"""
propose(prob, alg::AbstractFalsifier, state, rng, diag) =
    error("$(nameof(typeof(alg))) must implement Falsification.propose(prob, alg, state, rng, diag)")

"""
    init_state(prob, alg, rng, opts)

The state of `alg` before its first proposal, passed to `propose` and `update!`. `opts` holds
`falsify`'s shared options (`budget`, `verbose`, `diagnostics`, `normalize`); keep what `alg`
needs in the state. Default `nothing`.
"""
init_state(prob, alg::AbstractFalsifier, rng, opts) = nothing

"""
    update!(state, prob, alg, d, e, diag)

Updates `state` with experiment `e::Experiment`, run with decision variables `d`.
"""
update!(state, prob, alg::AbstractFalsifier, d, e, diag) = nothing

"""
    snapshot(alg, state)

A plain-data copy of the internal model `alg` proposes with (e.g. fitted parameters).
`falsify` stores it in `sol.snapshot` at the end of the run. Default `nothing`: no model.
"""
snapshot(alg::AbstractFalsifier, state) = nothing

"""
    predict(alg, snap, prob, d; n_draws=1)

The prediction of experiment `d` by the model in snapshot `snap`. Default `nothing`: no model.
"""
predict(alg::AbstractFalsifier, snap, prob, d; n_draws=1) = nothing

mutable struct FalsificationProblem
    sys # System under test that is being simulated.
    ϕ # Formal specification to test against
    signal # Parameterization/shell of the input signal. Takes parameters and converts them into an interpretable signal.
    FalsificationProblem(sys, ϕ, signal) = new(check_interface(sys), ϕ, signal)
end

"""
Attempts to falsify the SuT by generating signals from sample-policy and directly simulating them on the SuT.

`x0_sampler` samples the initial state independently of the signal (e.g. a
`UniformRandom` box over the state bounds).
"""
mutable struct DirectFalsifier <: AbstractFalsifier
    generator
    x0_sampler
    DirectFalsifier(generator, x0_sampler=nothing) = new(generator, x0_sampler)
end

propose(prob::FalsificationProblem, alg::DirectFalsifier, state, rng, diag) =
    (sample_decision_variables(alg.generator, alg.x0_sampler), nothing)


"""
    falsify(prob, alg; budget=100, rng=Random.default_rng(), verbose=true, diagnostics=false, normalize=nothing)

Runs falsifier `alg` on `prob` until an experiment violates the specification (ρ < 0) or `budget`
is exhausted. Returns a [`FalsificationSolution`].

Options shared across falsifiers (solver-specific settings go in the falsifier's constructor):
- `diagnostics`: `false`, `true` (≡ `:full`), `:light` or `:full`, see `init_diagnostics`
- `normalize`: `nothing`, `:zscore` or `:minmax`; how falsifiers that learn from trajectory data
  normalize it (ignored by the others)
"""
function falsify(prob::FalsificationProblem, alg::AbstractFalsifier; budget=100, rng=Random.default_rng(), verbose=true, diagnostics=false, normalize=nothing)
    level = diagnostics_level(diagnostics)
    sol = init_fals_sol(prob, alg)
    state = init_state(prob, alg, rng, (; budget, verbose, diagnostics=level, normalize))
    prog = Progress(budget; desc="Budget: ", enabled=verbose, dt=0.1, showspeed=true)

    while !is_falsified(sol) && length(sol.u) < budget
        t0 = time()
        diag = level === nothing ? NoDiagnostics() : init_diagnostics(alg, level)

        d, r = propose(prob, alg, state, rng, diag)
        e = timed!(diag, :sut) do
            experiment(prob, d.x0, generate(prob.signal, d.ψ))
        end
        update!(state, prob, alg, d, e, diag)

        log!(sol, d, e, r, diag, time() - t0)
        next!(prog; showvalues=[(:rep, "$(length(sol.u))/$budget"), (:ρ, e.ρ)])
    end
    sol.snapshot = snapshot(alg, state)

    if verbose
        is_falsified(sol) ?
            printstyled("Falsification successful after $(length(sol.u)) experiments!\n"; color = :green) :
            printstyled("Falsification failed.\n"; color = :red)
    end
    return sol
end