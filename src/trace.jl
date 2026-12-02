"""
Singular experiment container type for input-output trace with associated robustness
"""
struct Experiment
    u
    y
    ρ
end

"""
Saved form of one SuT experiment (`sol.u[k]`): the decision variables it was run with, in real
units, and its robustness. Trajectories not stored for memory reasons but can be recreated one with
`experiment(sol.prob, rec.x0, generate(sol.prob.signal, rec.ψ))`.
"""
struct ExperimentRecord
    x0 # initial state; `nothing` = the SuT's default
    ψ  # input signal parameters; `nothing` = no input signals
    ρ  # SuT robustness
end

struct Trace{T, U, Y} #TODO: Use this in Experiment, to incorporate timesteps.
    t
    u
    y
end


"""
Run statistics of a `FalsificationSolution`.
"""
mutable struct FalsificationStats
    durations # wall-clock seconds per iteration
end

mutable struct FalsificationSolution
    prob
    falsifier

    u # Experiment trace (one ExperimentRecord per iteration)
    s # Rationale trace
    d # Diagnostics trace (one AbstractDiagnostics per iteration, see init_diagnostics)
    stats # FalsificationStats: run statistics
    snapshot # the falsifier's model at the end of the run, see snapshot; nothing if it has none
end

"""
Convenience function to determine whether the final entry of the robustness trace is below 0.0.
"""
is_falsified(sol::FalsificationSolution) = length(sol.u) !== 0 ? sol.u[end].ρ < 0.0 : false

"Robustness of each experiment in `sol`, in order."
robs(sol) = [e.ρ for e in sol.u]
"Index of the falsifying experiment (the first with ρ < 0, as in `is_falsified`), or `missing`."
iters_to_falsify(sol) = is_falsified(sol) ? findfirst(<(0.0), robs(sol)) : missing
best_rho(sol) = minimum(robs(sol))
final_rho(sol) = robs(sol)[end]

function Base.show(io::IO, sol::FalsificationSolution)
    alg, n = nameof(typeof(sol.falsifier)), length(sol.u)
    n == 0 && return print(io, "FalsificationSolution($alg: no experiments)")
    outcome = is_falsified(sol) ? "falsified at experiment $(iters_to_falsify(sol))" : "not falsified in $n experiments"
    print(io, "FalsificationSolution($alg: $outcome, best ρ = $(round(best_rho(sol), sigdigits=3)), $(round(sum(sol.stats.durations), digits=1)) s)")
end


init_fals_sol(prob, fals) = FalsificationSolution(prob, fals, ExperimentRecord[], [], [], FalsificationStats(Float64[]), nothing)


struct DecisionVariables{X, P}
    x0::X
    ψ::P
end

"""
Samples a point of the search space: `x0` from `x0_sampler` and `ψ` from `generator` (one
sampler per input signal). `nothing` or an empty `generator` means no input signals.
"""
function sample_decision_variables(generator, x0_sampler)
    ψ = (generator === nothing || isempty(generator)) ? nothing : sample(generator)
    return DecisionVariables(sample(x0_sampler), ψ)
end


"""
Records one iteration in `sol`: the experiment `e` run with decision variables `d`, the rationale `r`, the
diagnostics `diag` and the iteration's wall-clock `duration`.
"""
function log!(sol::FalsificationSolution, d::DecisionVariables, e::Experiment, r, diag, duration)
    push!(sol.u, ExperimentRecord(d.x0, d.ψ, e.ρ))
    push!(sol.s, r)
    push!(sol.d, diag)
    push!(sol.stats.durations, duration)
end


"""
Runs a falsification experiment on the SuT. "Experiments" on a surrogate to generate candidates are done via the propose function.
"""
function experiment(prob, x0, sig; kwargs...)
        
    s = simulate(prob.sys, x0, sig; verbose=false)
    
    interpolate!(s)
    return Experiment(sig, s, robustness(prob, trace(s; tsteps=s.t_x), s.t_x))
end

"""
    robustness(prob, X, t)

Robustness of `prob.ϕ` on the trace `X` (rows: the SuT's states, then its inputs; one column per
time in `t`). Also how falsifiers evaluate the specification on a model's predicted trace.
"""
robustness(prob, X, t) = ρ(SignalTemporalLogic.Trace(X, collect(t)), prob.ϕ)

"""
Per-iteration internals of a falsifier's proposal step..
"""
abstract type AbstractDiagnostics end


struct NoDiagnostics <: AbstractDiagnostics end

"""
    init_diagnostics(alg, level)

Fresh diagnostics for one iteration of `alg`, at `level` `:light` or `:full`. Add a method per
falsifier that records anything.
"""
init_diagnostics(::AbstractFalsifier, level) = NoDiagnostics()

"""
The diagnostics level for `falsify`'s `diagnostics` kwarg: `nothing` (off) for `false`,
`:full` for `true`, else `:light` or `:full` as given.
"""
function diagnostics_level(diagnostics)
    diagnostics === false && return nothing
    diagnostics === true && return :full
    diagnostics in (:light, :full) || error("diagnostics must be false, true, :light or :full, got $(repr(diagnostics))")
    return diagnostics
end


record_timing!(::AbstractDiagnostics, phase, t) = nothing

"""
    timed!(f, d, phase)

Runs `f()`, records its wall-clock time under `phase` in `d`, and returns its result.
"""
function timed!(f, d::AbstractDiagnostics, phase::Symbol)
    out = nothing
    t = @elapsed out = f()
    record_timing!(d, phase, t)
    return out
end

"The vector `fit!`'s `loss_history` kwarg pushes onto, or `nothing` to record no losses."
loss_history(::AbstractDiagnostics) = nothing

record_candidates!(::AbstractDiagnostics, ψs, ρs, scores, seed_idx) = nothing

record_ocp_step!(::AbstractDiagnostics, ψ, ρ) = nothing

"`ρ_final` is a thunk, so the extra surrogate rollout only happens when it is recorded."
record_ocp_final!(::AbstractDiagnostics, ρ_final) = nothing

record_numerics!(::AbstractDiagnostics; kw...) = nothing

"`θ` is a thunk, so `slim_params` only runs when recorded."
record_θ!(::AbstractDiagnostics, θ) = nothing

record_modes!(::AbstractDiagnostics, m) = nothing