struct FalConN{G, M} <: AbstractFalsifier
    generator::G
    model::M
    ocp_iters::Int
    n_iters_adam::Int
    η
    n_robdist::Int
    steps_per_sample::Int
    train_window::Int
    δt
end
FalConN(generator, model; ocp_iters=10, n_iters_adam=100, η=nothing, n_robdist=50, steps_per_sample=5, train_window=1, δt=nothing) =
    FalConN(generator, model, ocp_iters, n_iters_adam, η, n_robdist, steps_per_sample, train_window, δt)

mutable struct FalConNState
    data
    nominal_ps
    normstats # Fixed at the first refinement iteration, then reused (never recomputed) for
              # every later one — see `_propose_refined`'s docstring for why.
    opts
end

init_state(prob, alg::FalConN, rng, opts) = FalConNState([], [], nothing, opts)

update!(state::FalConNState, prob, alg::FalConN, d, e, diag) = (push!(state.data, e); nothing)

snapshot(alg::FalConN, state::FalConNState) = (; normstats = state.normstats)

function rhodist(robs, ps, nominal_p)
    rhodists = [(_rob)/(norm(collect(_p) - collect(nominal_p))) for (_rob, _p) in zip(robs, ps)]
end

"""
Normalizes trajectory `data` per `method` (`nothing`, `:zscore`, or `:minmax`, matching
`normalize`'s vocabulary), dispatching on the method's type rather than branching on
a string/symbol value. `method === nothing` is a no-op, returning `(data, nothing)`, so
downstream code can uniformly branch on `normstats === nothing` instead of re-checking `method`.
"""
_normalize_data(data, ::Nothing) = data, nothing
# Discrete outputs (e.g. a gear) live in `data.q`, which normalization leaves as raw labels.
_normalize_data(data, method::Symbol) = normalize(data; method=method)

"""
Applies previously-fixed `normstats` (computed once by an earlier `_normalize_data` call) to
`data`, instead of recomputing statistics from `data` itself. Used by `_propose_refined` from
the second refinement iteration onward: see its docstring for why recomputing per-call would
break the warm-started surrogate.
"""
# Statistics saved while a discrete output was still the last row of x (e.g. the AT gear, with
# identity statistics) carry one row more than x now has: only x's rows are applied.
_apply_normalize_data(data, normstats, method::Symbol) =
    normalize(data, (x=map(v -> v[1:size(data.x, 1)], normstats.x), u=normstats.u); method=method)

_norm_traj(traj, ::Nothing, method) = traj
_norm_traj(traj, normstats, method::Symbol) = _apply_normalize_data(traj, normstats, method)

# fit!'s keyword for the trajectories hybrid surrogates learn their guards and resets from (only
# their fit! methods take it); the flows are still fit on the one trajectory passed to fit!.
_edge_kw(::Union{NeuralHybridAutomaton, CompositeModel}, trajs) = (; edge_data=trajs)
_edge_kw(model, trajs) = (;)

"""
Inverts a raw state matrix `X` (e.g. a surrogate ODE solve's output) back to real units using
`normstats.x` from `_normalize_data`, so it can be compared against an STL spec whose thresholds
are in real units. No-op when `normstats === nothing` (no normalization was applied upstream).
"""
_denormalize_x(X, ::Nothing, method) = X
# X holds the continuous outputs (the first rows of x, possibly fewer), possibly followed by a hybrid
# surrogate's mode row, which keeps its raw labels: only the rows the statistics cover are mapped.
function _denormalize_x(X, normstats, method::Symbol)
    n = min(size(X, 1), length(first(normstats.x)))
    return vcat(denormalize(X[1:n, :], map(v -> v[1:n], normstats.x); method=method), X[n+1:end, :])
end

_denormalize_u(U, ::Nothing, method) = U
_denormalize_u(U, normstats, method::Symbol) = denormalize(U, normstats.u; method=method)

"""
Rows of the `[x; u]` trace an STL spec is evaluated on, from the surrogate's rows `X` (its modelled
states, in the SuT's order, plus a mode row if any) and the inputs `U`. A surrogate may leave out
the SuT's last states (e.g. `Pos_NN` for the NeuralNetworkController): those rows are NaN, so the
inputs stay in the columns the spec reads them from. A spec reading one of them gets NaN robustness.
"""
function _spec_rows(X, U, sys)
    n_missing = max(n_states(sys) - size(X, 1), 0)
    return vcat(X, fill(eltype(X)(NaN), n_missing, size(X, 2)), U)
end

const _NHA = NeuralHybridAutomaton

"""
    mode_map(model::NeuralHybridAutomaton, traj)

The NHA's latent modes translated to the system's recorded mode labels, read off the segments of
`traj` (the trajectory it was just fit on): each segment pairs the mode the NHA uses for it, as
`ensemble_solve` assigns it (`segment_mode`: the observed label, else the encoder's argmax), with
its recorded label. Covers every mode a rollout can be in: q0 and every learned transition come
from these same segments. For a mode the system observes, the map is the identity.

Returns `(labels, samples, merged)`: `labels[q]` is mode q's label (the one it spends the most
samples in; NaN if no segment has it), `samples[q]` counts mode q's samples per label, and
`merged` lists the modes seen with more than one label (the encoder merged system modes, which
no translation can undo). Two modes with the same label (a split) are fine.
"""
function mode_map(model::_NHA, traj)
    samples = [Dict{Float64, Int}() for _ in 1:model.n_modes]
    segs = segment(traj)
    for seg in segs.segments[segs.views[1]] # mode row 1, as the edges are learned (identify_edges(model, segs, p, 1))
        q = segment_mode(model, seg, model.encoder(seg.traj, model.encoder.p))
        label = Float64(get_mode(seg.mode))
        samples[q][label] = get(samples[q], label, 0) + length(seg.traj.t_x)
    end
    labels = [isempty(s) ? NaN : last(findmax(s)) for s in samples]
    return (; labels, samples, merged = findall(s -> length(s) > 1, samples))
end

# The map the readout applies, from the trajectory `model` was just fit on: only a stand-alone
# NHA's mode row is read as the system's discrete output.
_mode_map(model, traj, sys) = nothing
function _mode_map(model::_NHA, traj, sys)
    has_discrete_outputs(sys) || return nothing
    m = mode_map(model, traj)
    isempty(m.merged) || @warn "NHA modes $(m.merged) each hold several recorded modes; their readout uses the majority label" maxlog=3
    return m
end

# A rollout's mode row as the system's labels. Also under the OCP's ForwardDiff duals, whose mode
# row has zero partials: the same `Int(round(q))` the NHA's own dynamics use.
_relabel(M, ::Nothing) = M
_relabel(M, m) = map(q -> zero(q) + m.labels[Int(round(q))], M)

_normalize_amp(v, stats, ::Val{:zscore}, i) = (v - stats.μ[i]) / stats.σ[i]
_normalize_amp(v, stats, ::Val{:minmax}, i) = (v - stats.lo[i]) / (stats.hi[i] - stats.lo[i])
_denormalize_amp(v, stats, ::Val{:zscore}, i) = v * stats.σ[i] + stats.μ[i]
_denormalize_amp(v, stats, ::Val{:minmax}, i) = v * (stats.hi[i] - stats.lo[i]) + stats.lo[i]

_normalize_bound(v, ::Nothing, method, i) = v
_normalize_bound(v, normstats, method::Symbol, i) = _normalize_amp(v, normstats.u, Val(method), i)

"""
Applies per-channel amplitude transform `f(v, i)` (`i` = channel index) to every `amp*` field of a
nested signal-parameter structure `p` (fields `s1`, `s2`, ... — one per input channel, in the same
order as the rows of `normstats.u`). `dt*` fields pass through unchanged, since interval durations
select *which* amplitude applies rather than being expressed in input-signal units, so normalization
doesn't apply to them.

Walks channels via `propertynames`/`getproperty` rather than iterating `p` directly, so it works
uniformly whether `p` is a plain NamedTuple-of-NamedTuples (e.g. from `sample`) or a
ComponentArray-of-ComponentVectors (e.g. an OCP decision variable `ψ`) — iterating a ComponentArray
directly flattens it to scalar elements rather than yielding its `s1`/`s2` sub-components. Always
returns a plain NamedTuple-of-NamedTuples, since that's what `PiecewiseConstant`/`MultidimSignal`
and downstream iteration over sub-signals expect.
"""
function _map_amp_fields(f, p)
    channels = propertynames(p)
    NamedTuple{channels}(Tuple(
        begin
            nt = NamedTuple(getproperty(p, ch))
            amp_keys = filter(k -> startswith(String(k), "amp"), keys(nt))
            transformed = NamedTuple{Tuple(amp_keys)}(Tuple(f(nt[k], i) for k in amp_keys))
            merge(nt, transformed)
        end
        for (i, ch) in enumerate(channels)
    ))
end

"""
Merges the amplitudes in `ψ_amp` (one sub-structure of `amp*` fields per channel) into the full
signal parameters `ps` (`dt*` and `amp*` per channel), for every channel of `ps`. Returns a plain
NamedTuple-of-NamedTuples, walking channels as `_map_amp_fields` does.
"""
function _merge_amps(ps, ψ_amp)
    channels = propertynames(ps)
    NamedTuple{channels}(Tuple(merge(NamedTuple(getproperty(ps, ch)), NamedTuple(getproperty(ψ_amp, ch))) for ch in channels))
end

"""
Normalizes/denormalizes only the `amp*` fields of a signal-parameter structure `p` (see
`_map_amp_fields`), using the per-channel `normstats.u` produced by `_normalize_data`. Mirrors
`_denormalize_x`/`_denormalize_u`'s dispatch: `normstats === nothing` is a no-op.

`alg.model`/`control_sim` are fit on `normstats`-normalized trajectories, so the OCP in
`_propose_refined` searches over amplitudes in that same normalized space throughout (seeded
from `robdist_heuristic`'s already-normalized `ps`, bounded by `_normalize_bound`-converted
box constraints). `_normalize_signal_params` is used once, on freshly-sampled real-unit
parameters inside `robdist_heuristic` (`sample(sampler)` draws from `alg.generator`'s
physical bounds), to bring them into that space before simulating. `_denormalize_signal_params`
is its inverse, used at the very end of `_propose_refined` to convert the OCP's normalized-space
result back to real units before it's handed to `prob.signal` for execution against the SUT.
"""
_normalize_signal_params(p, ::Nothing, method) = p
_normalize_signal_params(p, normstats, method::Symbol) =
    _map_amp_fields((v, i) -> _normalize_amp(v, normstats.u, Val(method), i), p)

_denormalize_signal_params(p, ::Nothing, method) = p
_denormalize_signal_params(p, normstats, method::Symbol) =
    _map_amp_fields((v, i) -> _denormalize_amp(v, normstats.u, Val(method), i), p)

"""
Samples `n` candidate signals, rolls the surrogate out on each and picks the seed by `rhodist`.
Candidates whose rollout throws or stops early (e.g. at the `maxiters` step cap) are left out
of the ranking and counted in `diag`'s `numerics`; if all of them fail, the first sample is the
seed (with score `Inf`).
"""
function robdist_heuristic(model, sampler, n, prob, δt, nominal_ps, current_data, sut; normstats=nothing, norm_method=nothing, verbose=true, diag=NoDiagnostics(), maxiters=nothing, mode_map=nothing)

    tsteps = 0.0:δt:horizon(prob.sys)

    prev_ps = nominal_ps
    p_nn = get_params(model)

    min_rho = Inf
    lennn = n
    best_sig = nothing

    initrobslist, initpslist, initpslist_raw = [], [], []
    n_failed, max_steps, first_ps = 0, 0, nothing

    # Only hybrid models carry a discrete mode state, appended as the last observation.
    has_mode = has_discrete_outputs(sut)

    obs_idx = get_observation_idxs(model; include_discrete=has_mode)
    x_idx = has_mode ? obs_idx[1:end-1] : obs_idx

    for i in 1:lennn
        _ps = sample(sampler)
        _ps = _normalize_signal_params(_ps, normstats, norm_method)
        first_ps === nothing && (first_ps = _ps)

        _subsigs = [PiecewiseConstant(p) for p in _ps];
        sig = MultidimSignal(_subsigs)

        foosol = try
            model(get_z0(current_data, model), p_nn, tsteps; signal=sig, maxiters=maxiters)
        catch err
            verbose && @warn "robdist_heuristic: candidate $i's rollout threw, leaving it out" exception=(err, catch_backtrace()) maxlog=3
            nothing
        end
        if foosol === nothing || !SciMLBase.successful_retcode(foosol)
            n_failed += 1
            continue
        end
        max_steps = max(max_steps, foosol.stats.naccept + foosol.stats.nreject)
        X_full = Array(foosol(tsteps))

        _X = _denormalize_x(X_full[x_idx, :], normstats, norm_method)
        _M = has_mode ? _relabel(X_full[obs_idx[end]:obs_idx[end], :], mode_map) : zeros(0, size(X_full, 2))

        _U = _denormalize_u(reduce(hcat, sig.(tsteps)), normstats, norm_method)

        _rho = robustness(prob, _spec_rows(vcat(_X, _M), _U, prob.sys), tsteps)
        push!(initrobslist, _rho)
        push!(initpslist, collect(Iterators.flatten(_ps)))
        push!(initpslist_raw, _ps)

        if _rho < min_rho
            best_sig = sig
            min_rho = _rho
        end
        if verbose
            print("\r\033[K")
            print("\rRobustness $(round(_rho, digits=3)) ($(round(min_rho, digits=3))) at iteration $i/$lennn")
            flush(stdout)
        end
    end

    verbose && println()
    n_failed > 0 && @warn "robdist_heuristic: $n_failed/$lennn candidate rollouts failed (left out of the ranking)"
    record_numerics!(diag; heuristic_failed=n_failed, heuristic_max_steps=max_steps, step_cap=maxiters)
    if isempty(initrobslist)
        @warn "robdist_heuristic: every candidate rollout failed; seeding the OCP with the first sample"
        record_candidates!(diag, [], [], [], nothing)
        return first_ps, Inf
    end

    normrobsdist = rhodist(initrobslist, initpslist, reduce(vcat, collect(Iterators.flatten(prev_ps))))
    best_ps_idx = argmin(normrobsdist)
    ps = initpslist_raw[best_ps_idx]
    ρ_opt = minimum(normrobsdist)

    record_candidates!(diag, initpslist_raw, initrobslist, normrobsdist, best_ps_idx)

    return ps, ρ_opt
end

#TODO: For more general cases, with e.g. BO stuff, this decision should be statistically informed.
function propose(prob::FalsificationProblem, alg::FalConN, state::FalConNState, rng, diag)
    verbose = state.opts.verbose

    d, r = if isempty(state.data) # No trajectory data yet: sample directly instead of fitting on nothing.
        _propose_initial(prob, alg; verbose=verbose)
    else
        _propose_refined(prob, alg, state; δt=something(alg.δt, timestep(prob.sys)), ocp_iters=alg.ocp_iters, norm_method=state.opts.normalize,
            n_iters_adam=alg.n_iters_adam, η=alg.η, n_robdist=alg.n_robdist, verbose=verbose, diag=diag, steps_per_sample=alg.steps_per_sample,
            train_window=alg.train_window)
    end
    push!(state.nominal_ps, r.ψ)
    return d, r
end

"""
Initial proposal: no trajectory data yet to fit a surrogate on, so sample directly from the
generator (identical in spirit to `DirectFalsifier`).
"""
function _propose_initial(prob::FalsificationProblem, alg::FalConN; verbose=true)
    verbose && @info "initializing"
    sig_params = sample(alg.generator)

    rationale = (; ψ=sig_params, ρ_init=Inf, ρ_ocp=Inf)
    # x0 is not searched by the surrogate yet: the SuT's default initial state is used, which is
    # also what the surrogate's z0 is read off of in _propose_refined.
    return DecisionVariables(nothing, sig_params), rationale
end

"""
Refinement proposal: fit the surrogate on the latest `train_window` trajectories, then search it 
for a falsifying signal.

`norm_method` (`nothing`, `:zscore`, or `:minmax`, see `_normalize_data`) controls where fitting and control happens. 
`normstats` are computed once.

Surrogate rollouts (heuristic and OCP) are capped at `steps_per_sample` solver steps per sample
of the trajectory fit on, so a rollout stuck switching can't stall the loop on any SuT. Rollouts that fail are
left out of the heuristic's ranking; if the OCP fails, its last cleanly evaluated iterate is
proposed, or the heuristic seed when that iterate is worse. Both are recorded in `diag`'s
`numerics`.
"""
function _propose_refined(prob::FalsificationProblem, alg::FalConN, b; δt, ocp_iters, norm_method, n_iters_adam=100, η=nothing, n_robdist=50, verbose=true, traj_lag=0, diag=NoDiagnostics(), steps_per_sample=5, train_window=1)
    verbose && @info "Refining"

    ρ_sampling = 0.0:δt:horizon(prob.sys)

    if b.normstats === nothing
        current_data, normstats = _normalize_data(b.data[end-traj_lag].y, norm_method)
        b.normstats = normstats
    else
        normstats = b.normstats
        current_data = _apply_normalize_data(b.data[end-traj_lag].y, normstats, norm_method) #! should slice b.data instead when traj_lag > 0
    end

    data = current_data

    lr_kw = η === nothing ? (;) : (; η) # only override fit!'s default when a learning rate is given
    # Flows: fit on the last `train_window` experiments (one: `data`, see traj_lag). Guards and resets: pooled over every experiment so far.
    train_window == 1 || alg.model isa _NHA ||
        error("train_window > 1 is only implemented for a stand-alone NeuralHybridAutomaton surrogate, got a $(nameof(typeof(alg.model)))")
    trajs = [_norm_traj(e.y, normstats, norm_method) for e in b.data]
    fit_data = train_window == 1 ? data : trajs[max(1, end-train_window+1):end]
    edge_kw = _edge_kw(alg.model, trajs)
    timed!(diag, :fit) do
        fit!(alg.model, fit_data; save_every_nth=20, n_iters_adam=n_iters_adam, loss_history=loss_history(diag), lr_kw..., edge_kw...)
    end

    p_nn = get_params(alg.model, f32)

    # latent NHA modes → the system's labels, for the mode row the spec reads (nothing otherwise)
    modes = _mode_map(alg.model, current_data, prob.sys)
    record_modes!(diag, modes)

    maxiters = steps_per_sample * length(current_data.t_x)

    ps, ρ_robdist = timed!(diag, :heuristic) do
        robdist_heuristic(alg.model, alg.generator, n_robdist, prob, δt, b.nominal_ps[end], current_data, prob.sys; normstats=normstats, norm_method=norm_method, verbose=verbose, diag=diag, maxiters=maxiters, mode_map=modes)
    end

    z0 = get_z0(current_data, alg.model)

    amp_fields(x) = (nt = NamedTuple(x); ks = filter(k -> startswith(String(k), "amp"), keys(nt)); NamedTuple{Tuple(ks)}(nt))

    # `dt` (interval durations) only selects *which* discrete amplitude is used at time t
    # (eval_PiecewiseConstant indexes into `vals` via searchsortedlast on cumsum(dt)), so its
    # true gradient is ~0 a.e.; seeding it with ForwardDiff duals was destabilizing the ODE
    # solve's initial step-size heuristic. Hold `dt` fixed at the sampled `ps` values and only
    # optimize the amplitudes.
    @warn "Currently not using smooth robustness semantics" maxlog=1
    function g(ψ_amp)
        ψ = ComponentArray(_merge_amps(ps, ψ_amp))

        # Iterating a ComponentArray directly flattens it to scalar elements rather than
        # yielding its s1/s2 sub-vectors (see _map_amp_fields's docstring) — walk channels via
        # propertynames/getproperty instead, same as _map_amp_fields does.
        _subsigs = [PiecewiseConstant(NamedTuple(getproperty(ψ, ch))) for ch in propertynames(ψ)]
        sig = MultidimSignal(_subsigs)

        has_mode = has_discrete_outputs(prob.sys)
        _Y = control_sim(alg.model, z0, ψ, ρ_sampling, include_discrete=has_mode, maxiters=maxiters)
        _X = _denormalize_x(has_mode ? _Y[1:end-1, :] : _Y, normstats, norm_method)
        _M = has_mode ? _relabel(_Y[end:end, :], modes) : zeros(eltype(_Y), 0, size(_Y, 2))
        _U = _denormalize_u(reduce(hcat, sig.(ρ_sampling)), normstats, norm_method)

        _X = _spec_rows(vcat(_X, _M), _U, prob.sys)

        @assert size(_X, 1) == (n_inputs(prob.sys) + n_states(prob.sys)) "Expected size(X, 1) == $(n_inputs(prob.sys) + n_states(prob.sys)) but got $(size(_X, 1))."

        return robustness(prob, _X, ρ_sampling)
    end

    channels = propertynames(ps)
    ψ0_amp = ComponentArray(NamedTuple{channels}(Tuple(amp_fields(getproperty(ps, ch)) for ch in channels)))

    # Per-channel box: channel i's amp* fields are bounded by sampler i's bounds, in channel i's units.
    function amp_bounds(side)
        ComponentArray(NamedTuple{channels}(Tuple(
            begin
                ks = keys(amp_fields(getproperty(ps, ch)))
                bound = getproperty(alg.generator[i], side)
                NamedTuple{ks}(Tuple(_normalize_bound(bound[k], normstats, norm_method, i) for k in ks))
            end
            for (i, ch) in enumerate(channels))))
    end
    _lb, _ub = amp_bounds(:lb), amp_bounds(:ub)

    ocp_sol = timed!(diag, :ocp) do
        optimal_control(g, ψ0_amp, _lb, _ub; iters=ocp_iters, verbose=verbose, diag=diag)
    end
    record_numerics!(diag; ocp_failed=ocp_sol.error !== nothing, ocp_error=ocp_sol.error === nothing ? nothing : sprint(showerror, ocp_sol.error), fallback=ocp_sol.fallback)
    ψ_opt = _merge_amps(ps, ocp_sol.u)

    ρ_ocp = ocp_sol.objective

    #TODO: use the searcher from alg instead of hardcoded.
    proposed_ψ = _denormalize_signal_params(ψ_opt, normstats, norm_method)

    GC.gc()

    record_θ!(diag, () -> slim_params(p_nn, alg.model))
    rationale = (; ψ=ψ_opt, ρ_init=ρ_robdist, ρ_ocp=ρ_ocp)
    return DecisionVariables(nothing, proposed_ψ), rationale # x0 not searched, see _propose_initial
end

"""
Box-constrains ψ to [lb, ub] via projection (projected Adam): the iterate is clamped
back into [lb, ub] after every step, and `g` is only ever evaluated on the clamped
value.

If evaluating `g` (or its gradient) throws, e.g. a surrogate rollout failing, the optimization
stops there and returns its last cleanly evaluated iterate, or `ψ0` when that iterate is worse
than `ψ0` (or there is none). `error` is then the exception and `fallback` `:ocp_last` or
`:seed`; both are `nothing` otherwise.
"""
function optimal_control(g, ψ0, lb, ub; iters=1, verbose=true, diag=NoDiagnostics())

    counter = 0
    ρ_seed, last_clean = nothing, nothing # g at ψ0 (the first iterate), and the last (iterate, g) evaluated

    to_feasible(ψ) = clamp.(ψ, lb, ub)

    function cb(p, l)
        counter += 1
        verbose && println("Iter [$counter/$iters]: ρ̃ = $(round(l; digits=3))")
        p.u .= to_feasible(p.u) # project the actual iterate, not just g's view of it
        record_ocp_step!(diag, p.u, l)
        counter == 1 && (ρ_seed = l)
        last_clean = (u = copy(p.u), ρ = l)
        return false
    end

    ψ0c = to_feasible(ComponentArray(ψ0))

    adtype = Optimization.AutoForwardDiff()
    optf = Optimization.OptimizationFunction((x, p) -> g(to_feasible(x)), adtype) #! This can sometimes give very odd instability issues.
    optprob = Optimization.OptimizationProblem(optf, ψ0c)

    optsol = try
        Optimization.solve(
            optprob,
            OptimizationOptimisers.Adam(0.005),
            callback=cb,
            allow_f_increases=true,
            maxiters=iters
            )
    catch err
        err isa InterruptException && rethrow()
        use_last = last_clean !== nothing && last_clean.ρ <= ρ_seed
        fallback = use_last ? :ocp_last : :seed
        @warn "optimal_control: stopped after $counter iterations ($(sprint(showerror, err))); proposing the $(use_last ? "last clean OCP iterate" : "heuristic seed")"
        u, ρ = use_last ? (last_clean.u, last_clean.ρ) : (ψ0c, something(ρ_seed, NaN))
        record_ocp_final!(diag, () -> ρ)
        return (u = u, objective = ρ, raw = nothing, error = err, fallback = fallback)
    end

    # optsol.objective is the last evaluated loss, not necessarily g at the returned (clamped) u.
    # g can still fail at that u (it was never evaluated), which doesn't change the proposal.
    record_ocp_final!(diag, () -> try g(to_feasible(optsol.u)) catch; NaN end)

    return (u = to_feasible(optsol.u), objective = optsol.objective, raw = optsol, error = nothing, fallback = nothing)
end

"""
Internals of one [`FalConN`](@ref) step: the robdist heuristic's
candidates, the OCP's descent from the chosen seed, the surrogate's training loss and
per-phase wall-clock times. Mostly empty on the initial (sampling-only) step.

With `full = false` (`diagnostics=:light`) only the per-iteration-small fields are kept: every
candidate's ρ and score but only the seed's ψ, the OCP's ρ path but not its ψ path, and no θ.
"""
mutable struct FalConNDiagnostics <: AbstractDiagnostics
    full              # also record candidates_ψ, ocp_path_ψ and θ (the per-iteration-large fields)
    candidates_ψ      # heuristic samples (normalized space, same as ψ_opt); full only
    candidates_ρ      # their surrogate robustness
    candidates_score  # their rhodist score (what the seed is picked by)
    seed_idx          # index of the chosen seed
    seed_ψ            # the chosen seed's ψ (normalized space)
    ocp_path_ψ        # OCP iterates (amplitudes), one per callback; full only
    ocp_path_ρ        # surrogate ρ at each iterate
    ocp_final_ρ       # g(u) at the returned, clamped u
    fit_loss          # training loss per Adam/BFGS step
    timings           # phase => wall-clock seconds (:fit, :heuristic, :ocp, :sut)
    θ                 # slim surrogate params used for this proposal; full only
    numerics          # surrogate rollout failures, see NO_NUMERICAL_ISSUES
    modes             # NHA latent mode → recorded label map applied to the mode row (see mode_map); nothing if none
end
FalConNDiagnostics(full::Bool=true) =
    FalConNDiagnostics(full, [], [], [], nothing, nothing, [], [], nothing, Float64[], Dict{Symbol, Float64}(), nothing, NO_NUMERICAL_ISSUES, nothing)

"""
`FalConNDiagnostics.numerics` of a proposal whose surrogate rollouts all succeeded:
- `heuristic_failed`: heuristic candidates whose rollout failed (left out of the ranking)
- `heuristic_max_steps`: most solver steps any successful candidate rollout took
- `step_cap`: the rollouts' solver step cap (`maxiters`)
- `ocp_failed`, `ocp_error`: whether the OCP stopped on an exception, and its message
- `fallback`: what was proposed instead (`:ocp_last` or `:seed`, see `optimal_control`)
"""
const NO_NUMERICAL_ISSUES = (; heuristic_failed=0, heuristic_max_steps=0, step_cap=nothing,
                               ocp_failed=false, ocp_error=nothing, fallback=nothing)

init_diagnostics(::FalConN, level) = FalConNDiagnostics(level === :full)

record_timing!(d::FalConNDiagnostics, phase, t) = (d.timings[phase] = t)

loss_history(d::FalConNDiagnostics) = d.fit_loss

function record_candidates!(d::FalConNDiagnostics, ψs, ρs, scores, seed_idx)
    d.candidates_ρ, d.candidates_score, d.seed_idx = ρs, scores, seed_idx
    d.seed_ψ = seed_idx === nothing ? nothing : ψs[seed_idx]
    d.full && (d.candidates_ψ = ψs)
end

function record_ocp_step!(d::FalConNDiagnostics, ψ, ρ)
    d.full && push!(d.ocp_path_ψ, copy(ψ))
    push!(d.ocp_path_ρ, ρ)
end

record_ocp_final!(d::FalConNDiagnostics, ρ_final) = (d.ocp_final_ρ = ρ_final())

record_numerics!(d::FalConNDiagnostics; kw...) = (d.numerics = merge(d.numerics, (; kw...)))

record_θ!(d::FalConNDiagnostics, θ) = d.full && (d.θ = θ())

record_modes!(d::FalConNDiagnostics, m) = (d.modes = m)
