abstract type TrainingRegime end

struct SupervisedHybrid <: TrainingRegime end

"""
    build_loss(model::AbstractModel, data::AbstractTrajectory, loss=ReconstructionLoss(comp_MSE_loss); kwargs...)

Builds and returns a scalar loss closure `L_func(p) = loss(data, model(data, p))`, suitable
for passing to an `Optimization.jl` solver. Used internally by
`fit(::AbstractModel, ::AbstractTrajectory, ...)`.

!!! warning
    For a [`UniversalDifferentialEquation`](@ref) (or [`NeuralHybridAutomaton`](@ref)) and a
    plain `Trajectory`, `model(data, p)` hits the confirmed dispatch bug described
    on `(model::UniversalDifferentialEquation)(t::Trajectory, θ)`'s docstring, so
    `build_loss`/`fit` currently error for that combination (confirmed by
    `test/test_train.jl`). Prefer [`ensemble_solve`](@ref)-based training (see
    `fit!(::UniversalDifferentialEquation, ::Vector{<:Trajectory}, ...)`) for a UDE until
    that dispatch bug is fixed.
"""
function build_loss(model::M, data::T, loss=ReconstructionLoss(comp_MSE_loss); kwargs...) where {M<:AbstractModel, T<:AbstractTrajectory}
    #provide_logits = get(kwargs, :provide_logits, provide_training_logits)
    #mode=get(kwargs, :mode, ProbMode)
    #tsteps = get(kwargs, :tsteps, data.t_x)
    function L_func(p)
        pred = model(data, p)#; provide_logits=provide_logits, mode=mode)
        
        return loss(data, pred)
    end
    return L_func
end

"""
    MSEObjective()

Default training objective of the point-estimate `fit!` methods: the mean over trajectories
(or segments) of each one's mean squared residual, plus any model-specific penalty returned by
[`_residuals`](@ref). Objectives are called as `objective(r, penalty, p)`, where `r` is the
vector of per-trajectory residual matrices, so swapping the objective (e.g. for
[`NegLogPosterior`](@ref) in [`fit_bayes!`](@ref)) reuses the exact same rollout and optimizer.
"""
struct MSEObjective end
(::MSEObjective)(r, penalty, p) = mean([mean(abs2, rᵢ) for rᵢ in r]) + penalty

"""
    _residuals(model, data, p; kwargs...) -> (r::Vector{<:AbstractMatrix}, penalty)

Rolls out `model` with parameters `p` against `data` and returns the per-trajectory residual
matrices `prediction - data` (modeled states only, the first rows of `data.x`, same convention
as `get_x0`) together with a scalar model-specific penalty (`0.0` if none). This is the single
place a model/data combination defines what it is trained against; both [`_fit`](@ref) (any
objective) and the Laplace covariance in [`fit_bayes!`](@ref) are built on it.

Keyword arguments: `save_every_nth` — only every n-th time step, plus each trajectory's last one
(see [`get_save_idxs`](@ref)), is saved and compared (and hence differentiated through);
`sensealg` (default `nothing`: picked by [`choose_sensealg`](@ref)) — the sensitivity algorithm
of the solve, validated with [`check_sensealg`](@ref) if given;`NeuralHybridAutomaton` also takes `no_of_trajectories` and `λ_mode` (see [`_mode_loss`](@ref)). Unknown
keywords are ignored, so the optimizer keywords of [`_train`](@ref) can be passed alongside.
"""
function _residuals end

function _residuals(model::UniversalDifferentialEquation, data::Vector{<:Trajectory}, p; save_every_nth=1, sensealg=nothing, _...)
    obs = ignore(() -> get_observation_idxs(vcat(get_order(model))))
    s = ensemble_solve(model, data, p; save_every_nth=save_every_nth, sensealg=sensealg)
    idx(x) = ignore(() -> get_save_idxs(size(x, 2), save_every_nth))
    r = [Array(s.u[i])[obs, :] - data[i].x[1:length(obs), idx(data[i].x)] for i in 1:length(data)]
    return r, 0.0
end

function _residuals(model::UniversalDifferentialEquation, data::Trajectory, p; save_every_nth=1, sensealg=nothing, _...)
    # Setup doesn't depend on params, hence ignore.
    x0 = ignore(() -> get_x0(data, get_order(model)))
    # Drive the model with the trajectory's recorded inputs. The low-level call resolves `sensealg`.
    signal = model.m == 0 ? NoSignal() : FunctionalSignal(t -> data.u_itp(t))
    obs = ignore(() -> get_observation_idxs(vcat(get_order(model))))
    ŷ = Array(model(x0, p, get_tsteps(data, save_every_nth); signal=signal, sensealg=sensealg))[obs, :]
    idx = ignore(() -> get_save_idxs(size(data.x, 2), save_every_nth))
    # A diverging trial θ (e.g. a BFGS line-search step) truncates the solve: return a huge but
    # finite loss, since HagerZhang's secant step asserts finiteness. The 0 * sum(p) penalty ties
    # it to p, so Zygote returns a zero gradient rather than `nothing`.
    size(ŷ, 2) == length(idx) || return [fill(1e5, length(obs), length(idx))], 0 * sum(p)
    return [ŷ - data.x[1:length(obs), idx]], 0.0
end

"""
    _fit_defaults(model, data)

Per model/data optimizer defaults for [`_train`](@ref); any of them can be overridden by
keyword arguments to `fit!`/`fit_bayes!`.
"""
_fit_defaults(::UniversalDifferentialEquation, ::Vector{<:Trajectory}) =
    (η=0.05, n_iters_adam=200, n_iters_lbfgs=10, maxtime_adam=500, maxtime_lbfgs=30)
_fit_defaults(::UniversalDifferentialEquation, ::Trajectory) =
    (η=0.005, n_iters_adam=100, n_iters_lbfgs=5, maxtime_lbfgs=40)
_fit_defaults(::AbstractModel, _) = (;)

"""
    _train(loss, θ0; η=0.005, n_iters_adam=200, n_iters_lbfgs=10, maxtime_adam=nothing, maxtime_lbfgs=40, verbose=true, loss_history=nothing)

The package's two-stage optimizer: Adam (learning rate `η`) followed by BFGS, minimizing the
scalar `loss(p)` from `θ0` with Zygote gradients. BFGS is skipped if `n_iters_lbfgs == 0`.
If `loss_history` is a vector, the loss of every Adam/BFGS step is pushed onto it.
Returns the final `Optimization.jl` solution.
"""
function _train(loss, θ0; η=0.005, n_iters_adam=200, n_iters_lbfgs=10, maxtime_adam=nothing, maxtime_lbfgs=40, verbose=true, loss_history=nothing, _...)
    n_iters = n_iters_adam + n_iters_lbfgs
    counter = 0
    verbose && println()
    function cb(p, l)
        counter += 1
        loss_history === nothing || push!(loss_history, l)

        verbose && print("\r\033[K")
        verbose && print("\rIter [$counter/$n_iters] | loss = $(round(l; digits=3))")
        flush(stdout)
        return false
    end

    adtype = Optimization.AutoZygote()
    optf = Optimization.OptimizationFunction((x, p) -> loss(x), adtype)
    optprob = Optimization.OptimizationProblem(optf, ComponentArray(θ0))

    
    optsol = Optimization.solve(
        optprob,
        OptimizationOptimisers.Adam(η),
        callback=cb,
        allow_f_increases=true,
        maxiters=n_iters_adam,
        maxtime=maxtime_adam
        )

    n_iters_lbfgs > 0 || return optsol

    optprob2 = remake(optprob; u0 = optsol.u)
    return Optimization.solve(
        optprob2,
        OptimizationOptimJL.Optim.BFGS(; initial_stepnorm=0.01f0);
        callback=cb,
        maxiters=n_iters_lbfgs,
        maxtime=maxtime_lbfgs
    )
end

"""
    _fit(model, data, θ0, objective=MSEObjective(); kwargs...)

Shared training pipeline behind the point-estimate `fit!` methods and
[`fit_bayes!`](@ref)`(...; method=LaplaceApprox())`: minimizes
`objective(_residuals(model, data, p; kwargs...)..., p)` with [`_train`](@ref), starting from
`θ0`. `kwargs` go to both [`_residuals`](@ref) (e.g. `save_every_nth`) and [`_train`](@ref)
(e.g. `η`, `n_iters_adam`), on top of [`_fit_defaults`](@ref)`(model, data)`. Returns the
`Optimization.jl` solution without committing it to `model`. If training diverges to non-finite
parameters, it returns `(u=θ0, retcode=:Diverged)` instead, so the caller keeps the parameters
training started from.
"""
function _fit(model, data, θ0, objective=MSEObjective(); kwargs...)
    loss(p) = objective(_residuals(model, data, p; kwargs...)..., p)
    #return p -> _residuals(model, data, p; kwargs...)
    optsol = _train(loss, θ0; _fit_defaults(model, data)..., kwargs...)
    all(isfinite, optsol.u) && return optsol
    @warn "Training diverged to non-finite parameters; keeping the parameters it started from"
    return (u=ComponentArray(θ0), retcode=:Diverged)
end

"""
    fit!(model::UniversalDifferentialEquation, data::Vector{<:Trajectory}, p0=get_params(model); kwargs...)

Trains `model`'s neural network parameters against a batch of `data` trajectories using a
two-stage Adam (`η=0.05`, up to 200 iterations) then BFGS (up to 10 iterations) optimization,
computing the loss via [`ensemble_solve`](@ref) (mean over trajectories of the mean squared
error of the modeled states). Compare with [`build_loss`](@ref)/[`fit`](@ref) against a
single `Trajectory`: this method does not hit the bare-`Function`/`get_dynamics` dispatch bug, since
`ensemble_solve` wraps each trajectory's input signal in a `FunctionalSignal`.
Keyword arguments are those of [`_fit`](@ref) (e.g. `save_every_nth`, `η`, `n_iters_adam`,
`n_iters_lbfgs`, `verbose=false` to suppress the progress printout). Returns the optimized
parameters.

!!! warning
    See the warning on [`ensemble_solve`](@ref): the underlying `EnsembleDistributed()` call
    has been observed to segfault independent of any autodiff, so this training path is not
    currently confirmed to run to completion despite avoiding the dispatch bug.
"""
function fit!(model::UniversalDifferentialEquation, data::Vector{<:Trajectory}, p0=get_params(model); kwargs...)
    return _fit(model, data, p0; kwargs...).u
end

#=
function MWE_train(w)
    function _l(p)
        return p.θ[1].^2
    end
    
    adtype = Optimization.AutoZygote()
    optf = Optimization.OptimizationFunction((x, p) -> _l(x), adtype)
    optprob = Optimization.OptimizationProblem(optf, w)
    
    optsol = Optimization.solve(
        optprob,
        OptimizationOptimisers.Adam(0.05),
        allow_f_increases=true,
        maxiters=100
    )
end
=#

"""
    fit!(model::UniversalDifferentialEquation, data::Trajectory, p=get_params(model); kwargs...)

Trains `model` against a single trajectory (driven by its recorded inputs) via [`_fit`](@ref):
Adam (`η=0.005`, up to 100 iterations) then BFGS (up to 5 iterations) on the mean squared error
of the modeled states. Returns the optimized parameters.
"""
function fit!(model::UniversalDifferentialEquation, data::Trajectory, p=get_params(model); kwargs...)
    p_fit = _fit(model, data, p; kwargs...).u
    model.p = p_fit
end
    
"""
    fit(model::AbstractModel, data::AbstractTrajectory, p=get_params(model); kwargs...)

Trains `model`'s parameters `p` against `data` via [`build_loss`](@ref), using a two-stage
Adam then BFGS optimization (`Optimization.jl`). Keyword arguments: `n_iters_adam=500`,
`n_iters_lbfgs=10`, `η=5e-2` (Adam learning rate); remaining `kwargs` are forwarded to
`build_loss`. Returns the final BFGS-optimized parameters.

See the warning on [`build_loss`](@ref): for a [`UniversalDifferentialEquation`](@ref)
against a plain `Trajectory`, this currently errors due to a confirmed dispatch bug — use
`fit!(::UniversalDifferentialEquation, ::Vector{<:Trajectory}, ...)` instead.
"""
function fit(model::AbstractModel, data::AbstractTrajectory, p=get_params(model); kwargs...)
    pinit = p
    _l = build_loss(model, data; kwargs...)
        
    n_iters_adam = get(kwargs, :n_iters_adam, 500)
    n_iters_lbfgs = get(kwargs, :n_iters_lbfgs, 10)
    
    η = get(kwargs, :η, 5e-2)
    
    _printevery = Int(round(n_iters_adam/100))
    iter = 0
    
    function cb(p, l)
        iter += 1
        if (iter % _printevery) == 0
            println("Iter $iter loss: $l")
        end
        return false
    end
    
    adtype = Optimization.AutoZygote()
    optf = Optimization.OptimizationFunction((x, p) -> _l(x), adtype)
    optprob = Optimization.OptimizationProblem(optf, ComponentArray(pinit))
    
    
    optsol = Optimization.solve(
        optprob,
        OptimizationOptimisers.Adam(η),
        callback=cb,
        allow_f_increases=true,
        maxiters=n_iters_adam
        )
    
    _printevery = 1
        
    optprob2 = remake(optprob; u0 = optsol.u)
    optsol2 = Optimization.solve(
        optprob2, 
        OptimizationOptimJL.Optim.BFGS(; initial_stepnorm=0.01f0);
        callback=cb, 
        maxiters=n_iters_lbfgs,
        maxtime=40
    )    
    return optsol2.u
end


"""
    fit!(model::CompositeModel, traj::Trajectory; kwargs...)

Teacher-forced training of a `CompositeModel` of per-observation
[`UniversalDifferentialEquation`](@ref)s on an unsegmented trajectory: each submodel `i` is fit
independently with `fit!(::UniversalDifferentialEquation, ::Trajectory)` on
[`submodel_data`](@ref)`(model, traj, i)`, i.e. its own observation, driven by the exogenous
inputs plus the *measured* [`coupled_observations`](@ref). `kwargs` are forwarded to every
submodel's fit (e.g. `save_every_nth`, `η`, `n_iters_adam`). Each submodel warm-starts from
its current params, and the fitted params are committed in place. Returns `get_params(model)`.

Each submodel `i` must be built with `m = n_exogenous_inputs + length(coupled_observations(model, i))`.

Hybrid submodels' guards and resets are learned pooled over the trajectories in `edge_data` (by
default `traj` alone), not forwarded to the submodel fits.
"""
function fit!(model::CompositeModel, traj::Trajectory; edge_data=[traj], kwargs...)
    for (i, sub) in enumerate(model.submodels)
        sub_data = traj[i, :]
        n_inputs = sub_data.u === nothing ? 0 : size(sub_data.u, 1)
        sub_data = is_hybrid(sub.model) ? segment(sub_data, mode_signal(model, traj, i))  : sub_data
        
        #sub.model.m == n_inputs ||
            #error("Submodel $i has m = $(sub.model.m) inputs, but its data has $n_inputs ($(n_inputs - length(coupled_observations(model, i))) exogenous + $(length(coupled_observations(model, i))) coupled observations).")

        fit!(sub.model, sub_data; kwargs...)
        #set_params!(sub.model, fit!(sub.model, sub_data; kwargs...))
    end

    # Guards are learned on the full trajectory (all observed outputs at each switch), so a
    # submodel's switching can depend on other submodels' states. Source/target are the
    # encoder's (latent) mode labels of the segments split at submodel i's switch times.
    for (i, sub) in enumerate(model.submodels)
        is_hybrid(sub.model) || continue
        segs = [segment(t, mode_signal(model, t, i)) for t in edge_data]
        set_transitions!(sub.model, identify_edges(sub.model, segs, get_params(sub.model), 1; signal_idx=i:i))
    end
    return get_params(model)
end

"""
    mode_signal(model::CompositeModel, traj::Trajectory, i)

Index in `traj.q` of the discrete signal hybrid submodel `i` segments on: `model.model_to_mode[i]`
if set, else the trajectory's only signal.
"""
function mode_signal(model::CompositeModel, traj::Trajectory, i)
    model.model_to_mode !== nothing && haskey(model.model_to_mode, i) && return model.model_to_mode[i]
    length(traj.q) == 1 && return 1
    throw(ArgumentError("hybrid submodel $i: the data has $(length(traj.q)) discrete signals; set which one it segments on in the CompositeModel's `model_to_mode` (`mode` in a surrogate config)"))
end

function fit!(model::CompositeModel, current_data::SegmentedTrajectory)
    @warn "This fit! call may need to be updated ad-hoc since it was ripped out of a larger falsify loop prior to extension of the package..."
    # TODO: wrap this all into a more general fit! method and dispatch
    for (i, submodel_Submodel) in enumerate(model.submodels) #keys(alg.model.submodels)
        submodel = submodel_Submodel.model
        
        if FalsificationLearning.is_hybrid(submodel)
            signal_idxs = model.model_to_output[i] #TODO: make this adaptive
            no_of_trajectories = 15
            
            
            segmented_D = segment(current_data)
            
            if length(signal_idxs) > 1
                @warn "Hybrid model mapped to multiple signals but only fitting on the first. Solution performance may suffer. General version needs implementation."
            end
            
            segmented_D_sig1 = get_segment(segmented_D, 2)[2, :]
                            
            p_fit = FalsificationLearning.fit!(submodel, segmented_D_sig1, no_of_trajectories; verbose=verbose)
            
            FalsificationLearning.set_params!(submodel, p_fit.u)
            
            for signal_id in signal_idxs
                _mdl = deepcopy(submodel)
                
                edges = FalsificationLearning.identify_edges(_mdl, segmented_D_full, p_fit.u, signal_id; signal_idx=signal_id:signal_id);
                _mdl.transitions = edges
                                    
                push!(trained_models, _mdl)
                push!(trained_params, p_fit)
            end
        else # Continuous case
            signal_idxs = model.model_to_output[i]
            @assert length(signal_idxs) == 1 "Continuous model currently only supports being assigned to a single signal."
            
            ude_data_size = min(5, length(b.data)) # at most 5 trajectories to train on
            ude_data = [s.y[signal_idxs, :] for s in b.data[end-(ude_data_size-1):end]] #[d[1, :] for d in state.data]
            
            Ω0 = get_params(submodel)
            
            p_fit = FalsificationLearning.fit!(submodel, ude_data, Ω0; verbose=verbose) #current_data[1, :])#state.data[end][1, :])
            
            submodel.p = p_fit
            
            push!(trained_models, submodel)
            push!(trained_params, p_fit)
        end
    end
    
    #!        
    compmodel = FalsificationLearning.CompositeModel(Dict([Symbol("M$i") => model for (i, model) in enumerate(trained_models)]), model.observation_coupling, nothing, Dict([i => i for i in 1:length(trained_models)])) # TODO: this needs to be cleanlier done than to remake an entire CompositeModel with full model explicity
    return compmodel
end

# function first_derivative(trajectory::Trajectory, tol=10e-12) #TODO generalize this to pass timesteps and handle multiple trajectories 
#! DEPRECATED ? 
    
#     δts = trajectory.time[2:end] .- trajectory.time[1:end-1]
#     if abs(maximum(δts) - minimum(δts)) > tol
#         throw("Irregular timesteps yet unsupported for finite differencing")
#     end
    
#     x = trajectory.sol
#     t = trajectory.time
    
#     n = length(x)
#     dxdt = zeros(n)
    
#     for i in 2:n-1
#         dt = (t[i+1] - t[i-1])/2
#         dxdt[i] = (x[i+1] - x[i-1]) / (2*dt)
#     end
#     return dxdt
# end
    
# function second_derivative(trajectory::Trajectory, tol=10e-12) #! DEPRECATED ? 
    
#     δts = trajectory.time[2:end] .- trajectory.time[1:end-1]
#     if abs(maximum(δts) - minimum(δts)) > tol
#         throw("Irregular timesteps yet unsupported for finite differencing")
#     end
    
#     x = trajectory.sol
#     t = trajectory.time
    
#     n = length(x) 
#     dx2d2t = zeros(n)
    
#     for i in 2:n-1
#         dt = dt = (t[i+1] - t[i-1])/2
#         dx2d2t[i] = (x[i+1] - 2x[i] + x[i-1]) / dt^2
#     end
#     return dx2d2t
    
# end

# function fit_pysr(model::UDEModel, D::Trajectory, enable_bcd=false; kwargs...)
   
#     X, y_highest = get_regressors(model, D; kwargs...)
    
#     der_bv = get_derivative_bitvector(model.orders)
    
    
#     r, mach = fit(Matrix(X'), Matrix(y_highest'))
    
   
#     if sum(der_bv) == 1
#         best_idxs = argmin.([r.losses])
#         ss = cast_to_statespace(model, [r.equations], best_idxs, 1)
    
#     else
#         best_idxs = argmin.(r.losses)
#         ss = cast_to_statespace(model, r.equations, best_idxs, 1)
        
#     end
    
#     @warn "The state-space model only supports modeling f_unknown currently."
    
#     return ss
    
# end

# function fit(model::SymbolicModel, D::Trajectory)
    
#     X, y = get_regressors(model, D)
#     pysr_models, options = fit(X, y);

    
#     return pysr_models, options
#     #outputs = D[1]["outputs"]["values"][:, 1:1000]
#=

function fit(X::AbstractMatrix, y::AbstractArray)
    
    if size(y)[2] == 1
        
        mdl = SRRegressor(; 
            binary_operators=[+, -, *],#, /], 
            #unary_operators=[exp, log, sin, cos],
            unary_operators=[],
            populations=20
        )
        mach = machine(mdl, X, y[:])
        
    elseif size(y)[2] >= 2
        
        mdl = MultitargetSRRegressor(; 
            binary_operators=[+, -, *, /], 
            #unary_operators=[exp, log, sin, cos],
            unary_operators=[],
            populations=20
        )
        mach = machine(mdl, X, y)
    end
    
    fit!(mach)
    r = report(mach)
    
    return r, mach
end
    # i = i[1, 1:1000]
    # y = y[1, 1:1000]
    
    #return x, x1, i, y

    
    #X = vcat(x, x1, i)#, D[1]["inputs"]) #TODO generalize this
    
    
    # options = Options(
    #     binary_operators=[+, *, /, -],
    #     unary_operators=[#=cos, exp=#],
    #     populations=20
    # )

    # hall_of_fame = equation_search(
    #     X, y, niterations=100, options=options,
    #     parallelism=:multithreading
    # )
    
    # return hall_of_fame
    
    # dominating = calculate_pareto_frontier(hall_of_fame)
    
    # #expressions = [node_to_symbolic(d.tree) for d in dominating]
        
#end

function fit(X::AbstractMatrix, y::AbstractArray)
    options = Options(
        binary_operators=[+, *, /, -],
        unary_operators=[exp, log, sin, cos],
        populations=40
    )

    hall_of_fame = equation_search(
        X, y, niterations=100, options=options,
        parallelism=:multithreading
    )
    
    dominating = calculate_pareto_frontier(hall_of_fame)
    
    return hall_of_fame, options
end
=#



"""
    fit!(model::NeuralHybridAutomaton, traj::Trajectory; edge_data=[traj], kwargs...)

Trains a stand-alone `model` on an unsegmented trajectory, as `fit!(::CompositeModel, ::Trajectory)`
does for a hybrid submodel: fits the flows on `traj` segmented by its modes, then learns the guards
and resets pooled over the trajectories in `edge_data` (by default `traj` alone; pass every
trajectory seen so far to accumulate switches across experiments). `kwargs` go to
`fit!(::NeuralHybridAutomaton, ::SegmentedTrajectory)`. Returns `get_params(model)`.
"""
function fit!(model::NeuralHybridAutomaton, traj::Trajectory; edge_data=[traj], kwargs...)
    fit!(model, _edge_segments(model, traj); kwargs...)
    set_transitions!(model, identify_edges(model, _edge_segments.(Ref(model), edge_data), get_params(model), 1))
    return get_params(model)
end


function fit!(model::NeuralHybridAutomaton, trajs::Vector{<:Trajectory}; edge_data=trajs, kwargs...)
    fit!(model, _edge_segments.(Ref(model), trajs); kwargs...)
    set_transitions!(model, identify_edges(model, _edge_segments.(Ref(model), edge_data), get_params(model), 1))
    return get_params(model)
end

# Only the modeled outputs, the first rows of x (a surrogate may model fewer than the system
# has), segmented by the discrete signal; discrete outputs such as a gear are in traj.q.
_edge_segments(model::NeuralHybridAutomaton, traj::Trajectory) =
    segment(traj[1:length(model.hybrid_states[1].n), :])

function _residuals(model::NeuralHybridAutomaton, trajs::SegmentedTrajectory, p; save_every_nth=10, no_of_trajectories=length(trajs.segments), λ_mode=1.0, sensealg=nothing, _...)
    obs_idxs = ignore(() -> get_observation_idxs(BitVector(model.g[1, :])))

    s, ε = ensemble_solve(model, trajs, p, no_of_trajectories; save_observed_only=false, save_every_nth=save_every_nth, sensealg=sensealg)
    # Only the modeled states (the first length(obs_idxs) rows, same convention as get_x0) are fit.
    idx(x) = ignore(() -> get_save_idxs(size(x, 2), save_every_nth))
    
    #@show size(Array(s.u[1])[obs_idxs, :]), size(trajs.segments[1].traj.x[1:length(obs_idxs), idx(trajs.segments[1].traj.x)])
    
    # A diverging θ truncates a segment's solve: give that segment a huge but finite residual, as
    # _residuals(::UniversalDifferentialEquation, ...) does. The 0 * sum(p) penalty ties the loss to
    # p, so Zygote returns a zero gradient rather than `nothing` when every segment is truncated.
    n_x(i) = length(idx(trajs.segments[i].traj.x))
    truncated = ignore(() -> [size(Array(s.u[i]), 2) != n_x(i) for i in 1:no_of_trajectories])
    r = [truncated[i] ? fill(1e5, length(obs_idxs), n_x(i)) :
         Array(s.u[i])[obs_idxs, :] - trajs.segments[i].traj.x[1:length(obs_idxs), idx(trajs.segments[i].traj.x)]
         for i in 1:no_of_trajectories]

    labels = ignore(() -> [training_label(trajs.segments[i].mode) for i in 1:no_of_trajectories])
    L_q = _mode_loss(ε, labels; λ_mode=λ_mode)

    return r, any(truncated) ? L_q + 0 * sum(p) : L_q
end

function _residuals(model::NeuralHybridAutomaton, data::Vector{<:SegmentedTrajectory}, p; max_segments=15, kwargs...)
    rs = [_residuals(model, s, p; kwargs..., no_of_trajectories=min(max_segments, length(s.segments))) for s in data]
    return reduce(vcat, first.(rs)), sum(last.(rs)) / length(rs)
end

"""
    _mode_loss(ε, labels; λ_mode=1.0)

The NHA's penalty on its per-segment encoder outputs `ε`. With observed labels (no `nothing` in
`labels`, see [`training_label`](@ref)), the encoder learns them: `λ_mode` times their mean
cross-entropy (the flows already ran in the labelled modes). Otherwise the mode separation
penalty: consecutive segments should be assigned different modes.
"""
function _mode_loss(ε, labels; λ_mode=1.0)
    if !isempty(labels) && all(!isnothing, labels)
        return λ_mode * sum(-log(max(ε[i][labels[i]], 1e-12)) for i in eachindex(labels)) / length(labels)
    end
    return 10 * sum(ε[i]' * ε[i+1] for i in 1:(length(ε)-1); init=0.0) / max(1, length(ε)-1) #! This assumes that segments are ordered and > 1
end

# BFGS stage is off by default for the NHA (enable with `n_iters_lbfgs`).
_fit_defaults(::NeuralHybridAutomaton, ::Union{SegmentedTrajectory, Vector{<:SegmentedTrajectory}}) = (n_iters_lbfgs=0,)

"""
    fit!(model::NeuralHybridAutomaton, trajs::SegmentedTrajectory, no_of_trajectories=length(trajs.segments); max_segments=15, kwargs...)

Trains `model` against the first `min(no_of_trajectories, max_segments, length(trajs.segments))`
segments of `trajs` via [`_fit`](@ref) (Adam with `η=0.005` for `iters=200` iterations, comparing
every `save_every_nth=10`-th step), then commits the fit via `set_params!`/`set_q0!`.
`max_segments` caps the training cost on trajectories with many mode switches. Returns the
`Optimization.jl` solution.

If the system observes the mode (segments labelled `DiscreteMode{Observed}`), each segment is
fit in its labelled mode and the encoder learns the labels, weighted by `λ_mode` (default 1.0, see
[`_mode_loss`](@ref)); otherwise the encoder assigns the modes.
"""
function fit!(model::NeuralHybridAutomaton, trajs::SegmentedTrajectory, no_of_trajectories=length(trajs.segments); max_segments=15, kwargs...)
    # `iters` is kept as an alias for `n_iters_adam`.

    no_of_trajectories = min(no_of_trajectories, max_segments, length(trajs.segments))

    iters = haskey(kwargs, :iters) ? (n_iters_adam=kwargs[:iters],) : (;)
    optsol = _fit(model, trajs, get_params(model); no_of_trajectories=no_of_trajectories, iters..., kwargs...)

    # Commit the fit to `model` here (params + inferred initial mode) so callers don't have to
    # separately call set_params!/set_q0! themselves after every fit! — mirrors the `!` in fit!'s
    # own name actually mutating its argument, which it didn't do before.
    
    
    #transitions = FalsificationLearning.identify_edges(model, trajs, optsol.u, 1)#; signal_idx=signal_id:signal_id);
    #set_transitions!(model, transitions)
        
    set_params!(model, optsol.u)
    set_q0!(model, trajs.segments[1])

    return optsol
end

function fit!(model::NeuralHybridAutomaton, data::Vector{<:SegmentedTrajectory}; max_segments=15, kwargs...)
    optsol = _fit(model, data, get_params(model); max_segments=max_segments, kwargs...)
    set_params!(model, optsol.u)
    set_q0!(model, data[end].segments[1])
    return optsol
end


"""
    learn_guards_linear(θ::Matrix{<:Number}; interior=nothing, features=identity, switch_weight=10.0, rtol=1e-6)
    learn_guards_linear(trans_mat::TransitionSamples; kwargs...)

Fits a guard `g(x) = w'φ(x) + b`, with `φ = features`, to observed transition points (the rows of
`θ`, via [`construct_regressor`](@ref)) by total least squares: `min Σᵢ (w'φ(xᵢ) + b)²` subject to
`‖w‖ = 1`, i.e. `w` is the right singular vector of the centred features with the smallest
singular value and `b = -w'mean(φ(xᵢ))`. For exact points this is the surface through them, for
noisy ones the best fit; its sign is arbitrary (see [`orient_guard`](@ref)).

If the transition points don't determine the surface (the centred features have more than one
zero direction, singular values below `rtol` times the largest: too few or degenerate points for
the number of features), `g = 0` at them has many solutions, `g ≡ 0` among them. Points inside the
source mode (the rows of `interior`) then give the target `g = -1`, which makes it an ordinary
least-squares problem: `g = 0` at the transition points (rows weighted by `switch_weight`) and
`g = -1` at the interior points, solved for the minimum-norm `(w, b)` with `pinv`. Even a single
switch so gives a guard, negative inside the source mode. Without `interior` points the
underdetermined case returns `nothing` (with a warning).

With the default `features=identity` the guard is the hyperplane `A*x + b` (a [`linear_guard`](@ref));
for polynomial guards pass e.g. `features=poly_features(2)` (a [`feature_guard`](@ref)).

The `TransitionSamples` method fits every observed `(source, target)` mode pair in `trans_mat`,
with that edge's source-segment midpoints (`interior_data`) as `interior`, and returns a
`Vector{Transition}` of the fitted guards. This is the mechanism behind post-hoc guard learning for
[`NeuralHybridAutomaton`](@ref)/[`CompositeModel`](@ref): see `get_trans_samples`/[`identify_edges`](@ref)
for how `TransitionSamples` are constructed from data.
"""
function learn_guards_linear(θ::Matrix{<:Number}; interior=nothing, features=identity, switch_weight=10.0, rtol=1e-6, kwargs...)
    feature_rows(X) = reduce(vcat, (reshape(features(X[i, :]), 1, :) for i in axes(X, 1)))
    Φ = feature_rows(θ)
    μ = vec(mean(Φ, dims=1))
    F = svd(Φ .- μ'; full=true)
    n_features = size(Φ, 2)
    rank_c = count(>(rtol * maximum(F.S; init=0.0)), F.S)

    if rank_c >= n_features - 1 # determined: the surface through the transition points
        w = F.V[:, end]
        b = -(w' * μ)
    elseif interior !== nothing # underdetermined: minimum-norm least squares, g = 0 at switches, -1 inside
        Φi = feature_rows(interior)
        A = vcat(switch_weight .* [Φ ones(size(Φ, 1))], [Φi ones(size(Φi, 1))])
        wb = pinv(A; rtol=rtol) * [zeros(size(Φ, 1)); -ones(size(Φi, 1))]
        w, b = wb[1:end-1], wb[end]
    else
        @warn "A transition guard is not uniquely determinable without interior points: Got centred features of rank $rank_c with $n_features features (need ≥ $(n_features - 1)). Returning nothing."
        return nothing
    end
    return features === identity ? linear_guard(permutedims(w), b) : feature_guard(w, b, features)
end

"The guard `x -> A*x + b`; `A` and `b` stay readable as the closure's fields."
linear_guard(A, b) = x -> (A*x)[1] + b

"The guard `x -> w'φ(x) + b`; `w`, `b` and `φ` stay readable as the closure's fields."
feature_guard(w, b, φ) = x -> w' * φ(x) + b

"""
    poly_features(degree::Int)

Feature map for polynomial guards (`features` of [`learn_guards_linear`](@ref)/[`identify_edges`](@ref)):
`x ->` every monomial of `x`'s entries of total degree `1:degree`, each once (the constant is the
guard's `b`). For `d` states that is `binomial(d + degree, degree) - 1` features, and the fit
needs at least that many well-spread transition points.
"""
function poly_features(degree::Int)
    degree >= 1 || throw(ArgumentError("poly_features: degree must be ≥ 1, got $degree"))
    return function (x)
        terms = collect(x)
        prev = [(i, x[i]) for i in eachindex(x)] # (last factor's index, monomial): non-decreasing indices, so each monomial once
        for _ in 2:degree
            prev = [(j, m * x[j]) for (i, m) in prev for j in i:lastindex(x)]
            append!(terms, last.(prev))
        end
        return terms
    end
end

"""
    orient_guard(g, interior_points::Vector{TrajectoryPoint})

The guard `g` (a [`linear_guard`](@ref) or [`feature_guard`](@ref)), sign-flipped if needed so that it's negative
at most of `interior_points`, points inside the source mode's segments: the sign of
`learn_guards_linear`'s total-least-squares fallback is arbitrary, and the transition callbacks need guards to be negative
while the source mode continues and to switch on an upward crossing (see
`get_transition_cb(::Transition, ...)`). Without interior points `g` is returned as is.
"""
function orient_guard(g, interior_points::Vector{TrajectoryPoint})
    if isempty(interior_points)
        @warn "No source-mode interior points to orient a guard with; keeping the sign learn_guards_linear gave it, so the transition may fire on the wrong crossing." maxlog = 1
        return g
    end
    n_positive = count(p -> g(p.sol) > 0, interior_points)
    n_positive > length(interior_points) / 2 || return g
    return hasproperty(g, :φ) ? feature_guard(-g.w, -g.b, g.φ) : linear_guard(-g.A, -g.b)
end

# function learn_guards(segments, condition_type="linear")
#     if condition_type == "linear"
#         guards = learn_guards_linear(segments)
#     else
#         error("Not yet implemented")
#     end
# end

"""
    construct_regressor(transition_points::Vector{TrajectoryPoint})

Stacks the `.sol` state vector of each `TrajectoryPoint` in `transition_points` into a
matrix (one row per point), for use as the regressor `θ` in [`learn_guards_linear`](@ref).
"""
function construct_regressor(transition_points::Vector{TrajectoryPoint})

    _θ = []
    for point in transition_points
        push!(_θ, reshape(point.sol, 1, :))
    end

    return reduce(vcat, _θ)
end

function learn_guards_linear(trans_mat::TransitionSamples; kwargs...)
    indexer = trans_mat.indexer
    transitions::Vector{Transition} = []

    for src in collect(keys(trans_mat.indexer))
        for tar in collect(keys(trans_mat.indexer))
            if trans_mat.adjacency[indexer[src], indexer[tar]] == 1
                θ = construct_regressor(trans_mat.transition_data[indexer[src], indexer[tar]])
                interior_points = trans_mat.interior_data[indexer[src], indexer[tar]]
                interior = isempty(interior_points) ? nothing : construct_regressor(interior_points)
                g = learn_guards_linear(θ; interior=interior, kwargs...)
                if g !== nothing
                    g = orient_guard(g, interior_points)
                    trans = Transition(src, g, tar)
                    push!(transitions, trans)
                end
            end
        end
    end
    return transitions
end

"""
    construct_reset_regressor(reset_pairs::Vector{<:Tuple})

Stacks the pre- and post-switch states `(x⁻, x⁺)` of each pair in `reset_pairs` into matrices
`X⁻`, `X⁺` (one row per switch), for use as the regressors in [`learn_resets_linear`](@ref).
The reset counterpart of [`construct_regressor`](@ref).
"""
function construct_reset_regressor(reset_pairs::Vector{<:Tuple})
    X⁻ = reduce(vcat, (reshape(x⁻, 1, :) for (x⁻, _) in reset_pairs))
    X⁺ = reduce(vcat, (reshape(x⁺, 1, :) for (_, x⁺) in reset_pairs))
    return X⁻, X⁺
end

"""
    learn_resets_linear(X⁻::Matrix{<:Number}, X⁺::Matrix{<:Number}; rtol=1e-6)
    learn_resets_linear(trans_mat::TransitionSamples; kwargs...)

Fits a linear reset map `r(x) = R*x + c` taking the switching submodel's continuous state just
before a switch (rows of `X⁻`) to just after it (rows of `X⁺`), by least squares on the jump:
`[R c] = [I 0] + D` with `[X⁻ 1] Dᵀ = X⁺ - X⁻`, solved with `pinv` (singular values below `rtol`
times the largest dropped). With enough independent switches this is the ordinary least-squares
fit of `[X⁻ 1] [R c]ᵀ = X⁺`; with fewer, the minimum-norm correction of the identity: the observed
switches are mapped, the directions they don't cover are left unchanged. The reset counterpart of
[`learn_guards_linear`](@ref).

The `TransitionSamples` method fits every observed `(source, target)` mode pair in `trans_mat`
with reset data and returns a `Dict((source, target) => reset)`, which [`identify_edges`](@ref)
attaches to the learned transitions.
"""
function learn_resets_linear(X⁻::Matrix{<:Number}, X⁺::Matrix{<:Number}; rtol=1e-6, kwargs...)
    n = size(X⁻, 2)
    Rc = vcat(Matrix{Float64}(I, n, n), zeros(1, n)) + pinv([X⁻ ones(size(X⁻, 1))]; rtol=rtol) * (X⁺ - X⁻)
    R = permutedims(Rc[1:end-1, :])
    c = vec(Rc[end, :])
    return x -> R*x .+ c
end

function learn_resets_linear(trans_mat::TransitionSamples; kwargs...)
    indexer = trans_mat.indexer
    resets = Dict()
    for src in collect(keys(indexer)), tar in collect(keys(indexer))
        pairs = trans_mat.reset_data[indexer[src], indexer[tar]]
        isempty(pairs) && continue
        resets[(src, tar)] = learn_resets_linear(construct_reset_regressor(pairs)...; kwargs...)
    end
    return resets
end

"""
    learn_guards(mdl::CompositeModel, data::Trajectory, type="linear")

Intends to learn transition guards for each hybrid submodel of `mdl` from `data`, by
building a [`TransitionSamples`](@ref) per submodel and fitting guards with
[`learn_guards_linear`](@ref).

!!! warning
    Currently non-functional: `hybridtrait(mdl)` for a [`CompositeModel`](@ref) always
    returns `IsContinuous()` (see the confirmed bug on [`hybridtrait`](@ref)'s docstring), so
    the leading `@assert` always fails, even for a `CompositeModel` that does contain a
    [`NeuralHybridAutomaton`](@ref) submodel. It also reads `mdl.mapper`, a field
    `CompositeModel` does not have (see the analogous confirmed bug on
    `get_trans_samples(::Trajectory, ::CompositeModel)`).
"""
function learn_guards(mdl::CompositeModel, data::Trajectory, type="linear")

    @assert typeof(hybridtrait(mdl)) == IsHybrid "Model does not have transitions."
    
    #TODO: Add identifier handling if some submodels assume the same
    #TODO: mode identifiers
    
    #TODO: Add some handling if continuous states are not mapped 1-to-1
    
    for (i, sub) in enumerate(mdl.submodels)
        tm = get_trans_samples(data, mdl.mapper[i])
        
        trans = learn_guards_linear(tm)
    end
end


"""
    _trans_samples(mdl::NeuralHybridAutomaton, data::SegmentedTrajectory, p, row_idx; signal_idx=1:size(data.segments[1].traj.x, 1))

Builds the raw [`TransitionSamples`](@ref) for one trajectory's segments (`data.views[row_idx]`),
without fitting guards or resets: takes each segment's mode from [`segment_mode`](@ref) (its
observed label, else the argmax of `mdl.encoder`) and records, at each segment boundary, the trajectory point (for
guards), the middle point of the source segment (to orient the guard, see `orient_guard`) and the
modeled state `(x⁻, x⁺)` at the end of the previous and the start of the next segment (for
resets; `get_xT`/`get_x0` on the `signal_idx` rows with `mdl`'s ODE orders, skipped where a
segment is too short to difference). Shared by both `identify_edges` methods below.
"""
function _trans_samples(mdl::NeuralHybridAutomaton, data::SegmentedTrajectory, p, row_idx; kwargs...)
    _p = p

    transition_data = [Vector{TrajectoryPoint}() for _ in 1:mdl.n_modes, _ in 1:mdl.n_modes]
    reset_data = [Tuple{Vector{Float64}, Vector{Float64}}[] for _ in 1:mdl.n_modes, _ in 1:mdl.n_modes]
    interior_data = [Vector{TrajectoryPoint}() for _ in 1:mdl.n_modes, _ in 1:mdl.n_modes]
    midpoint(traj) = traj[cld(length(traj.t_x), 2)]


    segments = data.segments[data.views[row_idx]]

    # Rows the encoder classifies on; the transition points keep all rows of the segment.
    signal_idx = get(kwargs, :signal_idx, 1:size(segments[1].traj.x, 1))
    orders = mdl.hybrid_states[1].n # as in ensemble_solve
    differentiable(traj) = maximum(orders) < 2 || length(unique(traj.t_x)) >= 2

    seg = segments[1]

    features = seg.traj[signal_idx, :]

    source = segment_mode(mdl, seg, mdl.encoder(features, _p.ε))
    transition_point = seg.traj[length(seg.traj.t_x)]
    interior_point = midpoint(seg.traj)
    prev = seg.traj[signal_idx, :]

    for seg in segments[2:end]
        next = seg.traj[signal_idx, :]
        ε = mdl.encoder(next, _p.ε)
        target = segment_mode(mdl, seg, ε)
        push!(transition_data[source, target], transition_point)
        push!(interior_data[source, target], interior_point)
        if differentiable(prev) && differentiable(next)
            x⁻, x⁺ = get_xT(prev, orders), get_x0(next, orders)
            all(isfinite, x⁻) && all(isfinite, x⁺) && push!(reset_data[source, target], (x⁻, x⁺))
        end

        transition_point = seg.traj[length(seg.traj.t_x)]
        interior_point = midpoint(seg.traj)
        prev = next
        source = target
    end

    adj_mat = BitArray(1 .- isempty.(transition_data))
    return TransitionSamples(adj_mat, transition_data, Dict([1:mdl.n_modes;] .=> [1:mdl.n_modes;]), reset_data, interior_data)
end

"""
    _trans_samples(mdl::NeuralHybridAutomaton, data::SegmentedTrajectory, p, row_idx; signal_idx=1:size(data.segments[1].traj.x, 1))

Extracts the ground-true [`TransitionSamples`](@ref) for one trajectory's segments (`data.views[row_idx]`),
provided that the mode switch are available in Trajectory. #TODO: This is currently just a wrapper of get_trans_samples. Fix this.
"""
_trans_samples(data::Trajectory, idx::Int) = get_trans_samples(data, idx)


"""
    identify_edges(mdl::NeuralHybridAutomaton, data::SegmentedTrajectory, p, row_idx; signal_idx=1:size(data.segments[1].traj.x, 1))

Infers the mode-transition structure of `mdl` from segmented trajectory `data`: builds a
[`TransitionSamples`](@ref) via [`_trans_samples`](@ref) for the segments observed along
`data.views[row_idx]`, then fits guards from it via [`learn_guards_linear`](@ref) and reset maps
via [`learn_resets_linear`](@ref).
"""
function identify_edges(mdl::NeuralHybridAutomaton, data::SegmentedTrajectory, p, row_idx; kwargs...)
    trans_samples = _trans_samples(mdl, data, p, row_idx; kwargs...)
    return attach_resets(learn_guards_linear(trans_samples; kwargs...), learn_resets_linear(trans_samples; kwargs...))
end

"""
    identify_edges(mdl::NeuralHybridAutomaton, data::Vector{<:SegmentedTrajectory}, p, row_idx; signal_idx=1:size(data[1].segments[1].traj.x, 1))

Pools transition samples across multiple independent trajectories before fitting guards, via
the [`merge`](@ref) combinator over [`TransitionSamples`](@ref)).
"""
function identify_edges(mdl::NeuralHybridAutomaton, data::Vector{<:SegmentedTrajectory}, p, row_idx; kwargs...)
    trans_samples = reduce(merge, (_trans_samples(mdl, d, p, row_idx; kwargs...) for d in data))
    return attach_resets(learn_guards_linear(trans_samples; kwargs...), learn_resets_linear(trans_samples; kwargs...))
end

function identify_edges(data::Vector{<:SegmentedTrajectory}, row_idx; kwargs...)
    trans_samples = reduce(merge, (_trans_samples(d, row_idx; kwargs...) for d in data))
    return attach_resets(learn_guards_linear(trans_samples; kwargs...), learn_resets_linear(trans_samples; kwargs...))
end

"`transitions` with the reset map of each one's (source, target) edge from `resets`, where there is one."
attach_resets(transitions, resets) =
    [Transition(tr.source, tr.guard, tr.target, get(resets, (tr.source, tr.target), tr.reset)) for tr in transitions]
attach_resets(transitions::Nothing, resets) = nothing


# function preprocess(data; kwargs...)
#     shooting_window = get(kwargs, :shooting_window, nothing)
        
#     if shooting_window !== nothing
#         train_data = setup_multipleshooting(data, shooting_window)
#     else
#         train_data = data
#     end
    
#     #TODO: add preprocessing steps
    
#     #TODO: Seperate validation and train data
#     return TrajectoryDataset(train_data, train_data)
# end


# """
# UDE model loss. Just regular loss handling that requires a mode identification
# """
# function L(d::Dict, θ::ComponentVector, model::UDEModel; kwargs...)
    
#     sol = d["sol"]
#     t = d["time"]
    
#     v0::Float64 = (sol[3, 2] - sol[3, 1])/(t[2] - t[1])

    
#     L::Float64 = loss_fn_1(X̄, X̂)
    
#     return L#, nothing
# end


function loss_fn_1(true_dyn, pred_dyn)
   
    td = @view true_dyn[:]
    pd = @view pred_dyn[:]
    
    
    e_traj = mean((td .- pd).^2)
    
    e_diff = ((pred_dyn[2:end] .- pred_dyn[1:end-1]) .- (true_dyn[2:end] .- true_dyn[1:end-1])).^2
        
    loss = e_traj + 2*mean(e_diff)
    return loss
end


function segment_trajs(D::Vector{<:AbstractMatrix}) #* Preprocessing step of segmenting trajectories by mode.
    
    X::Vector{Matrix{Float64}} = []
    
    for d in D
        
        l = size(d)[2]
        s_idx, e_idx = 1, 1
                        
        while e_idx+1 < l
            while (d[1, e_idx] == d[1, e_idx + 1]) & (e_idx+1 < l)
                e_idx += 1
            end
            
            if ((e_idx - s_idx) > 2) & (s_idx != 2) #* Ignore trajectories with only one datapoint and ignore first subtrajectory as this is with wrong model
                
                c1_states = @view d[5, s_idx:e_idx] 
                c2_states = @view d[6, s_idx:e_idx]
                modes = @view d[1, s_idx:e_idx]
                
                push!(X, hcat(c1_states, c2_states, modes))
            end
            e_idx += 1
            s_idx = e_idx
        
        end
    end
    
    return X  #* Returns vector of segmented state trajectories
end

function segment_trajs(D::Vector{<:Dict})
    
    X::Vector{Dict} = []
    
    for d in D
        
        sol = d["sol"]
        time = d["time"]
        
        l = size(sol)[2]
        s_idx, e_idx = 1, 1
                        
        while e_idx+1 < l
            while (sol[1, e_idx] == sol[1, e_idx + 1]) & (e_idx+1 < l)
                e_idx += 1
            end
            
            if ((e_idx - s_idx) > 2) & (s_idx != 2) #* Ignore trajectories with only one datapoint and ignore first subtrajectory as this is with wrong model
                
                c1_states = @view sol[:, s_idx:e_idx] 

                
                push!(X, Dict("sol"=>c1_states, "time"=>time[s_idx:e_idx]))
            end
            e_idx += 1
            s_idx = e_idx
        
        end
    end
    
    return X
end


# function plot_subtrajectory(idx, X)
    
#     Plots.plot(1:size(X[idx])[1], X[idx][:,2])
    
# end


# function synth_true(mode::Int, IVs::Vector{Float64}, tend::Float64; saveat=Nothing)

#     if saveat==Nothing
#         saveat=0.0:1.0:tend
#     end
    
#     function know_dyn!(du, u, p, t)
#         du .= [0, 1, -u[3]]    
#     end
    
#     prob::ODEProblem = ODEProblem{true}(know_dyn!, [IVs[1], IVs[1], IVs[1]], (0.0, tend))
    
#     S = Array(solve(prob, Tsit5(), saveat=saveat))
#     S = reshape(S[mode, :], 1, :)
    
#     return S
    
# end


function encode(features::Vector{Float64},  θ; kwargs...)
    
    model = get(kwargs, :model, nothing)
    
    if model === nothing
        throw(error("No model given"))
    end
    
    return model.ε(features, θ.p_ε, model.st_ε)[1]

end




"""
    onehot_encode(P::Vector)

Returns a one-hot vector with a `1` at `argmax(P)` and zeros elsewhere, e.g. for
hard-selecting a mode from softmax logits `P`.
"""
function onehot_encode(P::Vector)

    encoding = zeros(length(P))
    maxidx = argmax(P)
    encoding[maxidx] = 1

    return encoding
end


"""
    rrule(::typeof(onehot_encode), P)
    rrule(::typeof(make_hard), P)

Straight-through estimator (STE) adjoints for the non-differentiable hard-selection
functions [`onehot_encode`](@ref) and `make_hard`: the forward pass computes the
true (non-differentiable) hard output, but the backward pass passes the cotangent straight
through as if the function were the identity. This lets gradients flow through a
[`NeuralHybridAutomaton`](@ref)'s discrete mode selection during training.
"""
function rrule(::typeof(onehot_encode), P) #! defined Straight-Through Estimator
    u_primal = onehot_encode(P)

    function obtain_pullback(u_tangent)

        func_tangent = NoTangent()
        straight_through_gradient = I(length(P)) * u_tangent

        return func_tangent, straight_through_gradient
    end
    return u_primal, obtain_pullback
end

function rrule(::typeof(make_hard), P)
    u_primal = make_hard(P)
    
    function obtain_pullback(u_tangent)
        
        func_tangent = NoTangent()
        straight_through_gradient = I(length(P)) * u_tangent
        
        return func_tangent, straight_through_gradient
    end
    return u_primal, obtain_pullback
end



#=

"""
Add anonymous method to NeuralODE that takes external input signals.
ẋ = f(x(t), u(t), p)
x(0) = x0
"""
basic_tgrad(u, p, t) = zero(u) #? From neural_de.jl
function (n::NeuralODE)(x, p, st, itp_signal; kwargs...)
    model = StatefulLuxLayer{true}(n.model, nothing, st)

    saveat = itp_signal.knots[1]
    tspan = (saveat[1], saveat[end])
    
    
    dudt(u, p, t) = model(vcat(u, itp_signal(t)), p)
    ff = ODEFunction{false}(dudt; tgrad = basic_tgrad)
    prob = ODEProblem{false}(ff, x, tspan, p)
    

    return (
        solve(prob, n.args...;
            sensealg = InterpolatingAdjoint(; autojacvec = ZygoteVJP()), saveat=saveat#=, n.kwargs...=#),
        model.st)
end
=#