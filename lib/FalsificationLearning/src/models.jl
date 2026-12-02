"""
    AbstractModel

Supertype for all surrogate model types in FalsificationLearning.jl, including
[`UniversalDifferentialEquation`](@ref), [`NeuralHybridAutomaton`](@ref) and
[`CompositeModel`](@ref). A model is callable on a state/[`Trajectory`](@ref) and
parameters to simulate the surrogate, and typically implements `get_dynamics`, `get_params`,
`set_params!`, `get_order` and `get_state_size`.
"""
abstract type AbstractModel end

"""
    DynamicsTerm

Supertype for the additive terms composing the right-hand side of a
[`UniversalDifferentialEquation`](@ref): [`KnownDynamics`](@ref) (the nominal, physics-based
term) and [`ResidualDynamics`](@ref) (the learned neural network correction).
"""
abstract type DynamicsTerm end

"""
    EvaluationType

Supertype distinguishing how a hybrid model's dynamics are evaluated: with a soft,
differentiable mode mixture during training ([`TrainingEvaluation`](@ref)), or with the
hard, argmax-selected mode during inference ([`InferenceEvaluation`](@ref)).
"""
abstract type EvaluationType end


"""
    TrainingEvaluation <: EvaluationType

Selects training-time dynamics evaluation, where a [`NeuralHybridAutomaton`](@ref) blends
its modes according to the (soft) encoder output rather than hard-switching, so that
gradients flow through the mode selection.
"""
struct TrainingEvaluation <: EvaluationType end

"""
    InferenceEvaluation <: EvaluationType

Selects inference-time dynamics evaluation, where a [`NeuralHybridAutomaton`](@ref) simulates
using only the single active (argmax) mode.
"""
struct InferenceEvaluation <: EvaluationType end

"""
    KnownDynamics(A, B)
    KnownDynamics(f_known!, nothing)

The nominal, known-physics term of a [`UniversalDifferentialEquation`](@ref): a linear
state-space dynamics `ẋ = A*x + B*u`. For a UDE in controllable canonical form, `A` is the
shift/derivative matrix (see [`get_derivative_bitmatrix`](@ref)) and `B` maps control inputs
`u` onto the state derivatives. Alternatively, a custom in-place function
`f_known!(dx, x, u, t)` that adds its known-dynamics contribution onto `dx`.
"""
mutable struct KnownDynamics{A, B} <: DynamicsTerm
    A::A
    B::B
    function KnownDynamics(A, B)
        return new{typeof(A), typeof(B)}(A, B)
    end
end

function (d::KnownDynamics{<:AbstractArray, <:AbstractArray})(x, u)
    return d.A*x + d.B*u
end

"""
    get_dynamics(d::KnownDynamics)

Returns an in-place update function `f!(dx, x, u, t)` that adds `d.A*x + d.B*u` onto `dx`.
"""
function get_dynamics(d::KnownDynamics)
    function f!(dx, x, u, t)
        #u = eval_u(ψ, t)
        dx .+= d(x, u)
    end
    return f!
end

# Custom known dynamics: `f_known!(dx, x, u, t)` already adds onto `dx`.
get_dynamics(d::KnownDynamics{<:Function, Nothing}) = d.A

"""
    ResidualDynamics(model, st, Z_res=BitMatrix(I(get_order(model))))

The learned residual term of a [`UniversalDifferentialEquation`](@ref): a Lux `model`
(typically a `Chain`) with runtime state `st`, evaluated on a masked/reordered
concatenation of state `x` and control input `u`. `Z_res` selects and orders which entries
of `[x; u]` are fed to the network (defaults to the identity, i.e. no masking).

Calling `(d::ResidualDynamics)(x, u, θ)` evaluates `model(Z_res*[x; u], θ, st)` and returns
the network's scalar output, which is added onto the highest-order state derivative by
[`get_dynamics`](@ref).
"""
mutable struct ResidualDynamics{M, S, Z, N} <: DynamicsTerm
    model::M # Model structure. Could be NN / Fourier series, Chebyshev, etc.
    st::S # Runtime state
    Z_res::Z
    nn_to_x::N
    function ResidualDynamics(model, st, nn_to_x, Z_res=BitMatrix(I(get_order(model))))
        return new{typeof(model), typeof(st), typeof(Z_res), typeof(nn_to_x)}(model, st, Z_res, nn_to_x)
    end
end

"""
    get_order(nn::Lux.Chain)

Returns the input dimension of the first layer of `nn`, used as the inferred state order
when constructing a [`ResidualDynamics`](@ref).
"""
function get_order(nn::Chain)
    return nn.layers.layer_1.in_dims
end

function (d::ResidualDynamics)(x, u, θ)
    z = vcat(x, u)
    # T = promote_type(eltype(x), eltype(u)) # Don't do vcat here... it errors on method ambiguity during pullback.
    # z = Vector{T}(undef, length(x) + length(u))
    # z[1:length(x)] .= x
    # z[length(x)+1:end] .= u
    _z = d.Z_res*z
    d.model(_z, θ, d.st)[1]
end

"""
    get_dynamics(d::ResidualDynamics)

Returns an in-place update function `f!(dx, x, u, θ, t)` that adds the neural network's
scalar output `d(x, u, θ)` onto the last entry of `dx` (the highest-order derivative in
controllable canonical form).
"""
function get_dynamics(d::ResidualDynamics)
    function f!(dx, x, u, θ, t)
        dx .+= d.nn_to_x*d(x, u, θ)
    end
end

# Unused; superseded by eval_signal(ψ, t, m) below.
# function eval_u(ψ::ComponentArray, t) # TODO: Generalize to multiple signals
#     @error "Needs to be generalized"
#     u1 = eval_PiecewiseConstant(ψ.s1, t, DurationEncoding())
#     u2 = eval_PiecewiseConstant(ψ.s2, t, DurationEncoding())
#     u = [u1, u2] |> collect
# end
#
# function eval_u(ψ::NamedTuple, t)
#     u1 = eval_PiecewiseConstant(ψ.s1, t, DurationEncoding())
#     u2 = eval_PiecewiseConstant(ψ.s2, t, DurationEncoding())
#     u = [u1, u2] |> collect
# end

"""
    eval_signal(signal, t, m)

Evaluates a control/input `signal` at time `t`, dispatching on the signal representation:
`NoSignal` returns an `m`-length zero vector, `FunctionalSignal`
calls the wrapped function, and `MultidimSignal` evaluates each subsignal. Used
by [`get_dynamics`](@ref) for [`UniversalDifferentialEquation`](@ref) to obtain the control
input `u(t)` regardless of how the signal was supplied.
"""
function eval_signal(signal::NoSignal, t, m)
    return zeros(m)
end
function eval_signal(signal::FunctionalSignal{F}, t, m) where {F}
    signal.f(t)
end
function eval_signal(signal::MultidimSignal, t, m)
    return [sig(t) for sig in signal.subsignals]
end
# Piecewise-constant signal parameters, one sub-structure per input channel (s1, s2, ...).
function eval_signal(ψ, t, m)
    return [eval_PiecewiseConstant(getproperty(ψ, ch), t, DurationEncoding()) for ch in propertynames(ψ)]
end

# SS.isscimlstructure(::Parameters) = true
# SS.ismutablescimlstructure(::Parameters) = true

# function SS.canonicalize(::SS.Tunable, p::Parameters)
#     buffer = vcat(collect(p.nn), [])
# end


abstract type AbstractHybridState end

"""
Generic automaton state without neural components.
"""
struct HybridState <: AbstractHybridState
    id
end

"""
    UniversalDifferentialEquation(n, m, hidden_layers; z_to_nn=I(sum(n)+m), f_known! =nothing, B_nominal=zeros(sum(n), m), seed=1111)
    UniversalDifferentialEquation(n, m; kwargs...)

A Universal Differential Equation (UDE) combining known linear state-space dynamics with a
learned neural network residual, in controllable canonical form of order `n` with `m`
control inputs: `ẋ = A*x + B*u + e_n*nn([x; u], θ, st)`, where `A` is the shift/derivative
matrix (see [`get_derivative_bitmatrix`](@ref)) and the neural network correction is added
onto the highest-order state derivative.

# Arguments
- `n`: system order (`Int`), or a vector of orders, one per modeled output.
- `m`: number of control inputs.
- `hidden_layers`: hidden layer widths of the `tanh` MLP residual, which maps the
  `z_to_nn`-selected entries of `[x; u]` to one output per entry of `n`.

# Keyword arguments
- `z_to_nn`: selection/scaling matrix applied to `[x; u]` before it's passed to the network
  (default: identity, i.e. all states and all inputs). Its row count sets the network's input
  size, so dropping entries (e.g. a position the dynamics don't depend on) is allowed.
- `nn_to_x`: deprecated and ignored; the network's outputs always go onto the highest-order
  entry of each subsystem.
- `f_known!`: optional custom known-dynamics function `f_known!(dx, x, u, t)`, adding onto
  `dx`, that replaces the default linear `A*x + B*u` nominal term.
- `B_nominal`: the nominal input matrix `B` (default: `zeros(sum(n), m)`, i.e. no assumed
  input coupling; the inputs still reach the network through `z_to_nn`).
- `seed`: seed of the network's parameter initialization (default `1111`).

The two-argument constructor `UniversalDifferentialEquation(n, m; kwargs...)` uses
`hidden_layers=(8, 4)` and `seed=1234` (overridable), suitable for quick experimentation.

Call the model on a state vector, a functional input signal and parameters —
`model(x0, θ, u::Function; tsteps=...)` — or directly on a `Trajectory` —
`model(traj, θ)` — to simulate the surrogate. Use [`fit`](@ref)/[`build_loss`](@ref) or
`fit!` to train `θ` against data.
"""
mutable struct UniversalDifferentialEquation{O, N, R} <: AbstractModel
    n::O # Order
    m::Int # number of control inputs
    nn
    st
    p
    nominal::N
    residual::R
    z_to_nn::Matrix{Float64}
    nn_to_x::BitMatrix
    function UniversalDifferentialEquation(
        n,
        m,
        hidden_layers;
        #st,
        #p
        z_to_nn=Matrix{Float64}(I(sum(n)+m)),
        nn_to_x=nothing, #! deprecate (previously get_nn_to_x(n))
        f_known! = nothing,
        B_nominal = zeros(sum(n), m),
        kwargs...
        )

        seed = get(kwargs, :seed, 1111)

        layers = vcat(Dense(size(z_to_nn, 1), hidden_layers[1], tanh), [Dense(hidden_layers[i], hidden_layers[i+1], tanh) for i in 1:(length(hidden_layers)-1)], Dense(hidden_layers[end], length(n)))
        _nn = Chain(layers...)
        
        p, st = setup(StableRNG(seed), _nn) |> f64

        
        if f_known! === nothing
            if isa(n, Int)
                A_nominal = get_derivative_bitmatrix(n)
            elseif isa(n, Vector)
                A_subs = [get_derivative_bitmatrix(_n) for _n in n]
                A_nominal = cat(A_subs...; dims=(1, 2))
            end
            knownterm = KnownDynamics(A_nominal, B_nominal)
        else
            knownterm = KnownDynamics(f_known!, nothing)
        end
                
        nn_to_x = get_nn_to_x(n)
        residualterm = ResidualDynamics(_nn, st, nn_to_x, z_to_nn)
        
        return new{typeof(n), typeof(knownterm), typeof(residualterm)}(
            n,
            m,
            _nn, 
            st, 
            p, 
            knownterm, 
            residualterm, 
            z_to_nn,
            nn_to_x
            )
    end
end

function UniversalDifferentialEquation(n, m; kwargs...)
    return UniversalDifferentialEquation(n, m, (8, 4); merge((seed=1234,), values(kwargs))...)
end


    
"""
    DEFAULT_SENSEALG

Forward-mode sensitivities, the safe choice: exact through input lookups, mode switches and
events, and never integrates backwards. It is what [`choose_sensealg`](@ref) picks for small
problems and for solves with transition callbacks; differentiated solves now default to
`sensealg=nothing`, i.e. to that choice.
"""
const DEFAULT_SENSEALG = ForwardDiffSensitivity()

"""
    check_sensealg(sensealg; branching::Bool)

Errors if `sensealg` is known to give wrong or unstable gradients for a right-hand side that
branches on `(x, p, t)`, i.e. `branching=true` when the model reads a time-varying input
signal (interpolation lookup) or is hybrid (mode index / transition callbacks):

- a compiled ReverseDiff tape (`autojacvec=ReverseDiffVJP(true)`, any adjoint) replays the
  branches recorded at the first evaluation, giving silently wrong gradients;
- `BacksolveAdjoint` re-integrates the state backwards across input jumps/events (and through
  dissipative dynamics, which are unstable in reverse time).
"""
function check_sensealg(sensealg; branching::Bool)
    branching || return nothing
    if hasproperty(sensealg, :autojacvec) && sensealg.autojacvec isa ReverseDiffVJP{true}
        error("Compiled ReverseDiff tape (ReverseDiffVJP(true)) on a right-hand side that branches on (x, p, t) " *
              "(input signal or mode switching): gradients would be silently wrong. " *
              "Use ReverseDiffVJP(false) or ForwardDiffSensitivity() (ZygoteVJP() can't handle the in-place right-hand side).")
    end
    if sensealg isa BacksolveAdjoint
        error("BacksolveAdjoint on a right-hand side with input jumps or mode switching: the backward " *
              "state reconstruction is unreliable. Use ForwardDiffSensitivity(), InterpolatingAdjoint or QuadratureAdjoint.")
    end
    return nothing
end

"""
    choose_sensealg(; n_states, n_params, branching::Bool, events::Bool=false)

Sensitivity algorithm for a differentiated solve, picked for correctness first and speed second:

1. `events` (transition callbacks in the solve): `ForwardDiffSensitivity()`, exact through
   switches and resets at any parameter count (slow for large ones);
2. `n_states + n_params ≤ 100`: `ForwardDiffSensitivity()` (SciMLSensitivity's own threshold);
3. no `branching`: `InterpolatingAdjoint(autojacvec=ReverseDiffVJP(true))`, since a compiled tape
   is exact for a right-hand side without branches;
4. otherwise: `InterpolatingAdjoint(autojacvec=ReverseDiffVJP(false))`.

`n_params` counts the parameters the solve differentiates. `branching` is true when the
right-hand side reads an input signal (interpolation lookup) or user-supplied known dynamics
(see `_can_branch`). `BacksolveAdjoint` is never chosen (see [`check_sensealg`](@ref)), and faster
candidates (`GaussAdjoint`, `EnzymeVJP`) are left out until verified against ForwardDiff on
these models. Leaf 4 needs parameters ReverseDiff can track: a plain `ComponentArray`, not the
`NeuralHybridAutomaton`'s full parameter vector (see [`_mode_params`](@ref)).
"""
function choose_sensealg(; n_states, n_params, branching::Bool, events::Bool=false)
    events && return ForwardDiffSensitivity()
    n_states + n_params <= 100 && return ForwardDiffSensitivity()
    branching || return InterpolatingAdjoint(autojacvec=ReverseDiffVJP(true))
    return InterpolatingAdjoint(autojacvec=ReverseDiffVJP(false))
end

"""
    resolve_sensealg(sensealg; n_states, n_params, branching::Bool, events::Bool=false)

The `sensealg` a differentiated solve uses: [`choose_sensealg`](@ref)'s pick if `sensealg === nothing`,
else `sensealg` itself after [`check_sensealg`](@ref).
"""
function resolve_sensealg(sensealg; n_states, n_params, branching::Bool, events::Bool=false)
    sensealg === nothing && return choose_sensealg(; n_states, n_params, branching, events)
    check_sensealg(sensealg; branching=branching || events)
    return sensealg
end

# Number of scalar parameters in `p`: a flat array, or a NamedTuple/vector of them.
_n_params(p::AbstractArray{<:Number}) = length(p)
_n_params(p::Union{AbstractArray, Tuple, NamedTuple}) = sum(_n_params, p; init=0)
_n_params(::Number) = 1
_n_params(::Nothing) = 0

#* Low-level interface for θ adjoints (NN params).
"""
    (model::AbstractModel)(z0::Vector{<:Real}, Ω, tsteps; signal=NoSignal(), sensealg=nothing)

Low-level solver call, generic over `AbstractModel` subtypes: builds and solves the
`ODEProblem` for `model`'s dynamics (via [`get_dynamics`](@ref)) from initial state `z0`
over `tsteps`, given parameters `Ω` and an optional input `signal`. Differentiates through
`Ω` (the neural network parameters), not through the control input — see [`control_sim`](@ref)
for the complementary adjoint w.r.t. the input signal. `sensealg` goes through
[`resolve_sensealg`](@ref) (`nothing`: chosen; a hybrid model's transition callbacks count as events).
"""
function (model::AbstractModel)(
    z0::Vector{<:Real},
    Ω,
    tsteps;
    signal=NoSignal(),
    sensealg=nothing,
    maxiters=nothing # solver step cap; nothing = the solver's default
    )

    sensealg = ignore(() -> resolve_sensealg(sensealg; n_states=length(z0), n_params=_n_params(Ω),
        branching=_can_branch(model, !(signal isa NoSignal)), events=is_hybrid(model)))

    _tspan = (tsteps[1], tsteps[end])

    _f = get_dynamics(model, signal)
    _prob = ODEProblem{true}(_f, z0, _tspan, Ω)

    #sensealg=InterpolatingAdjoint(autojacvec=ReverseDiffVJP(true))

    # Tsit5 rather than the default stiffness-switching algorithm, same as control_sim
    if is_hybrid(model)
        cb = get_transition_cb(model)
        solve(_prob, Tsit5(); callback=cb, saveat=tsteps, sensealg=sensealg, _maxiters_kw(maxiters)...)
    else
        solve(_prob, Tsit5(); saveat=tsteps, sensealg=sensealg, _maxiters_kw(maxiters)...)
    end
end

_maxiters_kw(::Nothing) = (;)
_maxiters_kw(maxiters) = (; maxiters)

"""
    RolloutFailure(retcode, t)

Thrown by [`control_sim`](@ref) when its solve stops early (`retcode`, at time `t`) instead of
returning a truncated trajectory.
"""
struct RolloutFailure <: Exception
    retcode
    t
end
Base.showerror(io::IO, e::RolloutFailure) = print(io, "RolloutFailure: surrogate rollout stopped with retcode $(e.retcode) at t = $(e.t)")


#* Low-level interface for ψ adjoints (control params).
"""
    control_sim(model::AbstractModel, z0::Vector{<:Real}, ψ, tsteps; sensealg=nothing)

Low-level solver call for computing adjoints with respect to the control/input signal
parameters `ψ`, rather than the model's neural network parameters (compare with the
`(model::AbstractModel)(z0, Ω, tsteps; ...)` call, which differentiates through `Ω`).
`sensealg` goes through [`resolve_sensealg`](@ref) (`nothing`: chosen); the right-hand side
always reads the signal `ψ`, so it counts as branching.
"""
function control_sim(model::AbstractModel,
    z0::Vector{<:Real},
    ψ,
    tsteps;
    include_discrete=false,
    sensealg=nothing,
    maxiters=nothing # solver step cap; nothing = the solver's default
    )

    _tspan = (tsteps[1], tsteps[end])

    _f = get_dynamics(model)
    _prob = ODEProblem{true}(_f, z0, _tspan, ψ)

    cb = ignore() do
        get_transition_cb(model)
    end
    sensealg = ignore(() -> resolve_sensealg(sensealg; n_states=length(z0), n_params=_n_params(ψ),
        branching=true, events=cb !== nothing))

    # Tsit5 rather than the default stiffness-switching algorithm: with transition callbacks under
    # ForwardDiff duals, the switching one hit "Current interpolant only works between tprev and t"
    sol = cb !== nothing ?
        solve(_prob, Tsit5(); callback=cb, saveat=tsteps, sensealg=sensealg, _maxiters_kw(maxiters)...) : #, save_idxs=get_observation_idxs(model))
        solve(_prob, Tsit5(); saveat=tsteps, sensealg=sensealg, _maxiters_kw(maxiters)...)#, save_idxs=get_observation_idxs(model))
    # a solve that stopped early would return a truncated trajectory
    SciMLBase.successful_retcode(sol) || throw(RolloutFailure(sol.retcode, sol.t[end]))

    idxs = ignore() do 
        get_observation_idxs(model, include_discrete=include_discrete)
    end
    return Array(sol)[idxs, :]
end



#=
"""
High-level solve call for UniversalDifferentialEquation with parametric inputs.
"""
function (model::UniversalDifferentialEquation)(
    x0::Vector{<:Real}, θ, ψ::AbstractArray; 
    tsteps=0.0:0.1:1.0,
    )
    
    _tspan = (tsteps[1], tsteps[end])
    
    padded_x0 = get_x0(x0, model.n) 
    _f = ODEFunction(get_dynamics(model))
    
    p = ComponentArray(nn=θ, u=ψ)
        
    _prob = ODEProblem{true}(_f, padded_x0, _tspan, p)
    
    s = solve(_prob, Tsit5(), saveat=tsteps; sensealg=ForwardDiffSensitivity())#, save_idxs=[1]) #BacksolveAdjoint(autojacvec=ReverseDiffVJP(true)))
    
    return Trajectory(s.t, Array(s))
end
=#

"""
    (model::UniversalDifferentialEquation)(x0::Vector{<:Real}, θ, u::Function=t->zeros(model.m); tsteps=0.0:0.1:1.0)

Intends to simulate `model` from initial (0th-order) state `x0`, given neural network
parameters `θ` and a functional control input `u(t)`, and return a `Trajectory`
sampled at `tsteps`. `x0` is padded to the model's controllable-canonical-form order via
[`get_x0`](@ref) before solving.

!!! warning
    Confirmed broken (`test/test_models.jl`): this method calls
    `get_dynamics(model, u)` with a bare `Function` `u`, which does not match the
    `Union{NoSignal, FunctionalSignal, AbstractSignal}` signature of the signal-based
    `get_dynamics` method, so it silently falls through to the `θ`-based method instead
    (dispatching `u` into the `θ` slot). Use the generic low-level call
    `model(x0, θ, tsteps; signal=FunctionalSignal(u))` instead, which is confirmed
    to dispatch correctly.
"""
function (model::UniversalDifferentialEquation)(
    x0::Vector{<:Real}, θ, u::Function=t->zeros(model.m);
    tsteps=0.0:0.1:1.0,
    )
    
    _tspan = (tsteps[1], tsteps[end])
    
    padded_x0 = get_x0(x0, model.n)
    _f = ODEFunction(get_dynamics(model, u))
        
    p = ComponentArray(nn=θ,)
        
    _prob = ODEProblem{true}(_f, padded_x0, _tspan, p)
    
    s = solve(_prob, Tsit5(), saveat=tsteps; save_idxs=[1], sensealg=BacksolveAdjoint(autojacvec=ReverseDiffVJP(true)))
    
    us = reduce(hcat, u.(tsteps))
        
    return Trajectory(s.t, Array(s), tsteps, us)
end



"""
    (model::UniversalDifferentialEquation)(t::Trajectory, θ=get_params(model); kwargs...)

Rollout of `model` over the full horizon of `t` via the generic solver call, starting from `t`'s
initial state and driven by `t`'s input signal, saved at `t.t_x`. `kwargs` go to the solver call.
Returns the `ODESolution` of the lifted state (see [`get_observation_idxs`](@ref)).
"""
function (model::UniversalDifferentialEquation)(t::Trajectory, θ=get_params(model); kwargs...)
    sig = get_input_size(model) == 0 ? NoSignal() : FunctionalSignal(_t -> t.u_itp(_t))
    model(get_z0(t, model), θ, t.t_x; signal=sig, kwargs...)
end

"Rollout of `model` over segment `seg`'s trajectory (a UDE has no modes to start in)."
(model::UniversalDifferentialEquation)(seg::TrajectorySegment, θ=get_params(model); kwargs...) =
    model(seg.traj, θ; kwargs...)

# function (model::UniversalDifferentialEquation)(t::TrajectoryDataset, θ=get_params(model); kwargs...)
#     return model.(t.train, Ref(θ))
# end


#TODO: get_x0 in it's current state is weak for higher order initial states. Either learn it as a parameter, 
#TODO: or estimate it by fitting a low-order polynomial on the first k samples.
"""
    get_x0(u0::Vector, orders::Vector=ones(Int, length(u0)))
    get_x0(u0, order::Int)
    get_x0(t::Trajectory, order::Int)
    get_x0(t::Trajectory, orders=ones(Int, length(t.x[:, 1])))

Pads a vector of 0th-order initial states `u0` (or the initial state of a
`Trajectory` `t`) with zeros for the higher-order derivative states required by a
controllable-canonical-form model, so the result can be used directly as the ODE initial
condition. `orders`/`order` gives the per-state (or shared) system order; e.g. for a single
state of order `n`, `get_x0([x0], n) == [x0, 0, ..., 0]`.
"""
function get_x0(u0::Vector, orders::Vector=ones(Int, length(u0)))
    @assert length(u0) == length(orders) "Each state must have it's own order vector. Got states of length $(length(u0)) and orders of length $(length(orders)))"
    return reduce(vcat, (vcat(u0[i], zeros(eltype(u0), orders[i] - 1)) for i in eachindex(u0)))
end

function get_x0(u0, order::Int)
    return vcat(u0, zeros(order - 1))
end

function get_x0(t::Trajectory, order::Int)
    return get_x0(t.x[:, 1], order)
end

function get_x0(u0::Vector, n::Int)
    @error "Each state must have it's own order vector. Got states of length $(length(u0)) but only one order (Int)"
end

function get_x0(t::Trajectory, orders=ones(Int, length(t.x[:, 1])), finite_diff_approx=true) #TODO: extend to n > 2 case 
    
    
    if finite_diff_approx
        x0s = []
        for (i, order) in enumerate(orders)
            sub_x0 = [t.x[i, 1]]
            @assert order <= 2 "Finite differencing becomes sensitive for higher-order systems. Limiting to n ≤ 2."
            for j in 1:(order - 1)
                finite_diff_idx = i + (j-1)
                push!(sub_x0, (t.x[finite_diff_idx, 2] - t.x[finite_diff_idx, 1])/(t.t_x[2] - t.t_x[1]))
            end
            x0s = vcat(x0s, sub_x0)
        end
        return Float64.(x0s)
        #x0s = reduce(vcat, (vcat(t.x[i, 1], vcat()  #=(t.x[i, 2] - t.x[i, 1])/(t.t_x[2] - t.t_x[1])=#) for i in eachindex(orders)))
    else 
        return get_x0(t.x[:, 1], orders)
    end
end

"""
    get_xT(t::Trajectory, orders=ones(Int, size(t.x, 1)))

The state at the *end* of `t`, as `get_x0` gives it at the start: each observed state followed by
its derivatives up to `orders[i] - 1`, here by a backward difference over the last two samples
with distinct times (n ≤ 2; NaN if there are none). The pre-switch state for reset-map learning
(see `_trans_samples`).
"""
function get_xT(t::Trajectory, orders=ones(Int, size(t.x, 1)))
    # Samples duplicated at an event time come out of the Trajectory constructor nudged apart by
    # an ulp, so "distinct" needs a tolerance.
    tol = sqrt(eps(Float64)) * max(1.0, abs(t.t_x[end]))
    j = findlast(τ -> t.t_x[end] - τ > tol, t.t_x)
    xT = Float64[]
    for (i, order) in enumerate(orders)
        @assert order <= 2 "Finite differencing becomes sensitive for higher-order systems. Limiting to n ≤ 2."
        push!(xT, t.x[i, end])
        order == 2 && push!(xT, j === nothing ? NaN : (t.x[i, end] - t.x[i, j]) / (t.t_x[end] - t.t_x[j]))
    end
    return xT
end

function get_x0(t::Trajectory, model::AbstractModel)

    @error "NotImplementedError" # This is incorrect e.g. when using a trained NeuralHybridAutomaton
    
    #_x0 = ignore(vcat(get_x0(t.x[model.i, 1], get_order(model)), t.modes[1, 1]))
    #return _x0
end

# function get_x0(t::Trajectory, model::CompositeModel)
#     #orders = get_order(model)
#     #x0_nom = get_x0(t)
#     #x0 = get_x0(x0_nom, orders)
#     @error "NotImplementedError"
# end

# """
# Returns, directly, the augmented joint continuous + hybrid initial state
# """
# function get_z0(t::Trajectory, model::NeuralHybridAutomaton)
#     orders = get_order(model)
#     x0_nom = get_x0(t, orders)
    
#     @error 
#     #return vcat(order, x0_nom)
# end

"""
    Transition(source, guard::Function, target, reset=nothing)

A hybrid-automaton edge from mode `source` to mode `target`, active when `guard(x)` crosses
zero. `reset` maps the switching submodel's continuous state from just before the switch to just
after it (`nothing`: identity). Used with [`get_transition_cb`](@ref) to build a
`ContinuousCallback` that switches the active mode (and applies `reset`) during simulation, and
produced by [`identify_edges`](@ref) when guards ([`learn_guards_linear`](@ref)) and resets
([`learn_resets_linear`](@ref)) are learned from data.
"""
struct Transition
    source::Union{Int, String, AbstractHybridState}
    guard::Function
    target::Union{Int, String, AbstractHybridState}
    reset::Union{Function, Nothing}
end

Transition(source, guard::Function, target) = Transition(source, guard, target, nothing)
# Mode labels read off a Trajectory's (Float64) `modes` matrix.
Transition(source::AbstractFloat, guard::Function, target::AbstractFloat, reset=nothing) = Transition(Int(source), guard, Int(target), reset)

function get_dynamics(nn, st, x_to_nn, u_to_nn, nn_to_x; kwargs...)
    print_debug = get(kwargs, :print_debug, false) # TODO: Remove
    function f_θ!(du, u, θ, t; input_signals=t->zeros(size(u_to_nn, 1)))
        #p_u = θ.p_u
        #p_θ = θ.θ

        
        _inp = u_to_nn*input_signals(t)
        _x = x_to_nn*u
        
        z = vcat(_x, _inp)
                
        du .+= nn_to_x*nn(z, θ, st)[1]
    end
    return f_θ!
end

# function get_derivative_bitmatrix(n)
#     A = [zeros(n-1, 1) I(n-1); zeros(1, n)]
#     function f_known!(du, u, p, t)
#         du .= A*u
#     end
#     #f_known = (du, u, p, t) -> A*u
#     return f_known!
# end

"""
    get_derivative_bitmatrix(n)

Returns the `n×n` shift matrix `A` for an order-`n` system in controllable canonical form,
i.e. the nominal dynamics `A*x` mapping each state to the derivative of the state before it
(`ẋ_1 = x_2, ..., ẋ_{n-1} = x_n`), with the highest-order derivative row left as zeros to be
filled by the [`ResidualDynamics`](@ref) network. Used as the default `A` in
[`KnownDynamics`](@ref) when constructing a [`UniversalDifferentialEquation`](@ref).
"""
function get_derivative_bitmatrix(n)
    return [zeros(n-1, 1) I(n-1); zeros(1, n)]
end

function get_derivative_bitmatrix(n::Vector{Int})
    subbitmatrices = [get_derivative_bitmatrix(_n) for _n in n]
    return cat(subbitmatrices...; dims=(2,1))
end

# function (model::M)() where {M<:AbstractModel}
    
# end

"""
    NeuralHybridAutomaton{S, E} <: AbstractModel

A hybrid surrogate model composed of several [`UniversalDifferentialEquation`](@ref) "modes"
(`hybrid_states`) plus a softmax `encoder` neural network that classifies the active mode
from a trajectory. During training the modes are blended by the (soft) encoder output
(see [`TrainingEvaluation`](@ref)); during inference a single mode is selected by argmax
(see [`InferenceEvaluation`](@ref)) and mode switches occur via `transitions`, whose guards
can be learned post-hoc from data with [`learn_guards_linear`](@ref).

Construct with `NeuralHybridAutomaton(n_modes::Int, ode_orders=ones(n_modes), encoder_map=x->zeros(n_modes), m=0; z_to_nn=I(ode_order+m))`
for a default setup: `n_modes` fresh [`UniversalDifferentialEquation`](@ref) modes of order
`ode_order` with `m` control inputs, and a small `tanh` MLP encoder classifying among them.
"""
mutable struct NeuralHybridAutomaton{S, E} <: AbstractModel
    encoder::E
    n_modes
    hybrid_states::S #::#Dict{:Symbol, NeuralHybridState}
    transitions
    g::Matrix
    q0 # Cached initial discrete mode; set by fit! from the trajectory it fit against (get_x0 still supplies the continuous part per-call).

    function NeuralHybridAutomaton(enc, n_modes, states, transitions, g=nothing; q0=nothing)
        if g === nothing
            g = zeros(1, get_state_size(states) + 1)
            g[end] = 1
        end
        return new{typeof(states), typeof(enc)}(enc, n_modes, states, transitions, g, q0)
    end
end

function get_segment(t::SegmentedTrajectory, i)
    return t.segments[i]
end

function get_m0(t::Trajectory)
    @error "NotImplemtnedError"
end

"""
Returns the estimated initial modes, given a hybrid model.
"""
function get_m0(t::Trajectory, model::NeuralHybridAutomaton, p=model.encoder.p)
    return argmax(model.encoder(t, #=model,=# p))
end

function get_m0(t::Trajectory, model::UniversalDifferentialEquation, varargs...)
    return nothing
end

"""
    (model::NeuralHybridAutomaton)(t::Trajectory, p=get_params(model); q0=model.q0, kwargs...)

Hard-mode rollout of `model` over the full horizon of `t` via the generic solver call, starting
from `t`'s initial state in mode `q0` (by default the one cached by `fit!`, see [`set_q0!`](@ref))
and driven by `t`'s input signal. Mode switches and resets follow the learned transitions.
Returns the `ODESolution` of the full lifted state (mode indicator in the last row).
"""
function (model::NeuralHybridAutomaton)(t::Trajectory, p=get_params(model); q0=model.q0, kwargs...)
    z0 = vcat(get_x0(t, get_order(model)), q0)
    sig = get_input_size(model) == 0 ? NoSignal() : FunctionalSignal(_t -> t.u_itp(_t))
    model(z0, p, t.t_x; signal=sig, kwargs...)
end

"""
    (model::NeuralHybridAutomaton)(seg::TrajectorySegment, p=get_params(model); kwargs...)

Rollout over segment `seg` alone, starting in the segment's mode (see [`segment_mode`](@ref)).
"""
(model::NeuralHybridAutomaton)(seg::TrajectorySegment, p=get_params(model); kwargs...) =
    model(seg.traj, p; q0=segment_mode(model, seg, model.encoder(seg.traj, p.ε)), kwargs...)
#=
function (model::NeuralHybridAutomaton)(t::Trajectory, p=get_params(model), convert_logits=make_hard#=ret_enc=true=#; kwargs...)#   where M<:ModeRep
    
    tspan = get_tspan(t)
    
    #TODO: get rid of model index i and use the signal mappers from compositeModel instead when applicable.

    _x0 = get_x0(t, model)
    #_x0 = zeros(2) 
    
    logits = model.encoder(t, p.encoder)
    ε = convert_logits(logits)
    
    #_f = get_dynamics(model.hybrid_states[:state_1], _t -> t.u_itp(_t))
    _f = get_dynamics(model, t, TrainingEvaluation(); kwargs...)
    f = ODEFunction(_f)
    prob = ODEProblem{true}(f, _x0, tspan, p)
    
    
    #s = solve(prob, saveat=t.t_x, sensealg=ForwardDiffSensitivity())#, 
    s = solve(prob, saveat=t.t_x, sensealg=BacksolveAdjoint(autojacvec=ReverseDiffVJP(true)))
    S = Array(s)
    #return Array(s), ε
    
    #S = cast_to_traj(s, model.g)
    
    return S, ε
    
    
    #   x0::Vector{<:Real}, θ, u::Function=t->zeros(model.m); 
    # tsteps=0.0:0.1:1.0,
    # )
    
    # _tspan = (tsteps[1], tsteps[end])
    
    # padded_x0 = get_x0(x0, model.n)
    # _f = ODEFunction(get_dynamics(model, u))
        
    # p = ComponentArray(nn=θ,)
        
    # _prob = ODEProblem{true}(_f, padded_x0, _tspan, p)
    
    # s = solve(_prob, Tsit5(), saveat=tsteps; save_idxs=[1], sensealg=BacksolveAdjoint(autojacvec=ReverseDiffVJP(true)))
    
    # us = reduce(hcat, u.(tsteps))
        
    # return Trajectory(s.t, Array(s), tsteps, us)
end
=#


function (model::NeuralHybridAutomaton)(t::SegmentedTrajectory, p=get_params(model), convert_logits=make_hard; kwargs...)
    # Rollout only for signal of index t.i
    
    segment_rollouts = [model(τ, p; kwargs...) for τ ∈ t.segments[t.views[1]]]#TODO: This must be able to handle multi-dimensional SegmentedTrajectory's,
    
    subtrajs = [TrajectorySegment(r[1], r[2]) for r in segment_rollouts]
    
    return SegmentedTrajectory(subtrajs, [t.views[1]])
end

function get_tsteps(segment::TrajectorySegment, every_nth=1)
    return get_tsteps(segment.traj, every_nth)
    #return segment.traj.t_x[1:every_nth:end]
end
"""
    get_save_idxs(len::Int, every_nth=1)

Indices of every `every_nth`-th of `len` samples, always including the last one, so short
segments still span their full duration and long ones aren't cut off after their last stride
point. Used for both the solver's `saveat` ([`get_tsteps`](@ref)) and the matching data columns.
"""
get_save_idxs(len::Int, every_nth=1) = unique([1:every_nth:len; len])

function get_tsteps(t::Trajectory, every_nth=1)
    return t.t_x[get_save_idxs(length(t.t_x), every_nth)]
end

function get_tspan(t::Trajectory)
    return (t.t_x[1], t.t_x[end])
end

# Whether the right-hand side can branch on (x, p, t) (see choose_sensealg): when it reads an input
# signal (`has_input`) or user-supplied known dynamics. Other model types are assumed to.
_custom_known(model::UniversalDifferentialEquation) = model.nominal isa KnownDynamics{<:Function}
_custom_known(model::NeuralHybridAutomaton) = any(_custom_known, model.hybrid_states)
_can_branch(model::Union{UniversalDifferentialEquation, NeuralHybridAutomaton}, has_input::Bool) =
    has_input || _custom_known(model)
_can_branch(model, has_input::Bool) = true

"""
    ensemble_solve(model::NeuralHybridAutomaton, t::SegmentedTrajectory, p, no_of_segments=20; sensealg=nothing)

Simulates `model` in parallel against the first `no_of_segments` segments of `t`, solving each
with the dynamics of its mode: its observed label if the system observes the mode, else the
argmax of `model.encoder` (see [`segment_mode`](@ref)). Returns the `EnsembleSolution` together
with the per-segment encoder outputs.

Each segment's solve carries only its mode's flow parameters (see [`_mode_params`](@ref)), so the
sensitivities don't cover the encoder. `sensealg` goes through [`resolve_sensealg`](@ref)
(`nothing`: chosen; branching if the model has inputs): the right-hand side reads the segment's
input signal, which a compiled ReverseDiff tape would freeze at its value at the segment's end.
The segments are solved without transition callbacks, so they have no events.

If `save_observed_only=true` (the default), each trajectory is solved with
`save_idxs=get_observation_idxs(model.g[1, :])`, so `Array(s[i])` only contains the observed
rows. Set `save_observed_only=false` when the solve will be differentiated through a
continuous adjoint (e.g. `InterpolatingAdjoint`/`QuadratureAdjoint`, as in
`fit!(::NeuralHybridAutomaton, ::SegmentedTrajectory, ...)`): those sensealgs need the full
forward trajectory internally and silently ignore `save_idxs`, so `Array(s[i])` would end up
with the full lifted state (`sum(ode_orders)` rows) instead of the observed ones, breaking
any code that assumes the observed shape. With `save_observed_only=false`, `Array(s[i])`
consistently has `sum(ode_orders)` rows regardless of AD context; project down to the
observed rows yourself afterwards with `get_observation_idxs(model.g[1, :])`.

!!! warning
    Not AD-able on Julia 1.12+ (see inline `#!` note); use with a non-differentiating solve,
    or via `fit!(::NeuralHybridAutomaton, ::SegmentedTrajectory, ...)` at your own risk.
"""
function ensemble_solve(model::NeuralHybridAutomaton, t::SegmentedTrajectory, p, no_of_segments=length(t.segments); sensealg=nothing, save_observed_only=true, save_every_nth=1)

    sensealg = ignore(() -> resolve_sensealg(sensealg; n_states=sum(model.hybrid_states[1].n),
        n_params=maximum(_n_params, p.θ), branching=_can_branch(model, get_input_size(model) > 0)))

    orders = model.hybrid_states[1].n #[model.hybrid_states[1].n for _ in 1:size(t.segments[1].traj.x, 1)] #! Assumes all submodels have identical ode_orders
    _x0 = ignore(() -> get_x0(t.segments[1].traj, orders))
           
    
    _A = get_nominal(model.hybrid_states[1]).A
    @assert length(_x0) == size(_A, 1) "x0 must have the same height as A. Got $(length(_x0)) and $(size(_A, 1))"
    
    
    modes = [model.encoder(_traj.traj, p.ε) for _traj in t.segments[1:no_of_segments]]
    mode_ids = ignore(() -> [segment_mode(model, t.segments[i], modes[i]) for i in 1:no_of_segments])

    f = get_dynamics(model, NoSignal())

    prob = ODEProblem{true}(f, _x0, (0.0, 1.0), p)

    obs_idxs = get_observation_idxs(BitVector(model.g[1, :]))

    function prob_func(prob, i, repeat)
        tsteps = get_tsteps(t.segments[i], save_every_nth)
        
        sig = FunctionalSignal(_t->t.segments[i].traj.u_itp(_t))
        
        mode_id = mode_ids[i]
        
        _f_mode = get_dynamics(model.hybrid_states[mode_id], sig)
        θ_mode = _mode_params(p, mode_id)

        _x0 = ignore(() -> get_x0(t.segments[i].traj, orders)) # independent of params; get_x0 mutates
        if save_observed_only
            remake(prob, f=_f_mode, u0=_x0, p=θ_mode, saveat=tsteps; tspan=(tsteps[1], tsteps[end]), save_idxs=obs_idxs)
        else
            remake(prob, f=_f_mode, u0=_x0, p=θ_mode, saveat=tsteps; tspan=(tsteps[1], tsteps[end]))
        end
    end

    ens_prob = EnsembleProblem(prob, prob_func=prob_func)

    s = solve(ens_prob, Tsit5(), EnsembleDistributed(), trajectories=no_of_segments, sensealg=sensealg)

    return s, modes
end

"""
    _mode_params(p, k)

Mode `k`'s flow parameters `p.θ[k]`, for a solve that should carry (and differentiate w.r.t.) only
those. For a `ComponentArray` they're sliced out of the flat data and re-wrapped with the mode's
axes: indexing `p.θ[k]` directly breaks ReverseDiff tracking and Zygote's pullback through the
partitioned `θ` axis.
"""
function _mode_params(p::ComponentArray, k)
    idx = ignore(() -> begin
        offset = first(getaxes(p)[1][:θ].idx) - 1
        lens = [length(θᵢ) for θᵢ in p.θ]
        (offset + sum(lens[1:k-1]; init=0) + 1):(offset + sum(lens[1:k]))
    end)
    return ComponentArray(getdata(p)[idx], ignore(() -> getaxes(p.θ[k])))
end
_mode_params(p, k) = p.θ[k]

"""
    ensemble_solve(model::UniversalDifferentialEquation, trajs::Vector{<:Trajectory}, p=get_params(model); save_every_nth=1, sensealg=nothing)

Simulates `model` against a batch of `Trajectory`s in parallel using
`SciMLBase.EnsembleProblem`/`EnsembleDistributed`, remaking the ODE problem for each
trajectory's initial state, timespan and input signal. Used internally by
`fit!(::UniversalDifferentialEquation, ::Vector{<:Trajectory}, ...)` to compute a batched
training loss without a Julia-level loop over trajectories. Unlike the direct
`model(traj::Trajectory, θ)` call, this correctly wraps each trajectory's input signal in a
`FunctionalSignal`, so it does not hit the dispatch bug described on that method's
docstring. Only every `save_every_nth`-th time step of each trajectory is saved. `sensealg`
goes through [`resolve_sensealg`](@ref) (`nothing`: chosen; branching if `model.m > 0`).

!!! warning
    Segfaults in at least one tested environment (Julia 1.12.2, no `Distributed` worker
    processes added) deep inside `SciMLBase`/`Distributed`'s `pmap`, independent of any
    autodiff — i.e. even a bare call to this function without training/gradients can crash
    the Julia process. This appears tied to the hardcoded `EnsembleDistributed()` ensemble
    algorithm rather than to anything AD-specific.
"""
function ensemble_solve(model::UniversalDifferentialEquation, trajs::Vector{<:Trajectory}, p=get_params(model); save_every_nth=1, sensealg=nothing)

    n = get_order(model)
    sensealg = ignore(() -> resolve_sensealg(sensealg; n_states=sum(n), n_params=_n_params(p),
        branching=_can_branch(model, model.m > 0)))
    _x0_init = ignore(() -> get_x0(trajs[1], n))
    _tspan_init = get_tspan(trajs[1])
        
    prob = ODEProblem{true}(get_dynamics(model, NoSignal()), _x0_init, _tspan_init, p)
    function prob_func(prob, i, repeat)

        signal = FunctionalSignal(t -> trajs[i].u_itp(t))
        _f = get_dynamics(model, signal) 
        
        _x0 = ignore(() -> get_x0(trajs[i], n)) # independent of params; get_x0 mutates
        _tsteps = get_tsteps(trajs[i], save_every_nth)
        _tspan = get_tspan(trajs[i])
        
        
        remake(prob, f=_f, u0=_x0, saveat=_tsteps; tspan=_tspan, p=p)
    end
    ens_prob = EnsembleProblem(prob, prob_func=prob_func)
    s = solve(ens_prob, Tsit5(), EnsembleDistributed(), trajectories=length(trajs), sensealg=sensealg)
end

"""
    encoder{N, S, F}

The mode-classification neural network of a [`NeuralHybridAutomaton`](@ref): a Lux model
`nn` with runtime state `st` and parameters `p`, mapping a (transformed) trajectory
observation to a softmax distribution over `n_classes` modes. `input_transform` is applied
to the raw input before the network (e.g. to extract translation-invariant features), and
`w` is a softmax sharpness factor.

Calling `(enc::encoder)(x, p=get_params(enc))` returns `softmax(nn(input_transform(x), p, st))`.
"""
mutable struct encoder{#=P, =#N, S, F}
    nn::N
    st::S
    p#P
    w::Float64 # Softmax sharpness
    input_transform::F
    n_classes::Int
end

function (enc::encoder)(x, p=get_params(enc))
    x′ = enc.input_transform(x) #? Apply input transform such as translation-invariance, differentiation, etc.
    softmax(enc.nn(x′, p, enc.st)[1])
    #enc.nn(x, p, enc.st)[1]
end


function NeuralHybridAutomaton(n_modes::Int, ode_orders, encoder_map=x->zeros(n_modes), n_features=2, m=0; z_to_nn=Matrix(Float64.(I(sum(ode_orders)+m))), hidden_layers=(8, 8)) #τ is the logits scaler to make softmax sharper
    
    #TODO: add support to provide one order per observed state, e.g. ode_orders = [3, 2, 2]
    
    enc_NN = Chain(
        Dense(n_features, 128, tanh), 
        Dense(128, 128, tanh),
        Dense(128, 32, tanh),
        Dense(32, n_modes),
        #x -> softmax(x)# ./ τ)
    )
    p, st = setup(StableRNG(1111), enc_NN) |> f64
    # The encoder only sees the modeled states, i.e. the first length(ode_orders) rows of the
    # trajectory (same convention as get_x0). Slicing doesn't depend on params, hence ignore.
    n_states = length(ode_orders)
    modeled_encoder_map = t -> encoder_map(ignore(() -> t[1:n_states, :]))
    _enc = encoder{typeof(enc_NN), typeof(st), typeof(modeled_encoder_map)}(enc_NN, st, p, 2.0, modeled_encoder_map, n_modes)

    seed = 1112
    nn_inputs = unique([cartesianid[2] for cartesianid in findall(x->x==1, z_to_nn)])
    
    states = [begin
        seed += 1
        
#        _p, _st = setup(StableRNG(seed), _nn) |> f64
        #_state = NeuralHybridState(_nn, _st, ComponentArray(_p), ode_order, BitMatrix(I(ode_order)), BitMatrix(I(ode_order))#=, BitVector([0, 1])=#)  #! for CC: assume position-invariant.
        _state = UniversalDifferentialEquation(ode_orders, m, hidden_layers#=, _st, _p=#; z_to_nn=z_to_nn, seed=seed)
    end
    for i in 1:n_modes]
    
    # Observation map over z = [x; q]: the observed entries of x, and a zero column for the mode q.
    return NeuralHybridAutomaton(_enc, n_modes, states, nothing, hcat(Array(Float64.(get_observation_bitvector(ode_orders)')), 0.0))
end

#TODO: Mode policy: training/inference
function encoder_policy(model::NeuralHybridAutomaton)
    function f(du, u, p, t, logits)
        for (i, state) in enumerate(values(model.hybrid_states))
            du[i] = state.f(du, u, p, t)
        end
        du *= logits
        return du
    end
    return f
end

function inference_policy(model::NeuralHybridAutomaton)
    function f(du, u, p, t) #TODO: add callbacks.
        for (i, (modename, mode)) in enumerate(zip(keys(model.hybrid_states), values(model.hybrid_states)))
            du[i] = mode.f(du, u, p[modename], t)
        end
    end
    return f
end


#=
"""
    StateSpaceModel(dudt, T_end, A, B, C; complexity=nothing, expression=nothing)

Wraps a right-hand-side function `dudt(u, input, t)` (e.g. a symbolic expression recovered
via `SymbolicRegression.jl`) as an `n`-th order state-space model in controllable canonical
form, with `n = length(C)`. `A`/`B` mask which states/inputs feed `dudt`, and `C` selects
which states are observed outputs. `complexity`/`expression` optionally record the
provenance of a symbolically-discovered `dudt`.

Call `model(x0; kwargs...)` or `model(t::Trajectory; kwargs...)` to simulate; the model's
output is `C`-selected from the full padded state trajectory.
"""
mutable struct StateSpaceModel <: AbstractModel

    n::Int #order
    tspan::Tuple
    tsteps::StepRangeLen{Float64, Base.TwicePrecision{Float64}, Base.TwicePrecision{Float64}, Int64}
    f::Function
    A::BitVector # State mask for f
    B # Input mask for f
    C#::A # Selection matrix for outputs
    complexity::Union{Nothing, Int}
    expression

    function StateSpaceModel(dudt, T_end, A, B, C; complexity=nothing, expression=nothing)
        n = length(C)
        tspan = (0.0, T_end)
        tsteps = 0.0:T_end
        
        function f(du, u, p, t; itp_signal=t->zeros(1)) #TODO: give field m to StatespaceModel
            
            ŷ = dudt(u, itp_signal(t), t)     
            for i in range(1, length(u))
                if i == 1
                    du[i] = ŷ
                else
                    du[i] = u[i-1]
                end
            end
            return du
        end
        return new(n, tspan, tsteps, f, A, B, C, complexity, expression)
    end
end

=#

"""
    Submodel{T}(model::T, lifted_idxs::UnitRange)

Wraps a single `AbstractModel` `model` together with `lifted_idxs`, the range of indices
it occupies in a [`CompositeModel`](@ref)'s lifted (concatenated) joint state vector.
Produced automatically by [`assign_slices!`](@ref).
"""
mutable struct Submodel{T}# where T <: AbstractModel
    model::T
    lifted_idxs::UnitRange # Maps submodel states to lifted state indexes
end

"""
    CompositeModel(submodels::Dict{Symbol, <:AbstractModel}, observation_coupling=:decoupled, g=nothing, model_to_output=nothing, model_to_mode=nothing)

Composes several `AbstractModel`s (e.g. multiple [`UniversalDifferentialEquation`](@ref) or
[`NeuralHybridAutomaton`](@ref) instances) into one model over a lifted joint state vector,
where each submodel occupies a contiguous slice (see [`Submodel`](@ref),
[`assign_slices!`](@ref)).

- `submodels`: a `Symbol => AbstractModel` dict; keys must be `:M1, :M2, ...` matching
  submodel order.
- `observation_coupling`: which observations each submodel receives as extra inputs, on top of
  the exogenous inputs (see [`coupled_observations`](@ref)): `:decoupled` (none; each submodel
  only sees its own observation), `:coupled` (every other observation), or an explicit
  `BitMatrix` (row = "from" observation, column = "to" submodel; the diagonal is ignored).
- `g`: the observation map from lifted state to output signals (defaults to one built from
  each submodel's own `get_g`).
- `model_to_output`: maps each submodel index to the output signal indices it is
  responsible for (defaults to a 1-to-1 mapping).
- `model_to_mode`: maps a hybrid submodel's index to the index in the data's `q` of the discrete
  signal it segments on (see [`mode_signal`](@ref)); not needed when the data has one signal.

Simulate via `model(traj::Trajectory, m0, θ=get_params(model); kwargs...)`. Guards between
hybrid submodels can be learned from data with [`learn_guards`](@ref)/[`learn_guards_linear`](@ref).
"""
mutable struct CompositeModel{SubModels} <: AbstractModel
    submodels::SubModels
    observation_coupling::BitMatrix # Row_idx = "from" observation, col_idx = "to" model
    g#::BitMatrix # Relates the lifted state vector z -> output vector o
    model_to_output # Dict(Symbol, BitVector) where model :M$i relates model i to observed output signals j
    model_to_mode # Dict(i => k): hybrid submodel i segments on the data's discrete signal q[k]; nothing if unset
    #p
    #f
    function CompositeModel(submodels::Dict{Symbol, <:AbstractModel}, observation_coupling=:decoupled, g=nothing, model_to_output=nothing, model_to_mode=nothing)
    
        submodels = assign_slices!(submodels)
        
        if model_to_output === nothing
            #model_to_output = Dict([Symbol("M$i")=>[i] for i in 1:length(submodels)])
            model_to_output = Dict([i=>[i] for i in 1:length(submodels)])
        end
        
        n_submodels = get_n_submodels(model_to_output)
        
        if observation_coupling == :coupled
            coupling_mat = BitMatrix(ones(n_submodels, n_submodels))
        elseif observation_coupling == :decoupled
            coupling_mat = BitMatrix(I(n_submodels))
        elseif isa(observation_coupling, BitArray)
            coupling_mat = observation_coupling
        else
            @error "Coupling argument not found."
        end
        n_signals = size(coupling_mat, 2)
        
        
        if g === nothing        
            g = get_g(submodels)
        end
        
        @assert n_submodels >= size(g, 1) "Each submodel must have at least one data coupling. Got $n_submodels submodels and and observation map of size $(size(g, 1))"
        #@assert size(g) == (n_submodels, n_signals) "Expected size of the output function to be ($n_submodels, $n_signals), got $(size(g))"
        return new{typeof(submodels)}(submodels, coupling_mat, g, model_to_output, model_to_mode)
        #return CompositeModel{typeof(submodels)}(submodels, coupling_mat, g, model_to_output)#, p, f)
    end
end

function get_n_submodels(model_to_output)
    return sum([length(output_map) for output_map in values(model_to_output)])
end

"""
    coupled_observations(model::CompositeModel, i)

Observation indices submodel `i` receives as inputs: column `i` of `model.observation_coupling`
(rows = "from" observation), minus submodel `i`'s own outputs (`model.model_to_output[i]`).
"""
coupled_observations(model::CompositeModel, i) = setdiff(findall(model.observation_coupling[:, i]), model.model_to_output[i])

"""
    submodel_data(model::CompositeModel, traj::Trajectory, i)

Teacher-forced training data for submodel `i`: its own observation (`model.model_to_output[i]`,
which must be a single index) as the state, and as inputs the exogenous inputs of `traj`
followed by the *measured* [`coupled_observations`](@ref), evaluated on the input time grid.
"""
function submodel_data(model::CompositeModel, traj::Trajectory, i)
    outputs = model.model_to_output[i]
    @assert length(outputs) == 1 "Submodel $i is mapped to observations $outputs; only one observation per submodel is supported."
    obs = only(outputs)

    c = coupled_observations(model, i)
    t_u = traj.u === nothing ? traj.t_x : traj.t_u
    u_coupled = isempty(c) ? zeros(0, length(t_u)) : reduce(hcat, [traj.x_itp(t)[c] for t in t_u])
    u = traj.u === nothing ? u_coupled : vcat(traj.u, u_coupled)

    return size(u, 1) == 0 ? Trajectory(traj.t_x, traj.x[obs:obs, :]) : Trajectory(traj.t_x, traj.x[obs:obs, :], t_u, u)
end


"""
    get_dynamics(model::AbstractModel, signal=NoSignal())
    get_dynamics(model::AbstractModel, θ)
    get_dynamics(model::AbstractModel, τ::Trajectory)

Returns an in-place ODE right-hand-side function `f!(dx, x, p, t)` for `model`, closing over
either a control `signal`/`Trajectory` (for simulating with fixed parameters `p`
being the neural network weights), or over neural network parameters `θ` (for simulating
with the control input passed as `p` at call time). Concrete models — currently
[`UniversalDifferentialEquation`](@ref), [`NeuralHybridAutomaton`](@ref) and
[`CompositeModel`](@ref) — must implement this; the fallback below raises an error.
"""
function get_dynamics(model::M) where {M<:AbstractModel}
    @error "NotImplementedError"
end

function get_dynamics(model::M, u_sig) where {M<:AbstractModel}
    @error "NotImplementedError"
end

function get_dynamics(model::M, τ::Trajectory) where {M<:AbstractModel}
    @error "NotImplementedError"
end


function (model::CompositeModel)(traj::Trajectory, m0, θ=get_params(model); kwargs...)
    x0 = get_z0(traj, m0, model)
    model(x0, _t->traj.u_itp(_t), θ; kwargs...)
end



"""
    assign_slices!(submodels::Dict{Symbol, <:AbstractModel})

Converts a `:M1, :M2, ... => AbstractModel` dict into a tuple of [`Submodel`](@ref)s, each
tagged with its `lifted_idxs` range in the joint state vector of a [`CompositeModel`](@ref).
"""
function assign_slices!(submodels::Dict{Symbol, <:AbstractModel})
    N = length(submodels)
    state_lengths = []
    idxs = []
    i = 1
    for j in 1:N
        k = Symbol("M$j")
        m = submodels[k]
        l = get_state_size(m)
        
        push!(state_lengths, l)
        push!(idxs, i:i+l-1)
        
        i = i + l
    end
    
    #state_lengths = [get_state_size(submodels[Symbol("M$j")]) for j in 1:N]
    #idxs = [i:i+state_lengths[]]
    out = ntuple(j -> Submodel(submodels[Symbol("M$j")], idxs[j]), N)
    
    return out
end

"""
    get_g(model)

Returns the observation map `g` relating a model's (lifted) state vector to its observed
output signals, as used by [`CompositeModel`](@ref) to combine submodels. For a
[`UniversalDifferentialEquation`](@ref) this selects the 0th-order state; for a
[`NeuralHybridAutomaton`](@ref) it is the stored `model.g`; for a [`Submodel`](@ref)/
collections of submodels it composes the individual `get_g`s into a block matrix indexed by
each submodel's `lifted_idxs`. `get_g(model::CompositeModel, flat=true)` instead returns the
flat list of selected output indices.
"""
function get_g(model::CompositeModel, flat=false)
    @error "This function is currently not functioning correctly for multi-mapped models and thus not generally safe to use."
    if flat
        nonzeros = findall(x->x!=0, model.g)
        return [entry[2] for entry in nonzeros]
    else
        return model.g
    end
end

function get_g(submodels::Dict{<:Any, Submodel})
    g = zeros(length(submodels), get_state_size(submodels))
    #for (i, (k, m)) in enumerate(submodels)
    for i in 1:length(submodels)
        k = Symbol("M$i")
        m = submodels[k]
        g[i, m.lifted_idxs] = get_g(m)
    end
    return g
end

function get_g(submodels::Tuple)
    g = zeros(length(submodels), get_state_size(submodels))
    for i in 1:length(submodels)
        m = submodels[i]
        g[i, m.lifted_idxs] = get_g(m)
    end
    return g
end

"""
    get_g(submodels::Tuple, model_to_output)

Builds the observation map `g` for a [`CompositeModel`](@ref)'s submodels. `model_to_output`
(submodel index `i` => output-index list) does not describe the size of a submodel's own
augmented output or state — that's read directly from `get_g(m)` — only how many times its
own `get_g` block gets repeated: submodel `i`'s block is placed diagonally once per entry in
`model_to_output[i]`, zero elsewhere. So `g` has one diagonal copy of `get_g(m)` per output
index assigned to `m`, and its total size is the sum over submodels of
`size(get_g(m)) .* length(model_to_output[i])`.
"""
function get_g(submodels::Tuple, model_to_output)
    for i in 1:length(submodels)
        @assert haskey(model_to_output, i) "model_to_output has no entry for submodel $i."
    end
    blocks = [get_g(m) for m in submodels]
    reps = [length(model_to_output[i]) for i in 1:length(submodels)]
    n_outputs = sum(size(blocks[i], 1) * reps[i] for i in 1:length(submodels))
    n_cols = sum(size(blocks[i], 2) * reps[i] for i in 1:length(submodels))
    g = zeros(n_outputs, n_cols)
    row = 1
    col = 1
    for i in 1:length(submodels)
        b = blocks[i]
        r, c = size(b)
        for _ in 1:reps[i]
            g[row:row+r-1, col:col+c-1] = b
            row += r
            col += c
        end
    end
    return g
end


function get_g(model::NeuralHybridAutomaton)
    return model.g
end

function get_g(model::UniversalDifferentialEquation)
    # One row with a 1 at each observed (0th-order) state, as for the NHA; works for Int and vector orders.
    return Array(Float64.(get_observation_bitvector(vcat(model.n))'))
end

function get_g(model::Submodel)
    return get_g(model.model)
end

"""
    get_observation_idxs(model::CompositeModel; include_discrete=false)

Returns a `Vector{Int}` of column indices, one per row of `get_g(model.submodels,
model.model_to_output)` (see [`get_g`](@ref)), giving the 0th-order/observed state position
selected by that row within the diagonally-replicated observation layout — i.e. submodel `i`'s
own observed-state column, repeated once per entry in `model.model_to_output[i]`, in the same
order `get_g` lays its blocks out.

`include_discrete` adds nothing for a continuous composite (no mode state); it isn't
supported for composites with hybrid submodels.
"""
function get_observation_idxs(model::CompositeModel; include_discrete=false)
    include_discrete && is_hybrid(model) &&
        error("get_observation_idxs(::CompositeModel; include_discrete=true) is not implemented for composites with hybrid submodels.")
    idxs = Int[]
    col = 1
    for (i, sub) in enumerate(model.submodels)
        b = get_g(sub)
        r, c = size(b)
        for _ in 1:length(model.model_to_output[i])
            for row in 1:r
                nz = findall(!iszero, b[row, :])
                @assert length(nz) == 1 "Submodel $i's get_g row $row has $(length(nz)) nonzero entries; cannot reduce to a single observation index."
                push!(idxs, col + nz[1] - 1)
            end
            col += c
        end
    end
    return idxs
end

function get_observation_idxs(model::NeuralHybridAutomaton; include_discrete=false)
    #get_observation_idxs(BitVector(model.g[1, :]), include_discrete=include_discrete)
    get_observation_idxs(model.hybrid_states[1].n, include_discrete=include_discrete)
end

function get_observation_idxs(model::UniversalDifferentialEquation; include_discrete=false)
    get_observation_idxs(model.n, include_discrete=include_discrete)
end

function get_observation_idxs(orders::Vector{Int}; include_discrete=false)
    bv = get_observation_bitvector(orders)
    if include_discrete
        obs_idxs = get_observation_idxs(bv)
        return vcat(obs_idxs, sum(orders)+1)
    else 
        return get_observation_idxs(bv)
    end
end

function get_observation_idxs(idxs::BitVector)
    return findall(idxs)
end
"""
    get_state_size(model)

Returns the size of `model`'s state vector: `model.n` for a
[`UniversalDifferentialEquation`](@ref); the maximum mode order plus one (for the discrete
mode-index state) for a [`NeuralHybridAutomaton`](@ref); or the sum of submodel state sizes
for a [`CompositeModel`](@ref)/collection of [`Submodel`](@ref)s, matching the layout of
their `lifted_idxs`.
"""
function get_state_size(model::NeuralHybridAutomaton)
    return get_state_size(model.hybrid_states) + 1
end

function get_state_size(model::UniversalDifferentialEquation)
    return sum(model.n)
end


function get_state_size(hybrid_states::Vector{<:AbstractModel})
    maximum([get_state_size(mode) for mode in values(hybrid_states)])
end

function get_state_size(hybrid_states::Dict{<:Any, UniversalDifferentialEquation})
    maximum([get_state_size(mode) for mode in values(hybrid_states)])
end

"""
Computes the state vector size of the lifted composite states from submodels
"""
function get_state_size(submodels::Dict{<:Any, Submodel})
    sum([get_state_size(sub) for sub in values(submodels)])
end

function get_state_size(submodels::Tuple)
    sum([get_state_size(sub) for sub in values(submodels)])
end


function get_state_size(model::Submodel)
    get_state_size(model.model)
end
function get_state_size(model::CompositeModel)
    return sum([get_state_size(sub) for sub in values(model.submodels)])
end

function get_z0(t::Trajectory, m0s, model::CompositeModel)
    orders = get_order(model)
    @assert length(m0s) == length(orders)
    x0_nom = get_x0(t, orders)
    
    
    u0s = []
    c0 = 1
    
    for i in 1:length(m0s)
        cend = c0 + orders[i] - 1
        u0s = vcat(u0s,  x0_nom[c0:cend])
        if m0s[i] !== nothing
            push!(u0s, m0s[i])
        end
        c0 = cend + 1
    end
    return Float64.(u0s)
end

"""
    get_z0(t::Trajectory, model::CompositeModel)

Initial joint state of a `CompositeModel` of [`UniversalDifferentialEquation`](@ref) submodels:
for each submodel, in lifted order, the [`get_x0`](@ref) (finite-difference) initial state of
its own observation `model.model_to_output[i]` in `t`.
"""
function get_z0(t::Trajectory, model::CompositeModel)
    z0 = Float64[]
    for (i, sub) in enumerate(model.submodels)
        #sub.model isa UniversalDifferentialEquation ||
        #    error("get_z0(::Trajectory, ::CompositeModel) only supports UniversalDifferentialEquation submodels; submodel $i is a $(typeof(sub.model).name.name).")
        #o = only(model.model_to_output[i])
        #append!(z0, get_x0(Trajectory(t.t_x, t.x[o:o, :]), vcat(get_order(sub.model))))
        append!(z0, get_z0(t[i, :], sub.model))
    end
    return z0
end

function get_m0(t::Trajectory, model::CompositeModel)
    [get_m0(t[model.model_to_output[Symbol("M$i")], :], model.submodels[Symbol("M$i")].model) for i in 1:length(keys(model.submodels))]
    #@error "NotImplemtnedError"
end

get_z0(t::Trajectory, model::UniversalDifferentialEquation) = get_x0(t, model.n)

"""
Combined initial condition fed to the ODE solver: the trajectory's continuous initial state
(`get_x0`) concatenated with the model's cached initial mode (`model.q0`, see `set_q0!`).
"""
function get_z0(t::Trajectory, model::NeuralHybridAutomaton)
    x0 = get_x0(t, get_order(model))
    vcat(x0, model.q0)
end

function get_z0(s::SegmentedTrajectory, model::NeuralHybridAutomaton)
    get_z0(s.segments[1].traj, model)
end

"""
Caches the initial discrete mode `model` should simulate from, inferred via `model.encoder`
from trajectory `t` (see `get_m0`). Called by `fit!` once a trajectory's dynamics have been fit,
so search-time simulate calls (`robdist_heuristic`, OCP) read `model.q0` directly instead of the
mode being threaded through every function signature as a separate argument.
"""
function set_q0!(model::NeuralHybridAutomaton, t::Trajectory)
    model.q0 = get_m0(t, model)
end

function set_q0!(model::NeuralHybridAutomaton, q0)
    model.q0 = q0
end

"""
    set_q0!(model::NeuralHybridAutomaton, seg::TrajectorySegment)

Caches the mode of a trajectory's first segment `seg` as `model`'s initial mode: its recorded
label if the system observes it, else the encoder's estimate (see [`segment_mode`](@ref)).
"""
set_q0!(model::NeuralHybridAutomaton, seg::TrajectorySegment) =
    set_q0!(model, segment_mode(model, seg, model.encoder(seg.traj, model.encoder.p)))

"""
    training_label(mode::DiscreteMode)

The mode a segment is trained on: its recorded label if the system observes it
(`DiscreteMode{Observed}`), else `nothing` and the encoder assigns the mode.
"""
training_label(m::DiscreteMode{Observed}) = m.mode
training_label(::Any) = nothing

"""
    segment_mode(model::NeuralHybridAutomaton, seg::TrajectorySegment, ε)

The mode `model` uses for segment `seg`: its observed label (see [`training_label`](@ref)), which
must be one of `model`'s modes `1:n_modes`, else the argmax of the encoder output `ε` for `seg`.
"""
function segment_mode(model::NeuralHybridAutomaton, seg::TrajectorySegment, ε)
    y = training_label(seg.mode)
    y === nothing && return argmax(ε)
    1 <= y <= model.n_modes || throw(ArgumentError("observed mode label $y is not one of the model's modes 1:$(model.n_modes)"))
    return y
end

function get_m0(t::SegmentedTrajectory, model::NeuralHybridAutomaton)
    get_m0(t.segments[1].traj, model)
end

"""
Returns the estimated initial modes from a segmented trajectory.
"""
function get_m0(t::SegmentedTrajectory, model::CompositeModel)
    @assert length(t.views) == length(model.submodels) "Number of signals must be equal to number of submodels."
    _m0s = []
    for i in 1:length(t.views)
        #model_symb = Symbol("M$i")
        segment_id = t.views[i][1]
        segment = get_segment(t, segment_id)
        #_m = get_m0(segment.traj, model.submodels[model_symb].model)
        _m = get_m0(segment.traj[i, :], model.submodels[i].model)
        push!(_m0s, _m)
    end
    return _m0s
end


"""
    coupled_state_idxs(model::CompositeModel, i)

Indices in the lifted joint state of the [`coupled_observations`](@ref) of submodel `i`, in the
same order, i.e. where the *predicted* values of the observations fed to submodel `i` live
during a coupled rollout (training uses the measured ones instead, see [`submodel_data`](@ref)).
"""
function coupled_state_idxs(model::CompositeModel, i)
    # Observation index -> lifted state index of the submodel state that predicts it.
    obs_to_state = Dict{Int, Int}()
    for (k, sub) in enumerate(model.submodels)
        local_idxs = get_observation_idxs(vcat(get_order(sub.model)))
        outputs = model.model_to_output[k]
        @assert length(local_idxs) == length(outputs) "Submodel $k observes $(length(local_idxs)) states but is mapped to $(length(outputs)) outputs."
        for (o, l) in zip(outputs, local_idxs)
            obs_to_state[o] = sub.lifted_idxs[l]
        end
    end
    return [obs_to_state[o] for o in coupled_observations(model, i)]
end

"""
    coupled_input_layout(model::CompositeModel)

Per-submodel lifted state slices, explicit-input dynamics ([`get_input_dynamics`](@ref)) and
[`coupled_state_idxs`](@ref), plus the number of exogenous inputs, which must be the same for
every submodel (`m` minus its number of coupled observations).
"""
function coupled_input_layout(model::CompositeModel)
    N = length(model.submodels)
    idxs = ntuple(j -> model.submodels[j].lifted_idxs, N)
    fs = ntuple(j -> get_input_dynamics(model.submodels[j].model), N)
    cidxs = ntuple(j -> coupled_state_idxs(model, j), N)
    m_ext = unique([get_input_size(model.submodels[j].model) - length(cidxs[j]) for j in 1:N])
    @assert length(m_ext) == 1 "Submodels disagree on the number of exogenous inputs (m minus coupled observations): $m_ext."
    return N, idxs, fs, cidxs, only(m_ext)
end

# Coupled rollout: each submodel's input is the exogenous input followed by the current
# predicted values of its coupled observations, read off the joint state z. With
# `observation_coupling=:decoupled` nothing is appended.
function get_dynamics(model::CompositeModel, signal::Union{NoSignal, FunctionalSignal, AbstractSignal})#; eval_type=InferenceEvaluation())
    N, idxs, fs, cidxs, m_ext = coupled_input_layout(model)

    function f!(dz, z, p, t)
        u_ext = eval_signal(signal, t, m_ext)
        for j in 1:N
            u_j = vcat(u_ext, z[cidxs[j]])
            fs[j](view(dz, idxs[j]), view(z, idxs[j]), u_j, p[j], t)
        end
        return dz
    end
    return f!
end

# As above, with the exogenous input given by the control parameters ψ (the ODE parameters,
# see `control_sim`) and the network parameters θ fixed.
function get_dynamics(model::CompositeModel, θ=get_params(model))#; eval_type=InferenceEvaluation())
    N, idxs, fs, cidxs, _ = coupled_input_layout(model)

    function f!(dz, z, ψ, t)
        u_ext = eval_signal(ψ, t, nothing)
        for j in 1:N
            u_j = vcat(u_ext, z[cidxs[j]])
            fs[j](view(dz, idxs[j]), view(z, idxs[j]), u_j, θ[j], t)
        end
        return dz
    end
    return f!
end


function provide_training_logits(enc::encoder, X, p)
    f = let logits = enc(X, p)
        (u, p, t) -> logits
    end
    return f
end

function provide_inference_logits(enc, X, p)
    function logits_func(u, p, t)
        v = zeros(enc.n_classes)
        #@show u
        v[Int(round(u[end]))] = 1 # Access mode state and set the weighting to OHE.
        return v
    end
    return logits_func
end

"""
    get_order(model)

Returns the controllable-canonical-form order `n` of `model`: `model.n` for a
[`UniversalDifferentialEquation`](@ref); the maximum order among modes for a
[`NeuralHybridAutomaton`](@ref); or a vector of per-submodel orders for a
[`CompositeModel`](@ref).
"""
get_order(model::NeuralHybridAutomaton) = maximum([get_order(sm) for sm in values(model.hybrid_states)])

get_order(model::UniversalDifferentialEquation) = model.n

"""
    get_input_size(model)

Returns the number of inputs `m` of `model`: `model.m` for a
[`UniversalDifferentialEquation`](@ref), or that of its modes for a
[`NeuralHybridAutomaton`](@ref) (all modes share the same input).
"""
get_input_size(model::UniversalDifferentialEquation) = model.m
get_input_size(model::NeuralHybridAutomaton) = get_input_size(first(model.hybrid_states))

#get_order(model::CompositeModel) = [get_order(model.submodels[Symbol("M$i")].model) for i in 1:length(keys(model.submodels))]

get_order(model::CompositeModel) = [get_order(model.submodels[i].model) for i in 1:length(keys(model.submodels))]

get_nn_params(p) = p
get_nn_params(p::NamedTuple) = p.nn
get_nn_params(p::ComponentVector) = hasproperty(p, :nn) ? p.nn : p

get_u_params(p::NamedTuple) = p.u
get_u_params(p::ComponentVector) = hasproperty(p, :u) ? p.u : p
#get_u_params(p::Parameters) = p.u



# Returns inference dynamics (hardmode)
function get_dynamics(model::NeuralHybridAutomaton, signal::Union{FunctionalSignal, NoSignal, AbstractSignal})
    #_keys = collect(keys(model.hybrid_states))
    
    
    F = [get_dynamics(_state, signal) for _state in model.hybrid_states]
    #f = get_dynamics(model.hybrid_states[1], signal)

    
    f! = function(du, u, p, t)
        id = Int(round(u[end])) # solver internals (initial-dt/stiffness-detection probes, etc.) can perturb u[end] by ~sqrt(eps); round before converting to avoid InexactError

        duv = @view du[1:end-1]
        uv = @view u[1:end-1]


        F[id](duv, uv, p.θ[id], t)
        du[end] = zero(eltype(du)) # mode indicator is discrete; must not integrate whatever was left in the buffer
    end

    return f!
end

function get_dynamics(model::NeuralHybridAutomaton, θ=get_params(model))
    F = [get_dynamics(_state, θ.θ[i]) for (i, _state) in enumerate(model.hybrid_states)]

    f! = function(du, u, ψ, t)
        id = Int(round(u[end])) # solver internals (initial-dt/stiffness-detection probes, etc.) can perturb u[end] by ~sqrt(eps); round before converting to avoid InexactError

        duv = @view du[1:end-1]
        uv = @view u[1:end-1]


        F[id](duv, uv, ψ, t)
        du[end] = zero(eltype(du)) # mode indicator is discrete; must not integrate whatever was left in the buffer
    end

    return f!
end


function get_dynamics(model::NeuralHybridAutomaton, traj::Trajectory, ::TrainingEvaluation; kwargs...)
    
    hybrid_states = model.hybrid_states
    
    F = [get_dynamics(state_info, _t->traj.u_itp(_t); kwargs...) for (name, state_info) in pairs(hybrid_states)]
        
    f! = function(du, u, p, t)
        
        mode = make_hard(model.encoder(traj, p.encoder)) #TODO: This doesn't need to be eval'd every dt.
        
        #TODO: Reinstate the straight-through estimator.
        
        fill!(du, 0.0)
        
        for (i, (name, state_info)) in enumerate(pairs(hybrid_states))
            # tmp = similar(du)
            # fill!(tmp, 0.0)
            # _ff! = F[i]
            # _ff!(@view(tmp[1:end-1]), @view(u[1:end-1]), p[name], t)
            # du .+= tmp .* mode.mode[i] #modes[i] # mode.mode[i]
            
            tmp = similar(du)
            fill!(tmp, zero(eltype(tmp)))

            F[i](
                @view(tmp[1:end-1]),
                @view(u[1:end-1]),
                p[name],
                t
            )
            #du .+= modes[i] .* tmp
            du .+= mode.mode[i] .* tmp
        end
    end
    return f!
end

# Used for the dead-signal input-signal case
function get_dynamics(model::UniversalDifferentialEquation, signal::Union{NoSignal, FunctionalSignal, AbstractSignal})#; eval_type=InferenceEvaluation())
    f_nom! = get_dynamics(model.nominal)
    f_res! = get_dynamics(model.residual)
    m = model.m
    function f_h!(dx, x, p, t)
        fill!(dx, 0.0)
        
        u = eval_signal(signal, t, m)
        
        f_nom!(dx, x, u, t)
        
        f_res!(dx, x, u, p, t)
    
    end
    return f_h!
end

# Parameterized case
"""
    get_input_dynamics(model::UniversalDifferentialEquation)

Returns `f!(dx, x, u, θ, t)`: the UDE right-hand side with the input vector `u` passed in
explicitly rather than read from a signal. Used by the coupled [`CompositeModel`](@ref)
dynamics, where part of `u` is other submodels' predicted observations; a submodel type can
only be used in a `CompositeModel` rollout if it has a method of this function.
"""
function get_input_dynamics(model::UniversalDifferentialEquation)
    f_nom! = get_dynamics(model.nominal)
    f_res! = get_dynamics(model.residual)
    function f!(dx, x, u, θ, t)
        fill!(dx, 0.0)
        f_nom!(dx, x, u, t)
        f_res!(dx, x, u, θ, t)
    end
    return f!
end

# Same mode switch as the NHA get_dynamics methods: dispatch on the rounded mode state z[end].
function get_input_dynamics(model::NeuralHybridAutomaton)
    F = [get_input_dynamics(_state) for _state in model.hybrid_states]
    f! = function(du, z, u, θ, t)
        id = Int(round(z[end])) # solver internals can perturb z[end] by ~sqrt(eps); round before converting to avoid InexactError

        duv = @view du[1:end-1]
        zv = @view z[1:end-1]

        F[id](duv, zv, u, θ.θ[id], t)
        du[end] = zero(eltype(du)) # mode indicator is discrete; must not integrate whatever was left in the buffer
    end
    return f!
end

function get_dynamics(model::UniversalDifferentialEquation, θ=get_params(model))

    f_nom! = get_dynamics(model.nominal)
    f_res! = get_dynamics(model.residual)

    function f_h!(dx, x, ψ, t)
        fill!(dx, 0.0)
        u = eval_signal(ψ, t, nothing)
        
        #u = [ψ.t, ψ.b]
        
        
        f_nom!(dx, x, u, t)
        f_res!(dx, x, u, θ, t)
    end
    return f_h!
end



function get_dynamics(model::UniversalDifferentialEquation, τ::Trajectory)
    return get_dynamics(model, t->τ.u_itp(t))
end


"""
    set_params!(model::AbstractModel, p)

Mutates `model` in place to store `p` as its current parameters (mirrors [`get_params`](@ref)).
Implemented for [`UniversalDifferentialEquation`](@ref) (sets `model.p`),
[`NeuralHybridAutomaton`](@ref) (sets the encoder and per-mode parameters from `p.ε`/`p.θ`)
and [`CompositeModel`](@ref) (recurses into each submodel).
"""
function set_params!(model::AbstractModel, p)
    @error "set_params! not defined for model type $(typeof(model))."
end

function set_params!(model::UniversalDifferentialEquation, p)
    model.p = p
end

function set_params!(model::NeuralHybridAutomaton, p)
    model.encoder.p = p.ε
        
    for m_id in 1:model.n_modes
        model.hybrid_states[m_id].p = p.θ[m_id]
    end

end

function set_params!(model::CompositeModel, p)
    for (modelkey, submodel) in pairs(model.submodels)
        set_params!(submodel.model, p[modelkey])
    end
end

"""
    get_params(model)

Returns `model`'s current parameters, in the form expected by its `get_dynamics`/call
methods: `model.p` for a [`UniversalDifferentialEquation`](@ref); a `(θ, ε)` named tuple of
per-mode and encoder parameters for a [`NeuralHybridAutomaton`](@ref); or a vector of
per-submodel parameters for a [`CompositeModel`](@ref). Pairs with [`set_params!`](@ref).
"""
function get_params(model::NeuralHybridAutomaton, f=f64)
    return (θ=[get_params(submodel, f) for submodel in model.hybrid_states], ε=model.encoder.p |> f) #TODO Seperate input from the actual model parameters
end

function invert_params(p_nn, p_u)
    return NamedTuple(
        ((k => (nn=p_nn[k], u=p_u#=[k]=#,) for k in keys(p_nn)))
    )
end

function invert_params(p_nn, ::Nothing)
    return ComponentArray(
        (; (k => (nn=p_nn[k], u=nothing,) for k in keys(p_nn))...)
    )
end

get_params(model::M) where {M<:AbstractModel} = ComponentArray(model.p)
get_params(model::UniversalDifferentialEquation, f=f64) = _params_as(model.p, f)
_params_as(p, f) = p |> f


function slim_params(p, model::UniversalDifferentialEquation)
    return collect(p)
end

function slim_params(p, model::CompositeModel)
    return reduce(vcat, [slim_params(p[j], sub.model) for (j, sub) in enumerate(model.submodels)])
end

function slim_params(p, model::NeuralHybridAutomaton)
    p_ε = collect(p.ε)
    p_s = reduce(vcat, collect(_p for _p in p.θ))
    p = vcat(p_ε, p_s)
end

function get_params(model::Submodel, f=f64)
    return get_params(model.model, f)
end

function get_params(enc::encoder)
    return enc.p
end

function get_dynamics(model::Submodel; kwargs...)
    return get_dynamics(model.model; kwargs...)
end

function compose(mdl1::AbstractModel, mdl2::AbstractModel)
    
    function f!(du, u, p, t)
        du[1] = get_dynamics(mdl1)(du, u, p, t)
        du[2] = get_dynamics(mdl2)(du, u, p, t)
    end
    
    p = ComponentArray(mdl1=get_params(mdl1), mdl2=get_params(mdl2))
    
    error("Not fully implemented")
end

get_transition_cb(model::AbstractModel) = nothing

function set_transitions!(model::NeuralHybridAutomaton, transitions)
    model.transitions = transitions
end

"""
Constructs the composite callback function from a global indexing, rather than local per-submodel indexing.
"""
function get_transition_cb(model::CompositeModel)
    is_hybrid(model) || return nothing # no mode states, no transitions (as for any continuous model)
    callbacks = []
    trailing_mode_idx = 0
    for i in 1:length(model.submodels)
        #k = Symbol()
        #m = model.submodels[k]
        m = model.submodels[i]
        trailing_mode_idx += get_state_size(m.model)
        if hasfield(typeof(m.model), :transitions)
            if is_hybrid(m.model) & (m.model.transitions !== nothing)
                @assert trailing_mode_idx == last(m.lifted_idxs) "Submodel $i's mode state is at $(last(m.lifted_idxs)) in the joint state, but the state sizes put it at $trailing_mode_idx."
                cb = get_transition_cb(m.model.transitions, model.g, trailing_mode_idx, m.lifted_idxs[1:end-1])
                push!(callbacks, cb...)
            end
        end
    end
    if length(callbacks) == 0
        @warn "No transition callbacks generated. Either no transitions were present in the submodels, or some other issue occured."
    end
    return CallbackSet(callbacks...)
end

"""
    get_transition_cb(transitions::Vector{Transition}, mask, mode_state_index::Int, state_idxs)

Builds one `ContinuousCallback` per [`Transition`](@ref) in `transitions`, all keyed on the
same mode-state index `mode_state_index` in the (lifted) state vector, and resetting the same
continuous states `state_idxs` (the switching submodel's).
"""
function get_transition_cb(transitions::Vector{Transition}, mask, mode_state_index::Int, state_idxs)
    #@show mode_state_index
    cb = map(transitions) do tr
        get_transition_cb(tr, mask, mode_state_index, state_idxs)
    end
    return cb
end

# Condition value of a transition whose source mode isn't active: on the "keep the mode" side of
# an oriented guard (negative, see orient_guard), so switching a guard on or off never reads as an
# upward crossing.
const INACTIVE_GUARD_VALUE = -1.0

# The reset map, applied in place to the switching submodel's continuous states
apply_reset!(u, ::Nothing, state_idxs) = u
apply_reset!(u, reset::Function, state_idxs) = (u[state_idxs] = reset(u[state_idxs]); u)

"""
    get_transition_cb(transition::Transition, mask, mode_state_idx, state_idxs)

Builds a `ContinuousCallback` implementing a single [`Transition`](@ref): while the state at
`mode_state_idx` equals `transition.source`, the callback's condition is the transition's
guard function evaluated on the `mask`-selected state, otherwise the dummy
`INACTIVE_GUARD_VALUE`; an upward zero-crossing applies the transition's reset map to the
continuous states `state_idxs` and switches the mode state to `transition.target`.

Guards are oriented to be negative while their source mode should continue (see
`orient_guard`), so the condition doesn't change sign when the mode switches it from the dummy to
the guard (activation) and only a downward one when back (deactivation, ignored): a sign change
at an event would read as a crossing at the start of the next step ("Current interpolant only
works between tprev and t", or an event loop). Inactive guards sitting on zero (e.g. ChasingCars'
gap-10 guards at the initial state) read the dummy, so they never fire.
"""
function get_transition_cb(transition::Transition, mask, mode_state_idx, state_idxs)
    cb = ContinuousCallback(
        # condition
        (u, t, integrator) -> begin
            u[mode_state_idx] == transition.source ? transition.guard(mask*u) : INACTIVE_GUARD_VALUE
        end,
        # affect! (upcrossings only)
        integrator -> begin
            apply_reset!(integrator.u, transition.reset, state_idxs)
            integrator.u[mode_state_idx] = transition.target
        end,
        # affect_neg!: none, downcrossings (incl. deactivation) never switch
        nothing;
        # No extra saves at events, so the solution stays on the `saveat` grid (the STL trace
        # length must match the input grid). Adjoint sensealgs would want (true, true).
        save_positions=(false, false)
    )
    return cb
end

"""
Generates a callback function from the available transitions in NeuralHybridAutomaton. Only applies to internal states.
"""
function get_transition_cb(model::NeuralHybridAutomaton)
    (model.transitions === nothing || isempty(model.transitions)) && return CallbackSet()
    # Same per-transition callbacks as a hybrid CompositeModel submodel: guards see only the
    # observed (0th-order) states they were learned on, all continuous states are reset, and the
    # mode is the trailing state.
    n_z = get_state_size(model)
    mask = Matrix{Float64}(I, n_z, n_z)[get_observation_idxs(model), :]
    return CallbackSet((get_transition_cb(t, mask, n_z, 1:n_z-1) for t in model.transitions)...)
end

function (model::StateSpaceModel)(x0; kwargs...)
    
    if length(x0) > 1 #TODO generalize this to handle multiple 0-th order states. Probably best to do in StatespaceModel inner constructor
        throw("Only 1 zero:th order state is currently supported.")
    end
    
    tsteps = get(kwargs, :tsteps, model.tsteps)
    _C = get(kwargs, :C, model.C)
    tspan = (tsteps[1], tsteps[end])
    
    if hasfield(typeof(model), :solver)
        _solver = model.solver
    else
        _solver = Tsit5()
    end
    
    input_signal = get(kwargs, :input_signal, nothing)
    if input_signal === nothing
        @warn "No input signal provided."
        input_signal = zeros(1, length(tsteps))
    end
    
    sig = [input_signal[:, t] for t in range(1, size(input_signal)[2])]
    itp_signal = interpolate((tsteps,), sig, Gridded(Linear()))
    
    _model(du, u, pp, t) = model.f(du, u, pp, t; itp_signal=t->itp_signal(t))
    
    padded_x0 = model.C .* x0
        
    _prob = ODEProblem{true}(_model, padded_x0, tspan; saveat=tsteps)
    
    s = Array(solve(_prob, _solver, saveat=tsteps))
    
    return s[_C, :]
end

function (model::StateSpaceModel)(t::Trajectory; kwargs...)
    
    model(t.x0; input_signal=t.inputs, tsteps=t.time, kwargs...)
    
end


"""
    TransitionSamples(adjacency, transition_data, indexer, reset_data=[empty per edge], interior_data=[empty per edge])

Stores observed mode-to-mode transition data for guard and reset learning: `adjacency[i, j]`
is `1` if a transition from mode `i` to mode `j` was observed, `transition_data[i, j]` holds the
corresponding `TrajectoryPoint`s at those transitions, `reset_data[i, j]` the switching
submodel's continuous state `(x⁻, x⁺)` just before and after each of them, `interior_data[i, j]`
a `TrajectoryPoint` inside the source-mode segment of each (to orient the guard, see
`orient_guard`), and `indexer` maps mode labels to `1:n_modes` row/column indices. Built by
`get_trans_samples`/`_trans_samples` and consumed by [`learn_guards_linear`](@ref) and
[`learn_resets_linear`](@ref) to fit a linear guard hyperplane and a linear reset map per
observed edge.
"""
mutable struct TransitionSamples
    adjacency#::BitArray
    transition_data
    indexer
    reset_data
    interior_data
end

TransitionSamples(adjacency, transition_data, indexer) =
    TransitionSamples(adjacency, transition_data, indexer, [Tuple{Vector{Float64}, Vector{Float64}}[] for _ in transition_data])
TransitionSamples(adjacency, transition_data, indexer, reset_data) =
    TransitionSamples(adjacency, transition_data, indexer, reset_data, [TrajectoryPoint[] for _ in transition_data])

"""
    CompositeTransitionSamples(samples::Dict)

Stores a [`TransitionSamples`](@ref) per submodel of a [`CompositeModel`](@ref), keyed by
submodel identifier.
"""
mutable struct CompositeTransitionSamples
    samples::Dict # maps the submodel to TransitionSamples
end

function merge(tm1::TransitionSamples, tm2::TransitionSamples)
    
    @assert size(tm1.adjacency) == size(tm2.adjacency) "Adjacency matrices must be of same size. Got $(size(tm1.adjacency)) and $(size(tm2.adjacency))"
    @assert size(tm1.transition_data) == size(tm2.transition_data) "Data matrices must be of same size. Got $(size(tm1.transition_data)) and $(size(tm2.transition_data))"
    #@assert length(tm1.indexer) == length(tm2.indexer) "Indexers must be of same size. Got $(size(tm1.indexer)) and $(size(tm2.indexer))"
    @assert tm1.indexer == tm2.indexer "Indexers must be equivalent in current version."
    
    new_edge_matrix = clamp.(tm1.adjacency + tm2.adjacency, 0, 1)
    new_transition_data = vcat.(tm1.transition_data, tm2.transition_data)
    new_indexer = tm1.indexer
    new_reset_data = vcat.(tm1.reset_data, tm2.reset_data)
    new_interior_data = vcat.(tm1.interior_data, tm2.interior_data)

    return TransitionSamples(new_edge_matrix, new_transition_data, new_indexer, new_reset_data, new_interior_data)
end

function merge(ts1::TransitionSamples, ts2::Nothing)
    return ts1
end
function merge(ts1::Nothing, ts2::TransitionSamples)
    return ts2
end
function merge(cts1::CompositeTransitionSamples, cts2::CompositeTransitionSamples)
    # cts_new = Dict()
    # for key in vcat(collect(keys(cts1.samples)), collect(keys(cts2.samples)))
    #     push!(cts_new, key=>merge(cts1.samples[key], cts2.samples[key]))
    # end
    # return CompositeTransitionSamples(cts_new)
    cts_new = Dict()
    @assert keys(cts1.samples) == keys(cts2.samples) "CompositeTransitionSamples must have the same submodel IDs, currently have $(keys(cts1)) and $(keys(cts2))."
    for submodel_id in keys(cts1.samples)
        push!(cts_new, submodel_id=>merge(cts1.samples[submodel_id],cts2.samples[submodel_id]))
    end
    return CompositeTransitionSamples(cts_new)
end



"""
    get_trans_idx(x::Vector)
    get_trans_idx(traj::Trajectory, idx)

Returns the indices at which consecutive entries of `x` (or, for a `Trajectory`,
row `idx` of `traj.modes`) differ, i.e. where a discrete mode switch occurs.
"""
function get_trans_idx(x::Vector)
    return findall(x[1:end-1].!=x[2:end])
end

function get_trans_idx(traj::Trajectory, idx)
    get_trans_idx(traj.modes[idx, :])
end

"""
    get_trans_modes(traj::Trajectory, idx)

Returns a vector of `(source_mode, target_mode)` tuples for every mode transition detected
by [`get_trans_idx`](@ref) in row `idx` of `traj.modes`.
"""
function get_trans_modes(traj::Trajectory, idx)
    trans_idxs = get_trans_idx(traj, idx)

    mds = [(traj.modes[idx, t_idx], traj.modes[idx, t_idx+1]) for t_idx in trans_idxs]
end

"""
    get_trans_samples(data::Trajectory, idx::Int)

Scans row `idx` of `data.modes` for mode transitions and builds a [`TransitionSamples`](@ref)
recording, for every observed `(source, target)` mode pair, the `TrajectoryPoint`s at which
that transition occurred. This is the base case consumed by [`learn_guards_linear`](@ref) to
fit guard hyperplanes.
"""
function get_trans_samples(data::Trajectory, idx::Int)
    trans_idxs = get_trans_idx(data.modes[idx, 1:end])    
    trans_mds = get_trans_modes(data, idx)
        
    sources = first.(trans_mds)
    targets = last.(trans_mds)
        
    tot = unique(vcat(sources, targets))
    indexer = Dict(label => i for (i, label) in enumerate(tot))
    transition_data = [Vector{TrajectoryPoint}() for _ in 1:length(tot), _ in 1:length(tot)]

    for (trans_idx, source_target) in zip(trans_idxs, trans_mds)
        _src, _tar = source_target
        fff = data[trans_idx]
        push!(transition_data[indexer[_src], indexer[_tar]], fff)         
    end
    adj_mat = BitArray(1 .- isempty.(transition_data))
    return TransitionSamples(adj_mat, transition_data, indexer)    
end

"""
    get_trans_samples(data::SegmentedTrajectory, idx::Int)

!!! warning
    Unimplemented/broken: the function body references `tot`, which is never defined,
    so any call throws an `UndefVarError` (confirmed by `test/test_models.jl`).
"""
function get_trans_samples(data::SegmentedTrajectory, idx::Int)

    transition_data = [Vector{TrajectoryPoint}() for _ in 1:length(tot), _ in 1:length(tot)]


end

"""
    fold_merge(f, xs)

Applies `f` to each element of `xs` and reduces the results with `merge`. Used to combine
per-trajectory [`TransitionSamples`](@ref) across a dataset in [`get_trans_samples`](@ref).
"""
function fold_merge(f, xs)
    reduce(merge, map(f, xs))
end

function get_trans_samples(data::Trajectory, idx::UnitRange)
    fold_merge(i -> get_trans_samples(data, i), idx)
end

# function get_trans_samples(data::TrajectoryDataset, idx::Int)
#     fold_merge(traj -> get_trans_samples(traj, idx), data.train)
# end

# function get_trans_samples(data::TrajectoryDataset, idx::UnitRange)
#     fold_merge(i -> get_trans_samples(data, i), idx)
# end

"""
    get_trans_samples(data::Trajectory, model::CompositeModel)

Intends to build a [`CompositeTransitionSamples`](@ref) by collecting per-submodel
[`TransitionSamples`](@ref) from `data`.

!!! warning
    Broken: reads `model.mapper`, a field [`CompositeModel`](@ref) does not have (its fields
    are `submodels`/`observation_coupling`/`g`/`model_to_output`), so any call throws a
    `FieldError` (confirmed by `test/test_models.jl`).
"""
function get_trans_samples(data::Trajectory, model::CompositeModel)
    samples = Dict()
    for (i, sub) in enumerate(model.submodels)
        tm = get_trans_samples(data, model.mapper[i])
        push!(samples, i => tm)
    end
    return CompositeTransitionSamples(samples)
end


function get_trans_samples(data::Trajectory; kwargs...)
    
    #TODO: Top-level transition matrixer (merge with above method and set idx as kwargs)
    #TODO: Should accept identifiers on the different continuous states and treat their events as shared
end




"""
    HybridTrait

Trait type distinguishing purely continuous models ([`IsContinuous`](@ref)) from models with
discrete mode-switching behavior ([`IsHybrid`](@ref)). Query via [`hybridtrait`](@ref) or the
convenience predicate [`is_hybrid`](@ref).
"""
abstract type HybridTrait end

"""
    IsContinuous <: HybridTrait

Trait value for models without discrete mode transitions (e.g. a plain
[`UniversalDifferentialEquation`](@ref), or a [`CompositeModel`](@ref) whose submodels are
all continuous).
"""
struct IsContinuous <: HybridTrait end

"""
    IsHybrid <: HybridTrait

Trait value for models with discrete mode transitions, i.e. any [`NeuralHybridAutomaton`](@ref)
or a [`CompositeModel`](@ref) containing at least one hybrid submodel.
"""
struct IsHybrid <: HybridTrait end

"""
    hybridtrait(model::AbstractModel)

Returns [`IsHybrid`](@ref) if `model` is a [`NeuralHybridAutomaton`](@ref), or a
[`CompositeModel`](@ref) with at least one hybrid submodel; otherwise [`IsContinuous`](@ref).
Used by [`get_transition_cb`](@ref) to decide whether a submodel contributes transition callbacks.
"""
hybridtrait(::Type) = IsContinuous()
hybridtrait(::Type{NeuralHybridAutomaton{S, E}}) where {S, E} = IsHybrid()
hybridtrait(::Type{Submodel{T}}) where {T} = hybridtrait(T) # a CompositeModel's Subs are Submodel wrappers

hybridtrait(::CompositeModel{Subs}) where Subs = any(hybridtrait(T) isa IsHybrid for T in Subs.types) ? IsHybrid() : IsContinuous()

hybridtrait(model::AbstractModel) = hybridtrait(typeof(model))

"""
    is_hybrid(mdl::AbstractModel)

Convenience predicate equivalent to `hybridtrait(mdl) == IsHybrid()`.
"""
is_hybrid(mdl::AbstractModel) = hybridtrait(mdl) == IsHybrid()