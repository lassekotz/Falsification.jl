abstract type AbstractTrajectory end

abstract type ModeRep end

"""
    Visibility
    
Abstract singleton supertype to differentiate between observed or internal type, where the internal
can serve as switch labels for training hybrid surrogates in the ideal case.
"""
abstract type Visibility end
struct Observed <: Visibility end
struct Internal <: Visibility end

"""
    DiscreteMode{V}(mode)

Integer mode label of a segment from a discrete signal of visibility `V` (see
[`segment`](@ref)). `DiscreteMode(mode)` is `DiscreteMode{Internal}(mode)`.
"""
struct DiscreteMode{V<:Visibility} <: ModeRep
    mode::Int
end
DiscreteMode(mode) = DiscreteMode{Internal}(mode)

struct LogitsMode{T} <: ModeRep
    mode::Vector{T}
end

struct ProbMode{T} <: ModeRep
    mode::Vector{T}
end

make_soft(logits) = ProbMode(logits)
function make_hard(logits)
    z = zeros(length(logits))
    id = argmax(logits)
    z[id] = 1.0
    return LogitsMode(z)
end

get_mode(mode::DiscreteMode) = mode.mode

#Base.getindex(m::M, ::Int, ::Colon) where {M<:ModeRep} = get_mode(m)

"Zero-order hold over `values` sampled at `t`: the latest sample at or before `τ` (the first before `t[1]`)."
struct ZeroOrderHold{T}
    t::Vector{T}
    values::Vector{Int}
end
(z::ZeroOrderHold)(τ) = z.values[clamp(searchsortedlast(z.t, τ), 1, length(z.values))]

"""
    DiscreteSignal{V}(t, values)

An integer-valued signal sampled at times `t`, of visibility `V` (`Observed` or `Internal`, see
[`Visibility`](@ref)). Interpolation `itp` built from ZOH to always match `values`.
A [`Trajectory`](@ref) stores its discrete signals in `q` and identifies them by position; what
a signal means is up to the SuT.
"""
struct DiscreteSignal{V<:Visibility}
    values::Vector{Int}
    itp::ZeroOrderHold
    function DiscreteSignal{V}(t::AbstractVector, values::AbstractVector) where {V<:Visibility}
        length(t) == length(values) || throw(DimensionMismatch("a discrete signal needs one value per sample: got $(length(values)) values for $(length(t)) samples"))
        v = Vector{Int}(values)
        return new{V}(v, ZeroOrderHold(collect(t), v))
    end
end

"The visibility (`Observed` or `Internal`) of discrete signal `s`."
visibility(::DiscreteSignal{V}) where {V} = V

"""
    Trajectory(t_x, x, t_u=nothing, u=nothing, itp_method=Linear(), modes=nothing, system=nothing; q=nothing)

Immutable trajectory/trace type with outputs `x` at times `t_x`, inputs `u` at times `t_u` (default `t_x`), and the discrete signals `q::Vector{DiscreteSignal}`. 
The interpolants (`x_itp` linear, `u_itp` with `itp_method`, each signal's zero-order hold) are built here only.

`modes` is the older way of passing discrete signals: each row
becomes an `Internal` signal, i.e. used for segmentation only. `traj.modes` returns all signals'
values in that matrix form (or `nothing` without signals).
"""
struct Trajectory{T, U} <: AbstractTrajectory
    x::Matrix{T}
    u
    t_x::Vector{T}
    t_u::Vector{T}
    x_itp::U
    u_itp
    q::Vector{DiscreteSignal}
    system
    function Trajectory(t_x::AbstractVector, sol::AbstractMatrix, t_u, inputs, itp_method, q::AbstractVector{<:DiscreteSignal}, system)


        if (t_u !== nothing) & (inputs!==nothing)
            if itp_method !== nothing
                sig = [inputs[:, t] for t in range(1, size(inputs, 2))]
                itp_signal = extrapolate(interpolate((t_u,), sig, Gridded(itp_method)), Flat())
            else
                itp_signal = nothing
            end
        else
            itp_signal = nothing
        end

        sol_sig = [sol[:, t] for t in range(1, size(sol, 2))]



        sol_itp = extrapolate(interpolate((t_x,), sol_sig, Gridded(Linear())), Flat())

        all(s -> length(s.values) == length(t_x), q) || throw(DimensionMismatch("every discrete signal needs one value per sample of t_x"))

        @assert ndims(t_x) == 1 "t_x must be a 1D column vector"
        @assert ndims(sol) == 2 "Solution must be a 2D Array"
        
        x0 = sol[:, 1]
        nstates = length(x0) 
        ntsteps = length(t_x)
        if t_u !== nothing && inputs !== nothing
            ntsteps_inp = length(t_u)
            @assert size(inputs)[2] == ntsteps_inp "Inputs must be of size (inputs, t_u)"
        end
        @assert isa(x0, AbstractArray) && length(size(x0)) == 1 "x0 must be a row vector"
        @assert size(sol) == (nstates, ntsteps) "Solution must be of size (states, t_x). Got size $(size(sol))" 
        
        if t_u === nothing
            t_u = t_x
        end
        
        @assert t_u[1] == t_x[1] "x and u traces must share common t_0. Got $(t_u[1]) and  $(t_x[1])."
        @assert t_u[end] == t_x[end] "x and u traces must share common t_end. Got $(t_u[end]) and $(t_x[end])."
        
        return new{eltype(sol), typeof(sol_itp)}(sol, inputs, t_x, t_u, sol_itp, itp_signal, q, system)
    end
end

function Trajectory(t_x::AbstractVector, sol, _t_u=nothing, _inputs=nothing, _itp_method=Linear(), modes::Union{Nothing, AbstractMatrix}=nothing, _system=nothing;
        t_u=_t_u, u=_inputs, itp_method=_itp_method, q=nothing, system=_system)
    q !== nothing && modes !== nothing && throw(ArgumentError("pass the discrete signals either as `modes` or as `q`, not both"))
    q = q === nothing ? _modes_to_q(t_x, modes) : convert(Vector{DiscreteSignal}, q)
    return Trajectory(t_x, sol, t_u, u, itp_method, q, system)
end

# Older `modes` matrix -> one Internal signal per row (segmentation only).
_modes_to_q(t_x, ::Nothing) = DiscreteSignal[]
_modes_to_q(t_x, modes::AbstractMatrix) = DiscreteSignal[DiscreteSignal{Internal}(t_x, modes[i, :]) for i in axes(modes, 1)]

function Base.getproperty(c::Trajectory, s::Symbol)
    s === :modes && return _modes_matrix(getfield(c, :q))
    return getfield(c, s)
end
Base.propertynames(::Trajectory, private::Bool=false) = (fieldnames(Trajectory)..., :modes)
_modes_matrix(q) = isempty(q) ? nothing : Float64.(permutedims(reduce(hcat, [s.values for s in q])))

"Interpolation method of `c`'s inputs, so slices and copies rebuild `u_itp` the same way."
_u_method(c::Trajectory) = c.u_itp === nothing ? nothing : c.u_itp.itp.it.degree

"Input times and samples of `c` at the sample indices `cols` of `t_x` (resampled if `u` has its own grid)."
function _inputs_at(c::Trajectory, cols)
    c.u === nothing && return nothing, nothing
    c.t_u == c.t_x && return c.t_u[cols], c.u[:, cols]
    c.u_itp === nothing && throw(ArgumentError("cannot slice inputs sampled on their own time grid without an input interpolant"))
    return c.t_x[cols], stack(c.u_itp(τ) for τ in c.t_x[cols])
end

"""
Secondary Trajectory call function given inputs and outputs with differnet time signatures.
"""
function Trajectory(inputs::Dict{String, <:AbstractArray}, outputs::Dict{String, AbstractArray}, modes=nothing; itp_method=Linear(), system=nothing)
    
    t_inp = inputs["time"]
    inp = inputs["values"]
        
    t_sol = outputs["time"]
    sol = outputs["values"]
                
    return Trajectory(
        t_sol,
        sol,
        t_inp,
        inp,
        itp_method,
        modes,
        system
    )
end

# Slicing helpers. `traj[i]` is the sample at index i; `traj[rows, cols]` keeps rows `rows` of x
# (an Int, a range/vector or `:`) and samples `cols`, with all discrete signals and the system.
_idxs(::Colon, n) = 1:n
_idxs(i::Integer, ::Any) = i:i
_idxs(i, ::Any) = i

function Base.getindex(c::Trajectory, i::Integer)
    _, u = _inputs_at(c, i:i)
    return TrajectoryPoint(c.x[:, i], [s.values[i] for s in c.q], c.t_x[i], u === nothing ? nothing : u[:, 1])
end

Base.getindex(c::Trajectory, cols::AbstractUnitRange) = c[:, cols]

function Base.getindex(c::Trajectory, rows, cols)
    rs, cs = _idxs(rows, size(c.x, 1)), _idxs(cols, size(c.x, 2))
    t = c.t_x[cs]
    t_u, u = _inputs_at(c, cs)
    q = DiscreteSignal[DiscreteSignal{visibility(s)}(t, s.values[cs]) for s in c.q]
    return Trajectory(t, c.x[rs, cs], t_u, u, _u_method(c), q, c.system)
end

"Resamples `c` at times `ts`: outputs linearly, inputs with their method, discrete signals by zero-order hold."
function (c::Trajectory)(ts::AbstractVector{<:Real})
    t = collect(ts)
    u = c.u === nothing ? nothing : stack(c.u_itp(τ) for τ in t)
    q = DiscreteSignal[DiscreteSignal{visibility(s)}(t, [s.itp(τ) for τ in t]) for s in c.q]
    return Trajectory(t, stack(c.x_itp(τ) for τ in t), t, u, _u_method(c), q, c.system)
end

"""
    interpolate!(traj::Trajectory)

No-op kept for existing callers: a `Trajectory`'s interpolants are built by its constructor and
cannot fall out of sync with its data. Returns `traj`.
"""
interpolate!(traj::Trajectory) = traj

"Indices in `t.q` of the `Observed` discrete signals."
observed(t::Trajectory) = findall(s -> s isa DiscreteSignal{Observed}, t.q)

"Indices in `t.q` of the `Internal` discrete signals."
internal(t::Trajectory) = findall(s -> s isa DiscreteSignal{Internal}, t.q)

"A copy of `t` with discrete signal `i` marked `Observed` (e.g. to train on an internal mode deliberately)."
observe(t::Trajectory, i::Integer) = _with_visibility(t, i, Observed)

"A copy of `t` with discrete signal `i` marked `Internal`."
hide(t::Trajectory, i::Integer) = _with_visibility(t, i, Internal)

function _with_visibility(t::Trajectory, i::Integer, V)
    q = copy(t.q)
    q[i] = DiscreteSignal{V}(t.t_x, t.q[i].values)
    return Trajectory(t.t_x, t.x, t.t_u, t.u, _u_method(t), q, t.system)
end

function trace(t::Trajectory; kwargs...)#TODO: This is really only used when evaluating robustness. Eval it on Trajectory directly...
    _tsteps = get(kwargs, :tsteps, nothing)
    
    if _tsteps === nothing
        @warn "No tsteps specified, defaulting to $(0.0:timestep(t.system):horizon(t.system))"
        _tsteps = 0.0:timestep(t.system):horizon(t.system)
    end
    
    x_resampled = reduce(hcat, [t.x_itp(_t) for _t in _tsteps])
    
    # The trace is the system's outputs and inputs: [x; observed discrete signals; u]. Internal
    # signals are not outputs, so they never enter it.
    τ = x_resampled
    obs = observed(t)
    if !isempty(obs)
        τ = vcat(τ, [t.q[i].itp(_t) for i in obs, _t in _tsteps])
    end
    if !isa(t.u_itp, Nothing)
        u_resampled = reduce(hcat, [t.u_itp(_t) for _t in _tsteps])
        τ = vcat(τ, u_resampled)
    end
    
    return τ
end

"""
Helper to go from ODESolution to Trajectory.
"""
function cast_to_traj(ode_solution, tsteps)
    return Trajectory(tsteps, Array(ode_solution(tsteps)))
end

function cast_to_traj(ode_solution, g::AbstractArray)
    τ = Trajectory(ode_solution.t, g*Array(ode_solution))
    return τ
end

"""
Singular datapoint in a trajectory.
"""
struct TrajectoryPoint
    sol
    mode
    t
    inputs
end

struct TrajectorySegment{T, M} <: AbstractTrajectory
    traj::Trajectory{T}
    mode::M
end

Base.getindex(c::TrajectorySegment, i::Int, ::Colon) = TrajectorySegment(c.traj[i, :], c.mode)

mutable struct SegmentedTrajectory{T, M<:ModeRep} <: AbstractTrajectory
    segments::Vector{TrajectorySegment{T, M}}
    views::Vector{UnitRange{Int}} #Maps segments to state rows.
end

Base.getindex(c::SegmentedTrajectory, i::Int, ::Colon) = SegmentedTrajectory([segment[i, :] for segment in c.segments], c.views)


"""
    merge(segments::SegmentedTrajectory)

Concatenate segments, in order, into one `Trajectory`. All segments must carry the same number
of discrete signals and each keeps the first segment's visibility.
"""
function merge(segments::SegmentedTrajectory)
    trajs = [seg.traj for seg in segments.segments]
    first_col(i) = i > 1 && trajs[i].t_x[1] == trajs[i-1].t_x[end] ? 2 : 1
    parts = [trajs[i][:, first_col(i):length(trajs[i].t_x)] for i in eachindex(trajs) if first_col(i) <= length(trajs[i].t_x)]
    t = reduce(vcat, [p.t_x for p in parts])
    issorted(t) || throw(ArgumentError("segments must be in time order to merge"))
    u = parts[1].u === nothing ? nothing : reduce(hcat, [p.u for p in parts])
    q = DiscreteSignal[DiscreteSignal{visibility(s)}(t, reduce(vcat, [p.q[j].values for p in parts])) for (j, s) in enumerate(parts[1].q)]
    return Trajectory(t, reduce(hcat, [p.x for p in parts]), t, u, _u_method(trajs[1]), q, trajs[1].system)
end

function merge(traj1::Trajectory, traj2::Trajectory)
    error("NotImplemtnedError")
end

function get_segment(segments::SegmentedTrajectory, observation::Int)
    observed_segments = segments.segments[segments.views[observation]]
        
    return SegmentedTrajectory(observed_segments, [1:length(observed_segments)]) 
end