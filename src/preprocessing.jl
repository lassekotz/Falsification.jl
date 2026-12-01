"""
    segment(t::Trajectory, i=<the only signal>)

Splits `t` at the switches of its discrete signal `t.q[i]`; `i` may be omitted when `t` has
exactly one output. Each segment is a slice of `t`'s samples, labelled `DiscreteMode{V}(value)` with
the signal's visibility `V`.
""" #TODO: Do not return actual trajectories, just views/indices. Saves memory with no duplicates.
function segment(t::Trajectory{T}, i::Integer=_only_signal(t)) where {T}
    s = t.q[i]
    V = visibility(s)
    ids = find_switch_idxs(s.values)
    isempty(ids) && return SegmentedTrajectory([TrajectorySegment(t, DiscreteMode{V}(s.values[1]))], [1:1])
    starts, ends = [1; ids .+ 1], [ids; length(s.values)]
    keep = starts .!= ends
    segs = TrajectorySegment{T, DiscreteMode{V}}[TrajectorySegment(t[:, a:b], DiscreteMode{V}(s.values[a])) for (a, b) in zip(starts[keep], ends[keep])]
    return SegmentedTrajectory(segs, [1:length(segs)])
end

function _only_signal(t::Trajectory)
    length(t.q) == 1 && return 1
    isempty(t.q) && throw(ArgumentError("segment: the trajectory has no discrete signals"))
    throw(ArgumentError("segment: the trajectory has $(length(t.q)) discrete signals; pass the index of the one to segment on"))
end

function find_switch_idxs(x::Vector)
    return findall(x[1:end-1] .!= x[2:end])
end

function _normalize_rows(v::AbstractMatrix, method::Symbol)
    if method == :zscore
        μ = sum(v, dims=2) ./ size(v, 2)
        σ = sqrt.(sum((v .- μ) .^ 2, dims=2) ./ size(v, 2))
        σ[σ .== 0] .= 1
        return (v .- μ) ./ σ, (μ=vec(μ), σ=vec(σ))
    elseif method == :minmax
        lo = minimum(v, dims=2)
        hi = maximum(v, dims=2)
        span = hi .- lo
        span[span .== 0] .= 1
        return (v .- lo) ./ span, (lo=vec(lo), hi=vec(hi))
    else
        error("Unknown normalization method :$method. Use :zscore or :minmax.")
    end
end

"""
Normalizes and returns a Trajectory's state trace `x` and input trace `u` independently per state/input
channel (row), using either z-score (`:zscore`, the default) or min-max (`:minmax`)
normalization along with it's normalization coefficients in a NamedTuple.
"""
function normalize(t::Trajectory; method::Symbol=:zscore)
    x_norm, x_stats = _normalize_rows(t.x, method)

    if t.u !== nothing
        u_norm, u_stats = _normalize_rows(t.u, method)
    else
        u_norm, u_stats = t.u, nothing
    end

    t_norm = Trajectory(t.t_x, x_norm, t.t_u, u_norm, _u_method(t), t.q, t.system)
    return t_norm, (x=x_stats, u=u_stats)
end

function _apply_normalize_rows(v::AbstractMatrix, stats, method::Symbol)
    if method == :zscore
        return (v .- stats.μ) ./ stats.σ
    elseif method == :minmax
        span = stats.hi .- stats.lo
        span[span .== 0] .= 1
        return (v .- stats.lo) ./ span
    else
        error("Unknown normalization method :$method. Use :zscore or :minmax.")
    end
end

"""
Normalizes a Trajectory `τ` using previously-computed per-channel `stats` (a NamedTuple
`(x=..., u=...)`, as returned by `normalize(t::Trajectory; method)`), instead of computing
fresh statistics from `τ`. Use case: bring incrementally-collected trajectories into the
same normalized coordinate system as a fixed reference dataset.
"""
function normalize(τ::Trajectory, stats; method::Symbol=:zscore)
    x_norm = _apply_normalize_rows(τ.x, stats.x, method)

    if τ.u !== nothing && stats.u !== nothing
        u_norm = _apply_normalize_rows(τ.u, stats.u, method)
    else
        u_norm = τ.u
    end

    return Trajectory(τ.t_x, x_norm, τ.t_u, u_norm, _u_method(τ), τ.q, τ.system)
end

function _denormalize_rows(v::AbstractMatrix, stats, method::Symbol)
    if method == :zscore
        return v .* stats.σ .+ stats.μ
    elseif method == :minmax
        return v .* (stats.hi .- stats.lo) .+ stats.lo
    else
        error("Unknown normalization method :$method. Use :zscore or :minmax.")
    end
end

"""
Inverts a Trajectory from normalized space back to its original scale, given the per-channel
`stats` (a NamedTuple `(x=..., u=...)`) returned by `normalize`. `method` must match the one
used to produce `stats`.
"""
function denormalize(t::Trajectory, stats; method::Symbol=:zscore)
    x_denorm = _denormalize_rows(t.x, stats.x, method)

    if t.u !== nothing && stats.u !== nothing
        u_denorm = _denormalize_rows(t.u, stats.u, method)
    else
        u_denorm = t.u
    end

    return Trajectory(t.t_x, x_denorm, t.t_u, u_denorm, _u_method(t), t.q, t.system)
end

"""
Inverts a raw state matrix (rows = channels) back to its original scale, given the per-channel
`stats` (the `x` or `u` field of the NamedTuple returned by `normalize`). Companion to the
`Trajectory` method above, for callers that only have a bare state array on hand — e.g. an ODE
solve's output, which is what a fitted surrogate produces.
"""
function denormalize(x::AbstractMatrix, stats; method::Symbol=:zscore)
    return _denormalize_rows(x, stats, method)
end

