abstract type AbstractSignal end

abstract type AbstractSignalParameters end

abstract type AbstractSignalSampler end


abstract type TimeEncoding end # Singular type to encode the time-parameterization
struct KnotEncoding <: TimeEncoding end
struct DurationEncoding <: TimeEncoding end

struct PiecewiseConstant{E<:TimeEncoding, K, V} <: AbstractSignal
    t_knots::K#::Vector{Float64} #Knot times #TODO rename
    vals::V#::Vector{Float64}
    #transform
    function PiecewiseConstant(encoding, t_knots, vals)#, transform=x->x)
        @assert length(t_knots) == length(vals) "Got lengths $(length(t_knots)), $(length(vals))"
        return new{typeof(encoding), typeof(t_knots), typeof(vals)}(t_knots, vals)#, transform)
    end
end

struct NoSignal <: AbstractSignal end
(sig::NoSignal)(::Any) = NoSignal()

struct FunctionalSignal{F} <: AbstractSignal
    f::F
end


function PiecewiseConstant(p::NamedTuple)
    t_knots, amps = get_PiecewiseConstant_params(p)
    return PiecewiseConstant(KnotEncoding(), t_knots, amps)
end

function PiecewiseConstant(p::Vector{<:NamedTuple})
    MultidimSignal([PiecewiseConstant(_p) for _p in p])
end

function get_PiecewiseConstant_params(p)
    
    
    dt_keys = filter(k -> startswith(String(k), "dt"), keys(p))
    amp_keys = filter(k -> startswith(String(k), "amp"), keys(p))
    
    p_keys = vcat(collect(dt_keys), collect(amp_keys))
    
    if all(!contains(String(k), "_") for k in p_keys) 
        δt   = [p[k] for k in dt_keys]
        amps = [p[k] for k in amp_keys]

        t_knots = cumsum(δt)
        return t_knots, amps
    else
        @error "No underscores allowed."
    end
end

"""
Fast evaluation given knots and vals.
"""
function eval_PiecewiseConstant(t_knots, vals, t, ::KnotEncoding)
    i_last = searchsortedlast(t_knots, t)
    i_last_clamped = clamp(i_last+1, 1, length(vals))
      
    return vals[i_last_clamped]
end


"""
Fast eval given durations and vals.
"""
function eval_PiecewiseConstant(durations, vals, t, ::DurationEncoding) 
    t_knots = cumsum(durations)
    return eval_PiecewiseConstant(t_knots, vals, t, KnotEncoding())
end

function eval_PiecewiseConstant(p, t, ::DurationEncoding)
    ps = collect(p)
    mid_idx = Int(length(ps)/2)
    durations = ps[1:mid_idx]
    vals = ps[mid_idx+1:end]
    return eval_PiecewiseConstant(durations, vals, t, DurationEncoding())
end

"""
Fastest if possible.
"""
function eval_PiecewiseConstant(p::Vector, t, ::DurationEncoding)
    mid_idx = Int(length(p)/2)
    dts = @view p[1:mid_idx]
    vals = @view p[mid_idx+1:end]
    
    return eval_PiecewiseConstant(dts, vals, t, DurationEncoding())
end

mutable struct MultidimSignal{S} <: AbstractSignal
    subsignals::S
end

function (s::MultidimSignal{T})(p) where {T<:Tuple}
    return MultidimSignal([sigtype(p[Symbol("s$i")]) for (i, sigtype) in enumerate(s.subsignals)])
end

function (s::MultidimSignal{Vector{S}})(t) where {S<:AbstractSignal}
    return [_s(t) for _s in s.subsignals]
end

function PiecewiseConstant{DurationEncoding, K, V}(p) where {K, V}
    if haskey(p, :s1) #Multidim case
        sigs = [PiecewiseConstant(p[Symbol("s$i")]) for i in 1:length(keys(p))]
        return MultidimSignal(sigs)
    else
        t_knots, amps = get_PiecewiseConstant_params(p)
        return PiecewiseConstant(t_knots, amps)
    end
end

function sample(sampler::Vector{S}) where S<:AbstractSignalSampler 
    names = Tuple([Symbol("s$i") for i in 1:length(sampler)])
    signals = [sample(s#=, n)[1]=#) for (i, s) in enumerate(sampler)]
    nt = NamedTuple{names}(signals)
end


"""
Sample signal PiecewiseConstant at time t.
"""
function (s::PiecewiseConstant)(t)
    return eval_PiecewiseConstant(s.t_knots, s.vals, t, KnotEncoding())
end

"""
Sample signal PiecewiseConstant, without construction thereof, at time t from params p.
"""
function piecewise_constant(t, p)
    s = []
    for i in 1:length(keys(p))
        t_knots, vals = get_PiecewiseConstant_params(p[Symbol("s$i")])        
        push!(s, eval_PiecewiseConstant(t_knots, vals, t, KnotEncoding()))
    end
    return s
end


"""
Sample at time t. Preferred method.
"""
function (s::PiecewiseConstant{<:AbstractVector})(t)
    i_last = searchsortedlast(s.times, t)
    i_last_clamped = clamp(i_last+1, 1, length(s.vals))
        
    s.transform.(s.vals[i_last_clamped])
end

function generate(params, times, sample_times, S)
    signals = []
    for p in params
        sig = PiecewiseConstant(collect(times), reduce(vcat, p))
        vals = sig.(sample_times)
        
        push!(signals, vals)
    end
    push!(signals, times)
    return signals
end

struct SignalGenerator{S<:AbstractSignal} end

function (::SignalGenerator{S})(p) where S<:AbstractSignal
    return S(p) # signal
end



initialize(::AbstractSignalSampler) = error("Initializer not yet implemented")


mutable struct CornersRandom{S, P} <: AbstractSignalSampler # S: signal sekelton for signal parameters.
    lb::P # Lower bound
    ub::P # Upper bound
    CornersRandom{S}(lb::P, ub::P) where {S, P} = new{S, P}(lb, ub)
    CornersRandom(lb::P, ub::P) where {P} = new{Nothing, P}(lb, ub)
end

#TODO: adjust fields
function CornersRandom(fields::Dict)
    @assert length(fields["bounds"]) == length(fields["p"]) "You must provide exactly one bound-interval per input-parameter"
    _t = fields["times"]
    _p = fields["p"]
    _bounds = [Real.(inner) for inner in fields["bounds"]]
    return CornersRandom(
        _bounds,
        n
    )
end

function sample(sampler::CornersRandom)
    NamedTuple{keys(sampler.ub)}(
        rand(Bool) ? sampler.ub[k] : sampler.lb[k]
        for k in keys(sampler.ub)
    )
end

function sample(sampler::CornersRandom, n::Int)
    [sample(sampler) for _ in 1:n]
end

# function sample(sampler::Vector{<:AbstractSignalSampler})
#     Ψ = [sample(_sampler) for _sampler in sampler]
# end

"""
Generates a parameter-vector consisting of only upper or lower bound of bounds
"""
function corners(dims::Int, bounds::Vector{Vector{T}}) where T<:Real
    # Compute number of corners and the sampling pool
    n_corners = 2^dims
    sample_pool = [0:n_corners-1;]
    
    # Random sample and convert into binary (edges)
    num = rand(sample_pool)
    bounds_binary = digits(num, base=2, pad=dims)
    
    # map the bounds-binary to the upper/lower bounds
    params = reshape([bound[bounds_binary[i]+1] for (i, bound) in enumerate(bounds)], 1, :)
    
    return Float64.(params)
end

mutable struct UniformRandom{S, P} <: AbstractSignalSampler # S: signal type/skeleton for the parameters to span.
    lb::P
    ub::P
    UniformRandom{S}(lb::P, ub::P) where {S, P} = new{S, P}(lb, ub)
    UniformRandom(lb::P, ub::P) where {P} = new{Nothing, P}(lb, ub)
end

"""
Return nothing parameters when no signal generator is passed.
"""
function sample(sampler::Nothing)
    return nothing
end

function sample(sampler::UniformRandom)    
    #@assert length(sampler.lb) == length(sampler.ub) "Bounds must have the same length"
    #return sampler.lb .+ rand(length(sampler.lb)) .* (sampler.ub .- sampler.lb)
    @assert keys(sampler.lb) == keys(sampler.ub) "Bounds must have the same fields"
    NamedTuple{keys(sampler.lb)}(
        Tuple(sampler.lb[k] + rand() * (sampler.ub[k] - sampler.lb[k]) for k in keys(sampler.lb))
    )
end

function sample(sampler::UniformRandom, n::Int)
    [sample(sampler) for _ in 1:n]
end

"""
    UniformRandom(PiecewiseConstant, n, dt, amp)
    CornersRandom(PiecewiseConstant, n, dt, amp)
    UniformRandom(PiecewiseConstant, (t0, T), dt, amp)

Sampler over an `n`-piece `PiecewiseConstant`. `dt` and `amp` are each a number (fixed) or a
`(lo, hi)` range, shared by all pieces. Given a time span `(t0, T)` instead of `n`, `dt` must be
fixed and `n` is the number of pieces covering it.
"""
function (S::Type{<:Union{UniformRandom, CornersRandom}})(::Type{PiecewiseConstant}, n::Int, dt, amp)
    names = (ntuple(i -> Symbol("dt$i"), n)..., ntuple(i -> Symbol("amp$i"), n)...)
    bound(k) = NamedTuple{names}((fill(float(extrema(dt)[k]), n)..., fill(float(extrema(amp)[k]), n)...))
    return S{PiecewiseConstant}(bound(1), bound(2))
end
(S::Type{<:Union{UniformRandom, CornersRandom}})(::Type{PiecewiseConstant}, (t0, T)::Tuple{Real, Real}, dt::Real, amp) =
    S(PiecewiseConstant, ceil(Int, round((T - t0) / dt; sigdigits=12)), dt, amp)

"Helper to get the signal type of a samplers parameters."
signal_type(::Union{UniformRandom{S}, CornersRandom{S}}) where {S} = S

"""
    generate(generator, ψ = sample(generator))

Helper to generate a signal directly from sampler/generator (one per input; `NoSignal()` if empty). 
For a signal template `sig`, `sig(ψ)`.
"""
generate(s::AbstractSignalSampler, ψ = sample(s)) = signal_type(s)(ψ)
generate(gen::AbstractVector{<:AbstractSignalSampler}, ψ = sample(gen)) = isempty(gen) ? NoSignal() :
    MultidimSignal([generate(g, ψ[Symbol("s$i")]) for (i, g) in enumerate(gen)])
generate(sig::AbstractSignal, ψ) = ψ === nothing ? NoSignal() : sig(ψ)


function sample(sampler::AbstractSignalSampler)
    error("Sampler not yet implemented")
end