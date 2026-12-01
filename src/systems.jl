abstract type SystemUnderTest end

horizon(sut::SystemUnderTest) = sut.T_end
timestep(sut::SystemUnderTest) = sut.δt
state_names(sut::SystemUnderTest) = sut.state_names
input_names(sut::SystemUnderTest) = sut.input_names
n_states(sut::SystemUnderTest) = length(state_names(sut))
n_inputs(sut::SystemUnderTest) = length(input_names(sut))

has_discrete_outputs(sut::SystemUnderTest) = error("has_discrete_outputs is not defined for $(typeof(sut))")

simulate(sut::SystemUnderTest, x0; kwargs...) = simulate(sut, x0, NoSignal(); kwargs...)

function simulate(sut::SystemUnderTest, x0, u::AbstractSignal; kwargs...)
    T_end = get(kwargs, :T, horizon(sut))
    δt = get(kwargs, :δt, timestep(sut))

    _t = 0.0:δt:T_end
    _u = reduce(hcat, u.(_t))

    return simulate(sut, x0, Array(_u'); saveat=_t, kwargs...)
end

function check_interface(sut::SystemUnderTest)
    for f in (horizon, timestep, state_names, input_names, has_discrete_outputs)
        try f(sut) catch
            throw(ArgumentError("$(typeof(sut)) must define `$f` (by default it reads a field of the same purpose, e.g. `T_end`, `δt`)"))
        end
    end
    return sut
end
check_interface(sys) = throw(ArgumentError("$(typeof(sys)) is not a SystemUnderTest"))