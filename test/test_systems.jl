struct Ramp <: AbstractSignal end
(::Ramp)(t) = [t, 2t]

struct FieldSUT <: SystemUnderTest
    T_end::Float64
    δt::Float64
    state_names::Vector{String}
    input_names::Vector{String}
end
Falsification.has_discrete_outputs(::FieldSUT) = false
Falsification.simulate(::FieldSUT, x0, u::AbstractArray; saveat, kwargs...) = (; u, saveat)

struct MethodSUT <: SystemUnderTest
    T_end::Float64
end
Falsification.timestep(::MethodSUT) = 0.5
Falsification.state_names(::MethodSUT) = ["x1", "x2"]
Falsification.input_names(::MethodSUT) = String[]
Falsification.has_discrete_outputs(::MethodSUT) = false

struct IncompleteSUT <: SystemUnderTest
    T_end::Float64
end

@testset "SystemUnderTest" begin
    s = FieldSUT(2.0, 0.5, ["x1", "x2", "x3"], ["u1", "u2"])
    @test check_interface(s) === s
    @test (horizon(s), timestep(s), n_states(s), n_inputs(s)) == (2.0, 0.5, 3, 2)

    m = MethodSUT(3.0)
    @test check_interface(m) === m
    @test (horizon(m), timestep(m), n_states(m), n_inputs(m)) == (3.0, 0.5, 2, 0)

    @test_throws ArgumentError check_interface(IncompleteSUT(1.0))
    @test_throws ArgumentError check_interface(42)
    @test_throws ArgumentError FalsificationProblem(IncompleteSUT(1.0), nothing, nothing)
    @test FalsificationProblem(s, nothing, nothing).sys === s

    out = simulate(s, nothing, Ramp())
    @test out.saveat == 0.0:0.5:2.0
    @test out.u == [0.0 0.0; 0.5 1.0; 1.0 2.0; 1.5 3.0; 2.0 4.0]
    @test simulate(s, nothing, Ramp(); δt=1.0).saveat == 0.0:1.0:2.0
end
