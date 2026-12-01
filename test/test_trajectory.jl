@testset "Trajectory with discrete signals" begin
    t = collect(0.0:1.0:7.0)
    x = reshape(collect(1.0:16.0), 2, 8)
    u = reshape(collect(0.0:7.0), 1, 8)
    gear = [1, 1, 2, 2, 3, 3, 1, 1]

    @testset "constructors" begin
        tr = Trajectory(t, x; t_u=t, u=u, q=[DiscreteSignal{Observed}(t, gear)])
        @test tr.q[1] isa DiscreteSignal{Observed}
        @test tr.x_itp(0.5) ≈ [2.0, 3.0]                      # columns [1, 2] and [3, 4]
        @test tr.u_itp(0.5) ≈ [0.5]
        @test tr.q[1].itp(2.5) == 2                          # held, not interpolated
        @test tr.q[1].itp(-1.0) == 1 && tr.q[1].itp(10.0) == 1

        # Older `modes` matrix: one Internal signal per row; the matrix form stays readable.
        modes = Float64.([gear'; 2 .* gear'])
        old = Trajectory(t, x, t, u, Linear(), modes)
        @test length(old.q) == 2 && all(s -> s isa DiscreteSignal{Internal}, old.q)
        @test old.modes == modes
        @test Trajectory(t, x).modes === nothing

        @test_throws ArgumentError Trajectory(t, x, t, u, Linear(), ones(1, 8); q=DiscreteSignal[])
        @test_throws InexactError DiscreteSignal{Internal}(t, fill(1.5, 8))
        @test_throws DimensionMismatch DiscreteSignal{Internal}(t, gear[1:3])
        @test_throws DimensionMismatch Trajectory(t, x; q=[DiscreteSignal{Internal}(t[1:3], gear[1:3])])
    end

    @testset "slicing and resampling keep q and system" begin
        tr = Trajectory(t, x; t_u=t, u=u, q=[DiscreteSignal{Observed}(t, gear)], system=:sut)

        s = tr[1, :]
        @test s.x == x[1:1, :] && s.q[1] isa DiscreteSignal{Observed} && s.system === :sut

        w = tr[:, 3:5]
        @test w.t_x == t[3:5] && w.u == u[:, 3:5] && w.q[1].values == gear[3:5] && w.system === :sut
        @test tr[3:5].t_x == t[3:5]

        p = tr[3]
        @test p.sol == x[:, 3] && p.mode == [2] && p.inputs == u[:, 3]

        r = tr(0.0:0.5:2.0)
        @test r.q[1].values == [1, 1, 1, 1, 2]               # zero-order hold, no fractional modes
        @test r.x[:, 2] ≈ [2.0, 3.0] && r.system === :sut

        @test Trajectory(t, x)[:, 2:3].x == x[:, 2:3]         # no inputs, no signals
        @test interpolate!(tr) === tr
    end

    @testset "visibility helpers" begin
        tr = Trajectory(t, x; q=[DiscreteSignal{Internal}(t, gear), DiscreteSignal{Observed}(t, gear)])
        @test observed(tr) == [2] && internal(tr) == [1]
        @test observed(observe(tr, 1)) == [1, 2] && observed(tr) == [2]   # returns a copy
        @test internal(hide(tr, 2)) == [1, 2]
    end

    @testset "segment" begin
        tr = Trajectory(t, x; t_u=t, u=u, q=[DiscreteSignal{Observed}(t, gear)])
        segs = segment(tr)
        @test [seg.mode for seg in segs.segments] == DiscreteMode{Observed}.([1, 2, 3, 1])
        @test [seg.traj.t_x for seg in segs.segments] == [t[1:2], t[3:4], t[5:6], t[7:8]]   # incl. the tail after the last switch
        @test [seg.traj.u for seg in segs.segments] == [u[:, 1:2], u[:, 3:4], u[:, 5:6], u[:, 7:8]]
        @test segs.views == [1:4]

        @test DiscreteMode(2) === DiscreteMode{Internal}(2)
        @test get_mode(DiscreteMode(2)) == 2

        two = Trajectory(t, x; q=[DiscreteSignal{Internal}(t, gear), DiscreteSignal{Internal}(t, fill(1, 8))])
        @test_throws ArgumentError segment(two)
        @test length(segment(two, 1).segments) == 4
        @test segment(two, 2).segments[1].traj === two        # no switches: the whole trajectory
        @test_throws ArgumentError segment(Trajectory(t, x))

        # Single-sample segments are skipped, also as the tail.
        short = Trajectory(t, x; q=[DiscreteSignal{Internal}(t, [1, 2, 2, 3, 3, 3, 1, 1])])
        @test [seg.traj.t_x for seg in segment(short).segments] == [t[2:3], t[4:6], t[7:8]]
        last1 = Trajectory(t, x; q=[DiscreteSignal{Internal}(t, [1, 1, 2, 2, 2, 2, 2, 3])])
        @test [seg.traj.t_x for seg in segment(last1).segments] == [t[1:2], t[3:7]]
    end

    @testset "normalize keeps q; trace includes only observed signals" begin
        tr = Trajectory(t, x; t_u=t, u=u, q=[DiscreteSignal{Observed}(t, gear), DiscreteSignal{Internal}(t, 2 .* gear)])
        n, stats = normalize(tr)
        @test n.q[1] isa DiscreteSignal{Observed} && n.q[1].values == gear && n.q[2].values == 2 .* gear
        @test denormalize(n, stats).x ≈ x

        τ = trace(tr; tsteps=t)
        @test size(τ) == (2 + 1 + 1, 8)
        @test τ[3, :] == gear && τ[4, :] == u[1, :]
    end

    @testset "merge" begin
        tr = Trajectory(t, x; t_u=t, u=u, q=[DiscreteSignal{Observed}(t, gear)])
        parts = SegmentedTrajectory([TrajectorySegment(tr[:, 1:4], DiscreteMode{Observed}(1)),
                                     TrajectorySegment(tr[:, 4:8], DiscreteMode{Observed}(2))], [1:2])
        m = merge(parts)
        @test m.t_x == t && m.x == x && m.u == u
        @test m.q[1].values == gear && m.q[1] isa DiscreteSignal{Observed}
    end
end
