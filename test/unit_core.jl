# =========================================================================
# UNIT TESTS (group `core`): API contracts, utilities, grid buffers, MLS caches, boundary conditions,
# tableaus, the MOOD kernel and criteria, the time stepper.
# =========================================================================

@testset "API contracts & fallbacks" begin
    struct DummyPDE <: HyperbolicPDE{1, 1, Float64} end
    struct DummyExplicitSource <: AbstractExplicitSourceTerm end
    struct DummyImplicitSource <: AbstractImplicitSourceTerm end
    struct DummyInterpolator <: DivergenceInterpolator end
    struct DummyTimeStepper <: TimeStepper end

    eq = DummyPDE()
    u  = SVector{1, Float64}(1.5)

    @testset "PDE" begin
        @test_throws ErrorException flux(eq, u)
        @test_throws ErrorException max_eigenvalue(eq, u, 1)
        @test_throws ErrorException wave_speed(eq, u, 1)
        @test_throws ErrorException fluid_velocity(eq, u)
        @test cons2prim(eq, u) == u
    end

    # The derived defaults: a scalar equation with only its signed speed, a linear diagonal transport with only its
    # speeds, a block equation with only its block speeds, an equation with optional hooks but without the traits
    struct _SpeedOnlyEq <: HyperbolicPDE{2, 1, Float64} end
    HyperCloudCore.wave_speed(::_SpeedOnlyEq, U::State, d::Int) = d == 1 ? -2U[1] : U[1]
    struct _SpeedsOnlyEq <: HyperbolicPDE{2, 3, Float64} end
    HyperCloudCore.transport_speeds(::_SpeedsOnlyEq, d::Int) = d == 1 ? SVector(1.0, -3.0, 0.5) : SVector(0.0, 2.0, -1.0)
    struct _BlockSpeedsEq <: HyperbolicPDE{1, 2, Float64} end
    HyperCloudCore.num_blocks(::_BlockSpeedsEq) = 3
    HyperCloudCore.block_transport_speeds(::_BlockSpeedsEq, d::Int, b::Int) = SVector(Float64(b), -Float64(b))
    struct _BlockSpeedEq1 <: HyperbolicPDE{1, 1, Float64} end      # (blocks of one velocity: the scalar transport)
    HyperCloudCore.num_blocks(::_BlockSpeedEq1) = 2
    HyperCloudCore.block_transport_speeds(::_BlockSpeedEq1, d::Int, b::Int) = SVector(-Float64(b))
    struct _HooksOnlyEq <: HyperbolicPDE{1, 2, Float64} end
    HyperCloudCore.specific_entropy(::_HooksOnlyEq, U::State{2, Float64}) = U[1]
    HyperCloudCore.shock_sensor(::_HooksOnlyEq, U::State{2, Float64}, G) = (0.0, 0.0)
    HyperCloudCore.stress_moments(::_HooksOnlyEq, U::State{2, Float64}) = SVector(U[1], 2U[2], 0.0)

    @testset "Derived defaults" begin
        v = State{1, Float64}(0.5)
        @test max_eigenvalue(_SpeedOnlyEq(), v, 1) == 1.0 && max_eigenvalue(_SpeedOnlyEq(), v, 2) == 0.5
        @test fluid_velocity(_SpeedOnlyEq(), v) == Space{2, Float64}(-1.0, 0.5)
        @test_throws ErrorException flux(_SpeedOnlyEq(), v)
        w = State{3, Float64}(1.0, 2.0, 4.0)
        @test flux(_SpeedsOnlyEq(), w) == Flux{2, 3, Float64}((State(1.0, -6.0, 2.0), State(0.0, 4.0, -4.0)))
        @test max_eigenvalue(_SpeedsOnlyEq(), w, 1) == 3.0 && max_eigenvalue(_SpeedsOnlyEq(), w, 2, 1.0) == 2.0
        @test_throws ErrorException fluid_velocity(_SpeedsOnlyEq(), w)
        y = State{2, Float64}(1.0, 3.0)
        @test block_flux(_BlockSpeedsEq(), y, 2) == Flux{1, 2, Float64}((State(2.0, -6.0),)) == flux(BlockOf(_BlockSpeedsEq(), 2), y)
        @test block_flux(Burgers(), State{1, Float64}(2.0), 1) == flux(Burgers(), State{1, Float64}(2.0))   # (no speeds)
        @test block_wave_speed(_BlockSpeedEq1(), v, 1, 2) == -2.0 == wave_speed(BlockOf(_BlockSpeedEq1(), 2), v, 1)
        @test wave_speed(BlockOf(_BlockSpeedEq1(), 1), v, 1) == -1.0
        @test has_specific_entropy(_HooksOnlyEq()) && !has_entropy_density(_HooksOnlyEq()) && has_shock_sensor(_HooksOnlyEq())
        @test stress_moments_type(_HooksOnlyEq()) === SVector{3, Float64} && stress_moments_type(eq) === nothing
    end

    @testset "Sources" begin
        @test_throws ErrorException evaluate_source(DummyExplicitSource(), u, 1, nothing, 0.0)
        @test_throws ErrorException evaluate_source(DummyImplicitSource(), u, 1, nothing, 0.0)
        @test_throws ErrorException implicit_solve(DummyImplicitSource(), u, 0.1, 1, nothing, 0.0)
        @test evaluate_source(NoExplicitSource(), u, 1, nothing, 0.0) == zero(u)
        @test evaluate_source(NoImplicitSource(), u, 1, nothing, 0.0) == zero(u)
        @test implicit_solve(NoImplicitSource(), u, 0.1, 1, nothing, 0.0) == u
    end

    @testset "Interpolator defaults" begin
        g = DummyInterpolator()
        @test update_size!(g, 100) === nothing
        @test_throws ErrorException scheme_order(g)
        @test update_content!(g, 1, u, 1:5, nothing, nothing) === nothing
        @test order_reach(g, EPD1()) == 0
        @test HyperCloudCore.cached_gradients(g) === nothing
    end

    @testset "TimeStepper default" begin
        @test_throws ErrorException update_size!(DummyTimeStepper(), 100, 50)
    end

    @testset "Defaults without the hook: an error naming it, or the derived default" begin
        u = State{1, Float64}(1.0)
        @test_throws "`wave_speed` not implemented" wave_speed(IsothermalEuler(1.0), State{2, Float64}(1.0, 0.0), 1)
        @test_throws "`scheme_order` not implemented" scheme_order(DummyInterpolator())
        @test block_wave_speed(Burgers(), u, 1, 2) == wave_speed(Burgers(), u, 1) == wave_speed(BlockOf(Burgers(), 1), u, 1)
        m = MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux())
        @test scheme_order(m) == divergence_degree(m) == 3 && order_reach(m, EPD2()) == 2
    end
end

# The wave speed bound: `max_eigenvalue(eq, U, d, shift)` is the hook, the three-argument form its value at shift 0
struct _LegacyBoundEq <: HyperbolicPDE{1, 2, Float64} end             # (the hook of 0.9: the three-argument form only)
HyperCloudCore.max_eigenvalue(::_LegacyBoundEq, U::State, d::Int) = 2.0 + U[1]
struct _NoBoundEq <: HyperbolicPDE{1, 2, Float64} end                 # (a system with neither form)
struct _LegacyBlockBoundEq <: HyperbolicPDE{1, 1, Float64} end        # (the block hook of 0.9: four arguments)
HyperCloudCore.num_blocks(::_LegacyBlockBoundEq) = 2
HyperCloudCore.block_max_eigenvalue(::_LegacyBlockBoundEq, U::State, d::Int, b::Int) = 1.0
@testset "The wave speed bound: the shifted hook, its derived defaults, the deprecated three-argument form" begin
    v, y = State{1, Float64}(0.5), State{2, Float64}(0.25, 1.0)
    w = Space{1, Float64}(0.75)
    # the shifted form is the hook, the three-argument form is shift 0, bit for bit (`x − 0 == x`)
    @test max_eigenvalue(IsothermalEuler(1.0), y, 1) === max_eigenvalue(IsothermalEuler(1.0), y, 1, 0.0) === abs(1.0 / 0.25) + 1.0
    @test max_eigenvalue(IsothermalEuler(1.0), y, 1, 4.0) == 1.0
    # the scalar default from the signed speed, the exact |λ − shift| (it was |λ| + |shift|), in the frames as well
    @test max_eigenvalue(Burgers(), v, 1, 0.75) == 0.25 == max_eigenvalue(ALEFrame(Burgers(), w), v, 1)
    @test max_eigenvalue(LagrangianFrame(Burgers(), 0.5), v, 1) == 0.25                    # (the frame velocity α u)
    @test max_eigenvalue(_SpeedOnlyEq(), v, 1, -1.0) == 0.0
    # an ordinary equation run as one block keeps its exact shifted bound (`num_blocks`: the block pipeline reproduces
    # the standard one), also in the moving frame of the block stepper
    @test block_max_eigenvalue(Burgers(), v, 1, 1, 0.75) == 0.25 == max_eigenvalue(ALEFrame(BlockOf(Burgers(), 1), w), v, 1)
    @test block_max_eigenvalue(IsothermalEuler(1.0), y, 1, 1) === max_eigenvalue(IsothermalEuler(1.0), y, 1)
    @test_logs HyperCloudCore._check_max_eigenvalue(Burgers())
    @test_logs HyperCloudCore._check_max_eigenvalue(BlockOf(DiscreteTransport(Val(2), [(1.0,), (-1.0,), (0.5,), (2.0,)]), 1))
    # the deprecated three-argument form keeps working: called where the grid is at rest (the CFL step, the fluxes), and
    # `max_eigenvalue(eq, U, d) + |shift|` in the moving frames; the stepper warns when it is built
    leg = _LegacyBoundEq()
    @test max_eigenvalue(leg, y, 1) == 2.25 && max_eigenvalue(leg, y, 1, -0.5) == 2.75
    @test HyperCloudCore._get_Lambda(leg, y, Val(1)) == Space{1, Float64}(2.25)
    @test HyperCloudCore.max_eigenvalues(leg, Flux{1, 2, Float64}((y,)), Flux{1, 2, Float64}((2y,))) == SVector(2.5)
    @test max_eigenvalue(ALEFrame(leg, w), y, 1) == 3.0 == max_eigenvalue(ALEFrame(BlockOf(leg, 1), w), y, 1)
    @test_deprecated HyperCloudCore._check_max_eigenvalue(leg)
    @test_deprecated HyperCloudCore._check_max_eigenvalue(BlockOf(leg, 1))
    # neither form (a system without transport speeds): the two defaults would call each other; refused when the
    # stepper is built, with the hook named
    @test_throws ArgumentError HyperCloudCore._check_max_eigenvalue(_NoBoundEq())
    @test_throws ArgumentError HyperCloudCore._check_max_eigenvalue(BlockOf(_NoBoundEq(), 1))
    @test_logs HyperCloudCore._check_max_eigenvalue(_SpeedsOnlyEq())                       # (the transport default)
    # a block equation with the four-argument block form of 0.9 only: refused (no shim for block equations)
    @test_throws ArgumentError HyperCloudCore._check_max_eigenvalue(BlockOf(_LegacyBlockBoundEq(), 1))
    @test_throws ArgumentError HyperCloudCore._check_max_eigenvalue(BlockOf(_BlockSpeedsEq(), 1))
end

@testset "Parameter casting & branchless math" begin
    @test param2uvec(5.0) == SVector(5.0)
    @test param2uvec((1.0, 2.0, 3.0)) == SVector(1.0, 2.0, 3.0)
    @test param2uvec([4.0, 5.0]) == SVector(4.0, 5.0)
    @test param2uvec(SVector(6.0, 7.0)) == SVector(6.0, 7.0)
    @test param2uvec((1, 2.0)) isa SVector{2, Float64}              # mixed tuples are promoted (was SVector{2, Real})
    @test ExponentialWeightFunction(1.0, 0.25f0) isa ExponentialWeightFunction{Float64}   # mixed types promoted
    @test ExponentialWeightFunction(1, 2) isa ExponentialWeightFunction{Float64} && InverseWeightFunction(2)(1.0) ≈ 1   # integers: Float64
    @test InverseWeightFunction(0.5) isa InverseWeightFunction{Float64} && InverseWeightFunction(0.5f0) isa InverseWeightFunction{Float32}
    # `alpha` had no effect on the inverse kernel: the old two-argument forms are deprecated, forward to the one-argument
    # form (same float type as before) and give the same weights bit for bit
    @test (@test_deprecated InverseWeightFunction(1, 0.5)) === InverseWeightFunction(0.5)
    @test (@test_deprecated InverseWeightFunction(1.0, 0.25f0)) === InverseWeightFunction(0.25)
    @test (@test_deprecated InverseWeightFunction{Float32}(3, 0.5)) === InverseWeightFunction(0.5f0)
    for T in (Float32, Float64), d in (0, 1e-13, 1e-6, 0.01, 0.3, 1, 7.5)
        @test InverseWeightFunction(T(0.5))(d) === one(T) / (T(d) + T(1e-12))
    end
    # the builder: `:inverse` needs no `:alpha`; an `:alpha` (saved configurations) is ignored with a warning
    for T in (Float32, Float64)
        ctx() = Dict{Symbol, Any}(:T => T, :max_dx => T(0.1))
        @test build_weights(Dict(:name => :inverse, :range => 2.5), ctx()) === InverseWeightFunction(T(2.5) * T(0.1))
        c = ctx()
        @test (@test_logs (:warn, r":alpha` has no effect") build_weights(Dict(:name => :inverse, :range => 2.5, :alpha => 3.0), c)) ===
              InverseWeightFunction(T(2.5) * T(0.1))
        @test c[:interp_range] === T(2.5) * T(0.1)
    end

    @test param2xvec(-1.5) == SVector(-1.5)
    @test param2xvec((0.0, 1.0)) isa SVector{2, Float64}
    @test param2xvec([2.0, 3.0]) isa SVector{2, Float64}
    @test param2xvec(SVector(4.0, 5.0)) isa SVector{2, Float64}

    @test param2fvec(2.5)[1][1] == 2.5
    @test param2fvec(([1.0, 2.0], [3.0, 4.0]))[2] == SVector(3.0, 4.0)
    @test param2fvec([[5.0], [6.0], [7.0]])[3][1] == 7.0
    @test length(param2fvec(((1.0, 2.0), (3.0, 4.0)))) == 2
    @test length(param2fvec([8.0, 9.0])[1]) == 2

    @test param2svec((1.5, 2.5))[2][1] == 2.5
    @test param2svec(3.14)[1][1] == 3.14
    @test param2svec(param2fvec(2.5)) == param2fvec(2.5)

    @test param2vel(2.5)[1][1, 1] == 2.5
    @test param2vel((1.0, 2.0)) isa SVector{2, SMatrix{1, 1, Float64, 1}}
    @test param2vel(((1.0, 2.0), (3.0, 4.0)))[2] == SMatrix{2, 2}(3.0, 0.0, 0.0, 4.0)

    @test math_max(10.0, 5.0) == 10.0 && math_min(10.0, 5.0) == 5.0
    @test math_max(-2.0, 3.0) == 3.0  && math_min(-2.0, 3.0) == -2.0
    @test math_max([1.0, 5.0], [2.0, 4.0]) == [2.0, 5.0]
    @test math_min([1.0, 5.0], [2.0, 4.0]) == [1.0, 4.0]
    # Exact for infinite arguments and wide magnitudes (the former 0.5 (a + b ± |a - b|) gave NaN, 0, Inf, ...)
    @test math_min(1.0, Inf) == 1.0 && math_max(-Inf, 1.0) == 1.0 && math_max(1.0, Inf) == Inf
    @test math_min(1.0, 1e-17) == 1e-17 && math_min(1e20, 1.0) == 1.0 && math_max(-1e20, -1.0) == -1.0
    @test math_min(1.0f0, 1.0f8) == 1.0f0 && math_min(1f3, 1f-3) == 1f-3 && math_max(3.0f38, 3.0f38) == 3.0f38
    @test math_min(0.1, 0.3) == 0.1 && math_max(0.1, 0.3) == 0.3
    @test isnan(math_min(NaN, 1.0)) && isnan(math_max(1.0, NaN))
    @test math_min(SVector(1.0, 1f8), SVector(1e-17, 1.0)) == SVector(1e-17, 1.0)
    # ... so the limiters do not switch off at a large ratio r (unlimited: φ = 1, superbee 2)
    for (T, r) in ((Float64, 1e17), (Float32, 1.0f8))
        @test HyperCloudCore.limiter_phi(BarthJespersenLimiter(:hard), r) == one(T)
        @test HyperCloudCore.limiter_phi(MinmodLimiter(:hard), r) == one(T)
        @test HyperCloudCore.limiter_phi(SuperbeeLimiter(:hard), r) == T(2)
    end
    # a tiny increment inside wide bounds is not limited (Float32: φ was 0)
    @test HyperCloudCore._side_phi(BarthJespersenLimiter(:hard), 1f0, 1f-8, 0f0, 1f0) == 1f0
    # Venkatakrishnan: r² overflowed Float32 from r ≈ 1.8e19 (NaN); the same values as the textbook form otherwise
    vk(r) = HyperCloudCore.limiter_phi(VenkatakrishnanLimiter(:hard), r)
    @test all(r -> isapprox(vk(r), (r^2 + 2r) / (r^2 + r + 2); rtol = 4eps()), (0.0, 1e-3, 0.5, 1.0, 1.5, 7.0, 1e3, 1e7))
    @test vk(-2.0) == 0 && vk(1f20) ≈ 1f0 && vk(Inf32) == 1f0 && vk(1f20) ≈ Float32(vk(1e20))
    # The limiter skips increments at round-off level relative to the state and the bound.
    @test !isnan(HyperCloudCore._side_phi(VenkatakrishnanLimiter(:hard), 1f0, 1f-11, 0f0, 1f9))
    # the 1-D limiters are rejected when a scheme of another dimension is built (it used to fail inside the kernel)
    @test_throws ArgumentError MUSCL(Float64, 2, 1, 2, MinmodLimiter(:hard), RusanovFlux())
    @test_throws ArgumentError MUSCL(Float64, 3, 1, 2, SuperbeeLimiter(), RusanovFlux())
    @test MUSCL(Float64, 1, 1, 2, SuperbeeLimiter(), RusanovFlux()) isa MUSCL
    @test HyperCloudCore._side_phi(BarthJespersenLimiter(:hard), 1.0, 1e-14, 1e-13, 1e-13) == 0.0  # local maximum of a small field
end

@testset "Grid capacity management" begin
    pg = make_pg_1d(20)
    N0 = length(pg.rhos)
    req = N0 + 50
    cap = ceil(Int, req * 1.25)
    HyperCloudCore.ensure_capacity!(pg, req)

    for v in (pg.rhos,
              pg.core.positions, pg.core.is_boundary, pg.core.volumes, pg.core.tags, pg.core.particle_orders,
              pg.core.normals, pg.core.wall_distances,
              pg.shared.rho_buffer, pg.shared.pos_buffer, pg.shared.float_buffer, pg.shared.bit_buffer, pg.shared.int_buffer,
              pg.reorder.permutation,
              pg.bins.cell_particles, pg.bins.bin_of)
        @test length(v) == cap
    end

    nb0 = length(pg.neighbor.indices)
    HyperCloudCore.ensure_capacity!(pg.neighbor, nb0 + 100)
    nb_cap = ceil(Int, (nb0 + 100) * 1.25)
    @test length(pg.neighbor.indices) == nb_cap == length(pg.neighbor.weights) == length(pg.neighbor.distances)

    HyperCloudCore.ensure_capacity!(pg, req - 10)        # never shrinks
    @test length(pg.rhos) == cap
end

@testset "Grid construction" begin
    @testset "Mixed periodicity keeps ghost layers on the non-periodic axes" begin
        geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = (true, false))
        pg = ParticleGrid(geom, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.3), 1)
        @test pg.meta.N_ghost > 0
        @test pg.domain.canvas_mins[1] == 0.0 && pg.domain.canvas_maxs[1] == 1.0        # periodic axis: no band
        @test pg.domain.canvas_mins[2] < 0.0 && pg.domain.canvas_maxs[2] > 1.0          # ghost band in y
        @test any(i -> pg.core.is_boundary[i] && pg.core.positions[i][2] < 0, 1:pg.meta.N)
        @test count(i -> pg.core.positions[i][1] ≈ 1.0, 1:pg.meta.N) == 0               # no duplicated seam
    end

    @testset "Wall lattice points are interior on both sides" begin
        # canvas_mins + (I - 1) dx missed `maxs` by an ulp for many spacings: the right wall point became a ghost
        for T in (Float64, Float32), (lo, hi, Ns) in ((-1, 1, 20), (-1, 1, 22), (-1, 1, 25), (-1, 1, 30), (-1, 1, 46), (0, 0.7, 10))
            dx   = (T(hi) - T(lo)) / Ns
            pg   = ParticleGrid(get_rectangular_domain(T, (lo,), (hi,)), (dx,), ExponentialWeightFunction(one(T), T(2.5) * dx), 1)
            xs   = sort([pg.core.positions[i][1] for i in 1:pg.meta.N if !pg.core.is_boundary[i]])
            @test length(xs) == Ns + 1 && xs[1] == T(lo) && xs[end] == T(hi)
            ghosts = [pg.core.positions[i][1] for i in 1:pg.meta.N if pg.core.is_boundary[i]]
            @test count(<(T(lo)), ghosts) == count(>(T(hi)), ghosts)
        end
        # Float32 at fine resolutions: the round-off of the lattice coordinate grows with |x|/dx (lost from Ns ≈ 3900)
        for (lo, hi, Ns) in ((0, 1, 3900), (0, 1, 5900), (-1, 1, 3900), (-1, 1, 6500), (0, 1, 20000))
            dx   = (Float32(hi) - Float32(lo)) / Ns
            geom = get_rectangular_domain(Float32, (lo,), (hi,))
            cd   = HyperCloudCore.ComputationalDomain(geom, (dx,), 2.5f0)
            pos, isb, _, _, _ = HyperCloudCore.get_points(cd, geom; nominal_dx = (dx,), interp_range_factor = 2.5f0)
            xs   = [p[1] for (p, b) in zip(pos, isb) if !b]
            @test length(xs) == Ns + 1 && minimum(xs) == lo && maximum(xs) == hi
        end
        # Wall points are chosen by index: far from the origin in Float32 a distance tolerance grew to almost dx
        # and could put the wall point's neighbour on the wall as well (old code: 5003 and 10003 interior points, a
        # duplicated wall point). A wall at -1 in Float32 has its canvas minimum in the next binade: the index
        # tolerance needs that rounding (a fixed share of dx left the wall without a point).
        for (lo, hi, Ns) in ((61.6f0, 61.6f0 + 0.24f0, 5000), (-54.181f0, -54.181f0 + 0.39f0, 10_000), (-1f0, -0.7f0, 100_000))
            dx   = (Float32(hi) - Float32(lo)) / Ns
            geom = get_rectangular_domain(Float32, (lo,), (hi,))
            cd   = HyperCloudCore.ComputationalDomain(geom, (dx,), 2.5f0)
            pos, isb, _, _, _ = HyperCloudCore.get_points(cd, geom; nominal_dx = (dx,), interp_range_factor = 2.5f0)
            xs   = sort([p[1] for (p, b) in zip(pos, isb) if !b])
            @test length(xs) == Ns + 1 && xs[1] == lo && xs[end] == hi
            @test minimum(diff(xs)) > dx / 2                        # no duplicated wall point
        end
        # A wall between two lattice points (extent not a multiple of dx) is not given a lattice index, also within
        # 1 % of a multiple (only round-off is): the interior points stay on the lattice, except the one point less
        # than dx/2 outside the wall, which is snapped onto it (no ghost sits close to the wall; for dx = 0.3 the last
        # point is 0.2 outside, more than dx/2, and stays a ghost)
        for dxv in (0.3, 1 / 30.009, 1 / 29.991)
            geom = get_rectangular_domain(Float64, (0.0,), (1.0,))
            cd   = HyperCloudCore.ComputationalDomain(geom, (dxv,), 2.5)
            pos, isb, _, _, _ = HyperCloudCore.get_points(cd, geom; nominal_dx = (dxv,), interp_range_factor = 2.5)
            xs   = sort([p[1] for (p, b) in zip(pos, isb) if !b])
            on_lattice = filter(x -> x < 1, xs)
            @test xs[1] == 0 && maximum(abs.(on_lattice ./ dxv .- round.(on_lattice ./ dxv))) < 1e-12
            snapped = ceil(1 / dxv) * dxv - 1 < dxv / 2
            @test (xs[end] == 1) == snapped && minimum(diff(xs)) >= dxv / 2 - 1e-12
            @test all(p -> p[1] >= 0 || p[1] <= -dxv / 2 + 1e-12, pos) && all(p -> p[1] <= 1 || p[1] >= 1 + dxv / 2 - 1e-12, pos)
        end
        dx = 2 / 30                                                   # 2-D: no wall row or column lost
        pg = ParticleGrid(get_rectangular_domain(Float64, (-1.0, -1.0), (1.0, 1.0)), (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 1)
        @test pg.meta.N_interior == 31^2
    end

    @testset "Interior particles without a linear fit are reported" begin
        # 1-D, R = 1.2 dx with 20 % jitter: some particles have a single neighbour (frozen by Central/Upwind)
        geom = get_rectangular_domain(Float64, (0.0,), (1.0,); is_periodic = true)
        @test_logs (:warn, r"fewer than 2 neighbours") match_mode = :any ParticleGrid(geom, (0.025,),
            ExponentialWeightFunction(1.0, 1.2 * 0.025), 1; randomness = (0.2 * 0.025,), rng = MersenneTwister(3))
        @test_logs ParticleGrid(geom, (0.025,), ExponentialWeightFunction(1.0, 2.5 * 0.025), 1)    # normal radius: quiet
    end

    @testset "Anisotropic spacing: the ghost band is R thick on every axis" begin
        # Every axis used to get ceil(R / max dx) layers: on the finer axis the band was thinner than R (it reached
        # y = -0.03 for R = 0.05 with dx = (0.02, 0.01)), and wall particles there had truncated stencils.
        geom = get_rectangular_domain(Float64, (0.0, 0.0), (2.0, 1.0))
        for dx in ((0.02, 0.01), (0.1, 0.05))
            R  = 2.5 * maximum(dx)
            pg = ParticleGrid(geom, dx, ExponentialWeightFunction(1.0, R), 1)
            ghosts = [pg.core.positions[i] for i in 1:pg.meta.N if pg.core.is_boundary[i]]
            @test minimum(p -> p[2], ghosts) <= -R + 1e-12 && minimum(p -> p[1], ghosts) <= -R + 1e-12
            pos = pg.core.positions
            near(x) = argmin(i -> pg.core.is_boundary[i] ? Inf : sum(abs2, pos[i] - Space{2, Float64}(x)), 1:pg.meta.N)
            dx == (0.1, 0.05) && @test length(pg.neighbor.ranges[near((1.0, 0.0))]) == length(pg.neighbor.ranges[near((1.0, 0.5))])
        end
        # isotropic grids keep their layers
        pg = ParticleGrid(get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0)), (0.1, 0.1), ExponentialWeightFunction(1.0, 0.3), 1)
        @test pg.domain.canvas_mins ≈ Space{2, Float64}(-0.3, -0.3)
        # Complete stencils at every wall and corner, 2-D and 3-D: each interior particle of an unjittered lattice sees
        # the bulk count (R = 2.37 max dx avoids distance ties)
        function lattice_count(dx, R)
            K = ntuple(d -> floor(Int, R / dx[d]) + 1, length(dx))
            return count(I -> !all(==(0), Tuple(I)) && sum(abs2, ntuple(d -> I[d] * dx[d], length(dx))) <= R^2,
                         CartesianIndices(ntuple(d -> -K[d]:K[d], length(dx))))
        end
        for (mins, maxs, dx) in (((0.0, 0.0), (2.0, 1.0), (0.1, 0.05)), ((0.0, 0.0, 0.0), (1.0, 0.5, 0.5), (0.1, 0.05, 0.025)))
            R  = 2.37 * maximum(dx)
            pg = ParticleGrid(get_rectangular_domain(Float64, mins, maxs), dx, ExponentialWeightFunction(1.0, R), 1)
            nref = lattice_count(dx, R)
            @test all(i -> pg.core.is_boundary[i] || length(pg.neighbor.ranges[i]) == nref, 1:pg.meta.N)
        end
        # Float32: the layer count of the finer axis is ⌈R/dx_d⌉ = 6, not one more from round-off (the guard was a
        # Float64 factor that cannot pull a Float32 product back: 7 layers here). The spacings are given in Float64, so
        # their Float32 ratio is inexact.
        cd = HyperCloudCore.ComputationalDomain(get_rectangular_domain(Float32, (0.0, 0.0), (1.0, 1.0)), (1 / 53, 1 / 159), 2.0)
        @test round(Int, -cd.canvas_mins[2] * 159) == 6 && round(Int, -cd.canvas_mins[1] * 53) == 2
    end

    @testset "Boundary tags: periodic edges ignored, bc_map mismatches warned" begin
        bc   = Dict{Int, AbstractBoundaryCondition}(3 => OutflowBC(), 4 => OutflowBC())
        geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = (true, false), bc_map = bc)
        pg   = @test_logs ParticleGrid(geom, (0.05, 0.05), ExponentialWeightFunction(1.0, 0.125), 1)   # no warning
        ghosts = [i for i in 1:pg.meta.N if pg.core.is_boundary[i]]
        @test !isempty(ghosts)
        @test all(i -> pg.core.tags[i] == (pg.core.positions[i][2] < 0 ? 3 : 4), ghosts)   # 29 of 120 were 1 or 2
        # 1-D: the left wall carries tag 1, the right wall 2 (both carried 1 up to 0.7.9, so a tag-2 entry, e.g. an
        # outflow at the right end of a Sod tube, was dead); a map with only tag 1 leaves the right wall uncovered
        bc1 = Dict{Int, AbstractBoundaryCondition}(1 => FixedDirichlet(), 2 => OutflowBC())
        geom1 = get_rectangular_domain(Float64, (0.0,), (1.0,); bc_map = bc1)
        pg1 = @test_logs ParticleGrid(geom1, (0.1,), ExponentialWeightFunction(1.0, 0.25), 1)
        @test all(i -> !pg1.core.is_boundary[i] || pg1.core.tags[i] == (pg1.core.positions[i][1] < 0.5 ? 1 : 2), 1:pg1.meta.N)
        geom1b = get_rectangular_domain(Float64, (0.0,), (1.0,); bc_map = Dict{Int, AbstractBoundaryCondition}(1 => OutflowBC()))
        @test_logs (:warn, r"tag\(s\) \[2\] have no condition") ParticleGrid(geom1b, (0.1,), ExponentialWeightFunction(1.0, 0.25), 1)
        @test_logs ParticleGrid(geom1b, (0.1,), ExponentialWeightFunction(1.0, 0.25), 1)       # once per session
        # 3-D: faces 1/2 (x), 3/4 (y), 5/6 (z): the face a ghost is outside of, at edges and corners the one it is
        # farthest outside of (lower tag on ties); periodic z: no 5, 6
        for per in (false, (false, false, true))
            g3  = get_rectangular_domain(Float64, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0); is_periodic = per)
            pg3 = ParticleGrid(g3, (0.125, 0.125, 0.125), ExponentialWeightFunction(1.0, 0.3), 1)
            function face(x)
                best, bo = 0, 0.0
                for d in 1:3
                    per isa Tuple && per[d] && continue
                    -x[d] > bo && (best = 2d - 1; bo = -x[d])
                    x[d] - 1 > bo && (best = 2d; bo = x[d] - 1)
                end
                return best
            end
            gh = [i for i in 1:pg3.meta.N if pg3.core.is_boundary[i]]
            @test all(i -> pg3.core.tags[i] == face(pg3.core.positions[i]), gh)
            @test sort(unique(pg3.core.tags[gh])) == (per === false ? collect(1:6) : collect(1:4))
        end
        # 2-D: a ghost outside only the right wall gets tag 2 also next to the bottom plane (the nearest-plane rule
        # gave it 3: 66 of 276 ghosts of this grid had another wall's tag)
        g2  = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0))
        pg2 = ParticleGrid(g2, (0.05, 0.05), ExponentialWeightFunction(1.0, 0.125), 1)
        gh2 = [i for i in 1:pg2.meta.N if pg2.core.is_boundary[i]]
        outside(x) = (x[1] < 0, x[1] > 1, x[2] < 0, x[2] > 1)
        single = filter(i -> count(outside(pg2.core.positions[i])) == 1, gh2)
        @test !isempty(single) && all(i -> pg2.core.tags[i] == findfirst(outside(pg2.core.positions[i])), single)
        @test any(i -> pg2.core.positions[i][1] > 1 && pg2.core.positions[i][2] < 0.1, single)   # right wall, near the bottom
        # 2-D box with only the left/right walls mapped: the bottom/top particles keep their state
        geom2 = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0);
                                       bc_map = Dict{Int, AbstractBoundaryCondition}(1 => OutflowBC(), 2 => OutflowBC()))
        @test_logs (:warn, r"tag\(s\) \[3, 4\] have no condition") ParticleGrid(geom2, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
    end

    @testset "Reordering after buffer growth" begin
        # permute! needed buffers of length N: after any growth (adaptivity) it threw a BoundsError
        geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
        pg   = ParticleGrid(geom, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
        N    = pg.meta.N
        pos0 = pg.core.positions[1:N]                         # the reordered layout of the constructor
        f(x) = State{1, Float64}(x[1] + 10x[2])
        HyperCloudCore.ensure_capacity!(pg, N + 5)
        perm = shuffle(MersenneTwister(1), 1:N)
        # every per-particle array must follow its particle: tags carry the original index, the others a function of it
        for i in 1:N
            k = perm[i]
            pg.core.positions[i] = pos0[k]; pg.rhos[i] = f(pos0[k]); pg.core.tags[i] = k
            pg.core.volumes[i] = k / N; pg.core.particle_orders[i] = k; pg.core.is_boundary[i] = isodd(k)
            pg.core.wall_distances[i] = 2k
        end
        v0 = pg.meta.geometry_version
        pg.reorder(pg)
        @test pg.core.positions[1:N] == pos0
        @test all(i -> pg.rhos[i] == f(pg.core.positions[i]) && pos0[pg.core.tags[i]] == pg.core.positions[i], 1:N)
        @test all(i -> (k = pg.core.tags[i]; pg.core.volumes[i] == k / N && pg.core.particle_orders[i] == k &&
                       pg.core.is_boundary[i] == isodd(k) && pg.core.wall_distances[i] == 2k), 1:N)
        fill!(view(pg.core.is_boundary, 1:N), false)
        @test pg.meta.geometry_version > v0
        fill!(view(pg.core.tags, 1:N), 0)
        pg.neighbor(pg)
        @test all(i -> length(pg.neighbor.ranges[i]) > 0, 1:N)
    end

    @testset "Jittered periodic grids have no boundary particles at the seam" begin
        for D in (1, 2), seed in 1:3
            geom = get_rectangular_domain(Float64, ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D); is_periodic = true)
            pg = ParticleGrid(geom, ntuple(_ -> 0.05, D), ExponentialWeightFunction(1.0, 0.125), 1;
                              randomness = ntuple(_ -> 0.01, D), rng = MersenneTwister(seed))
            N = pg.meta.N
            @test N == 20^D && pg.meta.N_ghost == 0
            @test !any(view(pg.core.is_boundary, 1:N))
            @test all(i -> all(0 .<= pg.core.positions[i] .< 1), 1:N)
        end
    end

    @testset "Cell-list bins of non-finite and far positions (a blown-up Lagrangian run)" begin
        gb = HyperCloudCore.get_flat_bin_index
        mins, h = Space{2, Float64}(-1.0, 0.0), Space{2, Float64}(0.25, 0.5)
        dims = (8, 3)
        old(p) = clamp(floor(Int, (p[1] - mins[1]) / h[1]) + 1, 1, dims[1]) + (clamp(floor(Int, (p[2] - mins[2]) / h[2]) + 1, 1, dims[2]) - 1) * dims[1]
        rng = MersenneTwister(3)
        pts = [Space{2, Float64}(4 * rand(rng) - 2.5, 3 * rand(rng) - 1) for _ in 1:2000]
        @test all(p -> gb(p, mins, h, dims) == old(p), pts)                          # the bins of finite positions as before
        for p in (Space{2, Float64}(NaN, 0.3), Space{2, Float64}(0.1, Inf), Space{2, Float64}(-Inf, NaN), Space{2, Float64}(1e300, -1e300))
            @test 1 <= gb(p, mins, h, dims) <= prod(dims)                              # (threw InexactError from floor(Int, NaN))
        end
        @test 1 <= gb(Space{3, Float64}(NaN, 2.0, -1e300), Space{3, Float64}(0, 0, 0), Space{3, Float64}(1, 1, 1), (2, 3, 4)) <= 24
        pg = ParticleGrid(get_rectangular_domain(Float64, (0.0,), (1.0,); is_periodic = true), (0.05,),
                          ExponentialWeightFunction(1.0, 0.125), 1)
        pg.neighbor(pg)
        @test HyperCloudCore._collect_near!(pg, Space{1, Float64}(NaN), 0.01, Int[], Space{1, Float64}[]) == 0
        pg.core.positions[3] = Space{1, Float64}(NaN)                                  # a search with a non-finite particle runs
        pg.neighbor(pg)
        @test pg.meta.N == 20
        # ... and so does the reordering (the Morton keys threw InexactError from UInt32(NaN)); the particles stay a permutation
        for D in (2, 3)
            pgr = ParticleGrid(get_rectangular_domain(Float64, ntuple(_ -> 0.0, D), ntuple(_ -> 1.0, D)), ntuple(_ -> 0.25, D),
                               ExponentialWeightFunction(1.0, 0.6), 1)
            N = pgr.meta.N
            pgr.core.positions[3] = Space{D, Float64}(ntuple(d -> d == 1 ? NaN : 0.5, D))
            pgr.core.positions[7] = Space{D, Float64}(ntuple(d -> isodd(d) ? Inf : -Inf, D))
            for i in 1:N; pgr.core.tags[i] = i; end
            pgr.reorder(pgr)
            @test sort(pgr.core.tags[1:N]) == 1:N
            @test count(i -> any(isnan, pgr.core.positions[i]), 1:N) == 1
        end
    end

    @testset "Small periodic domains do not duplicate neighbours" begin
        geom = get_rectangular_domain(Float64, (0.0,), (1.0,); is_periodic = true)
        # a period below 2R lists only the nearest image (one-sided stencils): refused, naming axis, period and 2R
        err = try; ParticleGrid(geom, (0.1,), ExponentialWeightFunction(1.0, 0.6), 1); nothing; catch e; e; end
        @test err isa ArgumentError
        @test occursin("periodic axis 1", err.msg) && occursin("period 1.0", err.msg) && occursin("2R = 1.2", err.msg)
        @test occursin("Widen the domain", err.msg)
        @test_throws ArgumentError ParticleGrid(geom, (0.1,), ExponentialWeightFunction(1.0, 0.6), 1)                     # every time
        # only the short periodic axis counts: a short wall-bounded axis and a long periodic one are fine, the axis is named
        geom2 = get_rectangular_domain(Float64, (0.0, 0.0), (2.0, 0.5); is_periodic = (true, true))
        @test_throws r"periodic axis 2 " ParticleGrid(geom2, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.3), 1)
        geom3 = get_rectangular_domain(Float64, (0.0, 0.0), (2.0, 0.5); is_periodic = (true, false))
        @test ParticleGrid(geom3, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.3), 1) isa ParticleGrid
        for R in (0.45, 0.5)                                   # two coarse bins along the axis; 2R = L is allowed
            pg = ParticleGrid(geom, (0.1,), ExponentialWeightFunction(1.0, R), 1)
            nb = pg.neighbor
            @test pg.bins.coarse_dims[1] <= 2
            @test all(i -> allunique(view(nb.indices, nb.ranges[i])), 1:pg.meta.N)
            @test all(i -> !(i in view(nb.indices, nb.ranges[i])), 1:pg.meta.N)
            @test all(i -> length(nb.ranges[i]) == count(j -> j != i && (dd = pg.core.positions[j][1] - pg.core.positions[i][1]; abs(dd - round(dd)) <= R + 1e-12), 1:pg.meta.N), 1:pg.meta.N)
        end
    end

    @testset "Periodic lengths that are not a multiple of the spacing are warned" begin
        # L = 1, dx = 0.3: three points at 0, 0.3, 0.6 and a gap of 0.4 across the seam
        geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = (true, false))
        pg = @test_logs (:warn, r"not a multiple of the spacing 0\.3.*gap of 0\.4.*0\.333") match_mode = :any ParticleGrid(
            geom, (0.3, 0.25), ExponentialWeightFunction(1.0, 0.45), 1)
        @test sort(unique(round.(first.(pg.core.positions[1:pg.meta.N]); digits = 12))) == [0.0, 0.3, 0.6]   # (unchanged)
        @test_logs ParticleGrid(geom, (0.3, 0.25), ExponentialWeightFunction(1.0, 0.45), 1)                       # once
        @test_logs ParticleGrid(geom, (0.25, 0.3), ExponentialWeightFunction(1.0, 0.45), 1)       # a commensurate axis, or a wall: quiet
    end

    @testset "A domain without a shape: the tag function must agree with is_interior" begin
        BCD = Dict{Int, AbstractBoundaryCondition}
        inside(x) = all(0 .<= x .<= 1)
        good = GeometricDomain(Val(:rectangular), SVector(0.0, 0.0), SVector(1.0, 1.0), SVector(false, false), inside,
                               x -> inside(x) ? 0 : 1, BCD())
        pg = ParticleGrid(good, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
        @test pg.meta.N_interior == 121
        # a tag 0 at the ghost-band corner made those outside points interior (6 of them)
        corner = GeometricDomain(Val(:rectangular), SVector(0.0, 0.0), SVector(1.0, 1.0), SVector(false, false), inside,
                                 x -> (x[1] < 0 && x[2] < 0) || inside(x) ? 0 : 1, BCD())
        @test_throws ArgumentError ParticleGrid(corner, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
        # a boundary tag at interior points (the wall rows) is inconsistent as well
        rows = GeometricDomain(Val(:rectangular), SVector(0.0, 0.0), SVector(1.0, 1.0), SVector(false, false), inside,
                               x -> all(0 .< x .< 1) ? 0 : 1, BCD())
        @test_throws ArgumentError ParticleGrid(rows, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
    end

    @testset "Adaptivity and sweep refuse invalid input" begin
        @test_throws ArgumentError ParticleAdaptivity(; samples_per_dx = 0)                   # (a BoundsError later)
        @test_throws ArgumentError ParticleAdaptivity(; min_gap = -0.1)
        @test_throws ArgumentError ParticleAdaptivity(; min_gap = 1.0)
        @test_throws ArgumentError ParticleAdaptivity(; max_gap = 0.9)
        @test_throws ArgumentError ParticleAdaptivity(; clearance = -0.5)
        @test_throws ArgumentError ParticleAdaptivity(; max_events = 0)
        @test_throws ArgumentError ParticleAdaptivity(; max_rounds = 0)
        @test ParticleAdaptivity(Float32; min_gap = 0, clearance = 0).min_gap === 0f0
        pg32 = ParticleGrid(get_rectangular_domain(Float32, (0f0,), (1f0,); is_periodic = true), (0.05f0,),
                            ExponentialWeightFunction(1f0, 0.125f0), 1)
        # rules for another float type: a clear error (a bare MethodError before)
        @test_throws ArgumentError adapt_particles!(pg32, ParticleAdaptivity(), 1)
        @test_throws MethodError adapt_particles!(pg32, ParticleAdaptivity(Float32), 1.5)
        @test_throws ArgumentError sweep_boundaries!(pg32, 0.1f0, 1; samples_per_dx = 0)
        @test_throws ArgumentError sweep_boundaries!(pg32, 0.1f0, 1; clearance = -0.25)
        @test_throws ArgumentError sweep_boundaries!(pg32, 0.1f0, 1; min_gap = 0)
        @test sweep_boundaries!(pg32, 0.1f0, 1).inserted == 0                              # no moving pieces: nothing to do
        @test (@test_deprecated sweep_boundaries!(pg32, 0f0, 0.1f0, 1)).inserted == 0         # the old form forwards
    end

    @testset "Narrow ghost band equals the brute-force selection" begin
        geom = get_spherical_domain(Float64, (0.0, 0.0), 1.0)
        dx   = 2 / 40
        pg   = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 1)
        cd   = pg.domain
        Ns   = ntuple(d -> round(Int, (cd.canvas_maxs[d] - cd.canvas_mins[d]) / dx) + 1, 2)
        pts  = [Space{2, Float64}(cd.canvas_mins[1] + (I[1] - 1) * dx, cd.canvas_mins[2] + (I[2] - 1) * dx) for I in CartesianIndices(Ns)]
        inner, outer = filter(geom.is_interior, pts), filter(!geom.is_interior, pts)
        # points less than dx/2 outside the circle are snapped onto it (interior)
        near  = filter(g -> norm(g) - 1 < dx / 2, outer)
        inner = vcat(inner, [g / norm(g) for g in near])
        outer = filter(g -> norm(g) - 1 >= dx / 2, outer)
        cutoff_sq = (2.5dx + dx)^2
        expected = count(g -> any(p -> sum(abs2, g - p) <= cutoff_sq, inner), outer)
        @test pg.meta.N_interior == length(inner)
        @test pg.meta.N_ghost == expected
        @test all(i -> !pg.core.is_boundary[i] || any(j -> !pg.core.is_boundary[j] &&
                  sum(abs2, pg.core.positions[i] - pg.core.positions[j]) <= cutoff_sq, 1:pg.meta.N), 1:pg.meta.N)
    end
end

@testset "MLS divergence" begin
    @testset "Exact for a linear flux with one solve for all components" begin
        geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
        dx = 1 / 20
        pg = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 2)
        nb = pg.neighbor
        df_flux = Vector{Flux{2, 2, Float64}}(undef, length(nb.indices))
        scratch = Vector{State{2, Float64}}(undef, length(nb.indices))
        for i in (1, pg.meta.N ÷ 2)
            sl = nb.ranges[i]
            for k in sl
                d = nb.distances[k]
                df_flux[k] = Flux{2, 2, Float64}((State{2, Float64}(1.5d[1], -0.5d[1] + 2d[2]),
                                                  State{2, Float64}(2.0d[2], 3.0d[2] - d[1])))
            end
            for order in 1:3
                div = HyperCloudCore.Interpolator{2, order, 1}()(sl, nb.distances, nb.weights, df_flux, scratch; scale = pg.meta.dx)
                @test isapprox(div, State{2, Float64}(3.5, 2.5); atol = 1e-8)
            end
        end
    end

    @testset "1-D limiters refuse multi-dimensional grids" begin
        geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
        pg = ParticleGrid(geom, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
        g = zero(SVector{2, State{1, Float64}})
        @test_throws ErrorException HyperCloudCore._limit_slopes(MinmodLimiter(:hard), g, 1:0, State{1, Float64}(0.0),
                                                                 State{1, Float64}[], pg, pg.neighbor.distances, Val(1))
    end
end

@testset "Cached MLS moment matrices" begin
    geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
    dx = 1 / 24
    pg = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 2; randomness = (0.2dx, 0.2dx), rng = MersenneTwister(3))
    nb = pg.neighbor
    N = pg.meta.N
    df = [State{2, Float64}(sin(3k), cos(k)) for k in 1:length(nb.indices)]
    df_flux = [Flux{2, 2, Float64}((State{2, Float64}(sin(k), k / 10), State{2, Float64}(cos(2k), -k / 7))) for k in 1:length(nb.indices)]
    scratch = similar(df)

    @testset "Divergence fit: weights sum to zero, odd-order degree, regularisation" begin
        # The divergence fit has a constant term, so a constant flux difference has zero divergence on any
        # stencil (the Taylor fit through the particle does not have this property on irregular stencils).
        const_flux = fill(Flux{2, 2, Float64}((State{2, Float64}(1.0, -2.0), State{2, Float64}(0.5, 3.0))), length(nb.indices))
        for q in 1:3, i in (1, N ÷ 2, N)
            d = HyperCloudCore.Interpolator{2, q, 1}()(nb.ranges[i], nb.distances, nb.weights, const_flux, scratch; scale = pg.meta.dx)
            @test maximum(abs, d) < 1e-9
        end
        # Even fit degrees lose an order on symmetric stencils: odd orders fit the divergence one degree up,
        # if the stencil has 1.5× as many neighbours as unknowns (in 3-D only up to degree 3)
        @test HyperCloudCore._div_idx(Val(2), 1) == 2 && HyperCloudCore._div_idx(Val(2), 2) == 2
        @test HyperCloudCore._div_idx(Val(2), 3) == 4 && HyperCloudCore._div_idx(Val(2), 4) == 4
        @test HyperCloudCore._div_idx(Val(2), 5) == 6 && HyperCloudCore._div_idx(Val(3), 5) == 5
        @test HyperCloudCore._divergence_index(Val(0), Val(1), 3, 4) == 3     # 1-D, 4 neighbours: no bump
        @test HyperCloudCore._divergence_index(Val(0), Val(1), 3, 6) == 4
        @test HyperCloudCore._divergence_index(Val(3), Val(1), 1, 6) == 4     # a fixed MLS order ignores the particle order
        @test HyperCloudCore._divergence_index(Val(0), Val(1), 4, 3) == 3     # too few neighbours for degree 3
        @test HyperCloudCore._mls_reg(Float64) == sqrt(eps(Float64)) && HyperCloudCore._mls_reg(Float32) == sqrt(eps(Float32))
    end

    @testset "Conservation defect diagnostic" begin
        lat = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 2)      # lattice, no jitter
        for order in (2, 3)
            m = MUSCL(Float64, 2, 2, order, NoLimiter(), RusanovFlux())
            fill!(view(lat.core.particle_orders, 1:lat.meta.N), order)
            r = HyperCloudCore.conservation_defect(m, lat)
            @test r.onesided.pairs == 0 && r.mixed.pairs == 0 && r.equal.pairs > 0 && r.total.pairs == r.equal.pairs
            @test r.total.rel < 1e-10 && maximum(r.particle) < 1e-10          # symmetric stencils: antisymmetric weights
            @test all(i -> r.degree[i] == HyperCloudCore._divergence_index(Val(0), Val(2), order, length(lat.neighbor.ranges[i])) - 1, 1:lat.meta.N)
        end
        m = MUSCL(Float64, 2, 2, 3, NoLimiter(), RusanovFlux())
        fill!(view(pg.core.particle_orders, 1:N), 3)
        r = HyperCloudCore.conservation_defect(m, pg)                        # jittered cloud: a finite pair term
        @test r.mixed.pairs == 0 && 0 < r.total.rel < 1 && length(r.particle) == N && all(x -> 0 <= x < 1, r.particle)
        pg.core.particle_orders[N ÷ 2] = 1                                   # one MOOD-style drop: mixed pairs of order one
        rm = HyperCloudCore.conservation_defect(m, pg)
        # a mixed pair does not cancel at all (its defect exceeds the face magnitude), an equal pair cancels partly
        @test rm.mixed.pairs == length(nb.ranges[N ÷ 2]) && rm.degree[N ÷ 2] == 1
        @test rm.mixed.rel > 1 > rm.equal.rel && rm.mixed.rel > 2 * rm.equal.rel
        fill!(view(pg.core.particle_orders, 1:N), 0)                         # as constructed
        # bounded lattice: interior–ghost slots are boundary fluxes (the ghosts carry no volume), counted apart;
        # the interior pairs of the lattice nearly cancel (measured 4.7e-3, 0.17 when the ghost slots counted)
        hb  = 0.05
        box = ParticleGrid(get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0)), (hb, hb), ExponentialWeightFunction(1.0, 2.5hb), 2)
        fill!(view(box.core.particle_orders, 1:box.meta.N), 3)
        rb  = HyperCloudCore.conservation_defect(m, box)
        @test rb.wall.pairs > 0 && rb.onesided.pairs == 0 && rb.total.rel < 1e-2
        @test all(i -> !box.core.is_boundary[i] || rb.particle[i] == 0, 1:box.meta.N)
        @test maximum(rb.particle[i] for i in 1:box.meta.N if all(x -> abs(x - 0.5) < 0.5 - 3hb, box.core.positions[i])) < 1e-10
    end

    @testset "Conditional regularisation of degenerate stencils" begin
        for T in (Float64, Float32)
            # Healthy stencil: the plain factorisation is used as it is (no Tikhonov term)
            dists = [Space{2, T}(T(0.37) * cos(k), T(0.37) * sin(k) + T(0.1) * k) for k in 1:12]
            wts   = [exp(-sum(abs2, d)) for d in dists]
            Ns = sum(w * (HyperCloudCore.build_basis(Val(2), d) * HyperCloudCore.build_basis(Val(2), d)') for (w, d) in zip(wts, dists))
            C, ok = HyperCloudCore._cholesky_moment(Ns)
            @test ok && C.factors == cholesky(Symmetric(Ns)).factors
            # Collinear neighbours (all on the x axis): the y-moments vanish, so the plain factorisation fails or
            # leaves round-off pivots; the retry gives a finite, damped fit whose x-derivative is still right
            xd = [Space{2, T}(T(0.3) * k, zero(T)) for k in -4:4 if k != 0]
            xw = ones(T, length(xd))
            Nx = sum(w * (HyperCloudCore.build_basis(Val(2), d) * HyperCloudCore.build_basis(Val(2), d)') for (w, d) in zip(xw, xd))
            @test !HyperCloudCore._pivots_ok(cholesky(Symmetric(Nx), check = false), Nx)
            @test HyperCloudCore._cholesky_moment(Nx)[2]
            f = [State{1, T}(2 * d[1] + d[1]^2) for d in xd]              # f = 2x + x²: ∂x f(0) = 2, ∂y f = 0
            g = HyperCloudCore.Interpolator{2, 2, 1}()(1:length(xd), xd, xw, f; scale = one(T))
            @test all(s -> all(isfinite, s), g)
            @test isapprox(g[1][1], 2; atol = 100 * sqrt(eps(T))) && abs(g[2][1]) < 100 * sqrt(eps(T))
        end
    end

    for (order, div_order) in ((3, 0), (4, 2), (2, 0))
        interp = MUSCL(Float64, 2, 2, order, NoLimiter(), RusanovFlux(); div_order = div_order)
        @test !HyperCloudCore.is_current(interp.grad_weights, pg)
        HyperCloudCore.prepare_geometry!(interp, pg)
        @test HyperCloudCore.is_current(interp.grad_weights, pg) && HyperCloudCore.is_current(interp.div_weights, pg)
        grad_deg = max(1, order - 1)
        div_idx  = HyperCloudCore._full_div_idx(Val(order), Val(div_order), Val(2))
        @test div_idx == Dict((3, 0) => 4, (4, 2) => 2, (2, 0) => 2)[(order, div_order)]   # odd orders: one degree up
        @test interp.div_weights !== interp.grad_weights                # the divergence fit has a constant term
        @test HyperCloudCore._has_intercept(interp.div_weights) && !HyperCloudCore._has_intercept(interp.grad_weights)
        for i in (1, N ÷ 3, N)
            sl = nb.ranges[i]
            interp.grad_weights.ok[i] || continue
            direct = HyperCloudCore.Interpolator{2, grad_deg, 1}()(sl, nb.distances, nb.weights, df; scale = dx)
            cached = HyperCloudCore.apply_weights(interp.grad_weights, i, sl, nb.distances, nb.weights, df)
            @test all(isapprox.(direct, cached; atol = 1e-9))
            direct_div = HyperCloudCore.compute_dynamic_divergence(interp.interpolators, div_idx, sl, nb.distances, nb.weights, df_flux, scratch, pg.meta.dx)
            cached_div = HyperCloudCore.apply_weights_divergence(interp.div_weights, i, sl, nb.distances, nb.weights, df_flux)
            @test isapprox(direct_div, cached_div; atol = 1e-9)
        end
        # A geometry change invalidates the cache; the next pass rebuilds it
        refresh_geometry!(pg)
        @test !HyperCloudCore.is_current(interp.grad_weights, pg)
        HyperCloudCore.prepare_geometry!(interp, pg)
        @test HyperCloudCore.is_current(interp.grad_weights, pg)
    end

    # The stepper produces the same solution with and without the cache. The wrapper hides the cache hook,
    # so every particle takes the direct solves.
    struct NoCacheMUSCL{I} <: DivergenceInterpolator; inner::I; end
    HyperCloudCore.update_size!(w::NoCacheMUSCL, N::Int) = update_size!(w.inner, N)
    HyperCloudCore.update_content!(w::NoCacheMUSCL, args...) = update_content!(w.inner, args...)
    (w::NoCacheMUSCL)(args...) = w.inner(args...)
    HyperCloudCore.scheme_order(w::NoCacheMUSCL) = scheme_order(w.inner)
    HyperCloudCore.divergence_degree(w::NoCacheMUSCL) = divergence_degree(w.inner)
    HyperCloudCore.order_reach(w::NoCacheMUSCL, s::MOODStrategy) = order_reach(w.inner, s)
    HyperCloudCore.cached_gradients(w::NoCacheMUSCL) = HyperCloudCore.cached_gradients(w.inner)

    N1 = 60; eq = make_advection_1d(); dt = 0.4 * (2 / N1)
    pg_a = set_ic!(make_pg_1d(N1), x -> exp(-x^2 / 0.02)); pg_b = set_ic!(make_pg_1d(N1), x -> exp(-x^2 / 0.02))
    m_a = MUSCL(Float64, 1, 1, 3, VenkatakrishnanLimiter(:hard), RusanovFlux())
    m_b = NoCacheMUSCL(MUSCL(Float64, 1, 1, 3, VenkatakrishnanLimiter(:hard), RusanovFlux()))
    ts_a = GeneralRKTimeStepper(eq, m_a, MOOD(EPD1(), MOODu1(1e-6)), RK3_SSP_Tableau(Float64))
    ts_b = GeneralRKTimeStepper(eq, m_b, MOOD(EPD1(), MOODu1(1e-6)), RK3_SSP_Tableau(Float64))
    for k in 0:3; ts_a(eq, pg_a, k * dt, dt); ts_b(eq, pg_b, k * dt, dt); end
    @test HyperCloudCore.is_current(m_a.grad_weights, pg_a) && !HyperCloudCore.is_current(m_b.inner.grad_weights, pg_b)
    # (without the cache the per-slot weights stay empty: the flux pass must not index them for a plain flux, which
    # `--check-bounds=yes`, the default of `Pkg.test`, turns into an error here)
    @test isempty(m_b.inner.dweights)
    @test all(i -> isapprox(pg_a.rhos[i][1], pg_b.rhos[i][1]; atol = 1e-11), 1:pg_a.meta.N)
end

@testset "Boundary conditions as kernels" begin
    N  = 60
    dx = 2.0 / N
    make_pg_bc(bc) = ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); is_periodic = false,
                                                         bc_map = Dict{Int, AbstractBoundaryCondition}(1 => bc, 2 => bc)),
                                  (dx,), ExponentialWeightFunction(1.0, 2.5dx), 1)
    eq     = make_advection_1d()
    interp = MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux())
    ts     = GeneralRKTimeStepper(eq, interp, MOOD(), RK3_SSP_Tableau(Float64))

    @testset "FixedDirichlet restores the initial state" begin
        pg  = set_ic!(make_pg_bc(FixedDirichlet()), x -> x)
        n   = pg.meta.N
        buf = fill(State{1, Float64}(99.0), n)
        HyperCloudCore.apply_boundary_conditions!(pg, buf, ts, eq, 0.0)
        ghosts = findall(view(pg.core.is_boundary, 1:n))
        @test !isempty(ghosts) && all(buf[i] == pg.rhos[i] for i in ghosts)
        @test all(buf[i][1] == 99.0 for i in interior_indices(pg))
    end

    @testset "OutflowBC copies the nearest resolved donor outwards" begin
        pg  = set_ic!(make_pg_bc(OutflowBC()), x -> x)
        n   = pg.meta.N
        x   = i -> pg.core.positions[i][1]
        buf = copy(pg.rhos)
        HyperCloudCore.apply_boundary_conditions!(pg, buf, ts, eq, 0.0)
        inner = interior_indices(pg)
        x_lo, x_hi = minimum(x, inner), maximum(x, inner)
        for i in findall(view(pg.core.is_boundary, 1:n))
            @test buf[i][1] == (x(i) < 0 ? x_lo : x_hi)       # zero gradient: the outermost interior value
        end
        @test all(buf[i] == pg.rhos[i] for i in inner)
        # Orphaned targets (no donor within reach) fall back to their initial state
        pg2 = set_ic!(make_pg_bc(OutflowBC()), x -> x)
        fill!(view(pg2.core.is_boundary, 1:pg2.meta.N), true)   # nobody is a donor ...
        fill!(view(pg2.core.tags, 1:pg2.meta.N), 1)             # ... and everybody is a target of tag 1
        buf2 = fill(State{1, Float64}(99.0), pg2.meta.N)
        HyperCloudCore.apply_boundary_conditions!(pg2, buf2, ts, eq, 0.0)
        @test all(buf2[i] == pg2.rhos[i] for i in 1:pg2.meta.N)
    end

    @testset "Different conditions on the two walls of an interval (tags 1 and 2)" begin
        # The Sod-tube map: Dirichlet on the left, outflow on the right. Up to 0.7.9 both walls carried tag 1, so both
        # were Dirichlet and the outflow entry was dead.
        bc = Dict{Int, AbstractBoundaryCondition}(1 => FixedDirichlet(), 2 => OutflowBC())
        pg = set_ic!(ParticleGrid(get_rectangular_domain(Float64, (-1.0,), (1.0,); bc_map = bc), (dx,),
                                  ExponentialWeightFunction(1.0, 2.5dx), 1), x -> x)
        n   = pg.meta.N
        x   = i -> pg.core.positions[i][1]
        buf = fill(State{1, Float64}(99.0), n)
        for i in interior_indices(pg); buf[i] = pg.rhos[i]; end
        HyperCloudCore.apply_boundary_conditions!(pg, buf, ts, eq, 0.0)
        x_hi = maximum(x, interior_indices(pg))
        for i in findall(view(pg.core.is_boundary, 1:n))
            @test buf[i][1] == (x(i) < 0 ? x(i) : x_hi)        # left: the initial state; right: the outermost interior
        end
    end

    @testset "Backends agree with boundary conditions" begin
        dt = 0.4dx
        function run(backend, bc)
            set_backend!(backend)
            pg = set_ic!(make_pg_bc(bc), x -> exp(-(x + 0.5)^2 / 0.02))
            ts = GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux()), MOOD(EPD1(), MOODu1(1e-6)), RK3_SSP_Tableau(Float64))
            for k in 0:3; ts(eq, pg, k * dt, dt); end
            return copy(view(pg.rhos, 1:pg.meta.N))
        end
        try
            for bc in (FixedDirichlet(), OutflowBC())
                ref = run(PolyesterBackend(), bc)
                @test run(ThreadsBackend(), bc) == ref
                dev = run(KABackend(HyperCloudCore.KA.CPU(); workgroupsize = 32), bc)
                @test all(isapprox.(first.(dev), first.(ref); atol = 1e-12))
            end
        finally
            set_backend!(PolyesterBackend())
        end
    end
end

@testset "Shapes: signed distances, normals, tags, volumes" begin
    b = Cuboid((0.0, 0.0), (3.0, 1.0))
    @test signed_distance(b, SVector(1.0, 0.5)) == -0.5
    @test signed_distance(b, SVector(-1.0, 0.5)) == 1.0
    @test signed_distance(b, SVector(4.0, 2.0)) ≈ sqrt(2)                 # outside a corner: Euclidean
    @test boundary_normal(b, SVector(4.0, 2.0)) ≈ SVector(1, 1) / sqrt(2)
    @test boundary_normal(b, SVector(1.0, 0.9)) == SVector(0.0, 1.0)      # inside: the nearest face
    @test boundary_tag(b, SVector(-0.1, 0.5)) == 1 && boundary_tag(b, SVector(3.1, 0.5)) == 2
    @test boundary_tag(b, SVector(1.0, -0.1)) == 3 && boundary_tag(b, SVector(1.0, 1.1)) == 4
    @test boundary_tag(b, SVector(-0.2, -0.1)) == 1                       # the face it is farthest outside of
    @test boundary_tag(b, SVector(-0.1, -0.1)) == 1                       # ties: the lower tag
    @test shape_volume(b) == 3.0 && bounding_box(b) == (SVector(0.0, 0.0), SVector(3.0, 1.0))
    # an open axis has no faces: unbounded along it, no tag from it
    ob = Cuboid((0.0, 0.0), (3.0, 1.0); open = (true, false))
    @test signed_distance(ob, SVector(-5.0, 0.5)) == -0.5 && boundary_tag(ob, SVector(-5.0, 1.2)) == 4
    @test bounding_box(ob)[1][1] == -Inf && shape_volume(ob) == Inf
    @test_throws ArgumentError Cuboid((1.0,), (0.0,))
    # Float32 stays Float32
    bf = Cuboid((0f0,), (1f0,))
    @test signed_distance(bf, SVector(1.5f0)) === 0.5f0 && eltype(bf) == Float32 && ndims(bf) == 1

    ball = Ball((0.0, 0.0), 1.0)
    @test signed_distance(ball, SVector(0.0, 0.0)) == -1.0 && signed_distance(ball, SVector(0.0, 2.0)) == 1.0
    @test boundary_normal(ball, SVector(0.0, 2.0)) == SVector(0.0, 1.0) && boundary_tag(ball, SVector(0.0, 2.0)) == 1
    @test shape_volume(ball) ≈ π && shape_volume(Ball((0.0, 0.0, 0.0), 2.0)) ≈ 32π / 3 && shape_volume(Ball((0.0,), 1.0)) == 2
    @test_throws ArgumentError Ball((0.0,), 0.0)

    hs = HalfSpace((0.0, 0.0), (2.0, 0.0))                                # the normal is normalised
    @test hs.normal == SVector(1.0, 0.0) && signed_distance(hs, SVector(3.0, 7.0)) == 3.0
    @test boundary_normal(hs, SVector(-1.0, 0.0)) == SVector(1.0, 0.0)
    @test_throws ArgumentError HalfSpace((0.0,), (0.0,))
    @test_throws ArgumentError shape_volume(hs)                             # unbounded

    # the Mach 3 step: a channel minus a tagged block; the active piece provides normal and tag
    step = Tagged(Cuboid((0.6, -1.0), (4.0, 0.2)), t -> t + 4)
    dom  = b - step
    @test signed_distance(dom, SVector(1.0, 0.1)) > 0 && signed_distance(dom, SVector(0.5, 0.1)) < 0
    @test signed_distance(dom, SVector(0.5, 0.1)) ≈ -0.1                   # nearest: the step front
    @test boundary_tag(dom, SVector(0.65, 0.1)) == 5 && boundary_tag(dom, SVector(1.0, 0.15)) == 8
    @test boundary_normal(dom, SVector(0.65, 0.1)) ≈ SVector(1.0, 0.0)    # outward of the fluid: into the step
    @test boundary_normal(dom, SVector(1.0, 0.15)) ≈ SVector(0.0, -1.0)
    @test boundary_tag(dom, SVector(-0.1, 0.5)) == 1 && boundary_tag(dom, SVector(1.0, 1.1)) == 4
    @test isapprox(shape_volume(dom), 3.0 - 2.4 * 0.2; rtol = 1e-5)      # lattice integration
    @test shape_volume(Tagged(b, 7)) == 3.0 && boundary_tag(Tagged(b, 7), SVector(-1.0, 0.5)) == 7
    @test complement(complement(b)) === b && signed_distance(complement(b), SVector(1.0, 0.5)) == 0.5
    @test boundary_normal(complement(b), SVector(1.0, 0.9)) == SVector(0.0, -1.0)
    @test_throws ArgumentError union(b, Ball((0.0,), 1.0))

    # transforms and unions
    tb = Translated(ball, (2.0, 0.0))
    @test signed_distance(tb, SVector(2.0, 0.0)) == -1.0 && shape_volume(tb) ≈ π
    u = union(ball, tb)
    @test signed_distance(u, SVector(2.5, 0.0)) == -0.5 && boundary_normal(u, SVector(3.5, 0.0)) == SVector(1.0, 0.0)
    @test bounding_box(u) == (SVector(-1.0, -1.0), SVector(3.0, 1.0))
    @test isapprox(shape_volume(u), 2π; rtol = 1e-5)                      # two tangent unit discs: lattice integration
    @test bounding_box(intersect(b, hs)) == (SVector(0.0, 0.0), SVector(3.0, 1.0))
    @test signed_distance(intersect(b, HalfSpace((0.0, 0.0), (1.0, 1.0))), SVector(1.0, 1.0)) ≈ sqrt(2)
    rb = Rotated(Cuboid((-1.0, -0.5), (1.0, 0.5)), π / 2)
    @test signed_distance(rb, SVector(0.0, 0.9)) < 0 && signed_distance(rb, SVector(0.9, 0.0)) > 0
    @test boundary_normal(rb, SVector(0.0, 1.5)) ≈ SVector(0.0, 1.0) && boundary_tag(rb, SVector(0.0, 1.5)) == 2   # the box's x-max face
    lo, hi = bounding_box(rb)
    @test isapprox(lo, SVector(-0.5, -1.0); atol = 1e-12) && isapprox(hi, SVector(0.5, 1.0); atol = 1e-12)
    @test shape_volume(rb) == 2.0
    rc = Rotated(Cuboid((0.0, 0.0), (1.0, 1.0)), π / 2; center = (1.0, 0.0))   # about its lower right corner: now below the axis
    @test signed_distance(rc, SVector(0.5, -0.5)) < 0 && signed_distance(rc, SVector(0.5, 0.5)) > 0
    r3 = Rotated(Ball((0.0, 0.0, 0.0), 1.0), (0.0, 0.0, 1.0), 0.3)
    @test signed_distance(r3, SVector(0.5, 0.5, 0.5)) ≈ sqrt(0.75) - 1
    @test_throws ArgumentError Rotated(b, SMatrix{2, 2}(1.0, 1.0, 0.0, 1.0))

    # a user shape only needs the signed distance: the normal falls back to central differences
    struct TestParaboloid <: AbstractShape{2, Float64} end
    HyperCloudCore.signed_distance(::TestParaboloid, x::SVector{2, Float64}) = x[2] - x[1]^2   # not a true distance, a level set
    HyperCloudCore.bounding_box(::TestParaboloid) = (SVector(-1.0, -1.0), SVector(1.0, 1.0))
    n = boundary_normal(TestParaboloid(), SVector(1.0, 1.0))
    @test n ≈ SVector(-2.0, 1.0) / sqrt(5) atol = 1e-6
    @test boundary_tag(TestParaboloid(), SVector(1.0, 1.0)) == 1

    # an empty or flat intersection has volume 0 (a DomainError / InexactError of the lattice integration before), and a
    # domain on an empty one says so (it reported "mins must not exceed maxs")
    @test shape_volume(intersect(Cuboid((0.0, 0.0), (1.0, 1.0)), Cuboid((2.0, 0.0), (3.0, 1.0)))) == 0
    @test shape_volume(intersect(Cuboid((0.0, 0.0), (1.0, 1.0)), Ball((1.5, 0.5), 0.5))) == 0                # touching
    @test_throws r"empty" GeometricDomain(intersect(Cuboid((0.0, 0.0), (1.0, 1.0)), Cuboid((2.0, 0.0), (3.0, 1.0))))

    # A motion is evaluated at t ≥ 0 only: the acceleration at t = 0 is a one-sided difference (a sqrt(t) ramp threw a
    # DomainError from motion(-δ) at the first boundary condition), second order and exact for uniform acceleration
    Id2, Z2 = SMatrix{2, 2}(1.0, 0.0, 0.0, 1.0), zero(SMatrix{2, 2, Float64, 4})
    ramp = Moving(Ball((0.0, 0.0), 0.1), t -> RigidMotion(SVector(t * sqrt(t), 0.0), Id2, SVector(1.5 * sqrt(t), 0.0), Z2))
    @test all(isfinite, wall_acceleration(ramp, SVector(0.2, 0.0), 0.0))
    @test wall_acceleration(ramp, SVector(0.2, 0.0), 1.0) ≈ SVector(0.75, 0.0) rtol = 1e-6                 # central
    acc = Moving(Ball((0.0, 0.0), 0.1), t -> RigidMotion(SVector(t^2 / 2, 0.0), Id2, SVector(t, 0.0), Z2))
    @test wall_acceleration(acc, SVector(0.2, 0.0), 0.0) ≈ SVector(1.0, 0.0) rtol = 1e-8
    @test wall_acceleration(acc, SVector(0.2, 0.0), 1e-7) ≈ SVector(1.0, 0.0) rtol = 1e-8
    spin = Moving(Ball((0.0, 0.0), 0.1), rotating(2.0))                                                        # uniform: Ω̇ = 0
    @test norm(HyperCloudCore._pose_derivatives(spin, 0.0)[2]) < 1e-8
end

# A fluid that is a pressure field (the load on a body from a known field): one component, the traction p n
struct _PressureFluid <: HyperbolicPDE{2, 1, Float64} end
HyperCloudCore.stress_moments_type(::_PressureFluid) = SVector{1, Float64}
HyperCloudCore.stress_moments(::_PressureFluid, U::State{1, Float64}) = SVector{1, Float64}(U[1])
HyperCloudCore.wall_traction(::_PressureFluid, m::SVector{1, Float64}, wall) = m[1] * wall.normal

@testset "Free rigid bodies: surface, mass, trajectory, load, walls" begin
    L = union(Cuboid((0.4, 0.35), (0.6, 0.45)), Cuboid((0.5, 0.45), (0.6, 0.65)))       # the L of Tiwari, Klar, Russo

    @testset "The surface of a shape: closed, the measure of the faces" begin
        s = body_surface(L, 1 / 80)
        @test abs(sum(s.weights) - 1.0) < 5e-3                                           # the perimeter (corners cut within a cell)
        @test norm(sum(s.weights .* s.normals)) < 1e-14                                  # closed: no force from a uniform pressure
        @test abs(sum(w * (x[1] * n[2] - x[2] * n[1]) for (w, x, n) in zip(s.weights, s.points, s.normals))) < 1e-14   # … and no torque
        @test all(n -> abs(norm(n) - 1) < 1e-12, s.normals)
        @test all(x -> abs(signed_distance(L, x)) < 1 / 80, s.points)
        # a disc: the perimeter to second order, the normals radial
        d = body_surface(Ball((0.3, -0.2), 0.25), 0.01)
        @test abs(sum(d.weights) - 2π * 0.25) < 2e-3
        @test maximum(norm(n - (x - SVector(0.3, -0.2)) / norm(x - SVector(0.3, -0.2))) for (x, n) in zip(d.points, d.normals)) < 0.05
        # 1-D: the two ends of an interval; 3-D: the area of a sphere, closed
        s1 = body_surface(Cuboid((0.2,), (0.7,)), 0.05)
        @test sort(first.(s1.points)) ≈ [0.2, 0.7] && sort(first.(s1.normals)) == [-1.0, 1.0] && s1.weights == [1.0, 1.0]
        s3 = body_surface(Ball((0.0, 0.0, 0.0), 0.3), 0.04)
        @test abs(sum(s3.weights) / (4π * 0.09) - 1) < 0.02 && norm(sum(s3.weights .* s3.normals)) < 1e-13
        # a half space has a surface in a box only
        @test_throws ArgumentError body_surface(HalfSpace((1.0,), (1.0,)), 0.05)
        hs = body_surface(HalfSpace((1.0,), (1.0,)), 0.05; mins = (0.0,), maxs = (2.0,))
        @test only(hs.points)[1] ≈ 1.0 && only(hs.normals)[1] == 1.0
        # the lattice loop is inferred: the distances and the facets allocate, not every lattice point (`free_body` samples
        # 2 million of them; 1.5 GiB and 2.7 s when the loop was not inferred)
        @test @allocated(body_surface(L, 1 / 400)) < 2^20
    end

    @testset "free_body: mass, centre and inertia of a homogeneous body" begin
        pc = free_body(L; density = 10.0)
        b  = pc.motion
        @test pc isa Moving && b isa RigidBody{2, Float64} && only(moving_pieces(pc)) === pc
        @test isapprox(b.mass, 0.4; rtol = 1e-5) && isapprox(b.com, SVector(0.525, 0.475); atol = 1e-6)
        @test isapprox(b.inertia, 10 * 4.1666666e-4; rtol = 1e-4)                         # two rectangles, parallel axes
        @test b(0.0).c == zero(SVector{2, Float64}) && b(0.0).R == I                      # the identity at t = 0
        disc = free_body(Ball((0.0, 0.0), 0.5); density = 2.0, samples = 200_000).motion
        @test isapprox(disc.mass, 2π * 0.25; rtol = 1e-4) && isapprox(disc.inertia, 0.5 * disc.mass * 0.25; rtol = 1e-3)
        ball = free_body(Ball((0.0, 0.0, 0.0), 0.5); density = 1.0, samples = 100_000).motion
        @test isapprox(ball.mass, 4π / 3 * 0.125; rtol = 5e-3) && isapprox(ball.inertia, 0.4 * ball.mass * 0.25 * I; rtol = 2e-2)
        rod = free_body(Cuboid((1.0,), (3.0,)); density = 4.0).motion
        @test rod.mass ≈ 8.0 && rod.com[1] ≈ 2.0 && rod.inertia === nothing
        # given values, switched-off freedoms, the float type of the shape
        g = free_body(Ball((0f0, 0f0), 0.2f0); mass = 3, center = (0, 0), inertia = 2, velocity = (1, 2), angular_velocity = 0.5,
                      translate = (true, false), gravity = (0, -1)).motion
        @test g isa RigidBody{2, Float32} && g.mass == 3f0 && g.inertia == 2f0 && g.V0 == SVector(1f0, 0f0) && g.W0 == SVector(0.5f0)
        @test_throws ArgumentError free_body(L)                                            # neither density nor mass
        @test_throws ArgumentError free_body(L; density = 1, mass = 1)
        @test_throws ArgumentError free_body(L; density = 1, fit_degree = 2)
        @test_throws ArgumentError free_body(HalfSpace((1.0,), (1.0,)); density = 1.0)      # unbounded: no mass of its own
        @test free_body(HalfSpace((1.0,), (1.0,)); mass = 2.0, center = (1.0,)).motion.mass == 2.0
        # without rotation no inertia is needed: a 2-D piston given mass and centre (threw "the shape is unbounded")
        pist = free_body(Tagged(HalfSpace((1.0, 0.0), (1.0, 0.0)), 2); mass = 20.0, center = (1.0, 0.5), rotate = false).motion
        @test pist.mass == 20.0 && pist.com == SVector(1.0, 0.5) && !pist.rotate
        @test_throws ArgumentError free_body(Tagged(HalfSpace((1.0, 0.0), (1.0, 0.0)), 2); mass = 20.0, center = (1.0, 0.5))
        # invalid input: a zero or indefinite inertia (it divided by zero), a negative clearance
        @test_throws ArgumentError free_body(Ball((0.5, 0.5), 0.1); mass = 1.0, center = (0.5, 0.5), inertia = 0.0)
        @test_throws ArgumentError free_body(Ball((0.0, 0.0, 0.0), 0.1); mass = 1.0, center = (0.0, 0.0, 0.0), inertia = [1.0 0 0; 0 -1.0 0; 0 0 1.0])
        @test_throws ArgumentError free_body(Ball((0.5, 0.5), 0.1); mass = 1.0, center = (0.5, 0.5), inertia = 1.0, clearance = -0.1)
        @test_throws ArgumentError free_body(Cuboid((0.0, 0.0), (1.0, 1.0)) - Moving(Ball((0.5, 0.5), 0.1), translating((1.0, 0.0))); density = 1)
    end

    @testset "The trajectory: semi-implicit Euler steps, a function of time" begin
        b = free_body(Ball((0.0, 0.0), 0.5); mass = 2.0, center = (0.0, 0.0), inertia = 4.0).motion
        F, τ = SVector(1.0, 0.0), SVector(2.0)
        advance_body!(b, 0.0, 0.1, F, τ)
        # V⁺ = Δt F / M, ω⁺ = Δt τ / I; the pose over the step with these
        s = body_state(b, 0.1)
        @test s.velocity ≈ SVector(0.05, 0.0) && s.angular_velocity ≈ 0.05 && s.center ≈ SVector(0.005, 0.0) && s.angle ≈ 0.005
        @test s.force == F && s.torque == 2.0
        m = b(0.05)
        @test m.c ≈ SVector(0.0025, 0.0) && m.R ≈ [cos(0.0025) -sin(0.0025); sin(0.0025) cos(0.0025)] && m.v ≈ SVector(0.05, 0.0)
        @test m.Ω ≈ [0.0 -0.05; 0.05 0.0]
        advance_body!(b, 0.1, 0.1, zero(F), zero(τ))                                        # no load: the velocities stay
        @test body_state(b, 0.2).center ≈ SVector(0.01, 0.0) && body_state(b, 0.2).velocity ≈ SVector(0.05, 0.0)
        @test length(body_history(b).time) == 2 && body_history(b).time == [0.0, 0.1]
        # a step taken again replaces what was recorded from its start on
        advance_body!(b, 0.1, 0.05, -F, zero(τ))
        @test length(body_history(b).time) == 2 && body_state(b, 0.15).velocity ≈ SVector(0.025, 0.0)
        advance_body!(b, 0.0, 0.1, zero(F), zero(τ))
        @test length(body_history(b).time) == 1 && body_state(b, 0.3).center == SVector(0.0, 0.0)
        @test_throws ArgumentError advance_body!(b, -1.0, 0.1, F, τ)
        # the body turns about its centre of mass, wherever its frame's origin is: a point of the body
        c = free_body(Ball((1.0, 0.0), 0.5); mass = 1.0, center = (1.0, 0.0), inertia = 1.0, angular_velocity = 2.0).motion
        advance_body!(c, 0.0, 0.25, zero(F), zero(τ))
        mc = c(0.25)
        @test HyperCloudCore.body_to_world(mc, SVector(1.0, 0.0)) ≈ SVector(1.0, 0.0)       # the centre stays
        @test HyperCloudCore.body_to_world(mc, SVector(1.5, 0.0)) ≈ SVector(1 + 0.5cos(0.5), 0.5sin(0.5))
        @test HyperCloudCore.body_velocity(mc, SVector(1.0, 0.0)) ≈ SVector(0.0, 0.0) atol = 1e-14
        @test HyperCloudCore.body_velocity(mc, HyperCloudCore.body_to_world(mc, SVector(1.5, 0.0))) ≈ 2.0 * 0.5 * SVector(-sin(0.5), cos(0.5))
        # freedoms off, gravity
        f = free_body(Ball((0.0, 0.0), 0.5); mass = 1.0, center = (0.0, 0.0), inertia = 1.0, translate = (false, true), rotate = false,
                      gravity = (3.0, -2.0)).motion
        advance_body!(f, 0.0, 0.5, SVector(1.0, 1.0), SVector(1.0))
        @test body_state(f, 0.5).velocity ≈ SVector(0.0, 0.5 * (1.0 - 2.0)) && body_state(f, 0.5).angular_velocity == 0.0
        # the accelerations of the pose (the wall acceleration of the conditions): those of the step
        pc = free_body(Ball((0.0, 0.0), 0.5); mass = 2.0, center = (0.0, 0.0), inertia = 4.0)
        advance_body!(pc.motion, 0.0, 0.1, F, τ)
        a, Ωd = HyperCloudCore._pose_derivatives(pc, 0.05)
        @test a ≈ SVector(0.5, 0.0) && Ωd ≈ [0.0 -0.5; 0.5 0.0]
        # 3-D: a torque-free body keeps its angular momentum (a body with three different moments of inertia tumbles)
        t3 = free_body(Ball((0.0, 0.0, 0.0), 0.5); mass = 1.0, center = (0.0, 0.0, 0.0), inertia = [1.0 0 0; 0 2.0 0; 0 0 3.0],
                       angular_velocity = (1.0, 0.2, 0.1)).motion
        L0 = t3.inertia * SVector(1.0, 0.2, 0.1)
        for k in 0:199
            advance_body!(t3, 0.01k, 0.01, zero(SVector{3, Float64}), zero(SVector{3, Float64}))
        end
        Rk, Wk = t3.R[end], t3.W[end]                                                        # (at the last knot)
        @test norm(Rk * t3.inertia * Rk' * Wk - L0) < 1e-12
        @test Rk' * Rk ≈ I && norm(Wk - SVector(1.0, 0.2, 0.1)) > 0.05
        # Float32, small steps at a late time (dt < 64 eps t): every step is a knot of its own (the round-off tolerance
        # took each step's start for the previous knot and replaced it: 1 knot, v = -5e-5 instead of -5e-3)
        g32 = free_body(Tagged(HalfSpace((1f0,), (1f0,)), 2); mass = 1f0, center = (1f0,), gravity = (-1f0,)).motion
        dt32 = 5f-5
        for k in 0:99
            advance_body!(g32, 10f0 + k * dt32, dt32, zero(SVector{1, Float32}), SVector{0, Float32}())
        end
        @test length(g32.times) == 101 && isapprox(g32.V[end][1], -100 * dt32; rtol = 1e-4)
        @test body_state(g32, 10f0 + 50 * dt32).velocity[1] ≈ -51 * dt32 rtol = 1e-4
        advance_body!(g32, 10f0 + 99 * dt32, dt32, zero(SVector{1, Float32}), SVector{0, Float32}())   # retaken: replaced
        @test length(g32.times) == 101 && isapprox(g32.V[end][1], -100 * dt32; rtol = 1e-4)
    end

    @testset "The load of the fluid: a pressure field on a disc and on the L" begin
        h = 1 / 40
        wall = MirrorBC(; degree = 1)
        bc = Dict{Int, AbstractBoundaryCondition}(t => wall for t in 1:5)
        for (shape, vol) in ((Ball((0.5, 0.5), 0.15), π * 0.15^2), (L, 0.04))
            body = free_body(Tagged(shape, 5); density = 3.0)
            geom = GeometricDomain(Cuboid((0.0, 0.0), (1.0, 1.0)) - body; mins = (0.0, 0.0), maxs = (1.0, 1.0), bc_map = bc)
            pg = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
            @test has_free_bodies(geom) && free_bodies(pg) === (body.motion,) && has_moving_pieces(geom)
            @test HyperCloudCore._fluid_side(geom.shape, body) == -1
            N = pg.meta.N
            pos, isb = pg.core.positions[1:N], pg.core.is_boundary[1:N]
            eq = _PressureFluid()
            # a uniform pressure: nothing (the surface is closed, the fit of a constant exact)
            F, τ = body_load(eq, pg, body, [SVector(7.0) for _ in 1:N], pos, isb, 0.0)
            @test norm(F) < 1e-12 && abs(τ[1]) < 1e-13
            # a pressure gradient g: the force −g |S| of Archimedes, through the centre of mass
            g = SVector(2.0, -3.0)
            F, τ = body_load(eq, pg, body, [SVector(5.0 + sum(g .* x)) for x in pos], pos, isb, 0.0)
            @test isapprox(F, -g * vol; rtol = 1e-2) && abs(τ[1]) < 2e-4 * norm(g)
            # the weighted mean instead of the linear fit: one-sided, so the gradient is lost in part
            b0 = free_body(Tagged(shape, 5); density = 3.0, fit_degree = 0)
            pg0 = ParticleGrid(GeometricDomain(Cuboid((0.0, 0.0), (1.0, 1.0)) - b0; mins = (0.0, 0.0), maxs = (1.0, 1.0), bc_map = bc),
                               (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
            p0 = pg0.core.positions[1:pg0.meta.N]
            F0, _ = body_load(eq, pg0, b0, [SVector(5.0 + sum(g .* x)) for x in p0], p0, pg0.core.is_boundary[1:pg0.meta.N], 0.0)
            @test norm(F0 + g * vol) > norm(F + g * vol) && sum(F0 .* -g) > 0
        end
    end

    @testset "The other boundaries: the tree without the body, clearance, contact" begin
        box  = Cuboid((0.0, 0.0), (1.0, 1.0))
        body = free_body(Tagged(Ball((0.5, 0.8), 0.1), 5); density = 1.0, clearance = 0.05)
        other = Moving(Tagged(Ball((0.2, 0.2), 0.05), 6), translating((1.0, 0.0)))
        geom = GeometricDomain(box - body - other; mins = (0.0, 0.0), maxs = (1.0, 1.0),
                               bc_map = Dict{Int, AbstractBoundaryCondition}(t => MirrorBC(; degree = 1) for t in 1:6))
        rest = HyperCloudCore._surroundings(geom, body, 0.1)
        # the box and the other piece at its pose, without the body
        @test signed_distance(rest, SVector(0.5, 0.8)) ≈ -0.2                               # (the nearest wall: the lid)
        @test signed_distance(rest, SVector(0.3, 0.2)) > 0 && signed_distance(rest, SVector(0.2, 0.2)) < 0
        @test HyperCloudCore._surroundings(GeometricDomain(complement(body); is_periodic = true, mins = (0.0, 0.0), maxs = (1.0, 1.0)), body, 0.0) === nothing
        @test HyperCloudCore._fluid_side(geom.shape, body) == -1 && HyperCloudCore._fluid_side(geom.shape, other) == -1
        @test HyperCloudCore._fluid_side(box, body) == 0
        # the clearance: a step that would end closer than 0.05 to the lid is shortened along the lid's normal
        b = body.motion
        surf = body_surface(body.shape, 0.01)
        V, Vk = HyperCloudCore._keep_clearance(b, surf, rest, b.com, SMatrix{2, 2}(1.0I), SVector(0.3, 1.0), SVector(0.0), 0.1)
        @test V[1] ≈ 0.3 && isapprox(V[2], 0.5; atol = 0.02)                                # 0.1 to the lid, 0.05 kept: 0.05 in 0.1
        @test Vk[1] ≈ 0.3 && abs(Vk[2]) < 1e-3                                              # the body keeps what it had along the lid
        @test HyperCloudCore._keep_clearance(b, surf, rest, b.com, SMatrix{2, 2}(1.0I), SVector(0.3, 0.2), SVector(0.0), 0.1) ==
              (SVector(0.3, 0.2), SVector(0.3, 0.2))
        # The correction is one of the position, not a velocity the body keeps (up to 0.9.17 it was the knot's velocity
        # and carried into the next step)
        function held(shape; steps, dt, kw...)
            piece = free_body(Tagged(shape, 5); density = 1.0, clearance = 0.08, kw...)
            g  = GeometricDomain(box - piece; mins = (0.0, 0.0), maxs = (1.0, 1.0),
                                 bc_map = Dict{Int, AbstractBoundaryCondition}(t => MirrorBC(; degree = 1) for t in 1:5))
            bb = piece.motion
            sf = body_surface(piece.shape, 0.01)
            for k in 0:(steps - 1)
                t  = k * dt
                advance_body!(bb, t, dt, SVector(0.0, 0.0), SVector(0.0);
                              limit = (X, R, V, W) -> HyperCloudCore._keep_clearance(bb, sf, HyperCloudCore._surroundings(g, piece, t), X, R, V, W, dt))
            end
            return bb
        end
        # a ball at rest inside the clearance (0.03 under the lid, 0.08 to keep): moved out in its first step, then at rest
        # (it got the kick of the first step in every step)
        bb = held(Ball((0.5, 0.92), 0.05); steps = 5, dt = 1e-3)
        @test isapprox(bb.V[1][2], -0.05 / 1e-3; rtol = 0.03) && all(v -> iszero(v), bb.Vc)
        @test all(k -> abs(bb.V[k][2]) < 1e-9, 2:5) && isapprox(body_state(bb, 5e-3).center[2], 0.87; atol = 2e-3)
        @test all(a -> iszero(a), bb.acc)                                                    # (no acceleration for the boundary conditions)
        # a square spinning next to the floor: its corners turn into the clearance and push the centre up by what is
        # missing (0.2 → 0.2214); it was launched upward for good (v = 0.34, the centre at 0.32 by t = 0.4)
        bs = held(Cuboid((0.4, 0.1), (0.6, 0.3)); steps = 400, dt = 1e-3, angular_velocity = 5.0)
        yc = body_state(bs, 0.4).center[2]
        @test 0.2 < yc < 0.2 + (0.1 * sqrt(2) - 0.12) + 3e-3 && all(v -> iszero(v), bs.Vc)
        @test maximum(v -> v[2], bs.V) > 0.05 && abs(bs.V[end][2]) < 1e-9 && abs(body_state(bs, 0.4).angle - 2.0) < 1e-9
        # the seam of a union is no wall: a ball moving along a channel of two touching boxes passes it (it stopped
        # 0.12 before), and the real walls still count next to the seam
        ball = Ball((0.5, 0.5), 0.1)
        bm   = free_body(ball; mass = 1.0, center = (0.5, 0.5), rotate = false, clearance = 0.12).motion
        sb   = body_surface(ball, 0.0125)
        chan = union(Cuboid((0.0, 0.0), (1.0, 1.0)), Cuboid((1.0, 0.0), (2.0, 1.0)))
        R0, W0 = SMatrix{2, 2}(1.0I), SVector(0.0)
        @test HyperCloudCore._keep_clearance(bm, sb, chan, SVector(0.8, 0.5), R0, SVector(1.0, 0.0), W0, 0.1)[1] == SVector(1.0, 0.0)
        @test HyperCloudCore._keep_clearance(bm, sb, union(Cuboid((0.0, 0.0), (1.1, 1.0)), Cuboid((1.0, 0.0), (2.0, 1.0))),
                                             SVector(0.8, 0.5), R0, SVector(1.0, 0.0), W0, 0.1)[1] == SVector(1.0, 0.0)   # overlapping
        whole = Cuboid((0.0, 0.0), (2.0, 1.0))
        for x0 in (0.5, 0.95, 1.0)                                         # the lid: 0.12 kept, at the seam as elsewhere
            Vs = first(HyperCloudCore._keep_clearance(bm, sb, chan, SVector(x0, 0.5), R0, SVector(0.0, 3.0), W0, 0.1))
            @test Vs ≈ first(HyperCloudCore._keep_clearance(bm, sb, whole, SVector(x0, 0.5), R0, SVector(0.0, 3.0), W0, 0.1)) atol = 1e-3
            @test isapprox(Vs[2], 2.8; atol = 0.02)
        end
        # a real wall of a union where its pieces meet (a step) still counts
        step = union(Cuboid((0.0, 0.0), (1.0, 1.0)), Cuboid((1.0, 0.0), (2.0, 0.55)))
        @test HyperCloudCore._keep_clearance(bm, sb, step, SVector(0.8, 0.75), R0, SVector(1.0, 0.0), W0, 0.1)[1][1] < 0.9
        # the repulsion: nothing out of range, away from the wall within it, stronger when closer
        rep = PointRepulsion(2e-4, 0.1; range = 0.08, spacing = 0.025)
        @test_throws ArgumentError PointRepulsion(1.0, 0.0; range = 1.0)
        F0, τ0 = HyperCloudCore._contact_load(rep, b, surf, rest, b.com, SMatrix{2, 2}(1.0I), 0.025)
        @test F0 == SVector(0.0, 0.0) && τ0 == SVector(0.0)
        F1, τ1 = HyperCloudCore._contact_load(rep, b, surf, rest, SVector(0.5, 0.85), SMatrix{2, 2}(1.0I), 0.025)
        F2, _  = HyperCloudCore._contact_load(rep, b, surf, rest, SVector(0.5, 0.88), SMatrix{2, 2}(1.0I), 0.025)
        @test F1[2] < 0 && abs(F1[1]) < 2e-2 * abs(F1[2]) && abs(τ1[1]) < 2e-2 * 0.1 * abs(F1[2]) && F2[2] < 1.5 * F1[2]
        # the force of a pair at the model's spacing: one point facing a wall at distance d repels with C / l exp(−d / l)
        # per pair, summed over the wall points in range
        @test abs(F1[2]) < 2e-4 / 0.1 * (π * 0.1 / 0.025) * (2 * 0.08 / 0.025)              # (bounded by all pairs at d = 0)
    end
end

@testset "Shape domains: the box tags are the former ones, wall geometry per particle" begin
    for D in (1, 2, 3), per in (false, true)
        mins = ntuple(_ -> -1.0, D); maxs = ntuple(_ -> 1.0, D)
        isper = ntuple(d -> per && d == 1, D)
        geom = get_rectangular_domain(Float64, mins, maxs; is_periodic = isper)
        @test geom.shape isa Cuboid && geom.label == Val(:rectangular)
        dx = ntuple(_ -> 2.0 / (D == 3 ? 8 : 12), D)
        pg = ParticleGrid(geom, dx, ExponentialWeightFunction(1.0, 2.5 * dx[1]), 1;
                          randomness = ntuple(_ -> 0.2 * dx[1], D), rng = MersenneTwister(D))
        for i in 1:pg.meta.N
            x = pg.core.positions[i]
            inside = all(d -> mins[d] <= x[d] <= maxs[d], 1:D)
            @test pg.core.is_boundary[i] == !inside
            n = pg.core.normals[i]
            @test norm(n) ≈ 1
            if inside
                @test pg.core.wall_distances[i] <= 0
            else
                best_tag, best_out = 0, 0.0                       # the rule of get_rectangular_domain up to 0.8
                for d in 1:D
                    isper[d] && continue
                    o_lo = mins[d] - x[d]; o_hi = x[d] - maxs[d]
                    o_lo > best_out && (best_tag = 2d - 1; best_out = o_lo)
                    o_hi > best_out && (best_tag = 2d; best_out = o_hi)
                end
                @test pg.core.tags[i] == best_tag
                @test pg.core.wall_distances[i] > 0
                # the stored normal is that of the tagged face (behind an edge or corner too: the ghost is reflected in
                # its own face), the stored distance the one to that face's plane
                ax = (best_tag + 1) ÷ 2
                @test n == SVector(ntuple(d -> d == ax ? (isodd(best_tag) ? -1.0 : 1.0) : 0.0, D))
                @test pg.core.wall_distances[i] ≈ best_out
            end
        end
        @test domain_volume(pg) == 2.0^D
    end
    # a disc: radial normals, distance to the circle
    disc = get_spherical_domain(Float64, (0.0, 0.0), 1.0)
    @test disc.shape isa Ball && domain_volume(disc) ≈ π
    pg = ParticleGrid(disc, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
    for i in 1:pg.meta.N
        x = pg.core.positions[i]
        @test pg.core.wall_distances[i] ≈ norm(x) - 1 && (norm(x) == 0 || pg.core.normals[i] ≈ x / norm(x))
    end
    # a general shape: channel minus a block; its ghosts carry the block's tags and the volume is integrated
    shape = Cuboid((0.0, 0.0), (1.5, 1.0)) - Tagged(Cuboid((0.6, -1.0), (2.0, 0.2)), t -> t + 4)
    geom  = GeometricDomain(shape; bc_map = Dict{Int, AbstractBoundaryCondition}(t => OutflowBC() for t in (1, 2, 3, 4, 5, 8)))
    @test geom.label == Val(:shape) && geom.mins == SVector(0.0, 0.0) && geom.maxs == SVector(1.5, 1.0)
    pg = ParticleGrid(geom, (0.05, 0.05), ExponentialWeightFunction(1.0, 0.125), 1)
    tags = unique(pg.core.tags[i] for i in 1:pg.meta.N if pg.core.is_boundary[i])
    @test sort(tags) == [1, 2, 3, 4, 5, 8]
    @test all(i -> !pg.core.is_boundary[i] || !(0.6 < pg.core.positions[i][1] <= 1.5 && 0 <= pg.core.positions[i][2] < 0.2) ||
                   pg.core.tags[i] in (5, 8), 1:pg.meta.N)                 # (beyond x = 1.5 the right wall may be the farther face)
    @test isapprox(domain_volume(pg), 1.5 - 0.9 * 0.2; rtol = 1e-5)
    # Behind the corner where the floor meets the step (outside the floor and inside the step) the max of the two
    # signed distances is not the distance to the region: the wall point is found by repeated projection, the
    # normal points to the corner. Every ghost's mirror image lies in the region.
    n, d = wall_geometry(geom, SVector(0.7, -0.05))
    @test n ≈ SVector(2.0, -1.0) / sqrt(5) && d ≈ sqrt(0.1^2 + 0.05^2)
    @test wall_geometry(geom, SVector(0.3, -0.05)) == (SVector(0.0, -1.0), 0.05)       # one projection: unchanged
    n2, d2 = wall_geometry(geom, SVector(0.5, 0.3))                                       # the step's top-front corner
    @test n2 ≈ SVector(1.0, -1.0) / sqrt(2) && d2 ≈ -sqrt(0.02)
    # What a ghost stores: behind a convex corner (outside two faces) the face it is farther outside of, with the
    # distance to that face's plane, so that it is reflected in its own face (the point reflection through the corner
    # with the diagonal normal rotated a slip wall's velocity along the wall into the wall at the inflow corner)
    gg = HyperCloudCore._ghost_geometry
    @test gg(geom, SVector(-0.03, -0.02))[1] == SVector(-1.0, 0.0) && gg(geom, SVector(-0.03, -0.02))[2] ≈ 0.03
    @test gg(geom, SVector(-0.02, -0.03))[1] == SVector(0.0, -1.0) && gg(geom, SVector(-0.02, -0.03))[2] ≈ 0.03
    @test gg(geom, SVector(0.3, -0.05)) == (SVector(0.0, -1.0), 0.05)                   # outside one face: unchanged
    @test gg(geom, SVector(0.7, -0.05))[1] == SVector(1.0, 0.0) && gg(geom, SVector(0.7, -0.05))[2] ≈ 0.1     # under the step, farther inside it than below the floor: the step's front, tag 5
    @test gg(geom, SVector(0.5, 0.3)) == (n2, d2)                                        # inside: the nearest point
    # 3-D edges and corners alike: the face with the largest outside distance
    g3 = GeometricDomain(Cuboid((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
    @test gg(g3, SVector(-0.01, -0.03, -0.02))[1] == SVector(0.0, -1.0, 0.0) && gg(g3, SVector(-0.01, -0.03, -0.02))[2] ≈ 0.03
    @test gg(g3, SVector(1.02, 0.5, -0.01))[1] == SVector(1.0, 0.0, 0.0) && gg(g3, SVector(1.02, 0.5, -0.01))[2] ≈ 0.02
    # a rotated box: the face normal rotates with it
    rb = GeometricDomain(Rotated(Cuboid((0.0, 0.0), (1.0, 1.0)), π / 6))
    nr, dr = gg(rb, SVector(cos(π / 6), sin(π / 6)) * 1.03 + SVector(-sin(π / 6), cos(π / 6)) * (-0.02))   # beyond the far x face, below the y face
    @test nr ≈ SVector(cos(π / 6), sin(π / 6)) && dr ≈ 0.03
    # every ghost's mirror image lies in the region, except behind a convex corner, where it lies behind the other face
    for i in 1:pg.meta.N
        pg.core.is_boundary[i] || continue
        x  = pg.core.positions[i]
        xm = x - 2 * pg.core.wall_distances[i] * pg.core.normals[i]
        n_near = wall_geometry(geom, x)[1]
        if maximum(abs, n_near) > 1 - 1e-9                                                # outside one face
            @test signed_distance(shape, xm) <= 1e-12
        else                                                                              # a corner ghost: an axis normal
            @test maximum(abs, pg.core.normals[i]) ≈ 1 && pg.core.wall_distances[i] < wall_geometry(geom, x)[2]
        end
    end
    # unbounded shapes need the box
    @test_throws ArgumentError GeometricDomain(HalfSpace((0.0, 0.0), (1.0, 0.0)))
    # ... on the periodic axes; on the others the region must end inside the box (a half space the box only cuts, a box
    # open along a non-periodic axis continued into the ghost band: interior particles there without a condition)
    @test_throws ArgumentError GeometricDomain(HalfSpace((0.5, 0.0), (1.0, 0.0)); mins = (0.0, 0.0), maxs = (1.0, 1.0))
    @test_throws ArgumentError GeometricDomain(Cuboid((0.0, 0.0), (1.0, 1.0); open = (true, false)); mins = (0.0, 0.0), maxs = (1.0, 1.0))
    g2 = GeometricDomain(intersect(HalfSpace((0.5, 0.0), (1.0, 0.0)), Cuboid((0.0, 0.0), (1.0, 1.0); open = (false, true)));
                         is_periodic = (false, true), mins = (0.0, 0.0), maxs = (1.0, 1.0))
    @test g2.mins == SVector(0.0, 0.0) && g2.get_tag(SVector(0.7, 0.5)) == 1 && g2.is_interior(SVector(0.3, 0.5))
    # ... and they can be gridded: the volume is that of the shape within the box, computed once (it used to
    # integrate over the unbounded shape: an ArgumentError, or Inf for an open box)
    @test domain_volume(g2) ≈ 0.5 rtol = 1e-4
    plate = Rotated(Cuboid((-0.2, -0.02), (0.2, 0.02)), π / 6)
    gp = GeometricDomain(Cuboid((-1.0, -0.5), (1.0, 0.5); open = (true, false)) - Tagged(plate, 5);
                         is_periodic = (true, false), mins = (-1.0, -0.5), maxs = (1.0, 0.5))
    @test domain_volume(gp) ≈ 2 - 0.4 * 0.04 rtol = 1e-3
    pgp = ParticleGrid(gp, (0.05, 0.05), ExponentialWeightFunction(1.0, 0.125), 1)
    @test all(isfinite, view(pgp.core.volumes, 1:pgp.meta.N)) && domain_volume(pgp) === gp.volume
    @test domain_volume(GeometricDomain(Cuboid((0.0, 0.0), (1.0, 1.0); open = (true, false));
                                        is_periodic = (true, false), mins = (0.0, 0.0), maxs = (2.0, 1.0))) == 2.0
    # a box that would crop a bounded shape is refused (the cut had no ghosts); a larger one is used (it anchors the
    # lattice), and the volume is still that of the shape
    @test_throws ArgumentError GeometricDomain(Ball((0.0, 0.0), 1.0); mins = (0.0, 0.0), maxs = (1.0, 1.0))
    gl = GeometricDomain(Ball((0.0, 0.0), 1.0); mins = (-2.0, -2.0), maxs = (2.0, 2.0))
    @test gl.mins == SVector(-2.0, -2.0) && isapprox(domain_volume(gl), π; rtol = 1e-4)
    # boundary tags are positive (a tag 0 marked ghosts interior)
    @test_throws ArgumentError Tagged(Cuboid((0.0, 0.0), (1.0, 1.0)), 0)
    # Periodicity against the shape: a shape bounded along a periodic axis is refused (a periodic disc coupled
    # opposite sides through the minimum image: 392 interior pairs); a region bounded by half spaces that ends inside
    # the box is fine; the particles of a region that leaves the box between the probes of the constructor are refused
    @test_throws ArgumentError get_spherical_domain(Float64, (0.0, 0.0), 1.0; is_periodic = true)
    @test_throws ArgumentError GeometricDomain(Cuboid((0.0, 0.0), (1.0, 1.0)); is_periodic = (true, false))
    tri = intersect(HalfSpace((0.0, 0.0), (0.0, -1.0)), HalfSpace((0.0, 0.0), (-1.0, 1.0)), HalfSpace((1.0, 0.0), (1.0, 1.0)))
    @test domain_volume(GeometricDomain(tri; mins = (0.0, 0.0), maxs = (1.0, 0.5))) ≈ 0.25 rtol = 1e-4
    gs = GeometricDomain(union(Cuboid((0.0, 0.0), (1.0, 1.0)), Cuboid((0.05, 0.0), (0.15, 1.0); open = (false, true)));
                         mins = (0.0, 0.0), maxs = (1.0, 1.0))                                   # a column through the box
    @test_throws ArgumentError ParticleGrid(gs, (0.05, 0.05), ExponentialWeightFunction(1.0, 0.125), 1)
    # A shape string with an anonymous function (a tag map, a motion) builds and its functions can be called from the
    # world the build runs in (the closure is defined by `Core.eval` in a newer world: a MethodError "method too new")
    function string_shape_world()
        ctx = Dict{Symbol, Any}(:T => Float64, :D => 2)
        s = "box = Cuboid((T(0), T(0)), (T(2), T(1))); box - Tagged(Moving(Ball((T(1), T(0.5)), T(0.2)), t -> RigidMotion(Val(2), T)), t -> t + 4)"
        g = HyperCloudCore.build_domain(Dict{Symbol, Any}(:domain => :shape, :shape => s, :bc => Dict(1 => :outflow)), ctx)
        return g.get_tag(SVector(1.0, 0.6)), g.get_tag(SVector(-0.01, 0.5)), wall_velocity(g.shape, SVector(1.0, 0.7), 0.3)
    end
    @test string_shape_world() == (5, 1, SVector(0.0, 0.0))
    g0 = GeometricDomain(Tagged(Cuboid((0.0, 0.0), (1.0, 1.0)), t -> t - 1))
    @test_throws ArgumentError g0.get_tag(SVector(-0.1, 0.5))
    # Wedges: behind a convex corner of any angle the wall point is the nearest boundary point (the projections
    # alone stopped on a face at obtuse corners, 15 % off at 120°, and had not converged at acute ones)
    segdist(p, a, b) = (t = clamp(dot(p - a, b - a) / dot(b - a, b - a), 0, 1); norm(p - (a + t * (b - a))))
    for α in (30, 120, 150)
        a  = deg2rad(α)
        gw = GeometricDomain(intersect(Cuboid((-5.0, 0.0), (5.0, 5.0)), HalfSpace((0.0, 0.0), (-sin(a), cos(a)))))
        for x in (SVector(-0.04, -0.07), SVector(-0.1, -0.02), SVector(0.03, -0.05), 0.08 * SVector(cos(a + 0.6), sin(a + 0.6)))
            signed_distance(gw.shape, x) > 0 || continue
            exact = min(segdist(x, SVector(0.0, 0.0), SVector(5.0, 0.0)), segdist(x, SVector(0.0, 0.0), 5 * SVector(cos(a), sin(a))))
            @test isapprox(wall_geometry(gw, x)[2], exact; rtol = 1e-6)
        end
    end
    # a disc decides inside/outside on the squared distance, as the spherical domain did before shapes (the sqrt
    # rounded lattice points one ulp outside onto the circle: N 541 -> 545)
    pgd = ParticleGrid(get_spherical_domain(Float64, (0.0, 0.0), 1.0), (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
    @test all(i -> pgd.core.is_boundary[i] == (sum(abs2, pgd.core.positions[i]) > 1), 1:pgd.meta.N)
    @test pgd.meta.N_interior == count(i -> sum(abs2, pgd.core.positions[i]) <= 1, 1:pgd.meta.N)
    # the builder
    ctx = Dict{Symbol, Any}(:T => Float64, :D => 2)
    gb = HyperCloudCore.build_domain(Dict{Symbol, Any}(:domain => :shape, :shape => shape, :bc => Dict(1 => :outflow)), ctx)
    @test gb.shape === shape && gb.bc_map[1] isa OutflowBC
    @test_throws ErrorException HyperCloudCore.build_domain(Dict{Symbol, Any}(:domain => :shape, :shape => Ball((0f0, 0f0), 1f0)), ctx)
    @test_throws ErrorException HyperCloudCore.build_domain(Dict{Symbol, Any}(:domain => :shape, :shape => Ball((0.0,), 1.0)), ctx)
    gs = HyperCloudCore.build_domain(Dict{Symbol, Any}(:domain => "shape", :shape => "Ball((0.0, 0.0), 1.0)"), ctx)
    @test gs.shape isa Ball
    # The fits' Cholesky factorisation takes an exact square root (StaticArrays' takes `sqrt_fast`, which the device
    # compilers turn into an approximate one: single-precision fits in Float64 on CUDA); same factor as StaticArrays'
    for B in (1, 3, 6), T in (Float64, Float32)
        Xc = SMatrix{B, B, T}(reshape(T.(sin.(1:B * B)), B, B)); Ac = Xc' * Xc + T(0.1) * I
        C1, C2 = cholesky(Symmetric(Ac)), HyperCloudCore._cholesky_sym(Ac)
        @test issuccess(C2) && isapprox(C2.factors, C1.factors; rtol = 16eps(T))
    end
    @test !issuccess(HyperCloudCore._cholesky_sym(SMatrix{2, 2}(1.0, 2.0, 2.0, 1.0)))
    # (on the CPU both roots are exact, so look at the typed code: no fast-math square root, which a device compiler would
    # turn into an approximate one)
    ir_chol = string(Base.code_typed(HyperCloudCore._cholesky_sym, (SMatrix{3, 3, Float64, 9},))[1].first)
    @test occursin("sqrt", ir_chol) && !occursin("fast", ir_chol)
    # the finite-difference curvature of a user shape: right on a smooth wall, zero across a corner (no 1/h garbage)
    struct _UserDisc <: AbstractShape{2, Float64} end
    HyperCloudCore.signed_distance(::_UserDisc, x::SVector{2, Float64}) = sqrt(sum(abs2, x)) - 0.5
    struct _UserSquare <: AbstractShape{2, Float64} end
    HyperCloudCore.signed_distance(::_UserSquare, x::SVector{2, Float64}) =
        (q = abs.(x) .- 0.5; sqrt(sum(abs2, max.(q, 0.0))) + min(maximum(q), 0.0))
    @test boundary_hessian(_UserDisc(), SVector(0.3, 0.4)) ≈ boundary_hessian(Ball((0.0, 0.0), 0.5), SVector(0.3, 0.4)) atol = 1e-6
    @test boundary_hessian(_UserSquare(), SVector(0.5, 0.5)) == zero(SMatrix{2, 2, Float64, 4})
    @test boundary_hessian(_UserSquare(), SVector(0.5, 0.1)) == zero(SMatrix{2, 2, Float64, 4})   # (a flat face)
    # ... also next to the apex of a polygon whose edges are not axis-aligned (two steps agreed there by coincidence:
    # 1/h curvatures at wall points 1-1.5 steps from the vertex); a triangle with apex (0, 0.5), scanned along an edge
    struct _UserTriangle <: AbstractShape{2, Float64} end
    function HyperCloudCore.signed_distance(::_UserTriangle, x::SVector{2, Float64})
        vs = (SVector(0.0, 0.5), SVector(-0.433, -0.25), SVector(0.433, -0.25))
        d, s = Inf, 1.0
        for k in 1:3
            a, b = vs[k], vs[mod1(k + 1, 3)]
            e, w = b - a, x - a
            q = w - e * clamp(dot(w, e) / dot(e, e), 0.0, 1.0)
            d = min(d, sqrt(dot(q, q)))
            (e[1] * w[2] - e[2] * w[1]) < 0 && (s = -s)
        end
        return -s * d
    end
    hfd = eps(Float64)^(1 / 4)
    tri_e = normalize(SVector(-0.433, -0.75))
    @test all(δ -> maximum(abs, boundary_hessian(_UserTriangle(), SVector(0.0, 0.5) + δ * hfd * tri_e)) * hfd <= 0.1,
              range(0.25, 6.0; length = 400))
    # `T` in a string is the run's float type
    g32 = HyperCloudCore.build_domain(Dict{Symbol, Any}(:domain => :shape, :shape => "Ball((T(0), T(0)), T(1))"), Dict{Symbol, Any}(:T => Float32, :D => 2))
    @test g32.shape isa Ball{2, Float32}
    gm = HyperCloudCore.build_domain(Dict{Symbol, Any}(:domain => :shape, :shape => "r = T(0.5); Ball((T(0), T(0)), r)"), Dict{Symbol, Any}(:T => Float32, :D => 2))
    @test gm.shape isa Ball{2, Float32}
    @test HyperCloudCore.build_domain(Dict{Symbol, Any}(:domain => :shape, :shape => "r = T(0.5)\nBall((T(0), T(0)), r)"), Dict{Symbol, Any}(:T => Float32, :D => 2)).shape isa Ball{2, Float32}
    @test_throws ArgumentError HyperCloudCore.build_domain(Dict{Symbol, Any}(:domain => :shape, :shape => "Ball((T(0), T(0)), "), ctx)
    @test_throws ErrorException HyperCloudCore.build_domain(Dict{Symbol, Any}(:domain => :shape), ctx)
    # the former constructor still works, without wall geometry
    legacy = GeometricDomain(Val(:legacy_square), SVector(0.0, 0.0), SVector(1.0, 1.0), SVector(false, false),
                             x -> all(0 .<= x .<= 1), x -> all(0 .<= x .<= 1) ? 0 : 1, Dict{Int, AbstractBoundaryCondition}())
    @test legacy.shape === nothing
    HyperCloudCore.domain_volume(::GeometricDomain{Val{:legacy_square}}) = 1.0
    pgl = ParticleGrid(legacy, (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
    @test all(isnan, view(pgl.core.wall_distances, 1:pgl.meta.N)) && all(x -> all(isnan, x), view(pgl.core.normals, 1:pgl.meta.N))
end

@testset "Ghost states from one-sided fits: ExtrapolationBC and MirrorBC" begin
    dx = 1 / 20
    f(x) = 1 + 2x[1] + 3x[2] + 0.5x[1]^2 - x[1] * x[2] + 0.25x[2]^2
    eq     = LinearAdvection(((1.0,), (0.7,)), Float64)
    interp = MUSCL(Float64, 2, 1, 3, NoLimiter(), RusanovFlux())
    ts     = GeneralRKTimeStepper(eq, interp, MOOD(), RK3_SSP_Tableau(Float64))
    negate(eq, U, wall) = -U
    function make(bc_map; seed = 1)
        geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); bc_map = bc_map)
        pg   = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 1; randomness = (0.2dx, 0.2dx), rng = MersenneTwister(seed))
        for i in 1:pg.meta.N; pg.rhos[i] = State{1, Float64}(f(pg.core.positions[i])); end
        return pg
    end
    function apply(pg)
        buf = copy(pg.rhos)
        for i in 1:pg.meta.N; pg.core.is_boundary[i] && (buf[i] = State{1, Float64}(99.0)); end
        HyperCloudCore.apply_boundary_conditions!(pg, buf, ts, eq, 0.0)
        return buf
    end
    mirror(pg, i) = pg.core.positions[i] - 2 * pg.core.wall_distances[i] * pg.core.normals[i]
    ghosts(pg) = findall(view(pg.core.is_boundary, 1:pg.meta.N))

    @testset "Exact for quadratics at degree 2 (every ghost, including the outermost layer and the corners)" begin
        for seed in 1:3
            pg = make(Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(; degree = 2, bounded = false), 2 => ExtrapolationBC(2),
                                                           3 => MirrorBC(negate; degree = 2, bounded = false), 4 => ExtrapolationBC(2)); seed = seed)
            buf = apply(pg)
            for i in ghosts(pg)
                t = pg.core.tags[i]
                ref = t == 1 ? f(mirror(pg, i)) : t == 3 ? -f(mirror(pg, i)) : f(pg.core.positions[i])
                @test buf[i][1] ≈ ref atol = 1e-10
            end
            @test all(i -> buf[i] == pg.rhos[i], interior_indices(pg))
        end
    end

    @testset "Degree 1 is first order on a quadratic; degree 0 is a weighted average" begin
        pg  = make(Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(; degree = 1, bounded = false), 2 => ExtrapolationBC(1), 3 => ExtrapolationBC(0), 4 => OutflowBC()))
        buf = apply(pg)
        e1 = maximum(abs(buf[i][1] - f(pg.core.positions[i])) for i in ghosts(pg) if pg.core.tags[i] == 2)
        e0 = maximum(abs(buf[i][1] - f(pg.core.positions[i])) for i in ghosts(pg) if pg.core.tags[i] == 3)
        @test 1e-4 < e1 < 0.05 < e0 < 1.0
        lo, hi = extrema(buf[i][1] for i in interior_indices(pg))
        @test all(i -> pg.core.tags[i] != 3 || lo <= buf[i][1] <= hi, ghosts(pg))          # a convex combination of interior states
        # linear fields are exact at degree 1, in the mirror as well
        for i in 1:pg.meta.N; pg.rhos[i] = State{1, Float64}(1 + 2pg.core.positions[i][1] - pg.core.positions[i][2]); end
        buf = apply(pg)
        g(x) = 1 + 2x[1] - x[2]
        @test all(i -> pg.core.tags[i] in (3, 4) || isapprox(buf[i][1], pg.core.tags[i] == 1 ? g(mirror(pg, i)) : g(pg.core.positions[i]); atol = 1e-12), ghosts(pg))
    end

    @testset "Bounded mirror: within the range of its data, exact where that range contains the value" begin
        pg  = make(Dict{Int, AbstractBoundaryCondition}(t => MirrorBC(; degree = 2) for t in 1:4))
        buf = apply(pg)
        lo, hi = extrema(buf[i][1] for i in interior_indices(pg))
        @test all(i -> lo <= buf[i][1] <= hi, ghosts(pg))
        n_exact = count(i -> isapprox(buf[i][1], f(mirror(pg, i)); atol = 1e-10), ghosts(pg))
        @test n_exact > 0.9 * length(ghosts(pg))                  # the clamp acts only on ghosts whose mirror point is shallower than every datum
        @test MirrorBC() isa MirrorBC{1, Nothing, true} && MirrorBC(; bounded = false) isa MirrorBC{1, Nothing, false}
    end

    @testset "The donor's MOOD order caps the degree" begin
        pg = make(Dict{Int, AbstractBoundaryCondition}(t => ExtrapolationBC(2) for t in 1:4))
        fill!(view(pg.core.particle_orders, 1:pg.meta.N), 2)      # second order: linear fits only
        buf = apply(pg)
        e = maximum(abs(buf[i][1] - f(pg.core.positions[i])) for i in ghosts(pg))
        @test 1e-4 < e < 0.1
        fill!(view(pg.core.particle_orders, 1:pg.meta.N), 0)      # 0 = never set: no cap
        buf = apply(pg)
        @test maximum(abs(buf[i][1] - f(pg.core.positions[i])) for i in ghosts(pg)) < 1e-10
    end

    @testset "A ghost without an interior particle in reach keeps its state" begin
        pg = make(Dict{Int, AbstractBoundaryCondition}(t => ExtrapolationBC(1) for t in 1:4))
        fill!(view(pg.core.is_boundary, 1:pg.meta.N), true)
        buf = fill(State{1, Float64}(99.0), pg.meta.N)
        HyperCloudCore.apply_boundary_conditions!(pg, buf, ts, eq, 0.0)
        @test all(buf[i][1] == 99.0 for i in 1:pg.meta.N)
    end

    @testset "Backends agree; the launch does not allocate" begin
        bc  = Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC(negate; degree = 2), 2 => ExtrapolationBC(2), 3 => MirrorBC(; degree = 1), 4 => ExtrapolationBC(0))
        pg  = make(bc)
        ref = apply(pg)
        try
            set_backend!(ThreadsBackend())
            # Same kernel body, but compiled anew for each backend's loop: where LLVM fuses the `muladd`s of the fit
            # (moment matrix, Cholesky, solves) into FMAs can differ, and the degree-2 one-sided fits at the
            # ExtrapolationBC wall are ill-conditioned (moment-matrix condition numbers up to ~1e5, weights summing in
            # absolute value to ~35x the result), so a 1-ulp change moves a ghost by a few hundred ulps (3.5e-13 on
            # data of size 6 on a CI runner; KA differs by up to ~1000 ulps). No race: the fit reads only interior
            # states and writes only ghosts, and each backend is bitwise reproducible. cond * eps ≈ 3e-11 bounds it.
            thr = apply(pg)
            @test isapprox(first.(thr), first.(ref); rtol = 1e-10)
            set_backend!(KABackend(HyperCloudCore.KA.CPU(); workgroupsize = 32))
            dev = apply(pg)
            @test all(isapprox(dev[i][1], ref[i][1]; atol = 1e-12) for i in 1:pg.meta.N)
        finally
            set_backend!(PolyesterBackend())
        end
        buf = copy(pg.rhos)
        alloc_of(cond, tag) = (cond(pg, buf, tag, ts, eq, 0.0); @allocated cond(pg, buf, tag, ts, eq, 0.0))   # function barrier: a concrete `cond`
        # The arguments and the launch on the concrete backend, which is what may not allocate. The whole call goes
        # through `foreach_particle` on the abstract `get_backend()`, which is inferred only while `foreach_particle`
        # has the package's three methods: a test backend of another group (`block_helpers.jl`), defined earlier in the
        # same process (HYPERCLOUDCORE_TEST_JOBS=1), turns it into a dynamic call that boxes the arguments (384 bytes).
        args_alloc(cond, tag) = (HyperCloudCore._ghost_fit_args(cond, pg, buf, tag, eq, 0.0);
                                 @allocated HyperCloudCore._ghost_fit_args(cond, pg, buf, tag, eq, 0.0))
        launch_alloc(args) = (foreach_particle(HyperCloudCore._ghost_fit_body!, PolyesterBackend(), pg.meta.N, args);
                              @allocated foreach_particle(HyperCloudCore._ghost_fit_body!, PolyesterBackend(), pg.meta.N, args))
        own_methods = length(methods(foreach_particle)) == 3
        for (tag, cond) in bc                                      # (the Dict loop of apply_boundary_conditions! itself allocates)
            @test args_alloc(cond, tag) == 0
            @test launch_alloc(HyperCloudCore._ghost_fit_args(cond, pg, buf, tag, eq, 0.0)) == 0
            own_methods && @test alloc_of(cond, tag) == 0
        end
    end

    @testset "A MirrorBC needs a shape; an operator must be a bits type; degrees 0-5" begin
        legacy = GeometricDomain(Val(:legacy_square), SVector(0.0, 0.0), SVector(1.0, 1.0), SVector(false, false),
                                 x -> all(0 .<= x .<= 1), x -> all(0 .<= x .<= 1) ? 0 : 1,
                                 Dict{Int, AbstractBoundaryCondition}(1 => MirrorBC()))
        @test_throws ArgumentError ParticleGrid(legacy, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 1)
        @test requires_shape(MirrorBC()) && !requires_shape(ExtrapolationBC()) && !requires_shape(OutflowBC())
        v = [1.0]
        @test_throws ArgumentError MirrorBC((eq, U, w) -> U * v[1])
        @test_throws ArgumentError ExtrapolationBC(6)
        @test_throws ArgumentError MirrorBC(; degree = -1)
        @test MirrorBC(negate; degree = 3) isa MirrorBC{3, typeof(negate)}
    end

    @testset "A wall of a 2-D channel: the bounded mirror stays bounded and beats the donor copy" begin
        # Advection along the walls (velocity (1, 0)) of a Gaussian centred on the bottom wall: its even extension is
        # exact, the wall values are O(1), the exact solution only translates. The walls (tags 3, 4) are symmetry
        # planes: MirrorBC without an operator. A long run (one period) at the scheme's own time step.
        eqx = LinearAdvection(((1.0,), (0.0,)), Float64)
        u0(x, t) = exp(-((mod(x[1] - t, 1.0) - 0.5)^2 + x[2]^2) / 0.02)
        function run(bc, N, order, tab; tend = 1.0)
            h    = 1 / N
            geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = (true, false),
                                          bc_map = Dict{Int, AbstractBoundaryCondition}(3 => bc, 4 => bc))
            pg   = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1; randomness = (0.2h, 0.2h), rng = MersenneTwister(7))
            for i in 1:pg.meta.N; pg.rhos[i] = State{1, Float64}(u0(pg.core.positions[i], 0.0)); end
            interp = MUSCL(Float64, 2, 1, order, NoLimiter(), RusanovFlux())
            ts  = GeneralRKTimeStepper(eqx, interp, MOOD(), tab)
            dt  = 0.5 * get_time_step(pg, eqx, interp)
            t   = 0.0
            while t < tend - 1e-12
                d = min(dt, tend - t); ts(eqx, pg, t, d); t += d
            end
            err = maximum(abs(pg.rhos[i][1] - u0(pg.core.positions[i], t)) for i in interior_indices(pg))
            return err, maximum(abs(pg.rhos[i][1]) for i in 1:pg.meta.N)
        end
        e_mirror, m_mirror = run(MirrorBC(; degree = 2), 20, 3, RK3_SSP_Tableau(Float64))
        @test m_mirror <= 1.05
        e5, m5 = run(MirrorBC(; degree = 2), 20, 5, RK4_SSP_Tableau(Float64))          # unbounded: 1.25 at t = 1, 2.4 at t = 2
        @test m5 <= 1.05 && e5 < 1.0
        # ... and converges on the jittered cloud. With the ghosts the jitter used to push just across the wall (half
        # of the wall row, down to 1e-3 h outside) the error stalled at 0.17 for N = 20, 40, 80 at t = 0.25 (and grew
        # in time); the point generator now reflects them back inside
        e40, _ = run(MirrorBC(; degree = 2), 40, 3, RK3_SSP_Tableau(Float64); tend = 0.25)
        e80, _ = run(MirrorBC(; degree = 2), 80, 3, RK3_SSP_Tableau(Float64); tend = 0.25)
        @test e80 < 0.75 * e40 && e80 < 0.05
        e_copy80, _ = run(OutflowBC(), 80, 3, RK3_SSP_Tableau(Float64); tend = 0.25)
        @test e80 < e_copy80                                                       # the mirror beats the donor copy
        # A wall 0.1h above a lattice row, no jitter: that row's points used to be ghosts 0.1h outside, whose mirror
        # points fell between the wall and the first interior row (0.23/0.28/0.33 at N = 20/40/80); they are snapped
        # onto the wall now, and the mirror converges (0.17/0.033/0.014)
        function run_off(N)
            h  = 1 / N
            y0 = 0.1h
            u(x, t) = exp(-((mod(x[1] - t, 1.0) - 0.5)^2 + (x[2] - y0)^2) / 0.02)
            shape = intersect(Tagged(Cuboid((0.0, 0.0), (1.0, 1.0); open = (true, false)), 4), Tagged(HalfSpace((0.0, y0), (0.0, -1.0)), 3))
            bc = MirrorBC(; degree = 2)
            pg = ParticleGrid(GeometricDomain(shape; is_periodic = (true, false), mins = (0.0, 0.0), maxs = (1.0, 1.0),
                                              bc_map = Dict{Int, AbstractBoundaryCondition}(3 => bc, 4 => bc)),
                              (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
            @test all(i -> !pg.core.is_boundary[i] || pg.core.wall_distances[i] >= h / 2 - 1e-12, 1:pg.meta.N)
            for i in 1:pg.meta.N; pg.rhos[i] = State{1, Float64}(u(pg.core.positions[i], 0.0)); end
            interp = MUSCL(Float64, 2, 1, 3, NoLimiter(), RusanovFlux())
            ts = GeneralRKTimeStepper(eqx, interp, MOOD(), RK3_SSP_Tableau(Float64))
            dt = 0.5 * get_time_step(pg, eqx, interp); t = 0.0
            while t < 0.25 - 1e-12; d = min(dt, 0.25 - t); ts(eqx, pg, t, d); t += d; end
            return maximum(abs(pg.rhos[i][1] - u(pg.core.positions[i], t)) for i in interior_indices(pg))
        end
        eo40, eo80 = run_off(40), run_off(80)
        @test eo80 < 0.6 * eo40 && eo80 < 0.025
        # Ghost gradients: boundary particles take part in the gather pass, so both sides of a wall pair are
        # reconstructed. With the ghost side piecewise constant the wall rows were first order, and the mirror fed
        # that back: exact ghost values 4.1e-2 -> 1.4e-2 (N = 40 -> 80, t = 0.5, order 1.5) and the mirror 1.9x the
        # exact-ghost error; now 4.7e-2 -> 8.7e-3 (order 2.4) and the mirror within 1.2x
        struct ExactGhosts <: AbstractBoundaryCondition end
        function (::ExactGhosts)(pg, buf, tag, ts, eq, t, ref)
            for i in 1:pg.meta.N
                (pg.core.is_boundary[i] && pg.core.tags[i] == tag) && (buf[i] = State{1, Float64}(u0(pg.core.positions[i], t)))
            end
            return nothing
        end
        function run_lattice(bc, N; mood = MOOD(), drops = nothing)
            h    = 1 / N
            geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = (true, false),
                                          bc_map = Dict{Int, AbstractBoundaryCondition}(3 => bc, 4 => bc))
            pg   = ParticleGrid(geom, (h, h), ExponentialWeightFunction(1.0, 2.5h), 1)
            for i in 1:pg.meta.N; pg.rhos[i] = State{1, Float64}(u0(pg.core.positions[i], 0.0)); end
            interp = MUSCL(Float64, 2, 1, 3, NoLimiter(), RusanovFlux())
            ts = GeneralRKTimeStepper(eqx, interp, mood, RK3_SSP_Tableau(Float64))
            dt = 0.5 * get_time_step(pg, eqx, interp); t = 0.0
            while t < 0.5 - 1e-12
                d = min(dt, 0.5 - t); ts(eqx, pg, t, d); t += d
                drops === nothing || (drops[] += count(i -> ts.work.triggered_step[i] && pg.core.positions[i][2] < 2.5h, interior_indices(pg)))
            end
            return maximum(abs(pg.rhos[i][1] - u0(pg.core.positions[i], t)) for i in interior_indices(pg))
        end
        ex40, ex80 = run_lattice(ExactGhosts(), 40), run_lattice(ExactGhosts(), 80)
        @test ex80 < 0.25 * ex40
        @test run_lattice(MirrorBC(; degree = 2), 80) < 1.3 * ex80
        # The ghosts' gradients and curvatures enter MOODu2's smooth-extremum test of the wall rows. With zero ghost
        # curvatures the test always failed there and MOODu2 acted as MOODu1 on the first rows: MOODu2(1e-4) with a
        # mirror, N = 40, dropped orders 4.2 times per step on the wall rows (error 0.21); now never (0.068)
        nd = Ref(0)
        @test run_lattice(MirrorBC(; degree = 2), 40; mood = MOOD(MOODu2(1e-4)), drops = nd) < 0.1
        @test nd[] == 0
    end

    @testset "Jitter does not push interior points across a wall" begin
        # the jittered grid has the interior points of the unjittered one (none became a ghost on the wall), and the
        # ghosts of a box keep their lattice distance from it (rows at h, 2h, ... minus the jitter)
        geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0))
        pg0  = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 1)
        for jit in (0.2, 0.45)
            pgj = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 1; randomness = (jit * dx, jit * dx), rng = MersenneTwister(2))
            @test pgj.meta.N_interior == pg0.meta.N_interior
            @test all(i -> !pgj.core.is_boundary[i] || pgj.core.wall_distances[i] >= (1 - jit) * dx - 1e-12, 1:pgj.meta.N)
            @test all(i -> pgj.core.is_boundary[i] || pgj.core.wall_distances[i] <= 0, 1:pgj.meta.N)
        end
        # walls off the lattice: points less than h/2 outside are snapped onto the wall, no ghost is closer than h/2
        for g in (get_rectangular_domain(Float64, (0.0, 0.0), (1.03, 1.0)), get_spherical_domain(Float64, (0.0, 0.0), 1.0))
            for jit in (0.0, 0.2)
                p = ParticleGrid(g, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 1; randomness = (jit * dx, jit * dx), rng = MersenneTwister(4))
                @test all(i -> !p.core.is_boundary[i] || p.core.wall_distances[i] >= dx / 2 - 1e-12, 1:p.meta.N)
                @test all(i -> p.core.is_boundary[i] || p.core.wall_distances[i] <= 0, 1:p.meta.N)
                xs = view(p.core.positions, 1:p.meta.N)
                @test jit > 0 || minimum(sum(abs2, xs[i] - xs[j]) for i in eachindex(xs) for j in (i + 1):length(xs)) >= (dx / 2 - 1e-12)^2
                # snapped points (on the wall) keep dx/4 from every other particle, also on a jittered cloud
                onwall = [i for i in eachindex(xs) if abs(p.core.wall_distances[i]) <= 1e-12]
                @test isempty(onwall) || minimum(sum(abs2, xs[i] - xs[j]) for i in onwall for j in eachindex(xs) if j != i) >= (dx / 4 - 1e-12)^2
            end
        end
        # a case where snapped points landed next to jittered interior ones before the clash check included them
        # (0.19h apart); now they keep h/4
        hj = 0.037
        pj = ParticleGrid(GeometricDomain(Ball((0.0, 0.0), 1.0)), (hj, hj), ExponentialWeightFunction(1.0, 2.5hj), 1;
                          randomness = (0.3hj, 0.3hj), rng = MersenneTwister(3))
        xj = view(pj.core.positions, 1:pj.meta.N)
        wj = [i for i in eachindex(xj) if abs(pj.core.wall_distances[i]) <= 1e-12]
        @test !isempty(wj) && minimum(sum(abs2, xj[i] - xj[j]) for i in wj for j in eachindex(xj) if j != i) >= (hj / 4 - 1e-12)^2
        # also behind a curved wall: no jittered interior point ends up outside the disc
        pgd = ParticleGrid(get_spherical_domain(Float64, (0.0, 0.0), 1.0), (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1)
        pgdj = ParticleGrid(get_spherical_domain(Float64, (0.0, 0.0), 1.0), (0.1, 0.1), ExponentialWeightFunction(1.0, 0.25), 1;
                            randomness = (0.03, 0.03), rng = MersenneTwister(3))
        @test pgdj.meta.N_interior >= pgd.meta.N_interior - count(i -> !pgd.core.is_boundary[i] && pgd.core.wall_distances[i] > -0.03, 1:pgd.meta.N)
    end

    @testset "Degree fallback is monotone; 3-D degree cap; Float32 3-D" begin
        # 1-D, R = 3.5Δx: the wall donor carries degree 1 only, its neighbours degree 3; degree 4 used to fall back to
        # what the wall donor supports (degree 1) while degree 3 found the better donor. Now both fit degree 3: exact
        # for cubics.
        f3(x) = 1 + x[1] - 2x[1]^2 + 3x[1]^3
        g1 = get_rectangular_domain(Float64, (0.0,), (1.0,); bc_map = Dict{Int, AbstractBoundaryCondition}(1 => ExtrapolationBC(4), 2 => ExtrapolationBC(3)))
        p1 = ParticleGrid(g1, (0.05,), ExponentialWeightFunction(1.0, 3.5 * 0.05), 1)
        for i in 1:p1.meta.N; p1.rhos[i] = State{1, Float64}(f3(p1.core.positions[i])); end
        b1 = copy(p1.rhos)
        for (tag, bc) in g1.bc_map; bc(p1, b1, tag, nothing, nothing, 0.0); end
        @test all(i -> !p1.core.is_boundary[i] || isapprox(b1[i][1], f3(p1.core.positions[i]); atol = 1e-8), 1:p1.meta.N)
        # degrees 4-5 are capped at 3 in 3-D (they would need an allocating, host-only Cholesky in the kernel)
        @test HyperCloudCore._ghost_degree(Val(5), Val(3)) === Val(3) && HyperCloudCore._ghost_degree(Val(5), Val(2)) === Val(5)
        # Float32 3-D degree 2: the extrapolated ghosts of a quadratic to Float32 accuracy on the CPU backends (a
        # miscompile of the fit kernel by Julia 1.13.3 / LLVM 20 gave errors of 2-7 on data of size 4, depending on the
        # thread count; the out-of-line moment accumulation avoids that code shape, this test guards it)
        T  = Float32
        q3(x) = 1 + x[1] + x[2] + x[3] + x[1]^2 - x[2] * x[3]
        g3 = get_rectangular_domain(T, (0.0, 0.0, 0.0), (1.0, 1.0, 1.0); bc_map = Dict{Int, AbstractBoundaryCondition}(t => ExtrapolationBC(2) for t in 1:6))
        p3 = ParticleGrid(g3, (T(0.1), T(0.1), T(0.1)), ExponentialWeightFunction(T(1), T(0.25)), 1; randomness = (T(0.02), T(0.02), T(0.02)),
                          rng = MersenneTwister(1))
        for i in 1:p3.meta.N; p3.rhos[i] = State{1, T}(T(q3(Float64.(p3.core.positions[i])))); end
        eq3 = LinearAdvection(((1.0,), (1.0,), (1.0,)), T)
        b3 = copy(p3.rhos)
        for (tag, bc) in g3.bc_map; bc(p3, b3, tag, nothing, eq3, 0.0); end
        @test maximum(i -> p3.core.is_boundary[i] ? abs(b3[i][1] - q3(Float64.(p3.core.positions[i]))) : 0.0, 1:p3.meta.N) < 0.05
    end
end

@testset "Butcher tableaus" begin
    explicit = (RK1_Euler_Tableau, RK2_SSP_Tableau, RK2_Ralston_Tableau, RK3_SSP_Tableau, RK4_Classical_Tableau, RK4_SSP_Tableau)
    imex     = (IMEX_Euler_Tableau, IMEX_ARS233_Tableau, IMEX_ARS222_Tableau, IMEX_PRSSP3_Tableau, IMEX_SSP2332_Tableau)

    for make in (explicit..., imex...)
        bt = make(Float64)
        s  = HyperCloudCore.num_stages(bt)
        @test bt isa IMEXButcherTableau{Float64}
        @test size(bt.a) == size(bt.a_t) == (s, s)
        @test sum(bt.b_t) ≈ 1.0                                    # explicit part is consistent
        @test all(i -> isapprox(sum(bt.a_t[i, :]), bt.c_t[i]; atol = 1e-14), 1:s)
    end
    for make in explicit
        bt = make(Float64)
        @test all(iszero, bt.a) && all(iszero, bt.b)               # zero implicit part
    end
    # Order conditions of the explicit tableaus (the highest order p ≤ 4 whose conditions hold to round-off)
    function rk_order(bt)
        A, b, c = Matrix(bt.a_t), Vector(bt.b_t), Vector(bt.c_t)
        conds = ([sum(b) - 1], [b' * c - 1/2], [b' * (c .^ 2) - 1/3, b' * (A * c) - 1/6],
                 [b' * (c .^ 3) - 1/4, b' * (c .* (A * c)) - 1/8, b' * (A * (c .^ 2)) - 1/12, b' * (A * (A * c)) - 1/24])
        p = 0
        for (q, res) in enumerate(conds)
            maximum(abs, res) < 1e-13 || break
            p = q
        end
        return p
    end
    @test rk_order(RK1_Euler_Tableau(Float64)) == 1 && rk_order(RK2_SSP_Tableau(Float64)) == 2
    @test rk_order(RK3_SSP_Tableau(Float64)) == 3 && rk_order(RK4_Classical_Tableau(Float64)) == 4
    @test rk_order(RK4_SSP_Tableau(Float64)) == 4 && HyperCloudCore.num_stages(RK4_SSP_Tableau(Float64)) == 5
    # ... and the observed order on y' = -2 t y (y = exp(-t²)) with the explicit tableau applied by hand
    function ode_error(bt, dt)
        A, b, c = Matrix(bt.a_t), Vector(bt.b_t), Vector(bt.c_t); s = length(b)
        f(t, y) = -2t * y
        y = 1.0; t = 0.0
        while t < 1.0 - 1e-12
            k = zeros(s)
            for i in 1:s
                k[i] = f(t + c[i] * dt, y + dt * sum(A[i, j] * k[j] for j in 1:i-1; init = 0.0))
            end
            y += dt * sum(b .* k); t += dt
        end
        return abs(y - exp(-1.0))
    end
    for (make, order) in ((RK3_SSP_Tableau, 3), (RK4_Classical_Tableau, 4), (RK4_SSP_Tableau, 4))
        eoc = log2(ode_error(make(Float64), 0.05) / ode_error(make(Float64), 0.025))
        @test abs(eoc - order) < 0.2
    end
    @test build_tableau(Dict{Symbol, Any}(:stepper => :RK4SSP), Dict{Symbol, Any}(:T => Float64)).b_t ≈ RK4_SSP_Tableau(Float64).b_t
    for make in imex
        @test sum(make(Float64).b) ≈ 1.0
    end
    # Order conditions of the IMEX pairs (partitioned RK conditions: every combination of the explicit and
    # implicit weights, nodes and matrices), up to the claimed order, and the nodes are the row sums
    function imex_residuals(bt)
        A, At = Matrix(bt.a), Matrix(bt.a_t)
        bs, cs, As = (Vector(bt.b_t), Vector(bt.b)), (Vector(bt.c_t), Vector(bt.c)), (At, A)
        o1 = [sum(b) - 1 for b in bs]
        o2 = [b' * c - 1/2 for b in bs for c in cs]
        o3 = vcat([b' * (c .* c2) - 1/3 for b in bs for c in cs for c2 in cs],
                  [b' * (Am * c) - 1/6 for b in bs for Am in As for c in cs])
        nodes = max(maximum(abs, vec(sum(A; dims = 2)) - cs[2]), maximum(abs, vec(sum(At; dims = 2)) - cs[1]))
        return maximum(abs, o1), maximum(abs, o2), maximum(abs, o3), nodes
    end
    for (make, order) in ((IMEX_Euler_Tableau, 1), (IMEX_ARS222_Tableau, 2), (IMEX_ARS233_Tableau, 3),
                          (IMEX_PRSSP3_Tableau, 2), (IMEX_SSP2332_Tableau, 2)), T in (Float64, Float32)
        r1, r2, r3, nodes = imex_residuals(make(T))
        tol = 10eps(T)
        @test nodes < tol
        @test r1 < tol
        order >= 2 && @test r2 < tol
        order >= 3 && @test r3 < tol
        order == 2 && @test r3 > 1e-3                       # the claimed order is the actual one
    end
    @test num_stages(IMEX_ARS222_Tableau(Float64)) == 3 && iszero(IMEX_ARS222_Tableau(Float64).a[1, 1])
    @test_throws AssertionError IMEXButcherTableau([1.0 1.0; 0.0 1.0], zeros(2, 2), [1.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.5, 0.5])
    @test_throws AssertionError IMEXButcherTableau(zeros(2, 2), [0.0 1.0; 0.0 0.0], [0.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.5, 0.5])
end

@testset "MOOD kernel" begin
    pg = make_pg_1d(40)
    N  = pg.meta.N
    @test N == 40                                   # periodic axis: no duplicated seam point
    eq = make_advection_1d()
    interp = MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux())
    orders = pg.core.particle_orders
    nb_r, nb_i = pg.neighbor.ranges, pg.neighbor.indices

    # Every particle on the uniform periodic grid has the same symmetric neighbourhood
    n_nb = length(nb_r[20])
    @test n_nb == 4                                 # range 2.5 dx → ±1, ±2

    @testset "Interface orders" begin
        i  = 10
        j  = i + 2                                   # a neighbour of i
        k  = i - 2                                   # another neighbour, not adjacent to j
        fill!(orders, 3); orders[j] = 1
        @test HyperCloudCore._get_interface_orders(EPD0(),       pg, i, j) == (3, 1)
        @test HyperCloudCore._get_interface_orders(StrictEPD0(), pg, i, j) == (3, 1)
        @test HyperCloudCore._get_interface_orders(EPD1(),       pg, i, j) == (1, 1)
        @test HyperCloudCore._get_interface_orders(EPD1(),       pg, i, k) == (3, 3)
        @test HyperCloudCore._get_interface_orders(EPD2(),       pg, i, k) == (1, 1)   # j ∈ N(i) lowers nbmin(i)
    end

    @testset "Order reach" begin
        @test order_reach(interp, EPD0()) == 1
        @test order_reach(interp, EPD1()) == 1
        @test order_reach(interp, EPD2()) == 2
        @test order_reach(CentralDivergence(Float64, 1, 1, 2), EPD2()) == 0
        @test divergence_degree(interp) == 3                       # MUSCL3: the divergence is fitted with degree 3
        @test divergence_degree(CentralDivergence(Float64, 1, 1, 2)) == 2
    end

    @testset "Mask expansion" begin
        mask, scratch = zeros(Bool, N), zeros(Bool, N)
        mask[7] = true
        HyperCloudCore.expand_mask!(mask, scratch, pg, 1)
        @test count(mask) == 1 + n_nb
        HyperCloudCore.expand_mask!(mask, scratch, pg, 1)
        @test count(mask) == 1 + 2n_nb
    end

    @testset "Forcing halo uses the snapshot (no cascade)" begin
        p = 20
        fill!(orders, 3)
        orders[p] = 1                                          # p dropped to 1 in this pass
        triggered = zeros(Bool, N); triggered[p] = true
        snapshot  = copy(orders)
        changed   = zeros(Bool, N)
        nbs = [nb_i[k] for k in nb_r[p]]
        @test HyperCloudCore.forces_neighbours(StrictEPD0()) && !HyperCloudCore.forces_neighbours(EPD2())
        @test all(HyperCloudCore.forced_order(StrictEPD0(), j, pg, triggered, snapshot) == 1 for j in nbs)
        @test HyperCloudCore.forced_order(StrictEPD0(), p + 3, pg, triggered, snapshot) == 3
        @test HyperCloudCore.forced_order(EPD2(), nbs[1], pg, triggered, snapshot) == 3
        HyperCloudCore.force_neighbours!(StrictEPD0(), pg, triggered, snapshot, orders, changed)
        @test all(orders[j] == 1 for j in nbs)
        @test all(changed[j] for j in nbs)
        @test orders[p + 3] == 3 && !changed[p + 3]           # two hops away: untouched
        @test count(changed) == n_nb && !changed[p]            # p itself is not "changed" by forcing
        # A neighbour that dropped itself (to 2) is forced down to 1 from the snapshot, not from p's new value
        q = nbs[1]
        fill!(orders, 3); orders[p] = 1; orders[q] = 2; fill!(changed, false)
        triggered[q] = true; snapshot = copy(orders)
        HyperCloudCore.force_neighbours!(StrictEPD0(), pg, triggered, snapshot, orders, changed)
        @test orders[q] == 1 && changed[q]
        @test all(orders[j] == 1 for j in nbs)
        # EPD* strategies never force
        fill!(orders, 3); fill!(changed, false)
        HyperCloudCore.force_neighbours!(EPD2(), pg, triggered, snapshot, orders, changed)
        @test all(==(3), orders) && !any(changed)
    end

    @testset "Forced drops are marked for mood_flags and counted by the diagnostics" begin
        p = 20
        fill!(orders, 3); orders[p] = 1
        triggered = zeros(Bool, N); triggered[p] = true
        snapshot, changed = copy(orders), zeros(Bool, N)
        tstep = zeros(Bool, N); tstep[p] = true               # (the drop pass marked p itself)
        drops, floor_rej = zeros(Int32, N), zeros(Int32, N)
        HyperCloudCore.force_neighbours!(StrictEPD0(), pg, triggered, snapshot, orders, changed, tstep, (drops, floor_rej))
        nbs = [nb_i[k] for k in nb_r[p]]
        @test all(tstep[j] for j in nbs) && count(tstep) == 1 + n_nb
        @test all(drops[j] == 2 for j in nbs) && sum(drops) == 2n_nb && all(iszero, floor_rej)
    end

    @testset "detect_and_drop! terminates at order 1" begin
        ts = GeneralRKTimeStepper(eq, interp, MOOD(EPD1(), OnlyMOOD()), RK3_SSP_Tableau(Float64))
        update_size!(ts, N, length(nb_i), false)
        update_size!(interp, N)
        fill!(orders, 3)
        fill!(ts.work.dirty, false); fill!(ts.work.triggered_step, false)   # resize! leaves them undefined
        f = (full) -> HyperCloudCore.detect_and_drop!(ts.mood, ts.work, interp, pg, pg.rhos, pg.rhos, full)
        @test f(true)  == true  && all(==(2), view(orders, 1:N))
        @test f(false) == false                              # dirty mask empty → nobody checked
        fill!(ts.work.dirty, true)
        @test f(false) == true  && all(==(1), view(orders, 1:N))
        @test f(true)  == false && all(==(1), view(orders, 1:N))   # order-1 particles are never flagged
        @test all(view(ts.work.triggered_step, 1:N))
        # NoMOOD short-circuits
        ts0 = GeneralRKTimeStepper(eq, interp, MOOD(), RK3_SSP_Tableau(Float64))
        update_size!(ts0, N, length(nb_i), false)
        @test HyperCloudCore.detect_and_drop!(ts0.mood, ts0.work, interp, pg, pg.rhos, pg.rhos, true) == false
    end

    @testset "detect_and_drop! flags inadmissible candidates (PAD)" begin
        ts = GeneralRKTimeStepper(eq, interp, MOOD(EPD1(), MOODu1(0.0)), RK3_SSP_Tableau(Float64))
        update_size!(ts, N, length(nb_i), false)
        update_size!(interp, N)
        fill!(ts.work.dirty, false); fill!(ts.work.triggered_step, false)
        q = findfirst(i -> !pg.core.is_boundary[i], 1:N)
        cand = copy(pg.rhos); cand[q] = cand[q] * NaN        # passes the DMP: comparisons with NaN are false
        f = (; kw...) -> (fill!(orders, 3); HyperCloudCore.detect_and_drop!(ts.mood, ts.work, interp, pg, pg.rhos, cand, true; kw...))
        @test f() == false                                   # without an equation: no PAD
        @test f(eq = eq) == true && orders[q] == 2 && count(==(2), view(orders, 1:N)) == 1
        @test is_admissible(eq, pg.rhos[q]) && !is_admissible(eq, cand[q])
    end
end

@testset "MOODu2: smooth extrema, plateaus and jumps (2-D)" begin
    # A 2-D periodic lattice with hand-set states and curvature coefficients: the criterion is tested on its own.
    n    = 20
    dx   = 1 / n
    geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
    pg   = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 2)
    N    = pg.meta.N
    muscl = MUSCL(Float64, 2, 2, 3, NoLimiter(), RusanovFlux())
    update_size!(muscl, N)
    fill!(pg.core.particle_orders, 3)
    pos(i) = pg.core.positions[i]
    nearest(c) = argmin(i -> sum(abs2, pos(i) - Space{2, Float64}(c)), 1:N)

    # Component fields with their second derivatives (∂xx, ∂yy); the cached coefficients D+1, D+2 are curvatures
    function set_fields!(f1, d1, f2, d2)
        for i in 1:N
            x = pos(i)
            pg.rhos[i] = State{2, Float64}(f1(x), f2(x))
            c1, c2 = d1(x), d2(x)
            muscl.gradients[i] = SVector{5, State{2, Float64}}(zero(State{2, Float64}), zero(State{2, Float64}),
                State{2, Float64}(c1[1], c2[1]), State{2, Float64}(c1[2], c2[2]), zero(State{2, Float64}))
        end
    end
    U = pg.rhos
    function flags(crit, p, cand)
        mood  = MOOD(EPD2(), crit)
        range = HyperCloudCore._global_range(crit, U, N)
        return HyperCloudCore._criterion_flags(mood, muscl, p, U[p], pg.neighbor.ranges[p], cand, pg, U, range, nothing)
    end
    local_extrema(p, m) = extrema(U[k][m] for k in (p, (pg.neighbor.indices[s] for s in pg.neighbor.ranges[p])...))

    δ = 1e-8
    w = 0.1                                                     # Gaussian width²: the stencil (2.5 dx) is well inside it
    c0 = (0.5, 0.5)
    gauss(x)   = exp(-((x[1] - c0[1])^2 + (x[2] - c0[2])^2) / w)
    f1(x)      = 1 - 0.5 * gauss(x)
    d1(x)      = (-0.5 * gauss(x) * (4 * (x[1] - c0[1])^2 / w^2 - 2 / w), -0.5 * gauss(x) * (4 * (x[2] - c0[2])^2 / w^2 - 2 / w))
    f2(x)      = sin(2π * x[1])                                 # inflection line x = 1/2 through the minimum of f1
    d2(x)      = (-(2π)^2 * sin(2π * x[1]), 0.0)

    @testset "Smooth minimum next to another component's inflection line" begin
        set_fields!(f1, d1, f2, d2)
        p = nearest(c0)
        lo1, _ = local_extrema(p, 1)
        cand = State{2, Float64}(lo1 - 10δ, U[p][2])           # the discrete minimum is undershot, component 2 fine
        @test flags(MOODu2(δ), p, cand) == false                # accepted: only component 1 is tested
        # The curvature test is still there: the same undershoot of component 2 at its inflection line is rejected
        lo2, _ = local_extrema(p, 2)
        @test flags(MOODu2(δ), p, State{2, Float64}(U[p][1], lo2 - 10δ)) == true
        # Below order 3 there are no curvature coefficients: plain DMP
        pg.core.particle_orders[p] = 2
        @test flags(MOODu2(δ), p, cand) == true
        pg.core.particle_orders[p] = 3
    end

    @testset "Plateau: a component that barely varies across the stencil" begin
        # Component 1: a large bump elsewhere (global range 0.5) and a ripple of amplitude 1e-6 around p, whose
        # curvature changes sign across the stencil; the candidate overshoots the ripple by 5δ.
        q = (0.1, 0.1)
        narrow(x) = exp(-((x[1] - c0[1])^2 + (x[2] - c0[2])^2) / 0.01)   # e^-32 at q: the bump does not reach it
        ripple(x) = 1e-6 * sin(20π * x[1] + 0.7)                 # phase: not zero on the lattice
        g1(x)  = 1 - 0.5 * narrow(x) + ripple(x)
        dg1(x) = (-1e-6 * (20π)^2 * sin(20π * x[1] + 0.7), 0.0)
        set_fields!(g1, dg1, x -> 0.0, x -> (0.0, 0.0))
        p = nearest(q)
        lo, hi = local_extrema(p, 1)
        @test hi - lo < 1e-5                                    # the stencil sees the ripple only
        cand = State{2, Float64}(hi + 5δ, 0.0)
        @test flags(MOODu2(δ; plateau = 0), p, cand) == true    # no plateau test: the ripple's curvature changes sign
        @test flags(MOODu2(δ; plateau = 1e-3), p, cand) == false   # local range 2e-6 < 1e-3 × global range 0.5
        pg.core.particle_orders[p] = 1                          # a plateau needs no curvature: also below order 3
        @test flags(MOODu2(δ; plateau = 1e-3), p, cand) == false
        pg.core.particle_orders[p] = 3
    end

    @testset "A jump is still flagged with the plateau test on" begin
        step(x)  = x[1] < 0.5 ? 0.0 : 1.0
        dstep(x) = (abs(x[1] - 0.5) < 2.5dx ? (x[1] < 0.5 ? 1 / dx^2 : -1 / dx^2) : 0.0, 0.0)   # Gibbs-like curvature
        set_fields!(step, dstep, x -> 0.0, x -> (0.0, 0.0))
        p = nearest((0.5 - dx / 2, 0.5))
        _, hi = local_extrema(p, 1)
        cand = State{2, Float64}(hi + 1e-3, 0.0)
        for crit in (MOODu2(δ; plateau = 0), MOODu2(δ), MOODu2(δ; plateau = 1e-2))
            @test flags(crit, p, cand) == true
        end
        # The corner of a jump on a lattice: the plateau next to it has exactly zero curvature, so the sign test
        # passes (c_min c_max = 0); only the magnitude test among the nearest neighbours sees the collapse.
        corner(x) = (0.5 <= x[1] < 0.5 + dx / 2 ? -1 / dx^2 : 0.0, 0.0)
        set_fields!(step, corner, x -> 0.0, x -> (0.0, 0.0))
        p = nearest((0.5 + dx, 0.5))
        _, hi = local_extrema(p, 1)
        cand = State{2, Float64}(hi + 1e-3, 0.0)
        @test flags(MOODu2(δ), p, cand) == true
        @test flags(MOODu2(δ; ratio = 0), p, cand) == false    # without it a 1-D box rings by 10 %
    end

    @testset "Float32: no Float64 arithmetic in the curvature test" begin
        pg32 = make_pg_1d(20; T = Float32)
        g32  = MUSCL(Float32, 1, 1, 3, NoLimiter(), RusanovFlux())
        c32  = MOODu2(1f-4)
        U32  = pg32.rhos
        rng  = HyperCloudCore._global_range(c32, U32, pg32.meta.N)
        argt = (typeof(c32), typeof(g32), Int, eltype(U32), typeof(pg32.neighbor.ranges[1]), eltype(U32), typeof(pg32),
                typeof(U32), typeof(rng))
        ci, rt = only(code_typed(HyperCloudCore._u2_fails, argt))
        @test rt === Bool
        @test !any(t -> Core.Compiler.widenconst(t) === Float64, ci.ssavaluetypes)   # was (1.5 h)², a Float64
    end

    @testset "Public functor and builder" begin
        set_fields!(f1, d1, f2, d2)
        p = nearest(c0)
        lo1, _ = local_extrema(p, 1)
        cand = State{2, Float64}(lo1 - 10δ, U[p][2])
        @test MOOD(EPD2(), MOODu2(δ))(muscl, p, U[p], pg.neighbor.ranges[p], cand, pg, U) == false
        ctx = Dict{Symbol, Any}(:T => Float64, :Grid => pg)
        c = build_mood_criterion(Val(:U2), Dict{Symbol, Any}(:delta_relax => 1e-4, :plateau => 1e-3, :curvature_ratio => 0.25), ctx)
        @test c isa MOODu2{Float64} && c.d ≈ 1e-4 * dx^2 && c.plateau == 1e-3 && c.ratio == 0.25
        c0_ = build_mood_criterion(Val(:U2), Dict{Symbol, Any}(:delta_relax => 1e-4), ctx)
        @test c0_.plateau == HyperCloudCore.U2_PLATEAU_DEFAULT == MOODu2(δ).plateau && c0_.ratio == 0.5 == MOODu2(δ).ratio
        @test HyperCloudCore._global_range(MOODu2(δ; plateau = 0), U, N) === nothing   # plateau off: no reduction
    end
end

# An equation for the criterion tests: the non-advective rate is |∂_x U| of each component, the scale 1
struct _U3TestEq end
HyperCloudCore.nonadvective_rate(::_U3TestEq, U::State, G) = abs.(G[1])
HyperCloudCore.state_scale(::_U3TestEq, U::State) = one.(U)

@testset "MOODu3: tolerance, smooth extrema and jumps (2-D)" begin
    # The lattice of the MOODu2 tests with hand-set states; MOODu3 reads the first derivatives of the cached coefficients
    # (the tolerance) and nothing of the curvatures (its smooth-extremum test takes second differences of the states)
    n    = 20
    dx   = 1 / n
    geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
    pg   = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 2)
    N    = pg.meta.N
    muscl = MUSCL(Float64, 2, 2, 2, NoLimiter(), RusanovFlux())
    update_size!(muscl, N)
    fill!(pg.core.particle_orders, 2)
    pos(i) = pg.core.positions[i]
    nearest(c) = argmin(i -> sum(abs2, pos(i) - Space{2, Float64}(c)), 1:N)
    function set_fields!(f1, f2; gx = x -> (0.0, 0.0))
        for i in 1:N
            x = pos(i)
            pg.rhos[i] = State{2, Float64}(f1(x), f2(x))
            muscl.gradients[i] = SVector{2, State{2, Float64}}(State{2, Float64}(gx(x)...), zero(State{2, Float64}))
        end
    end
    U = pg.rhos
    function flags(crit, p, cand; eq = nothing, dt = nothing)
        mood = MOOD(EPD2(), crit)
        aux  = HyperCloudCore._mood_aux(crit, U, pg, dt)
        return HyperCloudCore._criterion_flags(mood, muscl, p, U[p], pg.neighbor.ranges[p], cand, pg, U, aux, eq)
    end
    local_extrema(p, m) = extrema(U[k][m] for k in (p, (pg.neighbor.indices[s] for s in pg.neighbor.ranges[p])...))
    c0 = (0.5, 0.5)
    gauss(x) = exp(-((x[1] - c0[1])^2 + (x[2] - c0[2])^2) / 0.1)
    δ = 1e-8

    @testset "Smooth extremum, at order 2 and by any amount" begin
        set_fields!(x -> 1 - 0.5 * gauss(x), x -> sin(2π * x[1]))
        p = nearest(c0)
        lo1, _ = local_extrema(p, 1)
        @test flags(MOODu3(δ), p, State{2, Float64}(lo1 - 10δ, U[p][2])) == false
        @test flags(MOODu3(δ), p, State{2, Float64}(lo1 - 1e-2, U[p][2])) == false      # a smooth minimum may deepen
        @test flags(MOODu1(δ), p, State{2, Float64}(lo1 - 10δ, U[p][2])) == true         # the plain DMP flags it
        @test flags(MOODu3(δ; ratio = -1), p, State{2, Float64}(lo1 - 10δ, U[p][2])) == true   # override off
        # the same undershoot of component 2 at its inflection line (the second differences change sign): flagged
        lo2, _ = local_extrema(p, 2)
        @test flags(MOODu3(δ), p, State{2, Float64}(U[p][1], lo2 - 10δ)) == true
        # inside the range nothing is flagged; below `d` neither
        @test flags(MOODu3(δ), p, U[p]) == false
        @test flags(MOODu3(δ), p, State{2, Float64}(lo1 - δ / 2, U[p][2])) == false
    end

    @testset "A jump and its corner are flagged" begin
        set_fields!(x -> x[1] < 0.5 ? 0.0 : 1.0, x -> 0.0)
        for c in ((0.5 - dx, 0.5), (0.5 + dx, 0.5))                                     # below the jump, on its upper corner
            p = nearest(c)
            _, hi = local_extrema(p, 1)
            for crit in (MOODu3(δ), MOODu3(δ; ratio = 0))                                # (the sign of the second differences changes)
                @test flags(crit, p, State{2, Float64}(hi + 1e-3, 0.0)) == true
            end
        end
        # a stencil that does not reach the jump is exactly constant: never flagged (the guard of MOODu1)
        p = nearest((0.5 + 2dx, 0.5))
        @test local_extrema(p, 1) == (1.0, 1.0) && flags(MOODu3(δ), p, State{2, Float64}(1 + 1e-3, 0.0)) == false
    end

    @testset "Tolerance: the non-advective rate, its gate and its cap" begin
        # a grid-scale ripple (rough: its second differences alternate, and are as large as its range and above the
        # noise level of 1e-3 of the scale, so the cap applies) with a prescribed gradient 0.3
        ripple(x) = 1 + 1e-2 * sin(20π * x[1] + 0.7) * cos(20π * x[2] + 0.3)
        set_fields!(ripple, x -> 0.0; gx = x -> (0.3, 0.0))
        p = nearest((0.31, 0.37))
        _, hi = local_extrema(p, 1)
        eq, dt = _U3TestEq(), 1e-3
        crit = MOODu3(δ; tolerance = 0.3, gate = 8)                                     # (explicit: the test's numbers)
        cap  = 0.3 * pg.meta.N_interior^(-3 / 4)                                        # N^(−3/(2D)) = 3.4e-3
        @test HyperCloudCore._mood_aux(crit, U, pg, dt) == (8 * dt, cap)
        @test cap > 8 * dt * 0.3 == 2.4e-3                                               # the gate decides here
        @test flags(crit, p, State{2, Float64}(hi + 2e-3, 0.0); eq, dt) == false        # within gate · Δt · |N|
        @test flags(crit, p, State{2, Float64}(hi + 3e-3, 0.0); eq, dt) == true         # beyond it
        @test flags(crit, p, State{2, Float64}(hi + 2e-3, 0.0); eq, dt = 10dt) == false # a longer step: the cap decides
        @test flags(crit, p, State{2, Float64}(hi + 3e-3, 0.0); eq, dt = 10dt) == false
        @test flags(crit, p, State{2, Float64}(hi + 4e-3, 0.0); eq, dt = 10dt) == true
        # without the step or the equation (the plain functor), with gate or tolerance 0: strict
        @test flags(crit, p, State{2, Float64}(hi + 2e-3, 0.0)) == true
        @test MOOD(EPD2(), crit)(muscl, p, U[p], pg.neighbor.ranges[p], State{2, Float64}(hi + 2e-3, 0.0), pg, U) == true
        @test flags(crit, p, State{2, Float64}(hi + 2e-3, 0.0); eq = nothing, dt) == true   # default rate: zero
        @test flags(MOODu3(δ; gate = 0), p, State{2, Float64}(hi + 2e-3, 0.0); eq, dt) == true
        @test flags(MOODu3(δ; tolerance = 0), p, State{2, Float64}(hi + 2e-3, 0.0); eq, dt) == true
        @test HyperCloudCore._mood_aux(MOODu3(δ; gate = 0), U, pg, dt) === nothing
        @test HyperCloudCore._mood_aux(crit, U, pg, nothing) === nothing
        # where the state is only transported (zero gradient of the rate's terms: a contact), the criterion is strict
        set_fields!(ripple, x -> 0.0)
        @test flags(crit, p, State{2, Float64}(hi + 2e-3, 0.0); eq, dt) == true
        # a ripple below the noise level is not rough: no cap (the grid noise of a nearly constant component)
        set_fields!(x -> 1 + 1e-4 * sin(20π * x[1] + 0.7) * cos(20π * x[2] + 0.3), x -> 0.0; gx = x -> (0.3, 0.0))
        _, hi_n = local_extrema(p, 1)
        @test flags(crit, p, State{2, Float64}(hi_n + 2e-2, 0.0); eq, dt = 10dt) == false                       # 2e-2 ≤ 8 · 1e-2 · 0.3
        @test flags(MOODu3(δ; noise = 0), p, State{2, Float64}(hi_n + 2e-2, 0.0); eq, dt = 10dt) == true       # capped at 3.4e-3
        # an interpolator without cached gradients: no tolerance
        set_fields!(ripple, x -> 0.0; gx = x -> (0.3, 0.0))
        aux = HyperCloudCore._mood_aux(crit, U, pg, dt)
        @test HyperCloudCore._criterion_flags(MOOD(EPD2(), crit), CentralDivergence(Float64, 2, 2, 2), p, U[p], pg.neighbor.ranges[p],
                                              State{2, Float64}(hi + 2e-3, 0.0), pg, U, aux, eq) == true
    end

    @testset "A smooth stencil has no cap" begin
        # the slope of a resolved wave (20 particles per wavelength: second differences well below 5 % of the range of the
        # stencil, changing sign at the inflection, so no smooth extremum either): the tolerance is gate · Δt · |N| alone
        set_fields!(x -> 1 + 0.5 * sin(2π * x[1]), x -> 0.0; gx = x -> (0.3, 0.0))
        p = nearest((0.5, 0.5))
        lo, hi = local_extrema(p, 1)
        eq, crit = _U3TestEq(), MOODu3(δ; ratio = -1)
        cap = 0.3 * pg.meta.N_interior^(-3 / 4)
        @test hi - lo > 0.5                                                             # a steep slope
        @test flags(crit, p, State{2, Float64}(hi + 2e-2, 0.0); eq, dt = 1e-2) == false  # 2e-2 ≤ 8 · 1e-2 · 0.3, six times the cap
        @test 2e-2 > 5 * cap
        @test flags(crit, p, State{2, Float64}(hi + 3e-2, 0.0); eq, dt = 1e-2) == true   # beyond the rate
        @test flags(MOODu3(δ; ratio = -1, smooth = 0), p, State{2, Float64}(hi + 2e-2, 0.0); eq, dt = 1e-2) == true   # every stencil capped
        @test flags(crit, p, State{2, Float64}(hi + 2e-2, 0.0)) == true                 # no step: no tolerance
    end

    @testset "Next to a jump of any component there is no tolerance" begin
        # the resolved wave in component 1, a band with jumps at y = 0.15 and 0.85 in component 2
        set_fields!(x -> 1 + 0.5 * sin(2π * x[1]), x -> abs(x[2] - 0.5) < 0.35 ? 1.0 : 0.0; gx = x -> (0.3, 0.0))
        eq, crit = _U3TestEq(), MOODu3(δ; ratio = -1)
        cand(p, dv) = State{2, Float64}(local_extrema(p, 1)[2] + dv, U[p][2])
        p_far  = nearest((0.5, 0.5))                         # no stencil nearby reaches the jump
        p_jump = nearest((0.5, 0.85 - dx))                   # its own stencil holds the jump
        p_next = nearest((0.5, 0.85 - 3.5dx))                # its own stencil does not, those of its neighbours do
        @test local_extrema(p_jump, 2) == (0.0, 1.0) && local_extrema(p_next, 2) == (1.0, 1.0)
        @test flags(crit, p_far, cand(p_far, 2e-2); eq, dt = 1e-2) == false              # within the rate
        @test flags(crit, p_jump, cand(p_jump, 2e-2); eq, dt = 1e-2) == true             # strict, in the smooth component too
        @test flags(crit, p_next, cand(p_next, 2e-2); eq, dt = 1e-2) == true
        @test flags(crit, p_jump, cand(p_jump, δ / 2); eq, dt = 1e-2) == false           # (inside the bounds up to `d`)
        # a jump below `jump` times the scale is none: the smooth component keeps its tolerance
        @test flags(MOODu3(δ; ratio = -1, jump = 2), p_jump, cand(p_jump, 2e-2); eq, dt = 1e-2) == false
        @test flags(MOODu3(δ; ratio = -1, jump = 2), p_next, cand(p_next, 2e-2); eq, dt = 1e-2) == false
    end

    @testset "A smooth extremum of another component is not a jump" begin
        # component 2 has a steep, moderately resolved peak at the centre (rough there, as every extremum, and varying
        # by more than `jump` times the scale nearby); component 1 is the resolved wave and keeps its tolerance next to it
        set_fields!(x -> 1 + 0.5 * sin(2π * x[1]), x -> exp(-((x[1] - 0.5)^2 + (x[2] - 0.5)^2) / 0.02); gx = x -> (0.3, 0.0))
        eq = _U3TestEq()
        p  = nearest((0.5, 0.5))
        lo2, hi2 = local_extrema(p, 2)
        @test hi2 - lo2 > 0.1                                                          # (more than `jump` times the scale)
        cand1 = State{2, Float64}(local_extrema(p, 1)[2] + 2e-2, U[p][2])
        @test flags(MOODu3(δ), p, cand1; eq, dt = 1e-2) == false
        @test flags(MOODu3(δ; ratio = -1), p, cand1; eq, dt = 1e-2) == true              # without the extremum test it is a jump
    end

    @testset "Second differences against the linear reconstruction (jittered cloud)" begin
        # a linear field on an irregular cloud: with the exact gradients its second difference vanishes, without them it
        # is the gradient times the offset of the stencil's centroid (first order in the spacing)
        pgj = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 2; randomness = (0.3, 0.3),
                           rng = Random.MersenneTwister(11))
        a  = Space{2, Float64}(0.7, -0.4)
        Uj = [State{2, Float64}(1 + sum(a .* pgj.core.positions[i]), 0.0) for i in 1:pgj.meta.N]
        Gj = [SVector{2, State{2, Float64}}(State{2, Float64}(a[1], 0.0), State{2, Float64}(a[2], 0.0)) for _ in 1:pgj.meta.N]
        inner = [i for i in 1:pgj.meta.N if all(x -> 0.3 < x < 0.7, pgj.core.positions[i])]   # (away from the periodic wrap of the field)
        function sd(i, grads)
            k   = pgj.neighbor.ranges[i]
            nbs = HyperCloudCore.neighbour_states(Uj, pgj)
            return HyperCloudCore._second_difference(i, Uj, nbs, pgj.neighbor.ranges, HyperCloudCore.get_weights(pgj),
                                                     HyperCloudCore.get_distances(pgj), grads)
        end
        @test maximum(i -> abs(sd(i, Gj)[1][1]), inner) < 1e-13
        @test maximum(i -> abs(sd(i, nothing)[1][1]), inner) > 1e-3
        L, r = sd(first(inner), Gj)
        @test r[1] > 0 && r[2] == 0                                                    # the range over the stencil, per component
    end

    @testset "Diagnostics: the event of a check (which components, why, how far)" begin
        R = mood_reasons()
        has(bits, names...) = all(n -> (bits & getproperty(R, n)) != 0, names)
        function event(crit, p, cand; eq = nothing, dt = nothing)
            mood = MOOD(EPD2(), crit)
            aux  = HyperCloudCore._mood_aux(crit, U, pg, dt)
            return HyperCloudCore._criterion_check(mood, muscl, p, U[p], pg.neighbor.ranges[p], cand, pg, U, aux, eq,
                                                   HyperCloudCore._new_event(true, cand))
        end
        # a jump in both components: both rejected next to it, the worst by the violation relative to its range
        set_fields!(x -> x[1] < 0.5 ? 0.0 : 1.0, x -> x[1] < 0.5 ? 0.0 : 2.0)
        p = nearest((0.5 - dx, 0.5))
        flagged, ev = event(MOODu3(δ), p, State{2, Float64}(1 + 1e-3, 2.0))
        @test flagged && ev.rejected == (true, false) && ev.component == 1 && ev.violation ≈ 1e-3 && ev.hi - ev.lo == 1.0
        @test has(ev.reasons, :dmp, :near_jump) && !has(ev.reasons, :rough) && !has(ev.reasons, :smooth) && !has(ev.reasons, :no_tolerance)
        @test has(ev.reasons, :extremum_sign) || has(ev.reasons, :extremum_ratio)
        @test ev.tolerance == 0 && ev.threshold == δ
        flagged, ev = event(MOODu3(δ), p, State{2, Float64}(1 + 1e-3, 2 + 1e-1))
        @test flagged && ev.rejected == (true, true) && ev.component == 2 && ev.violation ≈ 1e-1 && ev.hi - ev.lo == 2.0   # 0.05 > 0.001
        @test mood_reason_names(ev.reasons) == [n for n in keys(R) if has(ev.reasons, n)] && :dmp in mood_reason_names(ev.reasons)
        # the same check without an event: the flag alone, as before
        mood = MOOD(EPD2(), MOODu3(δ))
        @test HyperCloudCore._criterion_check(mood, muscl, p, U[p], pg.neighbor.ranges[p], State{2, Float64}(1 + 1e-3, 2.0), pg, U, nothing, nothing, nothing) === (true, nothing)
        @test event(MOODu3(δ), p, U[p]) == (false, HyperCloudCore._new_event(true, U[p]))                 # nothing rejected: an empty event
        # MOODu1, and MOODu2 at order 2 (no curvature test): the strict principle
        for crit in (MOODu1(δ), MOODu2(δ; plateau = 0))
            flagged, ev = event(crit, p, State{2, Float64}(1 + 1e-3, 2.0))
            @test flagged && ev.reasons == R.dmp | R.no_tolerance | R.extremum_off && ev.component == 1 && ev.violation ≈ 1e-3
        end
        @test event(OnlyMOOD(), p, U[p])[2].reasons == R.unspecified
        @test event(MOODPAD(), p, U[p]) == (false, HyperCloudCore._new_event(true, U[p]))
        # a rough component (the ripple): the cap is the tolerance; without the equation there is none
        set_fields!(x -> 1 + 1e-2 * sin(20π * x[1] + 0.7) * cos(20π * x[2] + 0.3), x -> 0.0; gx = x -> (0.3, 0.0))
        p = nearest((0.31, 0.37))
        hi = local_extrema(p, 1)[2]
        eq = _U3TestEq()
        flagged, ev = event(MOODu3(δ; ratio = -1), p, State{2, Float64}(hi + 4e-3, 0.0); eq, dt = 1e-2)
        @test flagged && has(ev.reasons, :dmp, :rough, :extremum_off) && !has(ev.reasons, :no_tolerance) && !has(ev.reasons, :near_jump)
        @test ev.tolerance ≈ 0.3 * pg.meta.N_interior^(-3 / 4) && ev.scale == 1.0
        flagged, ev = event(MOODu3(δ; ratio = -1), p, State{2, Float64}(hi + 4e-3, 0.0))
        @test flagged && has(ev.reasons, :dmp, :rough, :no_tolerance) && ev.tolerance == 0
        # a smooth component beyond the rate
        set_fields!(x -> 1 + 0.5 * sin(2π * x[1]), x -> 0.0; gx = x -> (0.3, 0.0))
        p = nearest((0.5, 0.5))
        hi = local_extrema(p, 1)[2]
        flagged, ev = event(MOODu3(δ; ratio = -1), p, State{2, Float64}(hi + 3e-2, 0.0); eq, dt = 1e-2)
        @test flagged && has(ev.reasons, :dmp, :smooth) && !has(ev.reasons, :rough) && ev.tolerance ≈ 8 * 1e-2 * 0.3 && ev.violation ≈ 3e-2
    end

    @testset "Diagnostics: the edges a drop lowers (the end-of-step pass)" begin
        # one particle at order 1 among particles at order 2: with EPD1 (and EPD0) its own edges run at order 1, with
        # EPD2 every edge of every neighbour does
        K  = 2
        p0 = nearest((0.5, 0.5))
        nb(i) = [pg.neighbor.indices[k] for k in pg.neighbor.ranges[i]]
        hop1 = Set(nb(p0)); hop2 = union(hop1, (Set(nb(j)) for j in hop1)...)
        counts = Dict{Symbol, Any}()
        for (name, strategy) in ((:EPD0, EPD0()), (:EPD1, EPD1()), (:EPD2, EPD2()))
            fill!(pg.core.particle_orders, K); pg.core.particle_orders[p0] = 1
            d = HyperCloudCore.MOODDiagnostics{Float64}(Array, 2)
            work = HyperCloudCore.MOODWork(Array; diagnostics = d)
            HyperCloudCore.update_size!(work, N)
            for _ in 1:3
                HyperCloudCore._step_diagnostics!(d, MOOD(strategy, MOODu1(δ)), work, pg, K)
            end
            f = mood_diagnostic_fields(d)
            @test d.steps[] == 3 && f.dropped_steps == [i == p0 ? 3 : 0 for i in 1:N]
            reach = strategy isa EPD2 ? hop2 : union(hop1, Set(p0))
            @test Set(findall(>(0), f.lowered_steps)) == union(reach, Set(p0)) && all(i -> f.lowered_steps[i] in (0, 3), 1:N)
            @test f.lowered_edges[p0] ≈ 3                                              # every edge of the dropped particle
            j = first(hop1)
            @test f.lowered_edges[j] ≈ (strategy isa EPD2 ? 3 : 3 / length(nb(j)))      # EPD1: only the edge to it
            counts[name] = count(>(0), f.lowered_steps)
            reset_mood_diagnostics!(d)
            @test d.steps[] == 0 && all(iszero, mood_diagnostic_fields(d).lowered_steps)
        end
        @test counts[:EPD0] == counts[:EPD1] < counts[:EPD2]
        fill!(pg.core.particle_orders, 2)
    end

    @testset "Round-off of the state is not a violation" begin
        set_fields!(x -> 1 + 1e-3 * sin(20π * x[1] + 0.7) * cos(20π * x[2] + 0.3), x -> 0.0)
        p = nearest((0.31, 0.37))
        _, hi = local_extrema(p, 1)
        @test flags(MOODu3(0.0), p, State{2, Float64}(hi + 4 * eps(hi), 0.0)) == false
        @test flags(MOODu3(0.0), p, State{2, Float64}(hi + 100 * eps(hi), 0.0)) == true
        @test flags(MOODu1(0.0), p, State{2, Float64}(hi + 4 * eps(hi), 0.0)) == true    # (the plain DMP with δ = 0 flags it)
    end

    @testset "Float32: no Float64 arithmetic" begin
        pg32 = make_pg_1d(20; T = Float32)
        g32  = MUSCL(Float32, 1, 1, 2, NoLimiter(), RusanovFlux())
        c32  = MOODu3(1f-4)
        U32  = pg32.rhos
        aux  = HyperCloudCore._mood_aux(c32, U32, pg32, 1f-3)
        @test aux isa Tuple{Float32, Float32}
        argt = (typeof(c32), typeof(g32), Int, eltype(U32), typeof(pg32.neighbor.ranges[1]), eltype(U32), typeof(pg32),
                typeof(U32), typeof(aux), _U3TestEq)
        ci, rt = only(code_typed(HyperCloudCore._u3_fails, argt))
        @test rt === Bool
        @test !any(t -> Core.Compiler.widenconst(t) === Float64, ci.ssavaluetypes)
    end

    @testset "Builder and defaults" begin
        ctx = Dict{Symbol, Any}(:T => Float64, :Grid => pg)
        c = build_mood_criterion(Val(:U3), Dict{Symbol, Any}(:delta_relax => 1e-4, :tolerance => 0.1, :gate => 4, :curvature_ratio => 0.25,
                                                             :smooth => 0.1, :jump => 0.2, :noise => 1e-2), ctx)
        @test c isa MOODu3{Float64} && c.d ≈ 1e-4 * dx^2 && c.tolerance == 0.1 && c.gate == 4 && c.ratio == 0.25 && c.smooth == 0.1
        @test c.jump == 0.2 && c.noise == 1e-2
        c0_ = build_mood_criterion(Val(:U3), Dict{Symbol, Any}(:delta_relax => 1e-4), ctx)
        @test c0_.tolerance == HyperCloudCore.U3_TOLERANCE_DEFAULT == MOODu3(δ).tolerance
        @test c0_.gate == HyperCloudCore.U3_GATE_DEFAULT == MOODu3(δ).gate && c0_.ratio == 0.5
        @test c0_.smooth == HyperCloudCore.U3_SMOOTH_DEFAULT == MOODu3(δ).smooth == 0.05
        @test c0_.jump == HyperCloudCore.U3_JUMP_DEFAULT == MOODu3(δ).jump == 0.1
        @test c0_.noise == HyperCloudCore.U3_NOISE_DEFAULT == MOODu3(δ).noise == 1e-3
        @test_throws KeyError build_mood_criterion(Val(:U3), Dict{Symbol, Any}(), ctx)   # :delta_relax is mandatory, as for :U1 and :U2
        # the diagnostics are asked for through the MOOD object
        mconf = Dict{Symbol, Any}(:criterion => :U3, :strategy => :EPD2, :delta_relax => 1e-4)
        @test !build_mood(mconf, ctx).diagnostics && build_mood(merge(mconf, Dict{Symbol, Any}(:diagnostics => true)), ctx).diagnostics
        @test MOOD(EPD1(), MOODu1(δ)).diagnostics == false && MOOD(EPD1(), MOODu1(δ); diagnostics = true).diagnostics
        @test nonadvective_rate(nothing, U[1], muscl.gradients[1]) == zero(U[1])          # the defaults of the API
        @test state_scale(nothing, State{2, Float64}(-2.0, 3.0)) == State{2, Float64}(2.0, 3.0)
    end
end


@testset "MOODk: every component against itself, the scale of the distribution (2-D)" begin
    # The lattice of the MOODu3 tests with hand-set states. The scale of a particle's state is its largest component, the
    # level of roughness `rough` (h/ℓ)^(3/2) of it (h/ℓ = 1/20: 1.1 % for `rough = 1`, which the tests of the mechanics
    # use; the default `rough = 4` is tested at the end)
    n    = 20
    dx   = 1 / n
    geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
    pg   = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 2)
    N    = pg.meta.N
    muscl = MUSCL(Float64, 2, 2, 2, NoLimiter(), RusanovFlux())
    update_size!(muscl, N)
    fill!(pg.core.particle_orders, 2)
    pos(i) = pg.core.positions[i]
    nearest(c) = argmin(i -> sum(abs2, pos(i) - Space{2, Float64}(c)), 1:N)
    function set_fields!(f1, f2)
        for i in 1:N
            x = pos(i)
            pg.rhos[i] = State{2, Float64}(f1(x), f2(x))
            muscl.gradients[i] = zero(eltype(muscl.gradients))
        end
    end
    U = pg.rhos
    S2 = State{2, Float64}
    flags(crit, p, cand; aux = nothing) =
        HyperCloudCore._criterion_flags(MOOD(EPD2(), crit), muscl, p, U[p], pg.neighbor.ranges[p], cand, pg, U, aux, nothing)
    function event(crit, p, cand; aux = nothing)
        return HyperCloudCore._criterion_check(MOOD(EPD2(), crit), muscl, p, U[p], pg.neighbor.ranges[p], cand, pg, U, aux, nothing,
                                               HyperCloudCore._new_event(true, cand))
    end
    local_extrema(p, m) = extrema(U[k][m] for k in (p, (pg.neighbor.indices[s] for s in pg.neighbor.ranges[p])...))
    level = (dx / 1.0)^(3 / 2)
    δ = 1e-12
    @test level ≈ pg.meta.N_interior^(-3 / 4) && 0.011 < level < 0.012        # (a box of equal sides)
    @test HyperCloudCore._level_factor(pg) ≈ level
    wave(x) = 1 + 0.5 * sin(2π * x[1])                       # a resolved slope at x = 0.5 (20 particles per wavelength)
    c0 = (0.5, 0.5)

    @testset "A smooth component may leave its range by a share of it" begin
        # the bulk component and a tail three orders below it with the same profile: each against its own range
        set_fields!(wave, x -> 1e-3 * wave(x))
        p = nearest(c0)
        for m in 1:2
            lo, hi = local_extrema(p, m)
            r = hi - lo
            cand(dv) = m == 1 ? S2(hi + dv, U[p][2]) : S2(U[p][1], hi + dv)
            @test r > 0.5 * (m == 1 ? 1 : 1e-3)
            @test flags(MOODk(δ; rough = 1), p, cand(0.015r)) == false                      # within relative · r = 2 % of the range
            @test flags(MOODk(δ; rough = 1), p, cand(0.03r)) == true
            @test flags(MOODk(δ; rough = 1, relative = 0.05), p, cand(0.03r)) == false
            @test flags(MOODk(δ; rough = 1, relative = 0), p, cand(0.015r)) == true          # the strict principle
            @test flags(MOODu1(δ), p, cand(0.015r)) == true
            @test flags(MOODk(δ; rough = 1), p, S2(m == 1 ? lo - 0.015r : U[p][1], m == 1 ? U[p][2] : lo - 0.015r)) == false   # below the range as well
        end
        @test flags(MOODu3(δ), p, S2(U[p][1], local_extrema(p, 2)[2] + 1e-8)) == true     # (MOODu3 has no tolerance without a rate)
        @test flags(MOODk(δ; rough = 1), p, U[p]) == false
        @test MOOD(EPD2(), MOODk(δ; rough = 1))(muscl, p, U[p], pg.neighbor.ranges[p], S2(local_extrema(p, 1)[2] + 0.02, U[p][2]), pg, U) == true   # the plain functor
        @test MOOD(EPD2(), MOODk(δ; rough = 1))(muscl, p, U[p], pg.neighbor.ranges[p], S2(local_extrema(p, 1)[2] + 0.005, U[p][2]), pg, U) == false
    end

    @testset "A jump and a kink are rough: no tolerance" begin
        set_fields!(x -> x[1] < 0.5 ? 1.0 : 2.0, x -> 1.0)
        for c in ((0.5 - dx, 0.5), (0.5 + dx, 0.5))                                # below the jump, on its upper corner
            p = nearest(c)
            _, hi = local_extrema(p, 1)
            @test flags(MOODk(δ; rough = 1), p, S2(hi + 1e-3, 1.0)) == true                   # 0.1 % of the range
            @test flags(MOODk(δ; rough = 1, ratio = 0), p, S2(hi + 1e-3, 1.0)) == true
            @test flags(MOODk(δ; rough = 1, smooth = 1), p, S2(hi + 1e-3, 1.0)) == false      # (nothing is rough: the share of the range)
            @test flags(MOODk(δ; rough = 100), p, S2(hi + 1e-3, 1.0)) == false     # (the level above the second differences)
        end
        p = nearest((0.5 + 3dx, 0.5))                                              # a stencil that does not reach the jump: constant
        @test local_extrema(p, 1) == (2.0, 2.0) && flags(MOODk(δ; rough = 1), p, S2(2 + 1e-3, 1.0)) == false
        # a kink: a constant state that turns into a ramp (the head of a rarefaction). Second differences of one sign,
        # zero on the flat side: no smooth extremum, and a fixed share of the range of the stencil
        set_fields!(x -> 1 + 4 * max(x[1] - 0.5, 0.0) - 4 * max(x[1] - 0.8, 0.0), x -> 1.0)
        for c in (c0, (0.5 - dx, 0.5), (0.5 + dx, 0.5))
            p = nearest(c)
            lo, hi = local_extrema(p, 1)
            @test hi - lo > 0.1
            @test flags(MOODk(δ; rough = 1), p, S2(hi + 0.01 * (hi - lo), 1.0)) == true
            @test flags(MOODk(δ; rough = 1), p, S2(lo - 0.01 * (hi - lo), 1.0)) == true
            @test flags(MOODk(δ; rough = 1, smooth = 1), p, S2(hi + 0.01 * (hi - lo), 1.0)) == false
        end
        # the same kink in a component far below the scale of the distribution is noise to it: the share of its range
        set_fields!(x -> 1.0 + 0.1 * sin(2π * x[2]), x -> 1e-4 * (1 + 4 * max(x[1] - 0.5, 0.0) - 4 * max(x[1] - 0.8, 0.0)))
        p = nearest(c0)
        lo, hi = local_extrema(p, 2)
        @test flags(MOODk(δ; rough = 1), p, S2(U[p][1], hi + 0.01 * (hi - lo))) == false
        @test flags(MOODk(δ; rough = 1), p, S2(U[p][1], hi + 0.03 * (hi - lo))) == true
        @test flags(MOODk(δ; rough = 1e-4, flat = 0), p, S2(U[p][1], hi + 0.01 * (hi - lo))) == true    # (a level below it: rough)
    end

    @testset "A rough component next to a boundary: the share of its range (`relative_wall`)" begin
        # a jump: the component is rough, and strict away from boundaries
        set_fields!(x -> x[1] < 0.5 ? 1.0 : 2.0, x -> 1.0)
        p = nearest((0.5 - dx, 0.5))
        lo, hi = local_extrema(p, 1)
        r = hi - lo
        over(f) = S2(hi + f * r, 1.0)
        c = MOODk(δ; rough = 1, relative_wall = 0.02)
        R = mood_reasons()
        has(bits, names...) = all(nm -> (bits & getproperty(R, nm)) != 0, names)
        @test c.relative == 0.02 && c.relative_wall == 0.02 && MOODk(δ).relative_wall == 0.0      # (off by default)
        @test !HyperCloudCore._has_boundary_neighbour(pg, pg.neighbor.ranges[p])
        @test flags(c, p, over(0.01)) == true
        @test has(event(c, p, over(0.01))[2].reasons, :rough, :no_tolerance) && !has(event(c, p, over(0.01))[2].reasons, :at_boundary)
        # with a boundary particle in the stencil the rough component has the wall's share of its range
        j = pg.neighbor.indices[first(pg.neighbor.ranges[p])]
        pg.core.is_boundary[j] = true
        try
            @test HyperCloudCore._has_boundary_neighbour(pg, pg.neighbor.ranges[p])
            @test flags(c, p, over(0.01)) == false
            @test flags(c, p, over(0.03)) == true
            flagged, ev = event(c, p, over(0.03))
            @test flagged && has(ev.reasons, :rough, :at_boundary) && !has(ev.reasons, :no_tolerance) && ev.tolerance ≈ 0.02r
            @test flags(MOODk(δ; rough = 1, relative_wall = 0.05), p, over(0.03)) == false
            @test flags(MOODk(δ; rough = 1), p, over(0.01)) == true                               # (the default: as away from a boundary)
            @test has(event(MOODk(δ; rough = 1), p, over(0.01))[2].reasons, :no_tolerance)
            # the implicit part counts where the share is not zero
            work = HyperCloudCore.MOODWork(Array; scale = HyperCloudCore.Growable{Float64}(Array))
            HyperCloudCore.update_size!(work, N)
            HyperCloudCore._state_scales!(work, U, N, 1)
            aux = HyperCloudCore._kinetic_aux(work, (([S2(0.5, 0.0) for _ in 1:N],), (0.1,)), pg)   # the implicit part: (0.05, 0)
            @test flags(c, p, S2(hi + 0.02r + 0.04, 1.0); aux) == false
            @test flags(c, p, S2(hi + 0.02r + 0.06, 1.0); aux) == true
            @test flags(MOODk(δ; rough = 1, relative_wall = 0), p, S2(hi + 0.04, 1.0); aux) == true
        finally
            pg.core.is_boundary[j] = false
        end
        # the builder keys
        ctx = Dict{Symbol, Any}(:T => Float64, :Grid => pg)
        k = build_mood_criterion(Val(:K), Dict{Symbol, Any}(:delta_relax => 1e-4, :relative => 0.03), ctx)
        @test k.relative == 0.03 && k.relative_wall == 0.0
        k = build_mood_criterion(Val(:K), Dict{Symbol, Any}(:delta_relax => 1e-4, :relative_wall => 0.02), ctx)
        @test k.relative == 0.02 && k.relative_wall == 0.02
    end

    @testset "The level of roughness follows the scale handed in and the resolution" begin
        # the scales of the flag pass: the largest component of every particle, over the blocks of a block-major array
        work = HyperCloudCore.MOODWork(Array; scale = HyperCloudCore.Growable{Float64}(Array))
        HyperCloudCore.update_size!(work, N)
        set_fields!(x -> x[1] < 0.5 ? 1.0 : 2.0, x -> -3.0 + x[2])
        HyperCloudCore._state_scales!(work, U, N, 1)
        @test parent(work.scale)[1:N] == [maximum(abs, U[i]) for i in 1:N]
        Y2 = vcat(U[1:N], [S2(10.0 + i, 0.0) for i in 1:N])                        # a second block with larger components
        HyperCloudCore._state_scales!(work, Y2, N, 2)
        @test parent(work.scale)[1:N] == [10.0 + i for i in 1:N]
        aux = HyperCloudCore._kinetic_aux(work, nothing, pg)
        @test aux[1] === parent(work.scale) && aux[2] === nothing && aux[3] === nothing && aux[4] ≈ level
        # the jump of height 1 against a distribution of scale > 10 · N^(3/4): below the level, not rough
        p = nearest((0.5 - dx, 0.5))
        _, hi = local_extrema(p, 1)
        @test flags(MOODk(δ; rough = 1), p, S2(hi + 1e-3, U[p][2])) == true
        fill!(parent(work.scale), 1e3)
        @test flags(MOODk(δ; rough = 1), p, S2(hi + 1e-3, U[p][2]); aux) == false
        @test flags(MOODk(δ; rough = 1e-3), p, S2(hi + 1e-3, U[p][2]); aux) == true
        @test event(MOODk(δ; rough = 1e-3), p, S2(hi + 1e-3, U[p][2]); aux)[2].scale == 1e3
    end

    @testset "The implicit part is no transport" begin
        set_fields!(wave, x -> 1.0)
        p = nearest(c0)
        lo, hi = local_extrema(p, 1)
        r = hi - lo
        work = HyperCloudCore.MOODWork(Array; scale = HyperCloudCore.Growable{Float64}(Array))
        HyperCloudCore.update_size!(work, N)
        HyperCloudCore._state_scales!(work, U, N, 1)
        # the implicit terms of three stages (the second with coefficient zero: not read, whatever it holds):
        # 0.1 (−0.1, 0.2) + 0.2 (−0.1, 0) = (−0.03, 0.02)
        Ks  = ([S2(-0.1, 0.2) for _ in 1:N], [S2(NaN, NaN) for _ in 1:N], [S2(-0.1, 0.0) for _ in 1:N])
        aux = HyperCloudCore._kinetic_aux(work, (Ks, (0.1, 0.0, 0.2)), pg)
        @test aux[2] === Ks && aux[3] === (0.1, 0.0, 0.2)
        @test HyperCloudCore._k_increment(aux, p, U[p]) ≈ S2(0.03, 0.02)
        @test HyperCloudCore._needs_implicit_parts(MOODk(δ)) && HyperCloudCore._needs_scale(MOODk(δ))
        cand = S2(hi + 0.02r + 0.025, 1.0)
        @test flags(MOODk(δ; rough = 1), p, cand; aux) == false                               # within relative · r + |c K|
        @test flags(MOODk(δ; rough = 1), p, S2(hi + 0.02r + 0.035, 1.0); aux) == true
        @test flags(MOODk(δ; rough = 1), p, cand) == true                                     # without the increment
        @test flags(MOODk(δ; rough = 1), p, cand; aux = HyperCloudCore._kinetic_aux(work, nothing, pg)) == true
        @test flags(MOODk(δ; rough = 1, relax = 0), p, cand; aux) == true
        @test flags(MOODk(δ; rough = 1, relax = 2), p, S2(hi + 0.02r + 0.055, 1.0); aux) == false
        # a rough component gets none of it
        set_fields!(x -> x[1] < 0.5 ? 1.0 : 2.0, x -> 1.0)
        HyperCloudCore._state_scales!(work, U, N, 1)
        pj = nearest((0.5 - dx, 0.5))
        @test flags(MOODk(δ; rough = 1), pj, S2(2 + 1e-3, 1.0); aux) == true
    end

    @testset "A flat component and round-off" begin
        # a grid-scale ripple of 1e-7 of the scale: below `flat`, it may leave its range by that range
        ripple(a) = x -> 1 + a * sin(20π * x[1] + 0.7) * cos(20π * x[2] + 0.3)
        set_fields!(ripple(1e-7), x -> 0.5)
        p = nearest((0.31, 0.37))
        lo, hi = local_extrema(p, 1)
        r = hi - lo
        @test 0 < r < 1e-5
        @test flags(MOODk(δ; rough = 1), p, S2(hi + 0.9r, 0.5)) == false
        @test flags(MOODk(δ; rough = 1), p, S2(hi + 1.5r, 0.5)) == true
        @test flags(MOODk(δ; rough = 1, flat = 0), p, S2(hi + 0.9r, 0.5)) == true
        @test flags(MOODk(δ; rough = 1, flat = 0), p, S2(hi + 0.015r, 0.5)) == false          # (still smooth to the level: the share)
        # a ripple of 1e-3 of the scale is not flat, and not rough either (below the level of 1.1 %)
        set_fields!(ripple(1e-3), x -> 0.5)
        lo, hi = local_extrema(p, 1)
        @test flags(MOODk(δ; rough = 1), p, S2(hi + 0.9 * (hi - lo), 0.5)) == true
        @test flags(MOODk(δ; rough = 1), p, S2(hi + 0.015 * (hi - lo), 0.5)) == false
        # one of 10 % is rough
        set_fields!(ripple(0.1), x -> 0.5)
        lo, hi = local_extrema(p, 1)
        @test flags(MOODk(δ; rough = 1, ratio = -1), p, S2(hi + 0.015 * (hi - lo), 0.5)) == true
        # round-off of the scale is not a violation (δ = 0), in the small component too
        set_fields!(ripple(1e-3), x -> 1e-9 * ripple(1e-3)(x))
        _, hi1 = local_extrema(p, 1)
        _, hi2 = local_extrema(p, 2)
        @test flags(MOODk(0.0; relative = 0, flat = 0), p, S2(hi1 + 4 * eps(hi1), U[p][2])) == false
        @test flags(MOODk(0.0; relative = 0, flat = 0), p, S2(hi1 + 100 * eps(hi1), U[p][2])) == true
        @test flags(MOODk(0.0; relative = 0, flat = 0), p, S2(U[p][1], hi2 + 4 * eps(1.0))) == false   # (the scale is that of the distribution)
        @test flags(MOODu1(0.0), p, S2(U[p][1], hi2 + 4 * eps(1.0))) == true
    end

    @testset "Smooth extrema, the diagnostics, Float32 and the builder" begin
        gauss(x) = exp(-((x[1] - c0[1])^2 + (x[2] - c0[2])^2) / 0.1)
        set_fields!(x -> 1 - 0.5 * gauss(x), wave)
        p = nearest(c0)
        lo1, _ = local_extrema(p, 1)
        @test flags(MOODk(δ; rough = 1), p, S2(lo1 - 1e-2, U[p][2])) == false                  # a smooth minimum may deepen
        @test flags(MOODk(δ; rough = 1, ratio = -1), p, S2(lo1 - 1e-2, U[p][2])) == true       # override off: rough, as every extremum
        R = mood_reasons()
        has(bits, names...) = all(n -> (bits & getproperty(R, n)) != 0, names)
        flagged, ev = event(MOODk(δ; rough = 1, ratio = -1), p, S2(lo1 - 1e-2, U[p][2]))
        @test flagged && ev.rejected == (true, false) && ev.component == 1 && ev.violation ≈ 1e-2 && ev.tolerance == 0
        @test has(ev.reasons, :dmp, :rough, :no_tolerance, :extremum_off) && !has(ev.reasons, :smooth) && !has(ev.reasons, :near_jump)
        @test ev.scale == maximum(abs, U[p]) && ev.threshold == max(δ, 8 * eps() * ev.scale)
        # the slope of component 2 beyond its tolerance: smooth, with the tolerance that was applied
        lo2, hi2 = local_extrema(p, 2)
        flagged, ev = event(MOODk(δ; rough = 1), p, S2(U[p][1], hi2 + 0.03 * (hi2 - lo2)))
        @test flagged && ev.component == 2 && has(ev.reasons, :dmp, :smooth) && !has(ev.reasons, :rough) && !has(ev.reasons, :no_tolerance)
        @test ev.tolerance ≈ 0.02 * (hi2 - lo2) && ev.hi - ev.lo ≈ hi2 - lo2
        @test has(ev.reasons, :extremum_sign) || has(ev.reasons, :extremum_ratio)
        @test event(MOODk(δ; rough = 1), p, U[p]) == (false, HyperCloudCore._new_event(true, U[p]))
        @test HyperCloudCore._criterion_check(MOOD(EPD2(), MOODk(δ; rough = 1)), muscl, p, U[p], pg.neighbor.ranges[p], S2(U[p][1], hi2 + 0.03 * (hi2 - lo2)),
                                              pg, U, nothing, nothing, nothing) === (true, nothing)
        # Float32: no Float64 arithmetic in the check
        pg32 = make_pg_1d(20; T = Float32)
        g32  = MUSCL(Float32, 1, 1, 2, NoLimiter(), RusanovFlux())
        c32  = MOODk(1f-4)
        @test c32 isa MOODk{Float32} && c32.relative == 0.02f0 && c32.flat == 1f-5
        U32  = parent(pg32.rhos)
        w32  = HyperCloudCore.MOODWork(Array; scale = HyperCloudCore.Growable{Float32}(Array))
        HyperCloudCore.update_size!(w32, pg32.meta.N)
        aux32 = HyperCloudCore._kinetic_aux(w32, ((pg32.rhos, pg32.rhos), (0.1f0, 0.2f0)), pg32)
        @test aux32 isa Tuple{Vector{Float32}, NTuple{2, typeof(U32)}, NTuple{2, Float32}, Float32}
        argt = (typeof(c32), typeof(g32), Int, eltype(U32), typeof(pg32.neighbor.ranges[1]), eltype(U32), typeof(pg32),
                typeof(U32), typeof(aux32), Nothing, Nothing)
        ci, rt = only(code_typed(HyperCloudCore._k_check, argt))
        @test rt === Tuple{Bool, Nothing}
        @test !any(t -> Core.Compiler.widenconst(t) === Float64, ci.ssavaluetypes)
        # the default level, `rough = 4`: 4.5 % of the scale at this resolution (h/ℓ = 1/20). A jump of three times the
        # scale is rough; a kink of a quarter of the slope of the one above is below the level here (under refinement
        # its second differences shrink like h, the level like h^(3/2))
        set_fields!(x -> x[1] < 0.5 ? 1.0 : 4.0, x -> 1.0)
        pj = nearest((0.5 - dx, 0.5))
        @test flags(MOODk(δ), pj, S2(4 + 1e-3, 1.0)) == true
        set_fields!(x -> 1 + max(x[1] - 0.5, 0.0) - max(x[1] - 0.8, 0.0), x -> 1.0)
        pk = nearest(c0)
        lok, hik = local_extrema(pk, 1)
        @test flags(MOODk(δ), pk, S2(hik + 0.01 * (hik - lok), 1.0)) == false
        @test flags(MOODk(δ; rough = 1), pk, S2(hik + 0.01 * (hik - lok), 1.0)) == true
        @test flags(MOODk(δ), pk, S2(hik + 0.03 * (hik - lok), 1.0)) == true           # (beyond the share of the range)
        # an elongated domain: the level follows the spacing over its largest extent, not the particle count
        strip = ParticleGrid(get_rectangular_domain(Float64, (0.0, 0.0), (2.0, 0.5); is_periodic = true), (0.05, 0.05),
                             ExponentialWeightFunction(1.0, 2.5 * 0.05), 2)
        @test HyperCloudCore._level_factor(strip) ≈ (0.05 / 2)^(3 / 2) && strip.meta.N_interior^(-3 / 4) > 2 * (0.05 / 2)^(3 / 2)
        # the builder
        ctx = Dict{Symbol, Any}(:T => Float64, :Grid => pg)
        c = build_mood_criterion(Val(:K), Dict{Symbol, Any}(:delta_relax => 1e-4, :relative => 0.05, :relax => 0, :flat => 1e-6, :curvature_ratio => 0.25,
                                                            :smooth => 0.1, :rough => 2), ctx)
        @test c isa MOODk{Float64} && c.d ≈ 1e-4 * dx^2 && c.relative == 0.05 && c.relax == 0 && c.flat == 1e-6 && c.ratio == 0.25
        @test c.smooth == 0.1 && c.rough == 2
        c0_ = build_mood_criterion(Val(:K), Dict{Symbol, Any}(:delta_relax => 1e-4), ctx)
        @test c0_ == MOODk(1e-4 * dx^2) && c0_.relative == HyperCloudCore.K_RELATIVE_DEFAULT == 0.02 && c0_.relax == HyperCloudCore.K_RELAX_DEFAULT == 1
        @test c0_.flat == HyperCloudCore.K_FLAT_DEFAULT == 1e-5 && c0_.ratio == 0.5 && c0_.smooth == HyperCloudCore.K_SMOOTH_DEFAULT == 0.05
        @test c0_.rough == HyperCloudCore.K_ROUGH_DEFAULT == 4 == MOODk(δ).rough
        @test_throws KeyError build_mood_criterion(Val(:K), Dict{Symbol, Any}(), ctx)
        @test build_mood(Dict{Symbol, Any}(:criterion => :K, :strategy => :EPD1, :delta_relax => 1e-4), ctx).criterion isa MOODk
        @test HyperCloudCore._needs_scale(c0_) && !HyperCloudCore._needs_scale(MOODu3(δ)) && !HyperCloudCore._needs_scale(MOODu1(δ))
    end
end

# Equations for the tests of the criteria from the literature: the first component is the "entropy" (both of them), the
# sensor reads the prescribed gradient, the "primitive" variables are (U₁, U₂ − U₁)
struct _EntropyTestEq end
HyperCloudCore.specific_entropy(::_EntropyTestEq, U::State) = U[1]
HyperCloudCore.entropy_density(::_EntropyTestEq, U::State) = U[1]
HyperCloudCore.has_specific_entropy(::_EntropyTestEq) = true
HyperCloudCore.has_entropy_density(::_EntropyTestEq) = true
HyperCloudCore.shock_sensor(::_EntropyTestEq, U::State, G) = (G[1][1], abs(G[1][2]))
HyperCloudCore.has_shock_sensor(::_EntropyTestEq) = true
HyperCloudCore.cons2prim(::_EntropyTestEq, U::State{2, T}) where {T} = State{2, T}(U[1], U[2] - U[1])
# A scalar law with an entropy density (u² / 2) and no specific entropy
struct _DensityOnlyEq <: HyperbolicPDE{1, 1, Float64} end
HyperCloudCore.entropy_density(::_DensityOnlyEq, U::State) = U[1]^2 / 2
HyperCloudCore.has_entropy_density(::_DensityOnlyEq) = true
# An implicit source that lets the state grow where it is large (new maxima without any transport)
struct _GrowthSource <: AbstractImplicitSourceTerm; λ::Float64; end
HyperCloudCore.evaluate_source(s::_GrowthSource, U, i::Int, pg, t::Real) = s.λ * U .* U
HyperCloudCore.implicit_solve(s::_GrowthSource, U_in, γ::Real, i::Int, pg, t::Real) = U_in .* (1 .+ γ * s.λ .* U_in)   # (one Picard step: enough for a test)

@testset "MOOD criteria from the literature: NAD, OnComponents, BeforeImplicit, ShockOnly, the entropy criteria (2-D)" begin
    n    = 20
    dx   = 1 / n
    geom = get_rectangular_domain(Float64, (0.0, 0.0), (1.0, 1.0); is_periodic = true)
    pg   = ParticleGrid(geom, (dx, dx), ExponentialWeightFunction(1.0, 2.5dx), 2)
    N    = pg.meta.N
    muscl = MUSCL(Float64, 2, 2, 2, NoLimiter(), RusanovFlux())
    update_size!(muscl, N)
    fill!(pg.core.particle_orders, 2)
    pos(i) = pg.core.positions[i]
    nearest(c) = argmin(i -> sum(abs2, pos(i) - Space{2, Float64}(c)), 1:N)
    S2 = State{2, Float64}
    function set_fields!(f1, f2; gx = x -> (0.0, 0.0))
        for i in 1:N
            x = pos(i)
            pg.rhos[i] = S2(f1(x), f2(x))
            muscl.gradients[i] = SVector{2, S2}(S2(gx(x)...), zero(S2))
        end
    end
    U = pg.rhos
    check(crit, p, cand; aux = nothing, eq = nothing, ev = nothing) =
        HyperCloudCore._criterion_check(MOOD(EPD2(), crit), muscl, p, U[p], pg.neighbor.ranges[p], cand, pg, U, aux, eq, ev)
    flags(crit, p, cand; kw...) = first(check(crit, p, cand; kw...))
    event(crit, p, cand; kw...) = check(crit, p, cand; ev = HyperCloudCore._new_event(true, cand), kw...)
    functor(crit, p, cand) = MOOD(EPD2(), crit)(muscl, p, U[p], pg.neighbor.ranges[p], cand, pg, U)
    local_extrema(p, m) = extrema(U[k][m] for k in (p, (pg.neighbor.indices[s] for s in pg.neighbor.ranges[p])...))
    # (a particle that has dropped an order in this step: the second pass of a cascade)
    function dropped(f, p)
        pg.core.particle_orders[p] = 1
        try f() finally pg.core.particle_orders[p] = 2 end
    end
    R = mood_reasons()
    has(bits, names...) = all(nm -> (bits & getproperty(R, nm)) != 0, names)
    wave(x) = 1 + 0.5 * sin(2π * x[1])
    c0 = (0.5, 0.5)
    work = HyperCloudCore.MOODWork(Array; scale = HyperCloudCore.Growable{Float64}(Array))
    HyperCloudCore.update_size!(work, N)
    adv  = make_advection_1d()
    m1(order) = MUSCL(Float64, 1, 1, order, NoLimiter(), RusanovFlux())

    @testset "MOODNAD: δ = max(δ0, ε (max − min))" begin
        set_fields!(wave, x -> 100.0)
        p = nearest(c0)
        lo, hi = local_extrema(p, 1)
        r = hi - lo
        @test MOODNAD() == MOODNAD(1e-4; epsilon = 1e-3, epsilon2 = 1e-3, primitive = false) && MOODNAD(1f-4) isa MOODNAD{Float32}
        @test MOODNAD(0.0; epsilon = 0.01).epsilon2 == 0.01                        # (the second pass as the first unless given)
        @test flags(MOODNAD(0.0), p, S2(hi + 0.5e-3r, 100.0)) == false            # within ε r
        @test flags(MOODNAD(0.0), p, S2(hi + 2e-3r, 100.0)) == true
        @test flags(MOODNAD(0.0), p, S2(lo - 2e-3r, 100.0)) == true
        @test flags(MOODNAD(0.0; epsilon = 0.01), p, S2(hi + 2e-3r, 100.0)) == false
        @test flags(MOODNAD(1e-2), p, S2(hi + 5e-3, 100.0)) == false              # within δ0 (above ε r = 6e-4)
        @test flags(MOODNAD(1e-2), p, S2(hi + 2e-2, 100.0)) == true
        # a constant component: δ0 is all there is; without it only round-off of the bound
        @test flags(MOODNAD(1e-4), p, S2(U[p][1], 100.0 + 5e-5)) == false
        @test flags(MOODNAD(1e-4), p, S2(U[p][1], 100.0 + 2e-4)) == true
        @test flags(MOODNAD(0.0), p, S2(U[p][1], 100.0 + 4 * eps(100.0))) == false
        @test flags(MOODNAD(0.0), p, S2(U[p][1], 100.0 + 100 * eps(100.0))) == true
        @test functor(MOODNAD(0.0), p, S2(hi + 2e-3r, 100.0)) == true && functor(MOODNAD(0.0), p, U[p]) == false
        flagged, ev = event(MOODNAD(1e-5), p, S2(hi + 2e-3r, 100.0))
        @test flagged && ev.rejected == (true, false) && has(ev.reasons, :dmp, :extremum_off) && !has(ev.reasons, :no_tolerance)
        @test ev.component == 1 && ev.violation ≈ 2e-3r && ev.tolerance ≈ 1e-3r && ev.hi - ev.lo ≈ r
        @test event(MOODNAD(1e-5), p, S2(hi + 2e-3r, 101.0))[2].rejected == (true, true)
        @test has(event(MOODNAD(0.0; epsilon = 0), p, S2(hi + 2e-3r, 100.0))[2].reasons, :no_tolerance)
        @test !HyperCloudCore._needs_scale(MOODNAD()) && !HyperCloudCore._needs_implicit_parts(MOODNAD()) && !HyperCloudCore._reads_gradients(MOODNAD())
        # the second pass (eMOOD: α = 1e-3, then 1e-1): the share for a particle that has dropped an order in this step
        two = MOODNAD(0.0; epsilon = 1e-3, epsilon2 = 0.1)
        @test flags(two, p, S2(hi + 2e-3r, 100.0)) == true
        @test dropped(() -> flags(two, p, S2(hi + 2e-3r, 100.0)), p) == false
        @test dropped(() -> flags(two, p, S2(hi + 0.2r, 100.0)), p) == true
        @test dropped(() -> event(two, p, S2(hi + 0.2r, 100.0))[2].tolerance, p) ≈ 0.1r
        # the primitive variables (here U₁ and U₂ − U₁): a candidate that moves along U₁ keeps the second one …
        eq   = _EntropyTestEq()
        prim = MOODNAD(1e-6; primitive = true)
        v    = lo + 0.25r
        @test abs(v - U[p][1]) > 1e-3
        @test flags(prim, p, S2(v, 100.0 + (v - U[p][1])); eq) == false
        @test flags(MOODNAD(1e-6), p, S2(v, 100.0 + (v - U[p][1]))) == true        # (the conserved U₂ left its constant)
        # … and one beyond the range of U₂ − U₁ is rejected in it
        flagged, ev = event(prim, p, S2(U[p][1], 100.0 + 2r); eq)
        @test flagged && ev.rejected == (false, true) && ev.hi ≈ 100.0 - lo && ev.lo ≈ 100.0 - hi
        @test_throws ArgumentError functor(prim, p, U[p])
        @test HyperCloudCore._needs_whole_state(prim) && !HyperCloudCore._needs_whole_state(MOODNAD()) && isbits(prim)
    end

    @testset "OnComponents: the verdict on some components" begin
        set_fields!(wave, x -> 100 + 0.1 * cos(2π * x[2]))
        p = nearest(c0)
        lo, hi = local_extrema(p, 1)
        r = hi - lo
        δ = 1e-9
        @test OnComponents(MOODu1(δ), 1) == OnComponents(MOODu1(δ), (1,)) && OnComponents(MOODNAD(), [1, 2]).components == (1, 2)
        second = S2(U[p][1], 101.0)                                                # only the second component leaves its bounds
        both   = S2(hi + 0.1r, 101.0)
        for inner in (MOODu1(δ), MOODu2(δ; plateau = 0), MOODu3(δ; ratio = -1), MOODNAD(δ))    # (no smooth-extremum override: the cached gradients of the fixture are zero)
            @test flags(inner, p, second) == true
            @test flags(OnComponents(inner, 1), p, second) == false
            @test flags(OnComponents(inner, 2), p, second) == true
            @test flags(OnComponents(inner, (1, 2)), p, second) == true
            @test flags(OnComponents(inner, 1), p, both) == true
            @test flags(OnComponents(inner, 1), p, U[p]) == false
            # the diagnostics: the criterion's event if a selected component was rejected, untouched if not
            flagged, ev = event(OnComponents(inner, 2), p, both)
            @test flagged && ev.rejected == (true, true)
            @test event(OnComponents(inner, 1), p, second) == (false, HyperCloudCore._new_event(true, second))
            @test HyperCloudCore._reports_components(OnComponents(inner, 1))
        end
        @test functor(OnComponents(MOODu1(δ), 1), p, second) == false && functor(OnComponents(MOODu1(δ), 2), p, second) == true
        # around MOODk (its scales through the wrapper), and inside the other wrappers
        HyperCloudCore._state_scales!(work, U, N, 1)
        k    = OnComponents(MOODk(δ; ratio = -1), 1)
        auxk = HyperCloudCore._check_aux(k, work, U, pg, 1e-3, nothing)
        @test auxk[1] === parent(work.scale)
        @test flags(k.criterion, p, second; aux = auxk) == true && flags(k, p, second; aux = auxk) == false
        @test flags(OnComponents(k.criterion, 2), p, second; aux = auxk) == true
        @test HyperCloudCore._needs_scale(k) && HyperCloudCore._needs_implicit_parts(k) && HyperCloudCore._reads_gradients(k) && !HyperCloudCore._needs_whole_state(k)
        @test HyperCloudCore._needs_whole_state(OnComponents(MOODNAD(; primitive = true), 1))
        @test isbits(BeforeImplicit(ShockOnly(OnComponents(MOODu2(δ; plateau = 0), 1))))
        # what the stepper refuses when it is built: a criterion that does not say which components it rejects, a
        # component the state does not have
        @test !HyperCloudCore._reports_components(MOODsmin()) && !HyperCloudCore._reports_components(OnComponents(MOODsprod(1.0), 1))
        @test_throws ArgumentError GeneralRKTimeStepper(IsothermalEuler(1.0), m1(2), MOOD(EPD1(), OnComponents(MOODsmin(), 1)), RK2_SSP_Tableau(Float64))
        @test_throws ArgumentError GeneralRKTimeStepper(adv, m1(2), MOOD(EPD1(), OnComponents(MOODu1(δ), 2)), RK2_SSP_Tableau(Float64))
        @test_throws ArgumentError GeneralRKTimeStepper(adv, m1(2), MOOD(EPD1(), BeforeImplicit(OnComponents(MOODu1(δ), (1, 0)))), RK2_SSP_Tableau(Float64))
        @test GeneralRKTimeStepper(adv, m1(2), MOOD(EPD1(), OnComponents(MOODu1(δ), 1)), RK2_SSP_Tableau(Float64)) isa GeneralRKTimeStepper
    end

    @testset "BeforeImplicit: the criterion on the transport part of the candidate" begin
        set_fields!(wave, x -> 1.0)
        p = nearest(c0)
        lo, hi = local_extrema(p, 1)
        r = hi - lo
        δ = 1e-12
        # the implicit terms of three stages: 0.1 (0.1, 0) + 0 · K₂ + 0.2 (0.1, −0.1) = (0.03, −0.02)
        Ks = ([S2(0.1, 0.0) for _ in 1:N], [S2(7.0, 7.0) for _ in 1:N], [S2(0.1, -0.1) for _ in 1:N])
        cs = (0.1, 0.0, 0.2)
        crit = BeforeImplicit(MOODu1(δ))
        aux  = HyperCloudCore._check_aux(crit, work, U, pg, 1e-3, (Ks, cs))
        @test aux === (nothing, Ks, cs)
        @test HyperCloudCore._check_aux(crit, work, U, pg, 1e-3, nothing) === (nothing, nothing, nothing)
        @test HyperCloudCore._transport_part(aux, p, S2(1.0, 1.0)) ≈ S2(0.97, 1.02)
        @test flags(crit, p, S2(hi + 0.02, 1.0 - 0.02); aux) == false               # the transported state is inside the range
        @test flags(MOODu1(δ), p, S2(hi + 0.02, 1.0 - 0.02)) == true                # the candidate itself is not
        @test flags(crit, p, S2(hi + 0.04, 1.0 - 0.02); aux) == true                # beyond the implicit terms
        @test flags(crit, p, S2(hi - 0.01, 1.0 - 0.02); aux) == false
        @test flags(crit, p, S2(lo + 0.01, 1.0 - 0.02); aux) == true                # (inside the range, but its transported state is below it)
        # without implicit terms (an explicit tableau, the plain functor): the criterion itself
        @test flags(crit, p, S2(hi + 0.02, 1.0); aux = (nothing, nothing, nothing)) == true
        @test flags(crit, p, S2(hi + 0.02, 1.0)) == true && functor(crit, p, S2(hi + 0.02, 1.0)) == true && functor(crit, p, U[p]) == false
        # around MOODk: its scales and level, no tolerance for the implicit part (none is left); MOODk with `relax = 1`
        # accepts what the wrapper accepts
        critk = BeforeImplicit(MOODk(δ; rough = 1))
        HyperCloudCore._state_scales!(work, U, N, 1)
        K1   = [S2(0.3, -0.2) for _ in 1:N]
        auxk = HyperCloudCore._check_aux(critk, work, U, pg, 1e-3, ((K1,), (0.1,)))
        @test auxk[1][1] === parent(work.scale) && auxk[1][2] === nothing && auxk[2] === (K1,) && auxk[3] === (0.1,)
        @test flags(critk, p, S2(hi + 0.03 + 0.015r, 1.0 - 0.02); aux = auxk) == false   # transported: hi + 1.5 % of the range
        @test flags(critk, p, S2(hi + 0.03 + 0.03r, 1.0 - 0.02); aux = auxk) == true
        kaux = HyperCloudCore._check_aux(MOODk(δ; rough = 1), work, U, pg, 1e-3, ((K1,), (0.1,)))
        @test flags(MOODk(δ; rough = 1), p, S2(hi + 0.03 + 0.015r, 1.0 - 0.02); aux = kaux) == false
        @test flags(MOODk(δ; rough = 1), p, S2(hi + 0.03 + 0.03r, 1.0 - 0.02); aux = kaux) == true
        # … and more: a candidate inside the range whose transported state is not
        @test flags(critk, p, S2(lo + 0.01, 1.0 - 0.02); aux = auxk) == true
        @test flags(MOODk(δ; rough = 1), p, S2(lo + 0.01, 1.0 - 0.02); aux = kaux) == false
        # the diagnostics see the transported violation
        flagged, ev = event(crit, p, S2(hi + 0.04, 1.0 - 0.02); aux)
        @test flagged && ev.component == 1 && ev.violation ≈ 0.01 && has(ev.reasons, :dmp)
        # the traits: every implicit term instead of the stage's increment, the rest follows the criterion
        @test HyperCloudCore._needs_implicit_parts(crit) && !HyperCloudCore._needs_scale(crit) && !HyperCloudCore._reads_gradients(crit)
        @test HyperCloudCore._needs_scale(critk) && HyperCloudCore._reads_gradients(critk) && HyperCloudCore._needs_implicit_parts(MOODk(δ))
        @test HyperCloudCore._reads_gradients(BeforeImplicit(MOODu2(δ))) && !HyperCloudCore._needs_implicit_parts(MOODu3(δ))
        @test HyperCloudCore._needs_implicit_parts(ShockOnly(BeforeImplicit(MOODu1(δ)))) && HyperCloudCore._needs_implicit_parts(OnComponents(BeforeImplicit(MOODu1(δ)), 1))
        @test isbits(critk) && isbits(BeforeImplicit(ShockOnly(MOODNAD())))

        # what the stepper hands it: the implicit sources of all stages with the coefficients of the candidate
        ars = GeneralRKTimeStepper(adv, m1(2), MOOD(EPD1(), crit), (), (_GrowthSource(1.0),), IMEX_ARS222_Tableau(Float64))
        bt, s = ars.tableau, ars.num_stages
        @test length(ars.K_I_stages) == s
        for i in 1:s
            Kp, cp = HyperCloudCore._mood_implicit_parts(ars, i, 0.1, true)
            # (a stage buffer the step never writes, ARS222's `K_I[1]`, is handed as `rho_n`: its coefficient is zero)
            @test all(j -> Kp[j] === (HyperCloudCore._implicit_rhs_written(ars, j, true) ? ars.K_I_stages[j] : ars.rho_n), 1:s) &&
                  all(j -> cp[j] ≈ (j <= i ? 0.1 * bt.a[i, j] : 0.0), 1:s)
        end
        @test all(j -> HyperCloudCore._mood_implicit_parts(ars, s + 1, 0.1, true)[2][j] ≈ 0.1 * bt.b[j], 1:s)
        @test HyperCloudCore._mood_implicit_parts(ars, 2, 0.1, false) === nothing                       # no implicit sources
        plain = GeneralRKTimeStepper(adv, m1(2), MOOD(EPD1(), MOODu1(δ)), (), (_GrowthSource(1.0),), IMEX_ARS222_Tableau(Float64))
        @test HyperCloudCore._mood_implicit_parts(plain, 2, 0.1, true) === nothing                      # (not asked for)
        ssp = GeneralRKTimeStepper(adv, m1(2), MOOD(EPD1(), crit), (), (_GrowthSource(1.0),), RK3_SSP_Tableau(Float64))
        @test HyperCloudCore._checks_substeps(ssp)
        @test HyperCloudCore._mood_implicit_parts(ssp, 3, 0.1, true)[2] == ntuple(j -> j == 2 ? ssp.substep_ratio * 0.1 : 0.0, length(ssp.K_I_stages))

        # through whole steps: a gas at rest (no transport) under a source that raises its maxima. The transport part
        # of every candidate is the reference itself, so the wrapper accepts all of them (to round-off: a wrong
        # coefficient of one implicit term would leave a part of the growth in it); the criterion alone rejects them
        rest = make_advection_1d(0.0)
        for tab in (IMEX_ARS222_Tableau(Float64), IMEX_ARS233_Tableau(Float64), IMEX_PRSSP3_Tableau(Float64), IMEX_SSP2332_Tableau(Float64),
                    IMEX_Euler_Tableau(Float64), RK3_SSP_Tableau(Float64))
            run(c) = begin
                pg1 = set_ic!(make_pg_1d(40), x -> 1 + exp(-x^2 / 0.02))
                ts  = GeneralRKTimeStepper(rest, m1(2), MOOD(EPD1(), c), (), (_GrowthSource(2.0),), tab)
                nfl = 0
                for k in 0:2
                    ts(rest, pg1, k * 0.02, 0.02)
                    nfl += count(mood_flags(ts))
                end
                nfl, maximum(u -> u[1], view(pg1.rhos, 1:pg1.meta.N))
            end
            n_pre, top = run(BeforeImplicit(MOODu1(1e-11)))
            n_u1, _    = run(MOODu1(1e-11))
            @test n_pre == 0 && top > 2.2                 # (the maximum grew: 2 → 2.27 at t = 0.06)
            @test n_u1 > 0
            # MOODk's tolerance for the implicit part covers the terms of all stages (the smooth-extremum override
            # off, the profile smooth to it): no rejection either; without the tolerance the growth is rejected. With
            # the implicit term of the candidate's own stage alone, the last stage of the IMEX tableaus was.
            n_k, _  = run(MOODk(1e-11; rough = 100, ratio = -1))
            n_k0, _ = run(MOODk(1e-11; rough = 100, ratio = -1, relax = 0))
            @test n_k == 0 && n_k0 > 0
        end
    end

    @testset "ShockOnly: the criterion where the flow is compressed or the pressure gradient is strong" begin
        eq = _EntropyTestEq()
        # a jump of component 1 that MOODu1 flags; the sensor reads the prescribed gradient: (div u, |∇p| / p)
        sensor(div_u, grad_p) = set_fields!(x -> x[1] < 0.5 ? 1.0 : 2.0, x -> 1.0; gx = x -> (div_u, grad_p))
        p = nearest((0.5 - dx, 0.5))
        cand = S2(2 + 1e-3, 1.0)
        crit = ShockOnly(MOODu1(1e-12))
        @test crit.sigma_v == 5.0 && crit.sigma_p == 5.0 && ShockOnly(MOODu1(1e-12); sigma_v = 1, sigma_p = 2).sigma_p == 2.0   # GP-MOOD's defaults
        sensor(-6.0, 6.0); @test flags(crit, p, cand; eq) == true                  # a shock: the criterion is asked
        sensor(-6.0, 0.0); @test flags(crit, p, cand; eq) == true                  # strong compression alone
        sensor(0.0, 6.0);  @test flags(crit, p, cand; eq) == true                  # a strong pressure gradient alone
        sensor(-4.0, 4.0); @test flags(crit, p, cand; eq) == false                 # neither: accepted without the criterion
        sensor(6.0, 4.0);  @test flags(crit, p, cand; eq) == false                 # an expansion
        sensor(-6.0, 6.0)
        @test flags(crit, p, S2(1.5, 1.0); eq) == false                             # (inside the range: the criterion accepts)
        @test flags(ShockOnly(MOODu1(1e-12); sigma_v = 10, sigma_p = 10), p, cand; eq) == false
        @test flags(ShockOnly(MOODu1(1e-12); sigma_v = 10), p, cand; eq) == true
        @test flags(ShockOnly(MOODu1(1e-12); sigma_v = -Inf), p, cand; eq) == true  # always asked
        flagged, ev = event(crit, p, cand; eq)
        @test flagged && ev.component == 1 && has(ev.reasons, :dmp)
        @test event(ShockOnly(MOODu1(1e-12); sigma_v = 10, sigma_p = 10), p, cand; eq) == (false, HyperCloudCore._new_event(true, cand))
        # GP-MOOD's criterion behind the detection: the density alone
        @test flags(ShockOnly(OnComponents(MOODu1(1e-12), 1)), p, cand; eq) == true
        @test flags(ShockOnly(OnComponents(MOODu1(1e-12), 2)), p, cand; eq) == false
        @test_throws ArgumentError functor(crit, p, cand)
        @test HyperCloudCore._reads_gradients(crit) && HyperCloudCore._needs_whole_state(crit) && !HyperCloudCore._needs_implicit_parts(crit)
        @test HyperCloudCore._check_aux(ShockOnly(MOODu2(1e-12; plateau = 0)), work, U, pg, 1e-3, nothing) === nothing   # (its criterion's)
        # what the stepper refuses when it is built
        @test_throws ArgumentError GeneralRKTimeStepper(adv, m1(2), MOOD(EPD1(), ShockOnly(MOODu1(1e-6))), RK2_SSP_Tableau(Float64))   # no sensor
        iso = IsothermalEuler(1.0)
        @test_throws ArgumentError GeneralRKTimeStepper(iso, CentralDivergence(Float64, 1, 2, 2), MOOD(EPD1(), ShockOnly(MOODu1(1e-6))), RK2_SSP_Tableau(Float64))   # no gradient cache
    end

    @testset "MOODsmin and MOODsprod: the entropy" begin
        eq = _EntropyTestEq()                                                       # (its entropies: the first component)
        set_fields!(wave, x -> x[1] < 0.5 ? 0.0 : 1.0)
        p = nearest(c0)
        lo, hi = local_extrema(p, 1)
        # the minimum principle: below the entropies of the stencil, whatever the other component does
        @test flags(MOODsmin(), p, S2(lo - 1e-6, U[p][2]); eq) == true
        @test flags(MOODsmin(), p, S2(lo + 1e-6, U[p][2]); eq) == false
        @test flags(MOODsmin(), p, S2(hi + 1.0, U[p][2] + 5.0); eq) == false         # (a maximum of the entropy, a new extremum of the rest)
        @test flags(MOODsmin(1e-3), p, S2(lo - 5e-4, U[p][2]); eq) == false && flags(MOODsmin(1e-3), p, S2(lo - 2e-3, U[p][2]); eq) == true
        @test flags(MOODsmin(), p, S2(lo - 4 * eps(lo), U[p][2]); eq) == false       # round-off of the bound
        @test flags(MOODsmin(), p, S2(NaN, U[p][2]); eq) == true
        flagged, ev = event(MOODsmin(), p, S2(lo - 1e-6, U[p][2]); eq)
        @test flagged && ev.reasons == R.entropy && ev.component == 0
        # the production indicator of eMOOD: the change of the particle's own entropy, times the mean spacing h̄ (the
        # paper's recommendation), by itself, or over h̄ (its eq. 12)
        h = HyperCloudCore._check_aux(MOODsprod(1.0), work, U, pg, 1e-3, nothing)
        @test h ≈ dx
        up(Δ) = S2(U[p][1] + Δ, 7.0)
        @test MOODsprod(1.0) == MOODsprod(1.0; second = 5, scaling = :times_h) && MOODsprod(1f0) isa MOODsprod{Float32}
        @test flags(MOODsprod(1.0), p, up(0.9 / dx); eq, aux = h) == false
        @test flags(MOODsprod(1.0), p, up(1.1 / dx); eq, aux = h) == true
        @test flags(MOODsprod(1.0), p, up(-1.1 / dx); eq, aux = h) == true           # (a loss as much as a gain)
        @test flags(MOODsprod(10.0), p, up(-1.1 / dx); eq, aux = h) == false
        @test flags(MOODsprod(1.0; scaling = :none), p, up(0.9); eq, aux = h) == false && flags(MOODsprod(1.0; scaling = :none), p, up(1.1); eq, aux = h) == true
        @test flags(MOODsprod(1.0; scaling = :over_h), p, up(0.9dx); eq, aux = h) == false && flags(MOODsprod(1.0; scaling = :over_h), p, up(1.1dx); eq, aux = h) == true
        @test_throws ArgumentError MOODsprod(1.0; scaling = :per_h)
        # the second threshold β₂ = 5 β₁ for a particle that has dropped an order in this step
        @test dropped(() -> flags(MOODsprod(1.0), p, up(4.9 / dx); eq, aux = h), p) == false
        @test dropped(() -> flags(MOODsprod(1.0), p, up(5.1 / dx); eq, aux = h), p) == true
        @test dropped(() -> flags(MOODsprod(1.0; second = 1), p, up(1.1 / dx); eq, aux = h), p) == true
        @test flags(MOODsprod(1.0), p, S2(NaN, 7.0); eq, aux = h) == true
        @test event(MOODsprod(1.0), p, up(1.1 / dx); eq, aux = h)[2].reasons == R.entropy
        # inside the wrapper its spacing travels with it
        pre = HyperCloudCore._check_aux(BeforeImplicit(MOODsprod(1.0)), work, U, pg, 1e-3, nothing)
        @test pre[1] == h && flags(BeforeImplicit(MOODsprod(1.0)), p, up(1.1 / dx); eq, aux = pre) == true
        @test_throws ArgumentError functor(MOODsmin(), p, U[p])
        @test_throws ArgumentError functor(MOODsprod(1.0), p, U[p])
        @test HyperCloudCore._needs_whole_state(MOODsmin()) && HyperCloudCore._needs_whole_state(BeforeImplicit(MOODsprod(1.0))) && !HyperCloudCore._needs_whole_state(MOODk(1e-6))
        # an equation without an entropy is refused when the stepper is built
        for crit in (MOODsmin(), MOODsprod(1.0), BeforeImplicit(MOODsmin()))
            @test_throws ArgumentError GeneralRKTimeStepper(adv, m1(2), MOOD(EPD1(), crit), RK2_SSP_Tableau(Float64))
        end
        @test !has_specific_entropy(adv) && !has_entropy_density(adv) && !has_shock_sensor(adv)
        @test has_specific_entropy(IsothermalEuler(1.0)) && has_entropy_density(IsothermalEuler(1.0)) && has_shock_sensor(IsothermalEuler(1.0))
        # each criterion asks for its own hook: a scalar law with a convex entropy (u² / 2) but no specific entropy
        # runs MOODsprod and is refused MOODsmin
        @test GeneralRKTimeStepper(_DensityOnlyEq(), m1(2), MOOD(EPD1(), MOODsprod(1.0)), RK2_SSP_Tableau(Float64)) isa GeneralRKTimeStepper
        @test_throws ArgumentError GeneralRKTimeStepper(_DensityOnlyEq(), m1(2), MOOD(EPD1(), MOODsmin()), RK2_SSP_Tableau(Float64))
        @test_throws ArgumentError specific_entropy(adv, State{1, Float64}(1.0))
        @test_throws ArgumentError entropy_density(adv, State{1, Float64}(1.0))
        @test_throws ArgumentError shock_sensor(adv, State{1, Float64}(1.0), nothing)
    end

    @testset "Builder keys" begin
        ctx = Dict{Symbol, Any}(:T => Float64, :Grid => pg)
        @test build_mood_criterion(Val(:NAD), Dict{Symbol, Any}(), ctx) == MOODNAD(1e-4; epsilon = 1e-3)
        @test build_mood_criterion(Val(:NAD), Dict{Symbol, Any}(:delta0 => 0, :epsilon => 0.02), ctx) == MOODNAD(0.0; epsilon = 0.02)
        @test build_mood_criterion(Val(:NAD), Dict{Symbol, Any}(:epsilon2 => 0.1, :primitive => true), ctx) == MOODNAD(1e-4; epsilon = 1e-3, epsilon2 = 0.1, primitive = true)
        @test build_mood_criterion(Val(:SMIN), Dict{Symbol, Any}(), ctx) == MOODsmin(0.0)
        @test build_mood_criterion(Val(:SMIN), Dict{Symbol, Any}(:entropy_tolerance => 1e-3), ctx) == MOODsmin(1e-3)
        @test build_mood_criterion(Val(:SPROD), Dict{Symbol, Any}(:beta => 2), ctx) == MOODsprod(2.0)
        @test build_mood_criterion(Val(:SPROD), Dict{Symbol, Any}(:beta => 2, :beta2_factor => 3, :entropy_scaling => :over_h), ctx) == MOODsprod(2.0; second = 3, scaling = :over_h)
        @test build_mood_criterion(Val(:SPROD), Dict{Symbol, Any}(:beta => 2, :entropy_scaling => "none"), ctx) == MOODsprod(2.0; scaling = :none)
        @test_throws KeyError build_mood_criterion(Val(:SPROD), Dict{Symbol, Any}(), ctx)
        ctx32 = Dict{Symbol, Any}(:T => Float32, :Grid => pg)
        @test build_mood_criterion(Val(:NAD), Dict{Symbol, Any}(), ctx32) isa MOODNAD{Float32}
        @test build_mood_criterion(Val(:SPROD), Dict{Symbol, Any}(:beta => 2), ctx32) isa MOODsprod{Float32}
        base = Dict{Symbol, Any}(:criterion => :U1, :strategy => :EPD1, :delta_relax => 1e-4)
        u1 = build_mood(base, ctx).criterion
        @test u1 isa MOODu1
        with(pairs...) = build_mood(merge(base, Dict{Symbol, Any}(pairs...)), ctx).criterion
        @test with(:before_implicit => true) == BeforeImplicit(u1)
        @test with(:shock_only => true) == ShockOnly(u1; sigma_v = 5, sigma_p = 5)
        @test with(:shock_only => true, :sigma_v => 0.2, :sigma_p => 0.3) == ShockOnly(u1, 0.2, 0.3)
        @test with(:components => 1) == OnComponents(u1, (1,)) && with(:components => (1, 4)) == OnComponents(u1, (1, 4)) && with(:components => [2, 3]) == OnComponents(u1, (2, 3))
        # the order of the wrappers: the components innermost, the transport part outermost
        @test with(:shock_only => true, :before_implicit => true, :components => 1) == BeforeImplicit(ShockOnly(OnComponents(u1, 1)))
        @test build_mood(merge(base, Dict{Symbol, Any}(:shock_only => true)), ctx32).criterion isa ShockOnly{<:MOODu1, Float32}
        @test with(:before_implicit => false, :shock_only => false) === u1
        k = build_mood(Dict{Symbol, Any}(:criterion => :K, :strategy => :EPD1, :delta_relax => 1e-4, :before_implicit => true), ctx).criterion
        @test k isa BeforeImplicit{<:MOODk}
    end
end

@testset "Movers and MOOD criteria in another float type than the grid's" begin
    pg32 = make_pg_1d(20; T = Float32)
    eq32 = LinearAdvection(((1.0,),), Float32)
    U    = State{1, Float32}(1f0)
    w = HyperCloudCore.grid_velocity(ScaledLagrangianMover(0.5), eq32, U, 1, pg32, 0f0)
    @test w isa Space{1, Float32} && w[1] == 0.5f0
    w = HyperCloudCore.grid_velocity(PrescribedMover((x, t) -> SVector(0.25)), eq32, U, 1, pg32, 0f0)
    @test w isa Space{1, Float32} && w[1] == 0.25f0
    @test HyperCloudCore.ALEFrame(eq32, SVector(0.25)).w === Space{1, Float32}(0.25f0)
    # every float parameter of a criterion (and of the criterion it wraps) in the float type of the state, same values
    function floats_ok(c32, c)
        return all(fieldnames(typeof(c))) do f
            a, b = getfield(c32, f), getfield(c, f)
            a isa MOODCriterion ? floats_ok(a, b) : a isa AbstractFloat ? (a isa Float32 && a == Float32(b)) : a == b
        end
    end
    for c in (MOODu1(1e-3), MOODu2(1e-3), MOODu3(1e-3), MOODk(1e-3), MOODNAD(), MOODsmin(), MOODsprod(0.5),
              OnComponents(MOODu1(1e-3), 1), BeforeImplicit(MOODk(1e-3)), ShockOnly(MOODu2(1e-3)))
        c32 = HyperCloudCore._criterion_precision(c, Float32)
        @test nameof(typeof(c32)) === nameof(typeof(c)) && floats_ok(c32, c)
    end
    @test HyperCloudCore._criterion_precision(MOODu1(1f-3), Float32) === MOODu1(1f-3)
    # the stepper converts when it is built (a Float64 criterion failed in the flag kernel of a Float32 run)
    ts = GeneralRKTimeStepper(eq32, MUSCL(Float32, 1, 1, 3, NoLimiter(), RusanovFlux()), MOOD(StrictEPD0(), MOODNAD()),
                              RK3_SSP_Tableau(Float32))
    @test ts.mood.criterion isa MOODNAD{Float32} && ts.mood.strategy isa StrictEPD0
    @test_throws ArgumentError OnComponents(MOODu1(1e-3), ())       # (it would never flag)
end

@testset "Time stepper (static grid)" begin
    N  = 60
    eq = make_advection_1d()
    ic = x -> exp(-x^2 / 0.02)
    dx = 2 / N
    dt = 0.4 * dx

    @testset "Explicit, IMEX and MOOD fixed point run and stay finite" begin
        for (tab, mood) in ((RK3_SSP_Tableau(Float64), MOOD()),
                            (RK3_SSP_Tableau(Float64), MOOD(EPD2(), MOODu2(1e-4 * dx))),
                            (IMEX_PRSSP3_Tableau(Float64), MOOD(StrictEPD0(), MOODu1(1e-4 * dx))))
            pg = set_ic!(make_pg_1d(N), ic)
            interp = MUSCL(Float64, 1, 1, 3, NoLimiter(), RusanovFlux())
            ts = GeneralRKTimeStepper(eq, interp, mood, tab)
            mass0 = sum(r[1] for r in pg.rhos)
            for k in 0:4; ts(eq, pg, k * dt, dt); end
            @test all(r -> isfinite(r[1]), pg.rhos)
            @test isapprox(sum(r[1] for r in pg.rhos), mass0; rtol = 1e-2)   # collocation: not exactly conservative
            @test length(mood_flags(ts)) == pg.meta.N
            @test all(o -> 1 <= o <= 3, view(pg.core.particle_orders, 1:pg.meta.N))
        end
    end

    @testset "OnlyMOOD drives every particle to order 1 within one step" begin
        pg = set_ic!(make_pg_1d(N), ic)
        interp = MUSCL(Float64, 1, 1, 4, NoLimiter(), RusanovFlux())
        ts = GeneralRKTimeStepper(eq, interp, MOOD(EPD1(), OnlyMOOD()), RK2_SSP_Tableau(Float64))
        ts(eq, pg, 0.0, dt)
        @test all(==(1), view(pg.core.particle_orders, 1:pg.meta.N))
        @test all(view(mood_flags(ts), 1:pg.meta.N))
    end

    @testset "First-order MUSCL advances the solution and matches the upwind scheme" begin
        pg_m, pg_u = set_ic!(make_pg_1d(N), ic), set_ic!(make_pg_1d(N), ic)
        ts_m = GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 1, 1, NoLimiter(), RusanovFlux()), MOOD(), RK1_Euler_Tableau(Float64))
        ts_u = GeneralRKTimeStepper(eq, UpwindDivergence(Float64, 1, 1, 1, :Classic, RusanovFlux()), MOOD(), RK1_Euler_Tableau(Float64))
        r0 = copy(pg_m.rhos)
        ts_m(eq, pg_m, 0.0, dt); ts_u(eq, pg_u, 0.0, dt)
        @test maximum(abs.(first.(view(pg_m.rhos, 1:pg_m.meta.N) .- view(r0, 1:pg_m.meta.N)))) > 1e-4
        @test all(i -> isapprox(pg_m.rhos[i][1], pg_u.rhos[i][1]; atol = 1e-12), 1:pg_m.meta.N)
    end

    @testset "dt must have the grid's element type" begin
        pg = set_ic!(make_pg_1d(N), ic)
        ts = GeneralRKTimeStepper(eq, CentralDivergence(Float64, 1, 1, 2), MOOD(), RK2_SSP_Tableau(Float64))
        @test_throws MethodError ts(eq, pg, 0.0, Float32(dt))
    end
end

@testset "Threaded loops do not allocate" begin
    # The @batch bodies used to build types from the method's static parameters (and the neighbour search
    # captured a reassigned variable), which allocated per particle and destroyed the thread scaling.
    N  = 4000
    eq = make_advection_1d()
    pg = set_ic!(make_pg_1d(N), x -> exp(-x^2 / 0.02))
    @test pg.meta.geometry_version >= 1
    v0 = pg.meta.geometry_version
    pg.neighbor(pg)
    @test pg.meta.geometry_version == v0 + 1
    refresh_geometry!(pg)
    @test pg.meta.geometry_version == v0 + 2
    @test (@allocated pg.neighbor(pg)) < 16_384

    dt = 0.4 * (2 / N)
    # Allocations per step must not grow with the particle count: every launch costs a constant amount
    # (closure/task set-up), nothing may be allocated per particle. Compared against a grid 10x smaller.
    # The warm-up steps until MOOD has triggered once, so the trigger path (first reached at the third
    # step of this profile) is compiled before the measurement; the minimum over a few steps leaves out
    # the extra launches of a step with a trigger. The aligned flux with `div_order = 3` takes the per-slot
    # dynamic fit for every particle (the safeguard lowers the degree at R = 2.5Δx).
    function step_alloc(n, flux = RusanovFlux(); kw...)
        pgn = set_ic!(make_pg_1d(n), x -> exp(-x^2 / 0.02))
        interp = MUSCL(Float64, 1, 1, 3, VenkatakrishnanLimiter(:hard), flux; kw...)
        ts = GeneralRKTimeStepper(eq, interp, MOOD(EPD1(), MOODu1(1e-6)), RK3_SSP_Tableau(Float64))
        h = 0.4 * (2 / n)
        k = 0
        while !any(mood_flags(ts)) && k < 10
            ts(eq, pgn, k * h, h); k += 1
        end
        @test any(mood_flags(ts))
        return minimum(@allocated(ts(eq, pgn, (k + j) * h, h)) for j in 0:2)
    end
    for backend in (PolyesterBackend(), ThreadsBackend())
        set_backend!(backend)
        tasks = backend isa ThreadsBackend                 # `Threads.@threads` spawns a task per thread and launch
        small, large = step_alloc(N ÷ 10), step_alloc(N)
        @test large <= small + 8192
        @test large < (tasks ? 256 * 1024 : 16 * 1024)
        small, large = step_alloc(N ÷ 10, AlignedRusanovFlux(); div_order = 3), step_alloc(N, AlignedRusanovFlux(); div_order = 3)
        @test large <= small + 8192
        interp = MUSCL(Float64, 1, 1, 3, VenkatakrishnanLimiter(:hard), RusanovFlux())
        get_time_step(pg, eq, interp); update_volumes!(pg, ShepardVolumes())   # compile first
        @test (@allocated get_time_step(pg, eq, interp)) < (tasks ? 32_768 : 8192)
        @test (@allocated update_volumes!(pg, ShepardVolumes())) < (tasks ? 32_768 : 8192)
    end
    set_backend!(PolyesterBackend())

    # Slope limiters run inside the MUSCL pre-gather kernel: static scratch only, nothing allocated per call
    # (the former `MVector` scratch did not compile on device backends).
    let pgl = set_ic!(make_pg_1d(200), x -> exp(-x^2 / 0.02)), i = 100
        nb_slice = pgl.neighbor.ranges[i]
        f_i, f_nb, dists = pgl.rhos[i], neighbour_states(pgl.rhos, pgl), pgl.neighbor.distances
        g = SVector{2, State{1, Float64}}(State{1, Float64}(-3.0), State{1, Float64}(0.5))
        for lim in (BarthJespersenLimiter(:hard), VenkatakrishnanLimiter(:soft), MinmodLimiter(:hard), SuperbeeLimiter(:soft))
            lg = HyperCloudCore._limit_slopes(lim, g, nb_slice, f_i, f_nb, pgl, dists, Val(2))
            @test lg isa SVector{2, State{1, Float64}} && all(isfinite, lg[1]) && lg[1][1] / g[1][1] >= 0
            @test (@allocated HyperCloudCore._limit_slopes(lim, g, nb_slice, f_i, f_nb, pgl, dists, Val(2))) == 0
        end
    end
end
