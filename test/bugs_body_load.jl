@isdefined(block_pg_1d) || include("block_helpers.jl")

# The load of the fluid on a free body is the traction of the state the wall's condition gives at the wall (the body's
# ghosts), not of the fit of the interior particles: a wall that emits (a diffuse kinetic wall) makes the force, and the
# interior state of a uniform gas has none.

# A diffusely emitting wall for the 1-D transport gas: the components moving into the wall (relative to it) keep the
# mirrored value, the others come back with one shared value that returns the mass flux the gas sends
struct _EmitOp end
@inline function (::_EmitOp)(eq::DiscreteTransport{1, M, T, 1, L}, U::State{M, T}, wall) where {M, T, L}
    n, w = wall.normal[1], wall.velocity[1]
    sent = zero(T); back = zero(T)
    @inbounds for k in 1:M
        c = (eq.speeds[k][1] - w) * n
        c > zero(T) ? (sent += c * U[k]) : (back -= c)
    end
    ρw = back > zero(T) ? sent / back : zero(T)
    return State{M, T}(ntuple(k -> ((@inbounds eq.speeds[k][1]) - w) * n > zero(T) ? U[k] : ρw, Val(M)))
end

@testset "A slab held in a drifting transport gas: its load is the momentum the gas loses" begin
    sym = [(-2.0,), (-1.5,), (-1.0,), (-0.5,), (0.5,), (1.0,), (1.5,), (2.0,)]
    eq  = DiscreteTransport(Val(8), sym)
    h   = 1 / 40
    # a free body that may not move (its load is recorded all the same), in a periodic tube: gas and body are closed
    slab = free_body(Tagged(Cuboid((0.4,), (0.6,)), 3); mass = 0.5, center = (0.5,), translate = false)
    geom = GeometricDomain(Cuboid((0.0,), (1.0,); open = true) - slab; mins = (0.0,), maxs = (1.0,), is_periodic = true,
                           bc_map = Dict{Int, AbstractBoundaryCondition}(3 => MirrorBC(_EmitOp())))
    pg = ParticleGrid(geom, (h,), ExponentialWeightFunction(1.0, 2.5h), 8)
    for i in 1:pg.meta.N                                                  # a uniform gas drifting to the right
        pg.rhos[i] = State{8, Float64}(ntuple(k -> 1.0 + 0.25 * sym[k][1], 8))
    end
    ts  = GeneralRKTimeStepper(eq, MUSCL(Float64, 1, 8, 2, MinmodLimiter(:hard), RusanovFlux()), MOOD(NoMOOD()), RK2_SSP_Tableau(Float64))
    gas = () -> sum(pg.core.volumes[i] * sum(sym[k][1] * pg.rhos[i][k] for k in 1:8) for i in 1:pg.meta.N if !pg.core.is_boundary[i])
    P0  = gas()
    dt  = 0.3 * h / 2.0
    advance!((t, d) -> ts(eq, pg, t, d), 0.1, dt)
    body = only(free_bodies(pg))
    F = body_history(body).force
    # The uniform gas against a wall that returns what it receives: on the face the gas drifts onto, the incident half
    # Σ_{v>0} v² f = 10.625 and the emission 1.375 Σ_{v<0} v² = 10.3125 push; on the other face 4.375 + 4.6875 push back.
    # The first load is this, from the ghosts the conditions give the initial state (the interior fit of the uniform gas
    # had no force at all, and 1.78 at the second step).
    @test F[1][1] ≈ 11.875 rtol = 1e-12
    @test all(f -> 11 < f[1] < 12.5, F)
    # what the body takes is what the gas loses, up to the discretisation of the wall (0.98; 0.76 with the interior fit,
    # whose load grew from 0 as the gas next to the wall took up what the wall emits)
    @test 0.97 < dt * sum(f -> f[1], F) / (P0 - gas()) < 1.01
    @test body_state(body, 0.1).center[1] == 0.5
end

# A fluid whose wall traction is its one moment times the wall normal: a uniform pressure
struct _PressureProbe{T} <: HyperbolicPDE{2, 1, T} end
HyperCloudCore.wall_traction(::_PressureProbe, m, wall) = m[1] * wall.normal

@testset "Uniform pressure on a thin slab and an L-shaped body: no force, no torque (Float32, Float64)" begin
    # The fit of the ghosts at a facet of a slab thinner than the spacing: its ghosts form one column, collinear, and in
    # Float32 the normal matrix of the affine fit was not singular by round-off (x-force −0.50, torque 0.019 under a
    # pressure of 5 on a body of perimeter 0.5; −2.68 at one facet)
    for T in (Float32, Float64)
        thin = Cuboid((T(0.42), T(0.40)), (T(0.46), T(0.61)))
        ell  = union(Cuboid((T(0.34), T(0.35)), (T(0.60), T(0.46))), Cuboid((T(0.49), T(0.39)), (T(0.60), T(0.65))))
        for shape in (thin, ell)
            body = free_body(Tagged(shape, 7); mass = 1, center = (0.5, 0.5), rotate = false)
            geom = GeometricDomain(Cuboid((zero(T), zero(T)), (one(T), one(T)); open = true) - body;
                                   mins = (0, 0), maxs = (1, 1), is_periodic = true)
            pg = ParticleGrid(geom, (T(0.05), T(0.05)), ExponentialWeightFunction(one(T), T(0.125)), 1)
            N  = pg.meta.N
            x, isb = pg.core.positions[1:N], pg.core.is_boundary[1:N]
            F, τ = body_load(_PressureProbe{T}(), pg, body, fill(SVector(T(5)), N), x, isb, zero(T))
            @test norm(F) <= 100 * eps(T) * 5 && norm(τ) <= 100 * eps(T) * 5
            # a 2-D transport gas at rest, the same state at every particle (its stress: the pressure 2 on every wall)
            eq = DiscreteTransport(Val(4), [(1, 0), (-1, 0), (0, 1), (0, -1)]; T = T)
            m  = stress_moments(eq, State{4, T}(1, 1, 1, 1))
            F, τ = body_load(eq, pg, body, fill(m, N), x, isb, zero(T))
            @test norm(F) <= 100 * eps(T) * 2 && norm(τ) <= 100 * eps(T) * 2
        end
    end
end

@testset "The fit at a facet changes continuously as a particle crosses the reach" begin
    # (a ghost that left the reach changed the load of a facet from 8 to 0 in a displacement of 2e-5)
    r   = 0.2
    pos = [SVector(0.05, 0.02), SVector(0.1, -0.08), SVector(-0.07, 0.03), SVector(0.0, 0.0)]
    val = [SVector(1.0), SVector(2.0), SVector(1.5), SVector(9.0)]
    fit(p) = begin
        pos[end] = p
        bins = HyperCloudCore._bin_points(pos, falses(4), 4, SVector(-1.0, -1.0), SVector(1.0, 1.0), r, SVector(0.0, 0.0), SVector(0.0, 0.0))
        first(HyperCloudCore._fit_at(bins, pos, val, SVector(0.0, 0.0), r, 1))
    end
    @test abs(fit(SVector(0.0, r - 1e-6))[1] - fit(SVector(0.0, r + 1e-6))[1]) < 1e-4
    # three collinear particles span one direction: the fit there is linear along it, the mean across it (in Float32
    # too, where round-off made the normal matrix of the old fit look regular)
    for T in (Float32, Float64)
        p = [SVector{2, T}(0.1, y) for y in (-0.1, 0.0, 0.1)]
        v = [SVector(T(1) + 3y) for (_, y) in p]
        bins = HyperCloudCore._bin_points(p, falses(3), 3, SVector{2, T}(-1, -1), SVector{2, T}(1, 1), T(0.3), SVector{2, T}(0, 0), SVector{2, T}(0, 0))
        @test first(HyperCloudCore._fit_at(bins, p, v, SVector{2, T}(0, 0.05), T(0.3), 1))[1] ≈ T(1.15) rtol = 10eps(T)
    end
end
