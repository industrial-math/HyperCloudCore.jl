@testset "Free-body knots one representable time apart" begin
    for T in (Float32, Float64)
        body = free_body(Cuboid((zero(T),), (one(T),)); mass = 1, center = (0,), gravity = (1,)).motion
        t = T(1.75)
        dt = nextfloat(t) - t
        for _ in 1:5
            advance_body!(body, t, dt, zero(Space{1, T}), SVector{0, T}())
            t = nextfloat(t)
        end
        @test body_history(body).time == vcat(zero(T), [T(1.75) + k * dt for k in 0:4])
        @test body_state(body, t).velocity == Space{1, T}(5dt)

        # An exact retry still replaces the last knot and starts from its incoming velocity.
        advance_body!(body, prevfloat(t), dt, Space{1, T}(2), SVector{0, T}())
        @test length(body_history(body).time) == 6
        @test body_state(body, t).velocity == Space{1, T}(7dt)
    end
end
