@testset "Growable copies into a PermutedDimsArray" begin
    src = Growable([1, 2])
    dest = PermutedDimsArray(zeros(Int, 2), (1,))
    @test copyto!(dest, src) === dest
    @test parent(dest) == [1, 2]

    dense = zeros(Int, 3)
    @test copyto!(dense, src) === dense
    @test copyto!(dense, 2, src, 1, 2) === dense
    @test dense == [1, 1, 2]
end
