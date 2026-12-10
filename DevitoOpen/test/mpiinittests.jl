using Devito, Test

# Needs a fresh process. runtests.jl runs it under mpiexec, which also fails if MPI is not finalized at exit.
@testset "mpi_initialize_for_decoupler" begin
    @test !mpi_is_initialized_for_decoupler()
    @test mpi_initialize_for_decoupler() === nothing
    @test mpi_is_initialized_for_decoupler()
    @test mpi_initialize_for_decoupler() === nothing
    @test mpi_is_initialized_for_decoupler()
end
