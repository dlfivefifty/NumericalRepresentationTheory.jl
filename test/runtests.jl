using NumericalRepresentationTheory, Permutations, LinearAlgebra, SparseArrays, BlockBandedMatrices, Random, Test
import NumericalRepresentationTheory: gelfandbasis, canonicalprojection, singlemultreduce, singlemultreduce_blockdiag, conjugate, gelfand_reduce, contents2partition, sortcontentsperm

# The tests conjugate representations by random orthogonal matrices. Fix the seed so that
# every run sees the same matrices: some draws make LAPACK's SVD fail to converge.
Random.seed!(0)

@testset "Partitions" begin
    @test_throws ArgumentError partitions(-1)
    @test_throws ArgumentError partitions(0)
    @test partitions(1) == [Partition([1])]
    @test partitions(2) == [Partition([2]), Partition([1,1])]
    @test partitions(3) == [Partition([3]), Partition([2,1]), Partition([1,1,1])]
    @test partitions(4) == [Partition([4]), Partition([3,1]), Partition([2,2]), Partition([2,1,1]), Partition([1,1,1,1])]
end

@testset "YoungTableau from rows" begin
    t = YoungTableau([[1, 3, 4, 5], [2]])
    @test t.partitions == [Partition(1), Partition(1,1), Partition(2,1), Partition(3,1), Partition(4,1)]
    for shape in partitions(5), t in youngtableaux(shape)
        rows = NumericalRepresentationTheory.tableaurows(t)
        @test YoungTableau(rows).partitions == t.partitions
    end
    for rows in (Vector{Int}[], [Int[]], [[1, 2], [2]], [[1, 3]], [[0]],
                 [[2, 1]], [[2], [1]], [[1], [2, 3]])
        @test_throws ArgumentError YoungTableau(rows)
    end
    # front removes the largest entry
    @test Base.front(YoungTableau([[1, 3, 4], [2]])).partitions == YoungTableau([[1, 3], [2]]).partitions
    @test Base.front(YoungTableau([[1, 2], [3]])).partitions == YoungTableau([[1, 2]]).partitions
end

@testset "contentvector" begin
    @test contentvector(YoungTableau([[1, 3, 4], [2]])) == [0, -1, 1, 2]
    @test contentvector(YoungTableau([[1, 2, 5], [3, 4], [6]])) == [0, 1, -1, 0, 2, -2]
    @test contentvector(YoungTableau([[1, 2, 3]])) == [0, 1, 2]
    @test contentvector(YoungTableau([[1], [2], [3]])) == [0, -1, -2]
    for n = 1:6, σ in partitions(n)
        ts = youngtableaux(σ)
        cs = contentvector.(ts)
        @test all(c -> contents2partition(c) == σ, cs)
        @test allunique(cs)
        if n > 1
            # Young–Jucys–Murphy elements are diagonal in Young's orthogonal form
            X = gelfandbasis(Matrix.(Representation(σ).generators))
            for k = 1:n-1
                @test X[k] ≈ Diagonal([c[k+1] for c in cs]) atol=1E-12
            end
        end
    end
end

@testset "YoungTableau display" begin
    t = youngtableaux(Partition([3,2]))[4]
    @test YoungMatrix(t) == [1 2 4; 3 5 0]
    @test sprint(show, t) == "[[1, 2, 4], [3, 5]]"
    @test sprint(show, MIME"text/plain"(), t) ==
        """
        ┌───┬───┬───┐
        │ 1 │ 2 │ 4 │
        ├───┼───┼───┘
        │ 3 │ 5 │
        └───┴───┘"""

    @test sprint(show, MIME"text/plain"(), only(youngtableaux(Partition([1])))) ==
        """
        ┌───┐
        │ 1 │
        └───┘"""

    @test sprint(show, MIME"text/plain"(), youngtableaux(Partition([2,2]))[2]) ==
        """
        ┌───┬───┐
        │ 1 │ 2 │
        ├───┼───┤
        │ 3 │ 4 │
        └───┴───┘"""

    # two-digit entries widen every column
    t = youngtableaux(Partition([3,1,1,1,1,1,1,1]))[end]
    @test sprint(show, t) == "[[1, 2, 3], [4], [5], [6], [7], [8], [9], [10]]"
    @test sprint(show, MIME"text/plain"(), t) ==
        """
        ┌────┬────┬────┐
        │  1 │  2 │  3 │
        ├────┼────┴────┘
        │  4 │
        ├────┤
        │  5 │
        ├────┤
        │  6 │
        ├────┤
        │  7 │
        ├────┤
        │  8 │
        ├────┤
        │  9 │
        ├────┤
        │ 10 │
        └────┘"""

    # vectors of tableaux use the compact form
    @test sprint(show, MIME"text/plain"(), youngtableaux(Partition([2,1]))) ==
        "2-element Vector{YoungTableau}:\n [[1, 3], [2]]\n [[1, 2], [3]]"
end

@testset "Representations" begin
    σ = Partition([3,3,2,1])
    @test length(youngtableaux(σ)) == hooklength(σ)
    @test all(isdiag,gelfandbasis(Representation(σ).generators)[3])

    @test multiplicities(standardrepresentation(4))[Partition([3,1])] == 1

    @testset "Standard irreducibles" begin
        for λ in ((3,1), (3,2,1))
            σ = Partition(λ...)
            n, d = Int(σ), Int(hooklength(σ))
            ρ = Representation(λ...; orthogonal=false)
            ρ_orth = Representation(λ...)
            Q, Qinv = changeofbasis(λ...)
            @test size(ρ) == size(ρ_orth) == (d,d)
            @test eltype(ρ.generators[1]) == Int
            @test !issymmetric(Matrix(ρ.generators[1]))
            @test Q * Qinv ≈ I
            @test Qinv * Q ≈ I
            @test istriu(Q)
            @test all(diag(Q) .> 0)

            # Coxeter relations
            s = ρ.generators
            for i = 1:n-1
                @test s[i]^2 == I
                i < n-1 && @test s[i]*s[i+1]*s[i] == s[i+1]*s[i]*s[i+1]
                for j = i+2:n-1
                    @test s[i]*s[j] == s[j]*s[i]
                end
            end

            for g in PermGen(n)
                @test tr(ρ(g)) ≈ tr(ρ_orth(g)) atol=1E-12
                @test Q * Matrix(ρ(g)) ≈ Matrix(ρ_orth(g)) * Q
                @test Qinv * Matrix(ρ_orth(g)) ≈ Matrix(ρ(g)) * Qinv
            end
        end
    end


    s = standardrepresentation(3)
    ρ = s ⊗ s
    @test multiplicities(ρ)[Partition([2,1])] == 3


    ρ = Representation(Partition([3,2,1])) ⊗ Representation(Partition([2,2,2]))
    @test multiplicities(ρ)[Partition([3,2,1])] == 2


    ρ = Representation(Partition([3,2])) ⊗ Representation(Partition([2,2,1])) ⊗ Representation(Partition([3,1,1]))
    λ,Q = blockdiagonalize(ρ)
    irreps = Representation(λ)
    for k = 1:length(ρ.generators)
        @test Q' * ρ.generators[k] * Q ≈ irreps.generators[k]
    end

    @testset "Rotate irrep" begin
        ρ  = Representation(3,2,1,1)
        λ,Q = blockdiagonalize(ρ)
        @test Q ≈ -I || Q ≈ I
        @test multiplicities(ρ)[Partition(3,2,1,1)] == 1

        Q = qr(randn(size(ρ,1), size(ρ,1))).Q
        ρ̃ = Representation(map(τ -> Q*τ*Q', ρ.generators))
        @test multiplicities(ρ̃) == multiplicities(ρ)
        @test abs.(blockdiagonalize(ρ̃)[2]) ≈ abs.(Matrix(Q))
    end

    @testset "Rico Bug" begin
        ρ = Representation(2,1)
        g = Permutation([1,2,3])
        @test ρ(g) == I(2)
    end

    @testset "group by rep" begin
        s = standardrepresentation(4)
        ρ = s ⊗ s
        Λ = gelfand_reduce(ρ)[1]
        p = sortcontentsperm(Λ)
        @test contents2partition(Λ[p,:]) == [fill(Partition(2,1,1),3); fill(Partition(2,2),2); fill(Partition(3,1),9); fill(Partition(4),2)]
    end

    @testset "singlemultreduce_blockdiag" begin
        σ = Representation(3,2,1)
        ρ = blockdiag(σ, σ)
        Q = qr(randn(size(ρ))).Q
        ρ = conjugate(ρ, Q)
        Λ, Q̃ = gelfand_reduce(ρ)
        p = sortcontentsperm(Λ)
        ρ = conjugate(ρ, Q̃[:,p])
        Q = singlemultreduce(ρ)

        Q̃ = singlemultreduce_blockdiag(ρ, σ)
        @test Q̃'Q̃ ≈ I
        for (σ_k,g) in zip(blockdiag(σ,σ).generators,ρ.generators)
            @test Q̃'g*Q̃ ≈ Q'g*Q ≈ σ_k
        end

        ρ = blockdiag(σ, σ)
        Q = qr(randn(size(ρ))).Q
        ρ = conjugate(ρ, Q)
        λ,Q = blockdiagonalize(ρ)
        for (σ_k,g) in zip(blockdiag(σ,σ).generators,ρ.generators)
            @test Q'g*Q ≈ σ_k
        end
    end

    @testset "reduce matrix" begin
        σ = Representation(2,2,1)
        ρ = blockdiag(σ, σ, σ)
        Q = qr(randn(size(ρ))).Q
        ρ = conjugate(ρ, Q)

        m = size(σ,1)
        ℓ = size(ρ,1)
        μ = ℓ ÷ m
        n = length(ρ.generators)+1

        jr = Int[]
        for κ = 1:m
            append!(jr, range((κ-1)*μ*m+κ; step=m, length=μ))
        end

        @time A = vcat((kron.(Ref(I(m)), ρ.generators) .- kron.(σ.generators, Ref(I(ℓ))))...);
        B = zeros(m*(n-1)*ℓ, length(jr));
        @time for κ=1:m, j= 1:μ, k = 1:n-1
            B[range((k-1)*m*ℓ + (κ-1)*ℓ + 1; length=ℓ),(κ-1)*μ+j] = ρ.generators[k][:,(j-1)*m+κ]
            B[range((k-1)*m*ℓ + (j-1)*m + κ; step=ℓ, length=m),(κ-1)*μ+j] -= σ.generators[k][:,κ]
        end
        @test B ≈ A[:,jr]
    end
end

@testset "Canonical Projection" begin
    @testset "standard" begin
        ρ = standardrepresentation(4)
        @test rank(canonicalprojection(Partition(4), ρ)) == 1
        @test rank(canonicalprojection(Partition(3,1), ρ)) == 3

        P_1 = canonicalprojection(Partition(4), ρ)
        P_2 = canonicalprojection(Partition(3,1), ρ)
        @test P_1^2 ≈ P_1
        @test P_2^2 ≈ P_2

        Q_1 = qr(P_1).Q[:,1:1]
        @test Q_1' ≈ Q_1'*P_1
        Q_2 = qr(P_2).Q[:,1:3]
        @test Q_2' ≈ Q_2'*P_2
        Q = [Q_1 Q_2]'
        @test Q'Q ≈ I
        ρ_2 = Representation(3,1)
        # we don't guarantee the ordering
        @test_broken Q*ρ.generators[1]*Q' ≈ blockdiag(sparse(I(1)),ρ_2.generators[3])
        @test_broken Q*ρ.generators[2]*Q' ≈ blockdiag(sparse(I(1)),ρ_2.generators[2])
        @test_broken Q*ρ.generators[3]*Q' ≈ blockdiag(sparse(I(1)),ρ_2.generators[1])
    end
    @testset "tensor" begin
        s = standardrepresentation(4)
        ρ = s ⊗ s
        λ,Q = blockdiagonalize(ρ)
        @test rank(canonicalprojection(Partition(4), ρ)) == 2
        @test rank(canonicalprojection(Partition(3,1), ρ)) == 3*3
        @test rank(canonicalprojection(Partition(2,2), ρ)) == 2
        @test rank(canonicalprojection(Partition(1,1,1,1), ρ)) == 0

        P_4 = canonicalprojection(Partition(4), ρ)
        @test P_4^2 ≈ P_4
        P_31 = canonicalprojection(Partition(3,1), ρ)
        @test P_31^2 ≈ P_31
        P_22 = canonicalprojection(Partition(2,2), ρ)
        @test P_22^2 ≈ P_22
        P_211 = canonicalprojection(Partition(2,1,1), ρ)
        @test P_211^2 ≈ P_211

        @test P_4*Q[:,end-1:end] ≈ Q[:,end-1:end]
        @test norm(P_4*Q[:,1:end-2]) ≤ 1E-15
        @test norm(P_31*Q[:,end-1:end]) ≤ 1E-15
        @test P_31*Q[:,end-10:end-2] ≈ Q[:,end-10:end-2]
        @test norm(P_31*Q[:,1:end-11]) ≤ 1E-15
        @test norm(P_22*Q[:,1:3]) ≤ 1E-14
        @test P_22*Q[:,4:5] ≈ Q[:,4:5]
        @test norm(P_22*Q[:,6:end]) ≤ 1E-14
        @test norm(P_211*Q[:,4:end]) ≤ 1E-14
        @test P_211*Q[:,1:3] ≈ Q[:,1:3]


        Q_31 = svd(P_31).U[:,1:9]
        @test Q_31'*P_31 ≈ Q_31'
        @test Q_31'*Q_31 ≈ I

        σ = Partition(3,1)
        n = Int(σ)
        ρ_31 = Representation(σ)
        n_σ = size(ρ_31,1)
        p_11 = n_σ/factorial(n) * sum(ρ_31(inv(g))[1,1]*ρ(g) for g in PermGen(n))
        @test p_11^2 ≈ p_11

        # sects a single representation
        @test rank(p_11 * P_31) == rank(p_11) == 3
        V_31_11 = svd(p_11).U[:,1:3]

        # V_31_11 is a basis
        Q̃_31 = hcat([Matrix(svd(hcat([(
        p_α1 = n_σ/factorial(n) * sum(ρ_31(inv(g))[1,α]*ρ(g) for g in PermGen(n));
        p_α1 * V_31_11[:,j]) for α = 1:3]...)).U) for j = 1:3]...)
        @test Q̃_31'Q̃_31 ≈ I

        # Q̃_31 spans same space as columns of Q
        @test norm(Q̃_31'Q[:,end-1:end]) ≤ 1E-14
        @test rank(Q̃_31'Q[:,end-10:end-2]) == 9
        @test norm(Q̃_31'Q[:,1:end-11]) ≤ 1E-14

        # this shows the action of ρ acts on each column space separately
        @test Q̃_31'ρ.generators[1]*Q̃_31 ≈ Diagonal(Q̃_31'ρ.generators[1]*Q̃_31)
        @test Q̃_31'ρ.generators[2]*Q̃_31 ≈ blockdiag(sparse((Q̃_31'ρ.generators[2]*Q̃_31)[1:3,1:3]), sparse((Q̃_31'ρ.generators[2]*Q̃_31)[4:6,4:6]), sparse((Q̃_31'ρ.generators[2]*Q̃_31)[7:end,7:end]))
        @test Q̃_31'ρ.generators[3]*Q̃_31 ≈ blockdiag(sparse((Q̃_31'ρ.generators[3]*Q̃_31)[1:3,1:3]), sparse((Q̃_31'ρ.generators[3]*Q̃_31)[4:6,4:6]), sparse((Q̃_31'ρ.generators[3]*Q̃_31)[7:end,7:end]))

        # replace basis
        Q̃ = copy(Q)
        Q̃[:,3:3 +8] = Q̃_31
        ρ_22 = Representation(2,2)
        ρ_211 = Representation(2,1,1)
        @test_skip Q'*ρ.generators[1]*Q ≈ blockdiag(sparse(I(2)),fill(ρ_31.generators[1],3)..., ρ_22.generators[1], ρ_211.generators[1])
        @test_skip Q'*ρ.generators[2]*Q ≈ blockdiag(sparse(I(2)),fill(ρ_31.generators[2],3)..., ρ_22.generators[2], ρ_211.generators[2])
        @test_skip Q'*ρ.generators[3]*Q ≈ blockdiag(sparse(I(2)),fill(ρ_31.generators[3],3)..., ρ_22.generators[3], ρ_211.generators[3])

        @test_skip Q̃'*ρ.generators[1]*Q̃ ≈ blockdiag(sparse(I(2)),fill(ρ_31.generators[1],3)..., ρ_22.generators[1], ρ_211.generators[1])
        @test_skip Q̃'*ρ.generators[2]*Q̃ ≈ blockdiag(sparse(I(2)),fill(ρ_31.generators[2],3)..., ρ_22.generators[1], ρ_211.generators[1])
    end
end


# basis = gelfandbasis(Representation(Partition([3,2,1])).generators)
# Λ = Matrix{Int}(undef, size(basis[1],1), length(basis))
# for k in axes(Λ,1), j in axes(Λ,2)
#     Λ[k,j] = round(Int,basis[j][k,k])
# end
