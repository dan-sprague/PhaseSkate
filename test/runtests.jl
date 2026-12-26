using Test
using PhaseSkate
using LinearAlgebra
using Statistics
using Distributions
using SpecialFunctions: logbeta
using Enzyme
using FiniteDifferences

# Resolve name conflicts between Distributions.sample and PhaseSkate.sample
const sample = PhaseSkate.sample

@testset "PhaseSkate" begin

# ═══════════════════════════════════════════════════════════════════════════════
# Log PDF Functions
# ═══════════════════════════════════════════════════════════════════════════════

@testset "Log PDF Functions" begin
    @testset "Density Evaluations" begin
        @test normal_lpdf(0.0, 0.0, 1.0) ≈ logpdf(Normal(0.0, 1.0), 0.0)
        @test cauchy_lpdf(0.0, 0.0, 1.0) ≈ logpdf(Cauchy(0.0, 1.0), 0.0)
        @test exponential_lpdf(1.0, 2.0) ≈ logpdf(Exponential(2.0), 1.0)
        @test gamma_lpdf(1.0, 2.0, 3.0) ≈ logpdf(Gamma(2.0, 1.0 / 3.0), 1.0)
        @test poisson_lpdf(3, 2.5) ≈ logpdf(Poisson(2.5), 3)
        @test binomial_lpdf(5, 10, 0.5) ≈ logpdf(Binomial(10, 0.5), 5)
        @test beta_binomial_lpdf(5, 10, 2.0, 3.0) ≈ logpdf(BetaBinomial(10, 2.0, 3.0), 5)
        @test weibull_lpdf(1.5, 2.0, 3.0) ≈ logpdf(Weibull(2.0, 3.0), 1.5)
    end

    @testset "Beta Distribution" begin
        @test beta_lpdf(-0.5, 2.0, 2.0) == -Inf
        @test multi_normal_cholesky_lpdf([0.0], [0.0], [0.0]) == -Inf
    end

    @testset "MVN Cholesky Log-PDF" begin
        Σ = [2.0 0.5;
             0.5 1.0]
        L = cholesky(Σ).L
        μ = [1.0, -0.5]
        x = [0.5, 0.2]

        @testset "Mathematical Accuracy" begin
            dist = MvNormal(μ, Σ)
            expected_logpdf = logpdf(dist, x)
            @test multi_normal_cholesky_lpdf(x, μ, L) ≈ expected_logpdf
        end

        @testset "Illegal Parameter Rejection" begin
            L_zero = LowerTriangular([0.0 0.0;
                                      0.5 1.0])
            @test multi_normal_cholesky_lpdf(x, μ, L_zero) == -Inf

            L_negative = LowerTriangular([-1.0  0.0;
                                           0.5  1.0])
            @test multi_normal_cholesky_lpdf(x, μ, L_negative) == -Inf
        end
    end

    @testset "LKJ Correlation Cholesky Log-PDF" begin
        @testset "Mathematical Accuracy (2x2 Case)" begin
            ρ = 0.5
            L_valid = LowerTriangular([1.0 0.0;
                                       ρ   sqrt(1.0 - ρ^2)])
            η = 2.0
            # Kernel: 2*log(L[2,2]) = log(0.75)
            # Normalizing constant for K=2: logbeta(η,η) + (2η-1)*log(2)
            log_c = logbeta(η, η) + (2η - 1) * log(2)
            expected_logpdf = log(0.75) - log_c
            @test lkj_corr_cholesky_lpdf(L_valid, η) ≈ expected_logpdf
        end

        @testset "Illegal Parameter Rejection" begin
            L_valid = LowerTriangular([1.0 0.0; 0.5 sqrt(0.75)])
            @test lkj_corr_cholesky_lpdf(L_valid, 0.0) == -Inf
            @test lkj_corr_cholesky_lpdf(L_valid, -1.0) == -Inf

            L_zero_diag = LowerTriangular([0.0 0.0;
                                           0.5 1.0])
            @test lkj_corr_cholesky_lpdf(L_zero_diag, 2.0) == -Inf

            L_neg_diag = LowerTriangular([1.0  0.0;
                                          0.5 -0.1])
            @test lkj_corr_cholesky_lpdf(L_neg_diag, 2.0) == -Inf
        end
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# Enzyme Gradient Tests
# ═══════════════════════════════════════════════════════════════════════════════

using PhaseSkate: ∇logp_reverse!

function simple_normal((; mu, sigma), (; y))
    lp = normal_lpdf(mu, 0.0, 10.0) + exponential_lpdf(sigma, 1.0)
    for i in eachindex(y)
        lp += normal_lpdf(y[i], mu, sigma)
    end
    return lp
end
simple_normal_model(y) = Model(simple_normal, (mu = Reals(), sigma = Positive()), (; y))

@testset "Enzyme Gradient via Model" begin
    y_data = randn(10)
    m = simple_normal_model(y_data)

    q = zeros(Float64, m.dim)
    g = zeros(Float64, m.dim)

    lp, ok = ∇logp_reverse!(g, m, q)
    @test ok
    @test isfinite(lp)

    # Compare against finite differences
    fdm = central_fdm(5, 1)
    fd_grad = FiniteDifferences.grad(fdm, q -> log_prob(m, q), q)[1]
    @test g ≈ fd_grad rtol=1e-5
end

# ═══════════════════════════════════════════════════════════════════════════════
# Constraint Transforms
# ═══════════════════════════════════════════════════════════════════════════════

@testset "Constraint Transforms" begin
    @testset "IdentityConstraint" begin
        c = IdentityConstraint()
        @test transform(c, 1.5) == 1.5
        @test log_abs_det_jacobian(c, 1.5) == 0.0
    end

    @testset "LowerBounded" begin
        c = LowerBounded(0.0)
        @test transform(c, 0.0) ≈ 1.0
        @test transform(c, -10.0) > 0.0
    end

    @testset "Bounded" begin
        c = Bounded(0.0, 1.0)
        @test 0.0 < transform(c, 0.0) < 1.0
        @test 0.0 < transform(c, -5.0) < 1.0
        @test 0.0 < transform(c, 5.0) < 1.0
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# Integration Test: Model → sample
# ═══════════════════════════════════════════════════════════════════════════════

@testset "Integration: Define → Sample" begin
    y_data = randn(20)
    m = simple_normal_model(y_data)

    @test m.dim == 2
    @test isfinite(log_prob(m, zeros(m.dim)))

    ch = sample(m, 100; warmup=50, chains=2, seed=42)
    @test ch isa Chains
    @test size(ch.data, 1) == 100   # nsamples
    @test size(ch.data, 3) == 2     # nchains

    mu_post = mean(ch, :mu)
    @test isfinite(mu_post)

    ess_val = min_ess(ch)
    @test ess_val > 0
end

# ═══════════════════════════════════════════════════════════════════════════════
# Regression Tests — Untested lpdf Functions
# ═══════════════════════════════════════════════════════════════════════════════

@testset "Scalar lpdf Regression" begin
    @testset "lognormal_lpdf" begin
        for (x, μ, σ) in [(1.0, 0.0, 1.0), (2.5, 1.0, 0.5), (0.1, -1.0, 2.0)]
            @test lognormal_lpdf(x, μ, σ) ≈ logpdf(LogNormal(μ, σ), x)
        end
    end

    @testset "gamma_lpdf far from 1" begin
        for x in (1e-300, 1e-100, 1e-20, 1e-10, 0.5, 40.0), α in (1e-20, 0.1667, 1.0, 3.0, 50.0), β in (1e-5, 1.0, 5.0)
            @test gamma_lpdf(x, α, β) ≈ logpdf(Gamma(α, 1 / β), x) rtol=1e-10 atol=1e-14
        end
        @test gamma_lpdf(-1.0, 2.0, 1.0) == -Inf
        @test gamma_lpdf(0.0, 1.0, 2.0) ≈ log(2.0)
        # On the log scale the left tail has slope α, however far out
        m = Model((θ, d) -> gamma_lpdf(θ.x, 0.1667, 1.0), (x = Positive(),))
        for u in (-30.0, -37.0, -100.0, -500.0)
            g = zeros(1)
            PhaseSkate.∇logp_reverse!(g, m, [u])
            @test g[1] ≈ 0.1667 rtol=1e-8
            PhaseSkate.∇logp_forward!(g, m, [u], ([1.0],))
            @test g[1] ≈ 0.1667 rtol=1e-8
        end
    end

    @testset "student_t_lpdf" begin
        for (x, ν, μ, σ) in [(0.0, 3.0, 0.0, 1.0), (1.5, 5.0, 1.0, 2.0), (-2.0, 1.0, 0.0, 0.5)]
            @test student_t_lpdf(x, ν, μ, σ) ≈ logpdf(LocationScale(μ, σ, TDist(ν)), x)
        end
    end

    @testset "uniform_lpdf" begin
        for (x, lo, hi) in [(0.5, 0.0, 1.0), (3.0, 2.0, 5.0), (-1.0, -2.0, 0.0)]
            @test uniform_lpdf(x, lo, hi) ≈ logpdf(Uniform(lo, hi), x)
        end
    end

    @testset "laplace_lpdf" begin
        for (x, μ, b) in [(0.0, 0.0, 1.0), (2.0, 1.0, 0.5), (-3.0, 0.0, 2.0)]
            @test laplace_lpdf(x, μ, b) ≈ logpdf(Laplace(μ, b), x)
        end
    end

    @testset "logistic_lpdf" begin
        for (x, μ, s) in [(0.0, 0.0, 1.0), (2.0, 1.0, 0.5), (-3.0, 0.0, 2.0)]
            @test logistic_lpdf(x, μ, s) ≈ logpdf(Logistic(μ, s), x)
        end
    end

    @testset "neg_binomial_2_lpdf" begin
        for (y, μ, ϕ) in [(0, 5.0, 2.0), (3, 10.0, 1.0), (10, 3.0, 5.0)]
            p = ϕ / (ϕ + μ)
            r = ϕ
            @test neg_binomial_2_lpdf(y, μ, ϕ) ≈ logpdf(NegativeBinomial(r, p), y)
        end
    end

    @testset "bernoulli_logit_lpdf" begin
        for (y, α) in [(1, 0.0), (0, 2.0), (1, -1.5)]
            p = 1.0 / (1.0 + exp(-α))
            @test bernoulli_logit_lpdf(y, α) ≈ logpdf(Bernoulli(p), y)
        end
    end

    @testset "binomial_logit_lpdf" begin
        for (y, n, α) in [(3, 10, 0.0), (0, 5, -1.0), (7, 10, 1.5)]
            p = 1.0 / (1.0 + exp(-α))
            @test PhaseSkate.binomial_logit_lpdf(y, n, α) ≈ logpdf(Binomial(n, p), y)
        end
    end

    @testset "categorical_logit_lpdf" begin
        α = [1.0, 2.0, 0.5]
        softmax_α = exp.(α) ./ sum(exp.(α))
        for y in 1:3
            @test categorical_logit_lpdf(y, α) ≈ logpdf(Categorical(softmax_α), y)
        end
    end

    @testset "weibull_logsigma_lpdf" begin
        for (x, α, log_σ) in [(1.0, 2.0, 0.0), (0.5, 1.5, -0.5), (2.0, 0.8, 1.0)]
            @test weibull_logsigma_lpdf(x, α, log_σ) ≈ weibull_lpdf(x, α, exp(log_σ))
        end
    end
end

@testset "Multivariate lpdf Regression" begin
    @testset "multi_normal_diag_lpdf — all overloads" begin
        x = [1.0, -0.5, 0.3]

        # Scalar μ, scalar σ
        @test multi_normal_diag_lpdf(x, 0.0, 1.0) ≈ logpdf(MvNormal(zeros(3), I), x)

        # Vector μ, scalar σ
        μ_vec = [0.5, -0.5, 0.0]
        @test multi_normal_diag_lpdf(x, μ_vec, 2.0) ≈ logpdf(MvNormal(μ_vec, 4.0 * I), x)

        # Vector μ, vector σ
        σ_vec = [1.0, 2.0, 0.5]
        Σ_diag = Diagonal(σ_vec .^ 2)
        @test multi_normal_diag_lpdf(x, μ_vec, σ_vec) ≈ logpdf(MvNormal(μ_vec, Σ_diag), x)
    end

    @testset "multi_normal_cholesky_scaled_lpdf" begin
        x = [1.0, -0.5]
        μ = [0.0, 0.0]
        log_sigma = [log(2.0), log(3.0)]
        L_corr = LowerTriangular([1.0 0.0; 0.3 sqrt(1 - 0.09)])
        L_full = diag_pre_multiply(exp.(log_sigma), L_corr)
        @test multi_normal_cholesky_scaled_lpdf(x, μ, log_sigma, L_corr) ≈ multi_normal_cholesky_lpdf(x, μ, L_full)
    end

    @testset "dirichlet_lpdf" begin
        x = [0.2, 0.3, 0.5]
        α_vec = [2.0, 3.0, 1.0]
        @test dirichlet_lpdf(x, α_vec) ≈ logpdf(Dirichlet(α_vec), x)

        # Scalar α overload
        @test dirichlet_lpdf(x, 2.0) ≈ logpdf(Dirichlet(3, 2.0), x)
    end

    @testset "correlated_topic_lpdf" begin
        # K=2 topics, V=3 words — hand-computed
        eta = [0.0, 0.0]  # equal topic weights → θ = [0.5, 0.5]
        log_phi = [log(0.5) log(0.3);
                   log(0.3) log(0.5);
                   log(0.2) log(0.2)]
        lse_phi = [log(0.5 + 0.3 + 0.2), log(0.3 + 0.5 + 0.2)]
        x_row = [10.0, 5.0, 3.0]

        result = correlated_topic_lpdf(x_row, eta, log_phi, lse_phi)
        @test isfinite(result)

        # Manual: with equal θ, p(w=v) = 0.5*(phi_norm[v,1] + phi_norm[v,2])
        # phi_norm[:,k] = phi[:,k] / sum(phi[:,k]) — but phi already sums to 1 per topic
        p_word = 0.5 .* [0.5, 0.3, 0.2] .+ 0.5 .* [0.3, 0.5, 0.2]
        expected = sum(x_row .* log.(p_word))
        @test result ≈ expected
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# Regression Tests — Untested Bijections
# ═══════════════════════════════════════════════════════════════════════════════

@testset "Bijection Regression" begin
    @testset "UpperBounded" begin
        c = UpperBounded(5.0)
        y = transform(c, 0.0)
        @test y < 5.0
        @test isfinite(log_abs_det_jacobian(c, 0.0))
    end

    @testset "SimplexConstraint" begin
        y = randn(2)  # K-1 = 2, K = 3
        x, log_jac = simplex_transform(y)
        @test length(x) == 3
        @test sum(x) ≈ 1.0
        @test all(0 .< x .< 1)
        @test isfinite(log_jac)

        # simplex_transform! matches simplex_transform
        x2 = similar(x)
        log_jac2 = simplex_transform!(x2, y)
        @test x2 ≈ x
        @test log_jac2 ≈ log_jac

        # Extreme values still sum to 1
        x_extreme, _ = simplex_transform([100.0, -100.0])
        @test sum(x_extreme) ≈ 1.0 atol=1e-10
    end

    @testset "OrderedConstraint" begin
        x = randn(4)
        y, log_jac = ordered_transform(x)
        @test issorted(y)
        @test isfinite(log_jac)

        # ordered_transform! matches ordered_transform
        y2 = similar(y)
        log_jac2 = PhaseSkate.ordered_transform!(y2, x)
        @test y2 ≈ y
        @test log_jac2 ≈ log_jac

        # Also test via struct interface
        oc = OrderedConstraint()
        y3 = transform(oc, x)
        @test y3 ≈ y
    end

    @testset "corr_cholesky_transform" begin
        # D=2: 1 free param
        z2 = [0.5]
        L2, jac2 = corr_cholesky_transform(z2, 2)
        R2 = L2 * L2'
        @test R2[1,1] ≈ 1.0
        @test R2[2,2] ≈ 1.0
        @test isfinite(jac2)
        @test all(eigvals(Symmetric(R2)) .> 0)

        # D=3: 3 free params
        z3 = [0.0, 0.3, -0.5]
        L3, jac3 = corr_cholesky_transform(z3, 3)
        R3 = L3 * L3'
        for i in 1:3
            @test R3[i,i] ≈ 1.0
        end
        @test isfinite(jac3)
        @test all(eigvals(Symmetric(R3)) .> 0)
    end

    @testset "ordered_simplex_matrix!" begin
        K, V = 2, 3
        q = randn(K * (V - 1))
        mat = zeros(K, V)
        log_jac = ordered_simplex_matrix!(mat, q, K, V)

        # Each row sums to 1
        for k in 1:K
            @test sum(mat[k, :]) ≈ 1.0
        end
        # First column strictly increasing
        @test mat[1, 1] < mat[2, 1]
        @test isfinite(log_jac)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# Regression Tests — Utilities and Chain Diagnostics
# ═══════════════════════════════════════════════════════════════════════════════

@testset "Utility Regression" begin
    @testset "log_sum_exp" begin
        @test log_sum_exp([0.0]) == 0.0
        @test log_sum_exp([0.0, 0.0]) ≈ log(2)
        # Numerical stability with extreme values
        @test log_sum_exp([-1000.0, -1000.0]) ≈ -1000.0 + log(2)
    end

    @testset "log_mix — callback overload" begin
        # Equal weights, same component → simplifies to single component
        weights = [0.5, 0.5]
        result = log_mix(weights) do j
            normal_lpdf(0.0, 0.0, 1.0)
        end
        @test result ≈ normal_lpdf(0.0, 0.0, 1.0)
    end

    @testset "log_mix — two-vector overload" begin
        log_w = [log(0.3), log(0.7)]
        log_lik = [-1.0, -2.0]
        expected = log(0.3 * exp(-1.0) + 0.7 * exp(-2.0))
        @test log_mix(log_w, log_lik) ≈ expected
    end

    @testset "log_mix — three-arg overload" begin
        a = [log(0.3), log(0.7)]
        b = [-1.0, -2.0]
        offset = 0.5
        expected = log_mix(a .+ offset, b)
        @test log_mix(a, b, offset) ≈ expected
    end
end

@testset "Chain Diagnostics Regression" begin
    # Build a minimal Chains object for testing ci and thin
    y_data = randn(20)
    m = simple_normal_model(y_data)
    ch = sample(m, 200; warmup=100, chains=2, seed=123)

    @testset "ci" begin
        lo95, hi95 = ci(ch, :mu; level=0.95)
        mu_mean = mean(ch, :mu)
        @test lo95 < mu_mean < hi95

        # Narrower at level=0.5
        lo50, hi50 = ci(ch, :mu; level=0.5)
        @test (hi50 - lo50) < (hi95 - lo95)
    end

    @testset "thin" begin
        ch_thin = thin(ch, 50)
        @test size(ch_thin.data, 1) == 50

        # M > nsamples → clamped to nsamples
        ch_big = thin(ch, 10000)
        @test size(ch_big.data, 1) == size(ch.data, 1)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# Error Handling Tests
# ═══════════════════════════════════════════════════════════════════════════════

@testset "Argument Error Guards" begin
    @test_throws ArgumentError uniform_lpdf(0.5, 5.0, 2.0)   # lo > hi
    @test_throws ArgumentError uniform_lpdf(0.5, 3.0, 3.0)   # lo == hi
    @test_throws ArgumentError log_sum_exp(Float64[])

    @testset "ci level out of range" begin
        y_data = randn(20)
        m = simple_normal_model(y_data)
        ch = sample(m, 50; warmup=25, chains=1, seed=99)
        @test_throws ArgumentError ci(ch, :mu; level=0.0)
        @test_throws ArgumentError ci(ch, :mu; level=1.0)
        @test_throws ArgumentError ci(ch, :mu; level=-0.5)
    end

    @testset "thin M <= 0" begin
        y_data = randn(20)
        m = simple_normal_model(y_data)
        ch = sample(m, 50; warmup=25, chains=1, seed=99)
        @test_throws ArgumentError thin(ch, 0)
        @test_throws ArgumentError thin(ch, -1)
    end
end

@testset "Boundary Value Tests" begin
    @testset "beta_lpdf and dirichlet_lpdf near the edges" begin
        for x in (1e-300, 1e-100, 1e-20, 1e-10, 0.5, 1 - 1e-10, prevfloat(1.0)), α in (1e-5, 0.1, 1.0, 3.0), β in (1e-5, 0.1, 1.0, 3.0)
            @test beta_lpdf(x, α, β) ≈ logpdf(Beta(α, β), x) rtol=1e-10 atol=1e-13
        end
        @test beta_lpdf(1.0, 2.0, 0.1) ≈ beta_lpdf(prevfloat(1.0), 2.0, 0.1)      # no false peak at 1
        for x in ([1e-300, 1e-20, 0.3, 0.7], [1e-100, 1e-200, 1e-18, 1.0]), α in ([0.1, 0.2, 1.0, 3.0], [1e-5, 0.1, 0.1, 0.1])
            @test dirichlet_lpdf(x, α) ≈ logpdf(Dirichlet(α), x) rtol=1e-10
            @test dirichlet_lpdf(x, 0.1) ≈ logpdf(Dirichlet(4, 0.1), x) rtol=1e-10
        end
        @test dirichlet_lpdf([-0.1, 0.5, 0.6], 0.5) == dirichlet_lpdf([-0.1, 0.5, 0.6], [0.5, 0.5, 0.5]) == -Inf
        # As for gamma: in the tail where x goes to 0, the slope is α
        b = Model((θ, d) -> beta_lpdf(θ.x, 0.1, 0.3), (x = UnitInterval(),))
        d1 = Model((θ, d) -> dirichlet_lpdf(θ.w, 0.1), (w = Simplex(4),))
        d2 = Model((θ, d) -> dirichlet_lpdf(θ.w, d.α), (w = Simplex(4),), (; α = [0.1, 0.2, 0.3, 0.4]))
        for m in (b, d1, d2), u in (-30.0, -40.0, -100.0, -300.0)
            g = zeros(m.dim)
            PhaseSkate.∇logp_reverse!(g, m, [u; zeros(m.dim - 1)])
            @test g[1] ≈ 0.1 rtol=1e-8
        end
    end

    @testset "beta_lpdf at support boundaries" begin
        # At exact boundaries (0 and 1) — should be finite for α,β > 1
        @test isfinite(beta_lpdf(0.0, 2.0, 2.0))
        @test isfinite(beta_lpdf(1.0, 2.0, 2.0))
        # Outside support
        @test beta_lpdf(-0.1, 2.0, 2.0) == -Inf
        @test beta_lpdf(1.1, 2.0, 2.0) == -Inf
    end

    @testset "Simplex transforms with one part close to 1" begin
        for y in ([30.0, 0.3, -0.2], [45.0, -3.0, 2.0], [-40.0, 60.0, 38.0], [100.0, 100.0, 100.0])
            x, lj = simplex_transform(y)
            exact, exact_lj = simplex_transform(big.(y))
            @test x ≈ exact rtol=1e-12
            @test all(isapprox.(x, exact; rtol=1e-12))        # each part, however small
            @test lj ≈ exact_lj rtol=1e-12
            @test sum(x) ≈ 1.0
        end
        q = [38.0, 1.0, 50.0, -2.0]
        mat, exact = zeros(2, 3), zeros(BigFloat, 2, 3)
        @test ordered_simplex_matrix!(mat, q, 2, 3) ≈ ordered_simplex_matrix!(exact, big.(q), 2, 3) rtol=1e-12
        @test all(isapprox.(mat, exact; rtol=1e-12))
        # Slopes: the first part going to 1 shrinks the other three, the last stick going to 1 shrinks only the last part
        α = [0.1, 0.2, 0.3, 0.4]
        m = Model((θ, d) -> dirichlet_lpdf(θ.w, d.α), (w = Simplex(4),), (; α))
        for u in (30.0, 40.0, 100.0, 300.0)
            g = zeros(3)
            PhaseSkate.∇logp_reverse!(g, m, [u, 0.0, 0.0])
            @test g[1] ≈ -0.9 rtol=1e-8
            PhaseSkate.∇logp_reverse!(g, m, [0.0, 0.0, u])
            @test g[3] ≈ -0.4 rtol=1e-8
        end
    end

    @testset "simplex_transform extreme inputs" begin
        x, _ = simplex_transform([100.0, -100.0])
        @test sum(x) ≈ 1.0 atol=1e-10
        @test all(xi -> 0 ≤ xi ≤ 1, x)
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# Dense metric
# ═══════════════════════════════════════════════════════════════════════════════

@testset "Integration: Dense Metric Sampling" begin
    y_data = randn(20)
    m = simple_normal_model(y_data)

    ch = sample(m, 200; warmup=100, chains=2, seed=42, metric=:dense)
    @test ch isa Chains
    @test size(ch.data, 1) == 200

    mu_post = mean(ch, :mu)
    @test isfinite(mu_post)

    ess_val = min_ess(ch)
    @test ess_val > 0
end

# ═══════════════════════════════════════════════════════════════════════════════
# Finite-Difference Jacobian Verification for Constraint Transforms
# ═══════════════════════════════════════════════════════════════════════════════

using PhaseSkate: simplex_transform!, ordered_transform!, corr_cholesky_transform!,
                  ordered_simplex_matrix!

@testset "Jacobian Finite-Difference Verification" begin
    fdm = central_fdm(5, 1)

    @testset "simplex_transform Jacobian (K=$K)" for K in [3, 5, 8]
        Km1 = K - 1
        y = randn(Km1)

        # Analytic log|det J|
        x = zeros(K)
        analytic_logjac = simplex_transform!(x, y)

        # Numerical Jacobian via finite differences
        function simplex_map(y_vec)
            x_out = zeros(eltype(y_vec), K)
            simplex_transform!(x_out, y_vec)
            return x_out[1:Km1]  # drop last (dependent) element
        end
        J = FiniteDifferences.jacobian(fdm, simplex_map, y)[1]
        numerical_logjac = logabsdet(J)[1]

        @test analytic_logjac ≈ numerical_logjac rtol=1e-4
    end

    @testset "ordered_transform Jacobian (K=$K)" for K in [3, 5]
        x = randn(K)

        y = zeros(K)
        analytic_logjac = ordered_transform!(y, x)

        function ordered_map(x_vec)
            y_out = zeros(eltype(x_vec), K)
            ordered_transform!(y_out, x_vec)
            return y_out
        end
        J = FiniteDifferences.jacobian(fdm, ordered_map, x)[1]
        numerical_logjac = logabsdet(J)[1]

        @test analytic_logjac ≈ numerical_logjac rtol=1e-4
    end

    @testset "corr_cholesky_transform Jacobian (D=$D)" for D in [2, 3, 4, 5]
        n_free = D * (D - 1) ÷ 2
        z = randn(n_free)

        L = zeros(D, D)
        analytic_logjac = corr_cholesky_transform!(L, z, D)

        # Map to lower-triangular elements (excluding diagonal, which is determined)
        function corr_map(z_vec)
            L_out = zeros(eltype(z_vec), D, D)
            corr_cholesky_transform!(L_out, z_vec, D)
            # Extract free elements: lower triangular below diagonal
            elems = eltype(z_vec)[]
            for i in 2:D, j in 1:i-1
                push!(elems, L_out[i, j])
            end
            return elems
        end
        J = FiniteDifferences.jacobian(fdm, corr_map, z)[1]
        numerical_logjac = logabsdet(J)[1]

        @test analytic_logjac ≈ numerical_logjac rtol=1e-4
    end

    @testset "ordered_simplex_matrix Jacobian" begin
        K, V = 3, 4
        n_free = K * (V - 1)
        q = randn(n_free)

        mat = zeros(K, V)
        analytic_logjac = ordered_simplex_matrix!(mat, q, K, V)

        # Map to non-redundant elements (drop last column of each row)
        function osm_map(q_vec)
            m = zeros(eltype(q_vec), K, V)
            ordered_simplex_matrix!(m, q_vec, K, V)
            # Each row: first V-1 elements (last is 1 - sum)
            elems = eltype(q_vec)[]
            for k in 1:K, v in 1:V-1
                push!(elems, m[k, v])
            end
            return elems
        end
        J = FiniteDifferences.jacobian(fdm, osm_map, q)[1]
        numerical_logjac = logabsdet(J)[1]

        @test analytic_logjac ≈ numerical_logjac rtol=1e-4
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# Gradient Tests for Multivariate Log-Density Functions
# ═══════════════════════════════════════════════════════════════════════════════

@testset "Multivariate lpdf Gradient Verification" begin
    fdm = central_fdm(5, 1)

    @testset "multi_normal_cholesky_lpdf gradient" begin
        k = 3
        x = randn(k)
        μ = randn(k)
        Σ = let A = randn(k, k); A' * A + I end
        L = Matrix(cholesky(Σ).L)

        fd_grad_x = FiniteDifferences.grad(fdm, x_ -> multi_normal_cholesky_lpdf(x_, μ, L), x)[1]
        fd_grad_μ = FiniteDifferences.grad(fdm, μ_ -> multi_normal_cholesky_lpdf(x, μ_, L), μ)[1]

        # Check gradient via Enzyme reverse mode
        g_x = zeros(k)
        Enzyme.autodiff(Enzyme.Reverse, multi_normal_cholesky_lpdf,
            Enzyme.Active, Enzyme.Duplicated(copy(x), g_x), Enzyme.Const(μ), Enzyme.Const(L))
        @test g_x ≈ fd_grad_x rtol=1e-5

        g_μ = zeros(k)
        Enzyme.autodiff(Enzyme.Reverse, multi_normal_cholesky_lpdf,
            Enzyme.Active, Enzyme.Const(x), Enzyme.Duplicated(copy(μ), g_μ), Enzyme.Const(L))
        @test g_μ ≈ fd_grad_μ rtol=1e-5
    end

    @testset "dirichlet_lpdf gradient (vector α)" begin
        K = 4
        α = [2.0, 3.0, 1.5, 0.5]
        # Valid simplex point
        raw = rand(K); x = raw / sum(raw)

        fd_grad = FiniteDifferences.grad(fdm, x_ -> dirichlet_lpdf(x_, α), x)[1]

        g = zeros(K)
        Enzyme.autodiff(Enzyme.Reverse, dirichlet_lpdf,
            Enzyme.Active, Enzyme.Duplicated(copy(x), g), Enzyme.Const(α))
        @test g ≈ fd_grad rtol=1e-5
    end

    @testset "lkj_corr_cholesky_lpdf gradient" begin
        D = 3
        # Build a valid correlation Cholesky factor
        z = randn(D*(D-1)÷2)
        L, _ = corr_cholesky_transform(z, D)
        L_mat = Matrix(L)
        η = 2.5

        # Gradient w.r.t. L elements via finite differences
        fd_grad_L = FiniteDifferences.grad(fdm, L_ -> lkj_corr_cholesky_lpdf(L_, η), L_mat)[1]

        g_L = zeros(D, D)
        Enzyme.autodiff(Enzyme.Reverse, lkj_corr_cholesky_lpdf,
            Enzyme.Active, Enzyme.Duplicated(copy(L_mat), g_L), Enzyme.Const(η))
        @test g_L ≈ fd_grad_L rtol=1e-5
    end
end

# ═══════════════════════════════════════════════════════════════════════════════
# Custom Adjoint Correctness Tests (vs Enzyme generic)
# ═══════════════════════════════════════════════════════════════════════════════

@testset "Custom Adjoint vs Finite Differences" begin
    fdm = central_fdm(5, 1)

    @testset "normal_lpdf adjoints" begin
        for (x, μ, σ) in [(0.5, 0.0, 1.0), (-1.0, 2.0, 0.5), (3.0, -1.0, 2.0)]
            fd = FiniteDifferences.grad(fdm, x_ -> normal_lpdf(x_, μ, σ), x)[1]
            g = Enzyme.autodiff(Enzyme.ReverseWithPrimal, normal_lpdf, Enzyme.Active, Enzyme.Active(x), Enzyme.Const(μ), Enzyme.Const(σ))[1][1]
            @test g ≈ fd rtol=1e-5

            fd_σ = FiniteDifferences.grad(fdm, σ_ -> normal_lpdf(x, μ, σ_), σ)[1]
            g_σ = Enzyme.autodiff(Enzyme.ReverseWithPrimal, normal_lpdf, Enzyme.Active, Enzyme.Const(x), Enzyme.Const(μ), Enzyme.Active(σ))[1][3]
            @test g_σ ≈ fd_σ rtol=1e-5
        end
    end

    @testset "cauchy_lpdf adjoint" begin
        for (x, μ, γ) in [(0.0, 0.0, 1.0), (2.0, 1.0, 0.5)]
            fd = FiniteDifferences.grad(fdm, x_ -> cauchy_lpdf(x_, μ, γ), x)[1]
            g = Enzyme.autodiff(Enzyme.ReverseWithPrimal, cauchy_lpdf, Enzyme.Active, Enzyme.Active(x), Enzyme.Const(μ), Enzyme.Const(γ))[1][1]
            @test g ≈ fd rtol=1e-5
        end
    end

    @testset "bernoulli_logit_lpdf adjoint" begin
        for (y, α) in [(1, 0.0), (0, 2.0), (1, -1.5)]
            fd = FiniteDifferences.grad(fdm, α_ -> bernoulli_logit_lpdf(y, α_), α)[1]
            g = Enzyme.autodiff(Enzyme.ReverseWithPrimal, bernoulli_logit_lpdf, Enzyme.Active, Enzyme.Const(y), Enzyme.Active(α))[1][2]
            @test g ≈ fd rtol=1e-5
        end
    end

    @testset "weibull_logsigma_lpdf adjoint" begin
        for (x, α, ls) in [(1.0, 2.0, 0.0), (0.5, 1.5, -0.5)]
            # Test (Active, Active, Active) pattern — covered by custom rule
            fd_x = FiniteDifferences.grad(fdm, x_ -> weibull_logsigma_lpdf(x_, α, ls), x)[1]
            fd_α = FiniteDifferences.grad(fdm, α_ -> weibull_logsigma_lpdf(x, α_, ls), α)[1]
            fd_ls = FiniteDifferences.grad(fdm, ls_ -> weibull_logsigma_lpdf(x, α, ls_), ls)[1]
            result = Enzyme.autodiff(Enzyme.ReverseWithPrimal, weibull_logsigma_lpdf, Enzyme.Active,
                Enzyme.Active(x), Enzyme.Active(α), Enzyme.Active(ls))
            @test result[1][1] ≈ fd_x rtol=1e-5 atol=1e-8
            @test result[1][2] ≈ fd_α rtol=1e-5 atol=1e-8
            @test result[1][3] ≈ fd_ls rtol=1e-5 atol=1e-8
        end
    end

    @testset "logistic_lpdf adjoint" begin
        for (x, μ, s) in [(0.5, 0.0, 1.0), (2.0, 1.0, 0.5)]
            fd = FiniteDifferences.grad(fdm, x_ -> logistic_lpdf(x_, μ, s), x)[1]
            g = Enzyme.autodiff(Enzyme.ReverseWithPrimal, logistic_lpdf, Enzyme.Active, Enzyme.Active(x), Enzyme.Const(μ), Enzyme.Const(s))[1][1]
            @test g ≈ fd rtol=1e-5 atol=1e-8
        end
    end

    @testset "gamma_lpdf adjoint" begin
        for (x, α, β) in [(1.0, 2.0, 3.0), (0.5, 1.0, 1.0)]
            fd = FiniteDifferences.grad(fdm, x_ -> gamma_lpdf(x_, α, β), x)[1]
            g = Enzyme.autodiff(Enzyme.ReverseWithPrimal, gamma_lpdf, Enzyme.Active, Enzyme.Active(x), Enzyme.Const(α), Enzyme.Const(β))[1][1]
            @test g ≈ fd rtol=1e-5
        end
    end

    @testset "beta_lpdf adjoint" begin
        for (x, α, β) in [(0.3, 2.0, 5.0), (0.7, 3.0, 2.0)]
            fd = FiniteDifferences.grad(fdm, x_ -> beta_lpdf(x_, α, β), x)[1]
            g = Enzyme.autodiff(Enzyme.ReverseWithPrimal, beta_lpdf, Enzyme.Active, Enzyme.Active(x), Enzyme.Const(α), Enzyme.Const(β))[1][1]
            @test g ≈ fd rtol=1e-5 atol=1e-8
        end
    end

    @testset "student_t_lpdf adjoint" begin
        for (x, ν, μ, σ) in [(0.5, 3.0, 0.0, 1.0), (1.5, 5.0, 1.0, 2.0)]
            fd = FiniteDifferences.grad(fdm, x_ -> student_t_lpdf(x_, ν, μ, σ), x)[1]
            g = Enzyme.autodiff(Enzyme.ReverseWithPrimal, student_t_lpdf, Enzyme.Active, Enzyme.Active(x), Enzyme.Const(ν), Enzyme.Const(μ), Enzyme.Const(σ))[1][1]
            @test g ≈ fd rtol=1e-5 atol=1e-8
        end
    end

    @testset "lognormal_lpdf adjoint" begin
        for (x, μ, σ) in [(1.0, 0.0, 1.0), (2.5, 1.0, 0.5)]
            fd = FiniteDifferences.grad(fdm, x_ -> lognormal_lpdf(x_, μ, σ), x)[1]
            g = Enzyme.autodiff(Enzyme.ReverseWithPrimal, lognormal_lpdf, Enzyme.Active, Enzyme.Active(x), Enzyme.Const(μ), Enzyme.Const(σ))[1][1]
            @test g ≈ fd rtol=1e-5
        end
    end

    @testset "poisson_lpdf adjoint" begin
        for (x, λ) in [(3, 2.5), (0, 1.0), (10, 5.0)]
            fd = FiniteDifferences.grad(fdm, λ_ -> poisson_lpdf(x, λ_), λ)[1]
            g = Enzyme.autodiff(Enzyme.ReverseWithPrimal, poisson_lpdf, Enzyme.Active, Enzyme.Const(x), Enzyme.Active(λ))[1][2]
            @test g ≈ fd rtol=1e-5
        end
    end

    @testset "binomial_lpdf adjoint" begin
        for (x, n, p) in [(5, 10, 0.3), (2, 5, 0.5)]
            fd = FiniteDifferences.grad(fdm, p_ -> binomial_lpdf(x, n, p_), p)[1]
            g = Enzyme.autodiff(Enzyme.ReverseWithPrimal, binomial_lpdf, Enzyme.Active, Enzyme.Const(x), Enzyme.Const(n), Enzyme.Active(p))[1][3]
            @test g ≈ fd rtol=1e-5 atol=1e-8
        end
    end
end

end # @testset "PhaseSkate"

include("test_native.jl")

# ── PosteriorDB validation tests (opt-in) ────────────────────────────────────
if get(ENV, "POSTERIORDB_TESTS", "false") == "true"
    include("posteriordb/runtests.jl")
end
