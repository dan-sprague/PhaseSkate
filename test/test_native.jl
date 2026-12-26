using Test, PhaseSkate, LinearAlgebra, Statistics, FiniteDifferences
using PhaseSkate: In, ParamArray, Unstructured, ∇logp_reverse!, ∇logp_forward!

# File-scope helpers so the models under test see concrete types.
struct AbstractField; y::Vector; end
struct LyingSpec <: ParamSpec{In{Positive}} end      # claims Positive, returns Reals
PhaseSkate.nfree(::LyingSpec) = 1
PhaseSkate.read_param(::LyingSpec, q, o, _) = (In{Reals}(q[o]), 0.0)
opaque_helper(x) = normal_lpdf(0.0, 0.0, x)
const UNTYPED = Ref{Any}(1.0)

sum_normal(xs) = (lp = 0.0; for x in xs; lp += normal_lpdf(x, 0.0, 1.0); end; lp)
mixture(θ, d) = (lp = 0.0; for y in d.y; lp += log_mix(j -> normal_lpdf(y, θ.c[j], θ.t), θ.w); end; lp)
function correlated(θ, d, s)
    S = diag_pre_multiply!(s.S, θ.s, θ.L)
    lp = lkj_corr_cholesky_lpdf(θ.L, 2.0) + multi_normal_diag_lpdf(θ.m, 0.0, 1.0) + sum_normal(θ.s)
    for j in axes(θ.z, 2)
        lp += multi_normal_cholesky_lpdf(θ.z[:, j], θ.m, S, s.work)
    end
    lp
end
function regression(θ, d, s)
    lp = multi_normal_diag_lpdf(θ.b, 0.0, 1.0) + normal_lpdf(θ.t, 0.0, 1.0)
    mul!(s.eta, d.X, θ.b)
    @inbounds for i in eachindex(d.y, s.eta, s.resid)
        s.resid[i] = d.y[i] - s.eta[i]
        lp += normal_lpdf(s.resid[i], 0.0, θ.t)
    end
    lp
end
# Pkg.test forces bounds checks on, which leaves a small constant (not per observation).
const BYTES_ALLOWED = Base.JLOptions().check_bounds == 1 ? 128 : 0
# Measured over a loop, as the sampler calls it: `@allocated f()` alone can count boxing f's result.
repeat_reverse(g, m, q, n) = for _ in 1:n; ∇logp_reverse!(g, m, q); end
repeat_forward(g, m, q, s, n) = for _ in 1:n; ∇logp_forward!(g, m, q, s); end
reverse_bytes(g, m, q) = (repeat_reverse(g, m, q, 1); (@allocated repeat_reverse(g, m, q, 10)) / 10)
forward_bytes(g, m, q, s) = (repeat_forward(g, m, q, s, 1); (@allocated repeat_forward(g, m, q, s, 10)) / 10)
msg(f) = try f(); "no error" catch e; sprint(showerror, e) end

@testset "Native models" begin
    @testset "Domain arithmetic" begin
        r, p, u = In{Reals}(-0.5), In{Positive}(2.0), In{UnitInterval}(0.3)
        @test exp(r) isa In{Positive}
        @test p * p isa In{Positive} && p + p isa In{Positive} && p / p isa In{Positive}
        @test u * u isa In{UnitInterval} && u * p isa In{Positive} && u + u isa In{Positive}
        @test p - p isa In{Reals} && -p isa In{Reals} && p * r isa In{Reals}
        @test 2.0 * p isa In{Reals} && pos(2.0) * p isa In{Positive}
        @test compl(u) isa In{UnitInterval} && value(compl(u)) ≈ 0.7
        @test value(logistic(logit(u))) ≈ 0.3
        @test inv(u) isa In{Positive} && sqrt(p) isa In{Positive} && log(p) isa In{Reals}
        @test max(p, -1.0) isa In{Positive} && min(p, -1.0) isa In{Reals}
        @test_throws DomainTypeError log(r)
        @test_throws DomainTypeError compl(p)
        @test_throws DomainError pos(-2.0)
        @test isnan(value(pos(r))) && isnan(value(unit(r)))      # rejected point, not a crash
        @test p^2 isa In{Positive} && p^0.5 isa In{Positive} && r^2 isa In{Reals}
        @test_throws MethodError Float64[1.0][1] = p      # no silent conversion to Float64
    end

    @testset "Spec contract and Jacobian: $name" for (name, s) in [
            "Reals" => Reals(), "Positive" => Positive(), "UnitInterval" => UnitInterval(),
            "Above" => Above(1.0), "Below" => Below(-1.0), "Between" => Between(-2.0, 3.0),
            "Reals(3)" => Reals(3), "Positive(3)" => Positive(3), "UnitInterval(3)" => UnitInterval(3),
            "Below(2)" => Below(0.0, 2), "Between(2)" => Between(0.5, 4.0, 2), "Reals(2,3)" => Reals(2, 3), "Positive(2,2)" => Positive(2, 2),
            "Simplex" => Simplex(4), "Ordered" => Ordered(4), "CorrCholesky" => CorrCholesky(4)]
        n = nfree(s)
        q = randn(n)
        free(v) = v isa In ? [value(v)] : name == "Simplex" ? collect(value(v))[1:n] :
            name == "CorrCholesky" ? [value(v)[i, j] for i in 2:4 for j in 1:i-1] : vec(collect(value(v)))
        # offset 3 catches specs that ignore `o`
        at(q) = read_param(s, vcat(9.0, 9.0, q), 3, buffer(s))
        J = FiniteDifferences.jacobian(central_fdm(5, 1), q -> free(at(q)[1]), q)[1]
        @test at(q)[2] ≈ logabsdet(J)[1] rtol=1e-5 atol=1e-8
        m = Model((θ, d) -> 0.0, (a = Reals(2), x = s))
        x = value(at(q)[1])
        @test m.constrain(vcat(9.0, 9.0, q)).x ≈ x          # output uses the same values
        @test log_prob(m, vcat(9.0, 9.0, q)) ≈ at(q)[2]
    end

    @testset "Typed densities match the originals" begin
        R(x) = In{Reals}(x); P(x) = In{Positive}(x); U(x) = In{UnitInterval}(x)
        V(D, x) = ParamArray{Unstructured,D}(x)
        for f in (normal_lpdf, cauchy_lpdf, laplace_lpdf, logistic_lpdf)
            want = f(0.4, -0.3, 1.7)
            for a in (0.4, R(0.4)), b in (-0.3, R(-0.3)), c in (1.7, P(1.7))
                @test f(a, b, c) ≈ want
            end
            @test_throws DomainTypeError f(0.4, 0.1, R(1.7))
            @test_throws DomainError f(R(0.4), 0.1, -1.7)
        end
        @test student_t_lpdf(R(0.4), P(3.0), R(0.1), P(2.0)) ≈ student_t_lpdf(0.4, 3.0, 0.1, 2.0)
        @test exponential_lpdf(P(0.4), P(2.0)) ≈ exponential_lpdf(0.4, 2.0)
        for f in (gamma_lpdf, weibull_lpdf, PhaseSkate.weibull_lccdf)
            @test f(P(0.4), P(2.0), P(3.0)) ≈ f(0.4, 2.0, 3.0)
        end
        for f in (lognormal_lpdf,)
            @test f(P(0.4), R(-0.2), P(3.0)) ≈ f(0.4, -0.2, 3.0)
        end
        for f in (weibull_logsigma_lpdf, weibull_logsigma_lccdf)
            @test f(0.4, P(2.0), R(-0.3)) ≈ f(0.4, 2.0, -0.3)
        end
        @test beta_lpdf(U(0.4), P(2.0), P(3.0)) ≈ beta_lpdf(0.4, 2.0, 3.0)
        @test_throws DomainTypeError beta_lpdf(P(0.4), 2.0, 3.0)
        @test poisson_lpdf(3, P(2.0)) ≈ poisson_lpdf(3, 2.0)
        @test_throws DomainTypeError poisson_lpdf(P(3.0), 2.0)
        @test neg_binomial_2_lpdf(3, P(2.0), P(1.5)) ≈ neg_binomial_2_lpdf(3, 2.0, 1.5)
        @test bernoulli_logit_lpdf(1, R(0.2)) ≈ bernoulli_logit_lpdf(1, 0.2)
        @test binomial_lpdf(3, 9, U(0.2)) ≈ binomial_lpdf(3, 9, 0.2)
        @test PhaseSkate.binomial_logit_lpdf(3, 9, R(0.2)) ≈ PhaseSkate.binomial_logit_lpdf(3, 9, 0.2)
        @test beta_binomial_lpdf(3, 9, P(2.0), P(1.5)) ≈ beta_binomial_lpdf(3, 9, 2.0, 1.5)
        x, m, s = [0.1, -0.4], [0.3, 0.2], [1.1, 0.7]
        for X in (x, V(Reals, x))
            @test multi_normal_diag_lpdf(X, R(0.3), P(1.1)) ≈ multi_normal_diag_lpdf(x, 0.3, 1.1)
            @test multi_normal_diag_lpdf(X, V(Reals, m), P(1.1)) ≈ multi_normal_diag_lpdf(x, m, 1.1)
            @test multi_normal_diag_lpdf(X, V(Reals, m), V(Positive, s)) ≈ multi_normal_diag_lpdf(x, m, s)
        end
        @test_throws DomainTypeError multi_normal_diag_lpdf(x, V(Reals, m), V(Reals, s))
        L = first(read_param(CorrCholesky(2), [0.4], 1, zeros(2, 2)))
        @test lkj_corr_cholesky_lpdf(L, 2.0) ≈ lkj_corr_cholesky_lpdf(value(L), 2.0)
        S = PhaseSkate.diag_pre_multiply(V(Positive, s), L)
        @test multi_normal_cholesky_lpdf(x, V(Reals, m), S) ≈ multi_normal_cholesky_lpdf(x, m, s .* value(L))
        @test_throws DomainTypeError lkj_corr_cholesky_lpdf(S, 2.0)      # covariance, not correlation
        w = first(read_param(Simplex(2), [0.4], 1, zeros(2)))
        @test dirichlet_lpdf(w, 2.0) ≈ dirichlet_lpdf(value(w), 2.0)
        @test_throws DomainTypeError dirichlet_lpdf(V(Positive, s), 2.0)
        @test categorical_logit_lpdf(2, V(Reals, x)) ≈ categorical_logit_lpdf(2, x)
        @test uniform_lpdf(R(5.0), 0.0, 1.0) == -Inf
    end

    @testset "Model rejects incorrect programs" begin
        sp = (mu = Reals(), log_sigma = Reals())
        @test occursin("`normal_lpdf` needs `σ` in Positive, but it is only known to be in Reals",
            msg(() -> Model((θ, d) -> normal_lpdf(0.0, θ.mu, θ.log_sigma), sp)))
        @test Model((θ, d) -> normal_lpdf(0.0, θ.mu, exp(θ.log_sigma)), sp).dim == 2
        # never executed: loop over empty data, and an untaken branch
        @test_throws DomainTypeError Model(sp, (; y = Float64[])) do θ, d
            lp = 0.0
            for y in d.y; lp += normal_lpdf(y, θ.mu, θ.log_sigma); end
            lp
        end
        @test_throws DomainTypeError Model((θ, d) -> d.flag ? normal_lpdf(0.0, 0.0, θ.mu) : 0.0, sp, (; flag = false))
        @test_throws DomainTypeError Model((θ, d) -> d.flag ? opaque_helper(θ.mu) : 0.0, sp, (; flag = false))
        @test occursin("dynamic dispatch", msg(() -> Model((θ, d) -> (UNTYPED[] + 1.0)::Float64, sp)))
        @test occursin("Float64 log-density", msg(() -> Model((θ, d) -> normal_lpdf(θ.mu, 0.0, 1.0) + θ.mu, sp)))
        @test occursin("Float64 log-density", msg(() -> Model((θ, d) -> 1, sp)))
        @test occursin("sgima", msg(() -> Model((θ, d) -> normal_lpdf(0.0, 0.0, θ.sgima), sp)))
        @test occursin("data.y", msg(() -> Model((θ, d) -> 0.0, sp, AbstractField([1.0]))))
        @test occursin("read_param", msg(() -> Model((θ, d) -> 0.0, (x = LyingSpec(),))))
        @test occursin("ParamSpec", msg(() -> Model((θ, d) -> 0.0, (x = 1.0,))))
        @test_throws DomainError Model((θ, d) -> normal_lpdf(0.0, θ.mu, d.s), sp, (; s = -1.0))
        @test_throws DomainTypeError Model((θ, d) -> log_mix(j -> 0.0, θ.w), (w = Positive(2),))
    end

    @testset "Gradients match finite differences" begin
        function kitchen((; mu, tau, z, w, c, L, s, B, h), (; y, X))
            lp = normal_lpdf(mu, 0.0, 2.0) + cauchy_lpdf(tau, 0.0, 1.0) + gamma_lpdf(h, 2.0, 1.0)
            lp += multi_normal_diag_lpdf(z, mu, tau) + dirichlet_lpdf(w, 2.0) + lkj_corr_cholesky_lpdf(L, 2.0)
            for x in s; lp += lognormal_lpdf(x, 0.0, 1.0); end
            Σ = PhaseSkate.diag_pre_multiply(s, L)
            lp += multi_normal_cholesky_lpdf(z, 0.0, Σ)
            for j in axes(B, 2); lp += multi_normal_diag_lpdf(B[:, j], 0.0, 1.0); end
            Xz = X * z
            for i in eachindex(y)
                lp += normal_lpdf(y[i], Xz[i], tau * h)
                lp += log_mix(j -> normal_lpdf(y[i], c[j], tau), w)
            end
            lp
        end
        m = Model(kitchen, (mu = Reals(), tau = Positive(), z = Reals(3), w = Simplex(2), c = Ordered(2),
            L = CorrCholesky(3), s = Positive(3), B = Reals(2, 2), h = Above(1.0)), (; y = randn(6), X = randn(6, 3)))
        for _ in 1:3
            q = 0.5 .* randn(m.dim)
            fd = FiniteDifferences.grad(central_fdm(5, 1), q -> log_prob(m, q), q)[1]
            g = zeros(m.dim); _, ok = ∇logp_reverse!(g, m, q)
            @test ok && isapprox(g, fd; rtol=1e-5)
            seeds = ntuple(i -> (v = zeros(m.dim); v[i] = 1.0; v), m.dim)
            _, ok = ∇logp_forward!(g, m, q, seeds)
            @test ok && isapprox(g, fd; rtol=1e-5)
        end
    end

    @testset "Gradients do not allocate: $name" for (name, m) in [
            "scalars" => Model((θ, d) -> normal_lpdf(θ.x, 0.0, θ.s), (x = Reals(), s = Positive())),
            "arrays" => Model((θ, d) -> multi_normal_diag_lpdf(θ.b, 0.0, 1.0) + sum_normal(θ.s) + sum_normal(θ.B),
                (b = Reals(4), s = Positive(4), B = Positive(2, 3))),
            "constrained" => Model((θ, d) -> dirichlet_lpdf(θ.w, 2.0) + multi_normal_diag_lpdf(θ.c, 0.0, 1.0) +
                lkj_corr_cholesky_lpdf(θ.L, 2.0), (w = Simplex(4), c = Ordered(3), L = CorrCholesky(3))),
            "mixture" => Model(mixture, (w = Simplex(3), c = Ordered(3), t = Positive()), (; y = randn(200))),
            "learned scale" => Model((θ, d) -> exponential_lpdf(θ.y, θ.t) + cauchy_lpdf(θ.x, 0.0, θ.t) +
                student_t_lpdf(θ.x, 4.0, θ.m, θ.t) + gamma_lpdf(θ.y, θ.t, θ.t),
                (y = Positive(), t = Positive(), x = Reals(), m = Reals())),
            "covariance" => Model(correlated, (z = Reals(3, 3), s = Positive(3), L = CorrCholesky(3), m = Reals(3)), (;);
                scratch = (S = Reals(3, 3), work = Reals(3))),
            "scratch" => Model(regression, (b = Reals(3), t = Positive()), (; y = randn(200), X = randn(200, 3));
                scratch = (eta = Reals(200), resid = Reals(200)))]
        q = 0.3 .* randn(m.dim)
        fd = FiniteDifferences.grad(central_fdm(5, 1), q -> log_prob(m, q), q)[1]
        g = zeros(m.dim)
        seeds = ntuple(i -> (v = zeros(m.dim); v[i] = 1.0; v), m.dim)
        ∇logp_reverse!(g, m, q)
        @test isapprox(g, fd; rtol=1e-5)
        @test reverse_bytes(g, m, q) <= BYTES_ALLOWED
        ∇logp_forward!(g, m, q, seeds)
        @test isapprox(g, fd; rtol=1e-5)
        @test forward_bytes(g, m, q, seeds) <= BYTES_ALLOWED
    end

    @testset "Sampler reproduces known moments ($metric)" for metric in (:dense, :diagonal)
        known(θ, d) = normal_lpdf(θ.x, 1.0, 2.0) + gamma_lpdf(θ.g, 3.0, 2.0) + beta_lpdf(θ.b, 2.0, 5.0) +
                      multi_normal_cholesky_lpdf(θ.z, 0.0, d.L)
        L = [1.0 0.0; 0.9 sqrt(1 - 0.81)]
        ch = sample(Model(known, (x = Reals(), g = Positive(), b = UnitInterval(), z = Reals(2)), (; L)),
                    10_000; chains=4, seed=3, metric)
        z(draws, truth) = (mean(draws) - truth) / (std(draws) / sqrt(PhaseSkate._ess(draws)))
        x, g, b, w = (reshape(samples(ch, n), 10_000, :, 4) for n in (:x, :g, :b, :z))
        for (draws, truth) in ((x[:, 1, :], 1.0), ((x[:, 1, :] .- 1) .^ 2, 4.0), (g[:, 1, :], 1.5),
                               ((g[:, 1, :] .- 1.5) .^ 2, 0.75), (b[:, 1, :], 2 / 7), (w[:, 1, :] .* w[:, 2, :], 0.9))
            @test abs(z(draws, truth)) < 4
        end
    end

    @testset "Warmup" begin
        schedule = PhaseSkate._warmup_schedule
        @test schedule(1000) == [(100, 25), (50, 50), (100, 100), (200, 200), (500, 500), (50, 0)]   # as in Stan
        # DynamicHMC needs at least 20 steps per stage
        valid(warmup, s) = sum(first, s) == warmup && all(((steps, window),) -> steps >= 20 && window <= steps, s)
        @test all(warmup -> valid(warmup, schedule(warmup)), 20:2100)
        # a chain that did not move, and fewer draws than parameters, still give a usable metric
        for draws in (ones(5, 25), randn(40, 25)), metric in (:dense, :diagonal)
            κ = PhaseSkate._kinetic_energy(draws, metric)
            @test all(isfinite, κ.W) && isposdef(Matrix(κ.M⁻¹))
        end
        m = Model((θ, d) -> normal_lpdf(θ.x, 1.0, 2.0), (x = Reals(),))
        for warmup in (0, 20, 60)
            @test mean(sample(m, 4000; warmup, seed=1), :x) ≈ 1.0 atol=0.2
        end
        @test_throws ArgumentError sample(m, 10; warmup=19)
    end

    @testset "Slices and buffers check sizes" begin
        B = ParamArray{Unstructured,Reals}(reshape(collect(1.0:6.0), 2, 3))
        @test value(B[:, 2]) == [3.0, 4.0] && value(B[2, 1:2]) == [2.0, 4.0]
        @test_throws BoundsError B[:, 4]
        @test_throws BoundsError B[0, :]
        @test_throws BoundsError B[1, 2:4]
        L = [1.0 0.0; 0.5 0.8]; x = [0.3, -0.2]; w = ParamArray{Unstructured,Reals}(zeros(2))
        @test multi_normal_cholesky_lpdf(ParamArray{Unstructured,Reals}(x), 0.0, L, w) ≈ multi_normal_cholesky_lpdf(x, 0.0, L)
        @test_throws DimensionMismatch multi_normal_cholesky_lpdf(B[1, :], 0.0, L, w)
    end

    @testset "Scratch buffers" begin
        bad(θ, d, s) = (s.x[1] = θ.a; normal_lpdf(θ.a, 0.0, 1.0))
        @test_throws DomainTypeError Model(bad, (a = Reals(),); scratch = (x = Positive(2),))
        @test_throws DomainTypeError Model(bad, (a = Reals(),); scratch = (x = Positive(),))
        # parallel chains must not share buffers: same draws as running each model alone
        D = (; y = randn(200), X = randn(200, 3))
        m = Model(regression, (b = Reals(3), t = Positive()), D; scratch = (eta = Reals(200), resid = Reals(200)))
        ch = sample(m, 1000; chains=4, seed=1)
        @test all(diagnostics(ch).rhat .< 1.02)
        @test mean(ch, :b) ≈ (D.X'D.X + mean(ch, :t)^2 * I) \ (D.X'D.y) atol=0.02
    end

    @testset "Attempts to get past the checks" begin
        N(x, m, s) = normal_lpdf(x, m, s)
        ok(θ) = N(θ.a, 0.0, 1.0)
        declared = (a = Reals(), t = Positive(), p = UnitInterval(), z = Reals(3))
        build(f, d=(;)) = Model(f, declared, d)
        flip!(r) = (r[] = -r[]; r[])
        # domains
        for f in ((θ, d) -> N(0.0, 0.0, θ.t - θ.t), (θ, d) -> N(0.0, 0.0, -θ.t), (θ, d) -> N(0.0, 0.0, log(θ.t)),
                  (θ, d) -> N(0.0, 0.0, min(θ.t, θ.a)), (θ, d) -> N(0.0, 0.0, θ.a^2), (θ, d) -> N(0.0, 0.0, abs(θ.a)),
                  (θ, d) -> N(0.0, 0.0, sum(θ.z)), (θ, d) -> N(0.0, 0.0, flip!(Ref(θ.a))),
                  (θ, d) -> (g = () -> θ.a; N(0.0, 0.0, g())), (θ, d) -> ok(θ) + beta_lpdf(1 - θ.p, 2.0, 2.0),
                  (θ, d) -> try N(0.0, 0.0, θ.a) catch; 0.0 end)
            @test_throws DomainTypeError build(f)
        end
        @test_throws DomainTypeError build((θ, d) -> N(0.0, 0.0, d.f ? θ.t : θ.a), (; f = true))
        @test_throws DomainTypeError build((θ, d) -> N(0.0, 0.0, θ.t * d.c), (; c = 2.0))
        @test build((θ, d) -> ok(θ) + beta_lpdf(compl(θ.p), 2.0, 2.0)) isa ModelLogDensity
        @test build((θ, d) -> N(0.0, 0.0, pos(θ.a^2))) isa ModelLogDensity
        # plain numbers that can never be right
        @test_throws DomainError normal_lpdf(1.0, 0.0, -1.0)
        @test_throws DomainError binomial_lpdf(3, 5, 1.5)
        @test_throws DomainError multi_normal_diag_lpdf([1.0, 2.0], [0.0, 0.0], [1.0, -1.0])
        @test_throws DomainError build((θ, d) -> ok(θ) + multi_normal_diag_lpdf(θ.z, d.m, d.s), (; m = zeros(3), s = [1.0, -1.0, 1.0]))
        @test_throws DomainError log_prob(build((θ, d) -> N(0.0, 0.0, 1.0 + value(θ.a))), fill(-3.0, 6))
        # unresolved dispatch
        for f in ((θ, d) -> ok(θ) + max(d.v...), (θ, d) -> Base.invokelatest(N, θ.a, 0.0, 1.0)::Float64,
                  (θ, d) -> ok(θ) + sum(Any[1.0, 2])::Float64, (θ, d) -> N(θ.a, Base.inferencebarrier(0.0), 1.0),
                  (θ, d) -> (s = 0.0; foreach(x -> (s += N(x, 0.0, 1.0)), θ.z); s))
            @test_throws DomainTypeError build(f, (; v = [1.0, 2.0]))
        end
    end

    @testset "Chains recover from bad random starts" begin
        # For |θ| > 1 the residuals grow exponentially, and a chain that starts there never gets out.
        function arma(p, d)
            lp = normal_lpdf(p.ϕ, 0.0, 2.0) + normal_lpdf(p.θ, 0.0, 2.0)
            err = zero(p.ϕ)
            for t in 2:length(d.y)
                err = d.y[t] - p.ϕ * d.y[t-1] - p.θ * err
                lp += normal_lpdf(err, 0.0, 1.0)
            end
            return lp
        end
        y = zeros(200); e = randn(200)
        for t in 2:200; y[t] = 0.5y[t-1] + 0.3e[t-1] + e[t]; end
        ch = sample(Model(arma, (ϕ = Reals(), θ = Reals()), (; y)), 200; warmup=300, chains=40, seed=1)
        @test all(diagnostics(ch).rhat .< 1.05)
    end

    @testset "Bounded vectors sample the right posterior" begin
        half(θ, d) = (lp = 0.0; for x in θ.s; lp += normal_lpdf(x, 0.0, 1.0); end; lp)
        for ad in (:forward, :reverse)
            ch = sample(Model(half, (s = Positive(2),)), 4000; chains=2, seed=1, ad)
            @test all(isapprox.(mean(ch, :s), sqrt(2 / π); atol=0.05))
        end
    end
end
