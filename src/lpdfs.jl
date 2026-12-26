"""
    _loggamma(z)

Lanczos approximation of log-gamma. Pure arithmetic for Enzyme compatibility.
"""
function _loggamma(z)
    x = float(z) - 1.0
    t = x + 7.5
    s = 0.99999999999980993 +
        676.5203681218851      / (x + 1.0) +
       -1259.1392167224028     / (x + 2.0) +
        771.32342877765313     / (x + 3.0) +
       -176.61502916214059     / (x + 4.0) +
        12.507343278686905     / (x + 5.0) +
       -0.13857109526572012    / (x + 6.0) +
        9.9843695780195716e-6  / (x + 7.0) +
        1.5056327351493116e-7  / (x + 8.0)
    return 0.5 * log(2π) + (x + 0.5) * log(t) - t + log(s)
end

"""
    _loggamma_shape(α)

The same series as `_loggamma`, for shapes that may be close to 0. `_loggamma` subtracts 1 and adds it back, which
loses a small argument. Needs `α ≥ _min_shape(typeof(α))`.
"""
@inline function _loggamma_shape(α)
    t = α + 6.5
    s = 0.99999999999980993 +
        676.5203681218851      / α +
       -1259.1392167224028     / (α + 1) +
        771.32342877765313     / (α + 2) +
       -176.61502916214059     / (α + 3) +
        12.507343278686905     / (α + 4) +
       -0.13857109526572012    / (α + 5) +
        9.9843695780195716e-6  / (α + 6) +
        1.5056327351493116e-7  / (α + 7)
    return 0.5 * log(2π) + (α - 0.5) * log(t) - t + log(s)
end

"Smallest shape for which `_loggamma_shape` and its derivative do not overflow, about 1e-151."
@inline _min_shape(::Type{T}) where T = 1024 * sqrt(floatmin(T))

"""
    _logbeta(a, b)

Log of the beta function via Lanczos log-gamma.
"""
_logbeta(a, b) = _loggamma(a) + _loggamma(b) - _loggamma(a + b)

"""
    multi_normal_cholesky_lpdf(x, μ, L[, workspace])

Stan-style log-density for MVN.
L is the Lower-Triangular Cholesky factor of the covariance matrix.
Optional `workspace` vector avoids heap allocation (Enzyme-safe hot path).
"""
function multi_normal_cholesky_lpdf(x, μ, L, workspace::AbstractVector)
    k = length(x)
    T = eltype(x)

    # Check for non-positive diagonal (degenerate Cholesky)
    @inbounds for i in 1:k
        L[i, i] <= 0 && return T(-Inf)
    end

    log_det = zero(T)
    quad = zero(T)
    @inbounds for i in 1:k
        s = x[i] - μ[i]
        for j in 1:i-1
            s -= L[i, j] * workspace[j]
        end
        zi = s / L[i, i]
        workspace[i] = zi
        quad += zi * zi
        log_det += log(L[i, i])
    end

    return -T(0.5) * quad - log_det - T(0.5) * k * log(T(2π))
end

function multi_normal_cholesky_lpdf(x, μ, L)
    multi_normal_cholesky_lpdf(x, μ, L, similar(x, length(x)))
end

# Scalar μ — broadcasts to all dimensions.
function multi_normal_cholesky_lpdf(x, μ::Real, L, workspace::AbstractVector)
    k = length(x)
    T = eltype(x)

    # Check for non-positive diagonal (degenerate Cholesky)
    @inbounds for i in 1:k
        L[i, i] <= 0 && return T(-Inf)
    end

    log_det = zero(T)
    quad = zero(T)
    @inbounds for i in 1:k
        s = x[i] - T(μ)
        for j in 1:i-1
            s -= L[i, j] * workspace[j]
        end
        zi = s / L[i, i]
        workspace[i] = zi
        quad += zi * zi
        log_det += log(L[i, i])
    end

    return -T(0.5) * quad - log_det - T(0.5) * k * log(T(2π))
end

function multi_normal_cholesky_lpdf(x, μ::Real, L)
    multi_normal_cholesky_lpdf(x, μ, L, similar(x, length(x)))
end

"""
    multi_normal_diag_lpdf(x, μ, σ)

Log-density of a diagonal multivariate normal. Supports scalar or vector μ and σ.
"""
function multi_normal_diag_lpdf(x, μ::Real, σ::Real)
    σ_safe = max(σ, eps(typeof(float(σ))))
    n = length(x)
    ss = dot(x, x) - 2μ * sum(x) + n * μ^2
    return -0.5 * ss / (σ_safe * σ_safe) - n * log(σ_safe) - 0.5 * n * log(2π)
end

# Vector μ, scalar σ — element-wise loop, zero allocations.
function multi_normal_diag_lpdf(x, μ::AbstractVector, σ::Real)
    σ_safe = max(σ, eps(typeof(float(σ))))
    n = length(x)
    inv_σ2 = 1.0 / (σ_safe * σ_safe)
    ss = 0.0
    @inbounds for i in eachindex(x, μ)
        d = x[i] - μ[i]
        ss += d * d
    end
    return -0.5 * ss * inv_σ2 - n * log(σ_safe) - 0.5 * n * log(2π)
end

# Vector μ, vector σ — element-wise loop, zero allocations.
function multi_normal_diag_lpdf(x, μ::AbstractVector, σ::AbstractVector)
    n = length(x)
    lp = -0.5 * n * log(2π)
    @inbounds for i in eachindex(x, μ, σ)
        σ_safe = max(σ[i], eps(typeof(float(σ[i]))))
        z = (x[i] - μ[i]) / σ_safe
        lp -= 0.5 * z * z + log(σ_safe)
    end
    return lp
end

"""Construct the Cholesky factor of a covariance matrix from scales and correlation Cholesky.
Equivalent to `Diagonal(sigma) * L_corr`, i.e. `sigma .* L_corr`."""
diag_pre_multiply(sigma, L) = sigma .* L

"""
    multi_normal_cholesky_scaled_lpdf(x, μ, log_sigma_row, L_corr)

Fused MVN Cholesky log-density with log-scale parameterization.
Equivalent to `multi_normal_cholesky_lpdf(x, μ, diag_pre_multiply(exp.(log_sigma), L_corr))`
but computes `exp()` per-element inline — no broadcast allocation, no `diag_pre_multiply` temp.
"""
function multi_normal_cholesky_scaled_lpdf(x, μ, log_sigma_row, L_corr, workspace::AbstractVector)
    k = length(x)
    T = eltype(x)
    log_det = zero(T)
    quad = zero(T)
    @inbounds for i in 1:k
        σi = exp(log_sigma_row[i])
        Lii = σi * L_corr[i, i]
        s = x[i] - μ[i]
        for j in 1:i-1
            s -= σi * L_corr[i, j] * workspace[j]
        end
        zi = s / Lii
        workspace[i] = zi
        quad += zi * zi
        log_det += log(Lii)
    end
    return -T(0.5) * quad - log_det - T(0.5) * k * log(T(2π))
end

function multi_normal_cholesky_scaled_lpdf(x, μ, log_sigma_row, L_corr)
    multi_normal_cholesky_scaled_lpdf(x, μ, log_sigma_row, L_corr, similar(x, length(x)))
end

"""Log-density of Normal(μ, σ) evaluated at x. Pure arithmetic — Enzyme-safe."""
function normal_lpdf(x, μ, σ)
    σ_safe = max(σ, eps(typeof(float(σ))))
    return -log(σ_safe) - 0.5 * log(2π) - 0.5 * abs2((x - μ) / σ_safe)
end

"""
    cauchy_lpdf(x, μ, γ) → Float64

Log-density of the Cauchy distribution.
"""
function cauchy_lpdf(x, μ, γ)
    γ_safe = max(γ, eps(typeof(float(γ))))
    return -log(π) + log(γ_safe) - log(abs2(x - μ) + abs2(γ_safe))
end

"""
    exponential_lpdf(x, λ) → Float64

Log-density of the exponential distribution with mean λ.
"""
function exponential_lpdf(x, λ)
    λ_safe = max(λ, eps(typeof(float(λ))))
    return -log(λ_safe) - x / λ_safe
end

"""
    gamma_lpdf(x, α, β) → Float64

Log-density of the Gamma(α, β) distribution (shape-rate).
"""
function gamma_lpdf(x, α, β)
    # Only guards against log(0). A larger bound such as `eps` would change the density: with a small
    # shape, x has real mass far below 1e-16.
    x_safe = max(x, floatmin(typeof(float(x))))
    α_safe = max(α, _min_shape(typeof(float(α))))
    β_safe = max(β, floatmin(typeof(float(β))))
    lp = α_safe * log(β_safe) - _loggamma_shape(α_safe) + (α_safe - 1) * log(x_safe) - β_safe * x_safe
    return ifelse(x < 0, oftype(lp, -Inf), lp)      # not a branch: that made gradients slower
end

"""
    poisson_lpdf(x, λ) → Float64

Log-density of the Poisson distribution.
"""
function poisson_lpdf(x, λ)
    λ_safe = max(λ, eps(typeof(float(λ))))
    return x * log(λ_safe) - λ_safe - _loggamma(x + 1)
end

"""
    binomial_lpdf(x, n, p) → Float64

Log-density of the binomial distribution.
"""
function binomial_lpdf(x, n, p)
    p_safe = clamp(p, eps(typeof(float(p))), one(p) - eps(typeof(float(p))))
    log_n_choose_x = -log(n + 1) - _logbeta(n - x + 1, x + 1)
    return log_n_choose_x + x * log(p_safe) + (n - x) * log(1 - p_safe)
end

"""
    beta_binomial_lpdf(x, n, α, β) → Float64

Log-density of the beta-binomial distribution.
"""
function beta_binomial_lpdf(x, n, α, β)
    α_safe = max(α, eps(typeof(float(α))))
    β_safe = max(β, eps(typeof(float(β))))
    return -log(n + 1) - _logbeta(n - x + 1, x + 1) + _logbeta(x + α_safe, n - x + β_safe) - _logbeta(α_safe, β_safe)
end

"""
    weibull_lpdf(x, α, σ) → Float64

Log-density of the Weibull distribution (shape α, scale σ).
"""
function weibull_lpdf(x, α, σ)
    x_safe = max(x, eps(typeof(float(x))))
    σ_safe = max(σ, eps(typeof(float(σ))))
    α_safe = max(α, eps(typeof(float(α))))
    return log(α_safe) - log(σ_safe) + (α_safe - 1) * (log(x_safe) - log(σ_safe)) - (x_safe / σ_safe)^α_safe
end

"""
    weibull_lccdf(x, α, σ) → Float64

Log complementary CDF of the Weibull distribution.
"""
function weibull_lccdf(x, α, σ)
    x_safe = max(x, eps(typeof(float(x))))
    σ_safe = max(σ, eps(typeof(float(σ))))
    α_safe = max(α, eps(typeof(float(α))))
    return -(x_safe / σ_safe)^α_safe
end

"""
    neg_binomial_2_lpdf(y, μ, ϕ)

Stan-style Negative Binomial log-density.
μ: Mean
ϕ: Dispersion (smaller ϕ = more variance/overdispersion)
"""
function neg_binomial_2_lpdf(y, μ, ϕ)
    μ_safe = max(μ, eps(typeof(float(μ))))
    ϕ_safe = max(ϕ, eps(typeof(float(ϕ))))

    term1 = _loggamma(y + ϕ_safe) - _loggamma(y + 1) - _loggamma(ϕ_safe)
    term2 = ϕ_safe * (log(ϕ_safe) - log(ϕ_safe + μ_safe))
    term3 = y * (log(μ_safe) - log(ϕ_safe + μ_safe))

    return term1 + term2 + term3
end

# log(1 + exp(x)). Each branch is smooth at 0, unlike the abs/max form.
_log1pexp(x) = x > 0 ? x + log1p(exp(-x)) : log1p(exp(x))

"""
    bernoulli_logit_lpdf(y, α)

Stan-style Bernoulli log-density using the logit-link linear predictor α.
α is typically (intercept + X * beta).
"""
function bernoulli_logit_lpdf(y, α)
    return y * α - _log1pexp(α)
end

"""
    binomial_logit_lpdf(y, n, α)
"""
function binomial_logit_lpdf(y, n, α)
    log_n_choose_y = -log(n + 1) - _logbeta(n - y + 1, y + 1)
    return log_n_choose_y + y * α - n * _log1pexp(α)
end

"""
    weibull_logsigma_lpdf(x, α, log_σ) → Float64

Log-density of the Weibull distribution with log-scale parameterization.
"""
function weibull_logsigma_lpdf(x, α, log_σ)
    x_safe = max(x, eps(typeof(float(x))))
    α_safe = max(α, eps(typeof(float(α))))
    return log(α_safe) - log_σ + (α_safe - 1) * (log(x_safe) - log_σ) - exp(α_safe * (log(x_safe) - log_σ))
end

"""
    categorical_logit_lpdf(y, α_vec) → Float64

Log-density of the categorical distribution with logit parameterization.
"""
function categorical_logit_lpdf(y, α_vec)
    return α_vec[Int(y)] - log_sum_exp(α_vec)
end

"""
    weibull_logsigma_lccdf(x, α, log_σ)
"""
function weibull_logsigma_lccdf(x, α, log_σ)
    α_safe = max(α, eps(typeof(float(α))))
    x_safe = max(x, eps(typeof(float(x))))
    return -exp(α_safe * (log(x_safe) - log_σ))
end

"""
    weibull_logsigma_lpdf_sum(times, α, log_scales, indices)

Vectorized sum of `weibull_logsigma_lpdf` over `indices`. Uses `@simd @inbounds`
for SIMD vectorization. Returns `∑ᵢ weibull_logsigma_lpdf(times[idx], α, log_scales[idx])`.
"""
function weibull_logsigma_lpdf_sum(times, α, log_scales, indices)
    α_safe = max(α, eps(typeof(float(α))))
    s = 0.0
    @inbounds @simd for j in eachindex(indices)
        idx = indices[j]
        x_safe = max(times[idx], eps(Float64))
        log_σ = log_scales[idx]
        log_x = log(x_safe)
        s += log(α_safe) - log_σ + (α_safe - 1.0) * (log_x - log_σ) - exp(α_safe * (log_x - log_σ))
    end
    return s
end

"""
    weibull_logsigma_lccdf_sum(times, α, log_scales, indices)

Vectorized sum of `weibull_logsigma_lccdf` over `indices`. Uses `@simd @inbounds`
for SIMD vectorization. Returns `∑ᵢ weibull_logsigma_lccdf(times[idx], α, log_scales[idx])`.
"""
function weibull_logsigma_lccdf_sum(times, α, log_scales, indices)
    α_safe = max(α, eps(typeof(float(α))))
    s = 0.0
    @inbounds @simd for j in eachindex(indices)
        idx = indices[j]
        x_safe = max(times[idx], eps(Float64))
        s += -exp(α_safe * (log(x_safe) - log_scales[idx]))
    end
    return s
end

"""
    normal_lpdf_sum(x, μ, σ)

Vectorized sum of `normal_lpdf` over elements of vector `x` with scalar `μ`, `σ`.
"""
function normal_lpdf_sum(x, μ, σ)
    σ_safe = max(σ, eps(typeof(float(σ))))
    inv_σ = 1.0 / σ_safe
    log_norm = -log(σ_safe) - 0.5 * log(2π)
    s = 0.0
    @inbounds @simd for i in eachindex(x)
        z = (x[i] - μ) * inv_σ
        s += log_norm - 0.5 * z * z
    end
    return s
end

"""
    lkj_corr_cholesky_lpdf(L, η)

Log-density of the LKJ Cholesky correlation distribution.
Includes the normalizing constant so that absolute log-density values are correct
(required for model comparison: WAIC, LOO-CV, Bayes factors).

Reference: Lewandowski, Kurowicka & Joe (2009); Stan Functions Reference §24.2.
"""
function lkj_corr_cholesky_lpdf(L, η)
    K = size(L, 1)
    T = eltype(L)
    # Reject non-positive diagonal or non-positive η
    η <= 0 && return T(-Inf)
    @inbounds for i in 1:K
        L[i, i] <= 0 && return T(-Inf)
    end
    # Kernel: sum of (K - i + 2(η-1)) * log(L[i,i])
    s = zero(T)
    @inbounds for i in 1:K
        s += (K - i + 2*(η - 1)) * log(L[i, i])
    end
    # Normalizing constant: log C(η, K)
    # C(η, K) = ∏_{k=2}^{K} B(η + (K-k)/2, η + (K-k)/2) * 2^{2η + K - k - 1}
    # ⟹ log C = ∑_{k=2}^{K} [ _logbeta(η + (K-k)/2, η + (K-k)/2) + (2η+K-k-1)*log(2) ]
    log_c = zero(T)
    for k in 2:K
        half_Kmk = T(K - k) / 2
        a = T(η) + half_Kmk
        log_c += _logbeta(a, a) + (2*T(η) + T(K - k) - 1) * log(T(2))
    end
    return s - log_c
end

"""
    beta_lpdf(x, α, β) → Float64

Log-density of the Beta distribution.
"""
function beta_lpdf(x, α, β)
    (x < 0 || x > 1) && return oftype(float(x), -Inf)
    # These only guard against log(0), see `gamma_lpdf`. Next to 1, floats are eps/2 apart, so 1 - x is either 0 or
    # at least that. A smaller bound there would give x == 1 a false peak when β < 1.
    x_safe = max(x, floatmin(typeof(float(x))))
    y_safe = max(1 - x, eps(typeof(float(x))) / 2)
    α_safe = max(α, _min_shape(typeof(float(α))))
    β_safe = max(β, _min_shape(typeof(float(β))))
    log_norm = _loggamma_shape(α_safe + β_safe) - _loggamma_shape(α_safe) - _loggamma_shape(β_safe)
    return (α_safe - 1)*log(x_safe) + (β_safe - 1)*log(y_safe) + log_norm
end

"""
    lognormal_lpdf(x, μ, σ) → Float64

Log-density of the log-normal distribution.
"""
function lognormal_lpdf(x, μ, σ)
    x_safe = max(x, eps(typeof(float(x))))
    σ_safe = max(σ, eps(typeof(float(σ))))
    return -log(x_safe) - log(σ_safe) - 0.5*log(2π) - 0.5*((log(x_safe) - μ)/σ_safe)^2
end

"""
    student_t_lpdf(x, ν, μ, σ) → Float64

Log-density of the Student-t distribution.
"""
function student_t_lpdf(x, ν, μ, σ)
    σ_safe = max(σ, eps(typeof(float(σ))))
    ν_safe = max(ν, eps(typeof(float(ν))))
    z = (x - μ) / σ_safe
    return _loggamma(0.5*(ν_safe + 1)) - _loggamma(0.5*ν_safe) -
           0.5*log(ν_safe*π) - log(σ_safe) -
           0.5*(ν_safe + 1)*log(1 + z^2/ν_safe)
end

"""
    dirichlet_lpdf(x, α) → Float64

Log-density of the Dirichlet distribution.
"""
function dirichlet_lpdf(x, α)
    K = length(x)
    length(α) == K || error("dirichlet_lpdf: x and α must have the same length")
    T = promote_type(eltype(x), eltype(α))
    tiny = floatmin(T)          # only guards against log(0), see `gamma_lpdf`
    sum_α = zero(T)
    sum_loggamma_α = zero(T)
    kernel = zero(T)
    smallest = one(T)
    for i in 1:K
        xi = x[i]
        αi_safe = max(α[i], _min_shape(T))
        sum_α += αi_safe
        sum_loggamma_α += _loggamma_shape(αi_safe)
        kernel += (αi_safe - one(T)) * log(max(xi, tiny))
        smallest = min(smallest, xi)
    end
    lp = _loggamma_shape(sum_α) - sum_loggamma_α + kernel
    return ifelse(smallest < 0, oftype(lp, -Inf), lp)
end

"""
    dirichlet_lpdf(x, K::Float64)

Symmetric Dirichlet with concentration α.
Equivalent to `dirichlet_lpdf(x, fill(α, length(x)))` but zero-allocation.
"""
function dirichlet_lpdf(x, α::Real)
    K = length(x)
    T = promote_type(eltype(x), typeof(α))
    tiny = floatmin(T)          # only guards against log(0), see `gamma_lpdf`
    α_safe = max(α, _min_shape(T))
    kernel = zero(T)
    smallest = one(T)
    for i in 1:K
        kernel += (α_safe - one(T)) * log(max(x[i], tiny))
        smallest = min(smallest, x[i])
    end
    lp = _loggamma_shape(K * α_safe) - K * _loggamma_shape(α_safe) + kernel
    return ifelse(smallest < 0, oftype(lp, -Inf), lp)
end

"""
    uniform_lpdf(x, lo, hi) → Float64

Log-density of the uniform distribution on [lo, hi].
"""
function uniform_lpdf(x, lo, hi)
    lo >= hi && throw(ArgumentError("uniform_lpdf: lo must be < hi"))
    return -log(hi - lo)
end

"""
    laplace_lpdf(x, μ, b) → Float64

Log-density of the Laplace distribution.
"""
function laplace_lpdf(x, μ, b)
    b_safe = max(b, eps(typeof(float(b))))
    return -log(2*b_safe) - abs(x - μ)/b_safe
end

"""
    logistic_lpdf(x, μ, s) → Float64

Log-density of the logistic distribution.
"""
function logistic_lpdf(x, μ, s)
    s_safe = max(s, eps(typeof(float(s))))
    z = (x - μ) / s_safe
    return -log(s_safe) - z - 2*log1p(exp(-z))
end

"""
    correlated_topic_lpdf(x_row, eta_row, log_phi, lse_phi)

Log-likelihood of word counts for one document under a correlated topic model.
Zero-allocation; uses inline log-sum-exp over topics.

- `x_row[v]` — word counts for the document (length V)
- `eta_row[k]` — unconstrained topic log-ratios (length K)
- `log_phi[v, k]` — log word weights (V × K)
- `lse_phi[k]` — precomputed `log_sum_exp(log_phi[:, k])` per topic

Returns `∑_v x[v] * log(∑_k θ[k] * ϕ_norm[v,k])` where
`θ = softmax(η)` and `ϕ_norm[v,k] = exp(log_phi[v,k]) / ∑_v exp(log_phi[v,k])`.
"""
function correlated_topic_lpdf(x_row, eta_row, log_phi, lse_phi)
    V = size(log_phi, 1)
    K = length(eta_row)
    log_denom_eta = log_sum_exp(eta_row)
    target = 0.0
    @inbounds for v in 1:V
        acc = eta_row[1] - log_denom_eta + log_phi[v, 1] - lse_phi[1]
        for k in 2:K
            lp = eta_row[k] - log_denom_eta + log_phi[v, k] - lse_phi[k]
            mx = max(acc, lp)
            acc = mx + log(exp(acc - mx) + exp(lp - mx))
        end
        target += x_row[v] * acc
    end
    return target
end