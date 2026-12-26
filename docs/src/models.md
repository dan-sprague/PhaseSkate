# Writing models

A model is a function that returns the log density, a list of parameters, and the data.

```julia
Model(f, params, data; scratch = (;))
```

## Parameters

| Declaration | Values |
|---|---|
| `Reals()` | any real number |
| `Positive()` | `x > 0` |
| `UnitInterval()` | `0 < x < 1` |
| `Above(lo)`, `Below(hi)`, `Between(lo, hi)` | bounded |
| `Simplex(k)` | `k` positive weights that sum to 1 |
| `Ordered(k)` | increasing vector of length `k` |
| `CorrCholesky(d)` | Cholesky factor of a `d × d` correlation matrix |

The first six also take dimensions: `Reals(n)` is a vector and `Positive(n, m)` a matrix. Transforms and
Jacobians are handled for you.

## Domains are part of the type

Inside the model a parameter is a number that carries its domain in its type. Arithmetic keeps what is certain:
the sum or product of two positives is positive, `exp(x)` is positive, and `x - y` is only known to be real. A plain
`Float64` or `Int` is treated as data. Multiplying a positive parameter by one gives a `Reals` value, because the
type of `2.0` does not say it is positive. Write `pos(2.0) * tau` if the result must stay positive.

Densities state the domain of each argument. If the types do not guarantee it, building the model fails:

```julia
Model((θ, d) -> normal_lpdf(0.0, θ.mu, θ.log_sigma), (mu = Reals(), log_sigma = Reals()))
# DomainTypeError: `normal_lpdf` needs `σ` in Positive, but it is only known to be in Reals.
```

Some helpers:

- `pos(x)`, `unit(x)`: state that `x` is positive, or in `[0, 1]`, when you know it but the types do not. The value is
  checked. A false claim about a parameter rejects that point; a false claim about data is an error.
- `logistic(x)`, `logit(p)`, `compl(p)` (`1 - p`): keep track of probabilities.
- `value(x)`: the plain `Float64`, without its domain. Use it to add a parameter-derived term to the log density.

`Model` also requires that data have concrete types, that every call in `f` can be resolved from types, and that
`f` returns `Float64`. The check reads the compiled code, so it covers branches and loops that do not run.

Some reasonable code is rejected because the types can't prove it's safe:

- `1 - p` isn't known to be a probability. Write `compl(p)`.
- `x^2` and `abs(x)` could be zero, so they can't be a scale. Write `pos(x^2)`.
- `max(v...)` depends on the length of `v`. Write `maximum(v)`.

The check doesn't look inside Julia's own libraries, beyond rejecting arrays with abstract element types passed to them.

It can't check the statistics. A missing prior or a wrong likelihood will pass.

## Mixtures

```julia
function mixture((; w, mu, sigma), (; x))
    lp = dirichlet_lpdf(w, 1.0) + multi_normal_diag_lpdf(mu, 0.0, 10.0) + normal_lpdf(sigma, 0.0, 5.0)
    for i in eachindex(x)
        lp += log_mix(j -> normal_lpdf(x[i], mu[j], sigma), w)
    end
    return lp
end
Model(mixture, (w = Simplex(2), mu = Ordered(2), sigma = Positive()), (; x))
```

## Working arrays

Creating arrays inside `f` makes every gradient allocate. Declare them in `scratch` instead, with the same words as
parameters, and take them as a third argument:

```julia
function regression((; beta, sigma), (; X, y), (; eta))
    lp = multi_normal_diag_lpdf(beta, 0.0, 1.0) + exponential_lpdf(sigma, 1.0)
    mul!(eta, X, beta)
    for i in eachindex(y)
        lp += normal_lpdf(y[i], eta[i], sigma)
    end
    return lp
end
Model(regression, (beta = Reals(size(X, 2)), sigma = Positive()), (; X, y); scratch = (eta = Reals(length(y)),))
```

Each chain gets its own copy. Scratch arrays keep their old contents between calls, so write to them before reading.

Correlated normals need two buffers:

```julia
S = diag_pre_multiply!(cov, scales, L)               # cov = Reals(d, d)
lp += multi_normal_cholesky_lpdf(z, mu, S, work)     # work = Reals(d)
```

Without the buffers, `diag_pre_multiply` and `multi_normal_cholesky_lpdf` still work but allocate.

## Your own parameter types

Define a subtype of `ParamSpec{V}` with methods for `nfree`, `read_param` and, if it needs storage, `buffer`. See the
docstring of [`ParamSpec`](@ref). The same method produces the value used in the density and the one saved in the
output.

## Densities

| Function | Distribution |
|---|---|
| `normal_lpdf(x, μ, σ)` | Normal |
| `cauchy_lpdf(x, μ, γ)` | Cauchy |
| `student_t_lpdf(x, ν, μ, σ)` | Student t |
| `laplace_lpdf(x, μ, b)` | Laplace |
| `logistic_lpdf(x, μ, s)` | Logistic |
| `exponential_lpdf(x, mean)` | Exponential (Stan's takes the rate) |
| `gamma_lpdf(x, α, β)` | Gamma, shape and rate |
| `lognormal_lpdf(x, μ, σ)` | Log-normal |
| `beta_lpdf(x, α, β)` | Beta |
| `uniform_lpdf(x, a, b)` | Uniform |
| `weibull_lpdf(x, α, σ)` | Weibull |
| `weibull_logsigma_lpdf`, `weibull_logsigma_lccdf` | Weibull with log scale, and its survival function |
| `poisson_lpdf(y, λ)` | Poisson |
| `neg_binomial_2_lpdf(y, μ, ϕ)` | Negative binomial, mean and dispersion |
| `binomial_lpdf(y, n, p)`, `binomial_logit_lpdf(y, n, α)` | Binomial |
| `bernoulli_logit_lpdf(y, α)` | Bernoulli |
| `beta_binomial_lpdf(y, n, α, β)` | Beta-binomial |
| `categorical_logit_lpdf(y, logits)` | Categorical |
| `dirichlet_lpdf(w, α)` | Dirichlet |
| `multi_normal_diag_lpdf(x, μ, σ)` | Normal, independent components |
| `multi_normal_cholesky_lpdf(x, μ, L)` | Multivariate normal |
| `lkj_corr_cholesky_lpdf(L, η)` | LKJ |

Names and argument order follow Stan, except where noted. The domain checks apply to arguments that come from
parameters or are mixed with them. If every argument is a plain number, only impossible values, such as a negative scale,
are errors.
