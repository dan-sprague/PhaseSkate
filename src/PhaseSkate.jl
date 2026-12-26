"""
    PhaseSkate

An experiment in connecting a log posterior, written as a plain Julia function, to Enzyme and
a NUTS sampler as directly as possible.

1. Write `f(params, data)::Float64`, the log joint density.
2. `Model(f, (mu = Reals(), sigma = Positive()), data)` declares parameters and checks `f`.
3. `sample(model, n)` returns [`Chains`](@ref); see `mean`, `ci`, `min_ess`, `diagnostics`.
"""
module PhaseSkate

using Enzyme
using Random: randn, randn!, Xoshiro
import LinearAlgebra: mul!
using LinearAlgebra: dot, cholesky, Symmetric, I, LowerTriangular, BLAS, diagm
using Statistics
using Printf: @sprintf
using SpecialFunctions: gamma_inc, loggamma, logbeta, erfinv

import Base.@kwdef
import Statistics: mean

include("utilities.jl")
include("bijections.jl")
include("lpdfs.jl")
include("welford.jl")
include("safe_grads.jl")
include("hmc.jl")
include("chains.jl")
include("domains.jl")
include("typed_lpdfs.jl")
include("model.jl")
include("sbc.jl")
include("compile.jl")

"""
    app(; kwargs...)

Launch the PhaseSkate IDE — a terminal-based environment for Bayesian modeling.
Requires Tachikoma.jl to be loaded (`using Tachikoma`).
"""
function app end

"""
    dashboard(model::ModelLogDensity, num_samples; kwargs...) → Chains
    dashboard(chains::Chains; sbc=nothing)

Launch the IDE with a pre-compiled model or existing results.
Requires Tachikoma.jl to be loaded (`using Tachikoma`).
"""
function dashboard end

export app, dashboard, compile,
       Model, ParamSpec, Reals, Positive, UnitInterval, Above, Below, Between,
       Simplex, Ordered, CorrCholesky, CovCholesky, DomainTypeError,
       mul!, buffer, nfree, read_param,
       value, pos, unit, logistic, logit, compl,
       sample, log_prob, ModelLogDensity,
       sbc, SBCResult, calibrated,
       Chains, samples, mean, ci, thin, min_ess, diagnostics,
       cholesky,
       transform, log_abs_det_jacobian,
       IdentityConstraint, LowerBounded, UpperBounded, Bounded,
       SimplexConstraint, OrderedConstraint,
       simplex_transform, simplex_transform!, ordered_transform, ordered_simplex_matrix!,
       corr_cholesky_transform, corr_cholesky_transform!,
       log_sum_exp, log_mix,
       multi_normal_cholesky_lpdf,
       multi_normal_cholesky_scaled_lpdf,
       multi_normal_diag_lpdf,
       normal_lpdf,
       cauchy_lpdf,
       exponential_lpdf,
       gamma_lpdf,
       poisson_lpdf,
       binomial_lpdf,
       beta_binomial_lpdf,
       weibull_lpdf,
       neg_binomial_2_lpdf,
       bernoulli_logit_lpdf,
       binomial_logit_lpdf,
       weibull_logsigma_lpdf,
       weibull_logsigma_lpdf_sum,
       categorical_logit_lpdf,
       weibull_logsigma_lccdf,
       weibull_logsigma_lccdf_sum,
       normal_lpdf_sum,
       lognormal_lpdf,
       student_t_lpdf,
       dirichlet_lpdf,
       uniform_lpdf,
       laplace_lpdf,
       logistic_lpdf,
       beta_lpdf,
       lkj_corr_cholesky_lpdf,
       correlated_topic_lpdf,
       diag_pre_multiply, diag_pre_multiply!

end # module PhaseSkate
