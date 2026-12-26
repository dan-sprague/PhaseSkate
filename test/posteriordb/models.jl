# Translations of posteriordb Stan models.
# Each model has:
#   1. A log joint function and its parameter declaration
#   2. build_*(data_dict) — convert posteriordb JSON data to ModelLogDensity
#   3. extract_*_draws(ch) — extract PhaseSkate Chains into Dict{String, Vector{Float64}}

# ─── Helpers ─────────────────────────────────────────────────────────────────

function _to_float_vec(x)
    Float64.(x)
end

function _to_float_mat(x::AbstractVector)
    nrows = length(x)
    ncols = length(x[1])
    M = Matrix{Float64}(undef, nrows, ncols)
    for i in 1:nrows
        for j in 1:ncols
            M[i, j] = Float64(x[i][j])
        end
    end
    return M
end

# ═════════════════════════════════════════════════════════════════════════════
# 1. Eight Schools (Non-Centered)
# ═════════════════════════════════════════════════════════════════════════════

function eight_schools((; mu, tau, theta_trans), (; y, sigma))
    lp = normal_lpdf(mu, 0.0, 5.0) + cauchy_lpdf(tau, 0.0, 5.0)
    for j in eachindex(y)
        lp += normal_lpdf(theta_trans[j], 0.0, 1.0)
        lp += normal_lpdf(y[j], mu + tau * theta_trans[j], sigma[j])
    end
    return lp
end
eight_schools_params(d) = (mu = Reals(), tau = Positive(), theta_trans = Reals(d.J))

function build_eight_schools(data_dict)
    d = (;
        J     = Int(data_dict["J"]),
        y     = _to_float_vec(data_dict["y"]),
        sigma = _to_float_vec(data_dict["sigma"]),
    )
    return Model(eight_schools, eight_schools_params(d), d)
end

function extract_eight_schools_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    draws["mu"]  = vec(samples(ch, :mu))
    draws["tau"] = vec(samples(ch, :tau))
    J = size(samples(ch, :theta_trans), 2)
    for j in 1:J
        draws["theta_trans[$j]"] = vec(samples(ch, :theta_trans)[:, j, :])
    end
    # Derived: theta[j] = mu + tau * theta_trans[j]
    for j in 1:J
        draws["theta[$j]"] = draws["mu"] .+ draws["tau"] .* draws["theta_trans[$j]"]
    end
    return draws
end

# ═════════════════════════════════════════════════════════════════════════════
# 2. Bayesian Linear Regression (sblrc-blr)
# ═════════════════════════════════════════════════════════════════════════════

# Row i of X times beta.
function row_dot(X, i, beta)
    s = zero(beta[1])
    for d in eachindex(beta)
        s += X[i, d] * beta[d]
    end
    return s
end

function linreg_lpdf(y, X, beta, sigma)
    lp = 0.0
    for i in eachindex(y)
        lp += normal_lpdf(y[i], row_dot(X, i, beta), sigma)
    end
    return lp
end

blr((; beta, sigma), (; X, y)) =
    multi_normal_diag_lpdf(beta, 0.0, 10.0) + normal_lpdf(sigma, 0.0, 10.0) + linreg_lpdf(y, X, beta, sigma)
blr_params(d) = (beta = Reals(d.D), sigma = Positive())

function build_blr(data_dict)
    d = (;
        N = Int(data_dict["N"]),
        D = Int(data_dict["D"]),
        X = Float64.(data_dict["X"] isa AbstractMatrix ? data_dict["X"] : _to_float_mat(data_dict["X"])),
        y = _to_float_vec(data_dict["y"]),
    )
    return Model(blr, blr_params(d), d)
end

function extract_blr_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    D = size(samples(ch, :beta), 2)
    for d in 1:D
        draws["beta[$d]"] = vec(samples(ch, :beta)[:, d, :])
    end
    draws["sigma"] = vec(samples(ch, :sigma))
    return draws
end

# ═════════════════════════════════════════════════════════════════════════════
# 3. Earnings ~ Height (earnings-earn_height)
# ═════════════════════════════════════════════════════════════════════════════

function line_lpdf(y, x, beta, sigma)
    lp = 0.0
    for i in eachindex(y)
        lp += normal_lpdf(y[i], beta[1] + beta[2] * x[i], sigma)
    end
    return lp
end

earn_height((; beta, sigma), (; earn, height)) = line_lpdf(earn, height, beta, sigma)
earn_height_params(d) = (beta = Reals(2), sigma = Positive())

function build_earn_height(data_dict)
    d = (;
        N      = Int(data_dict["N"]),
        earn   = _to_float_vec(data_dict["earn"]),
        height = _to_float_vec(data_dict["height"]),
    )
    return Model(earn_height, earn_height_params(d), d)
end

function extract_earn_height_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    draws["beta[1]"] = vec(samples(ch, :beta)[:, 1, :])
    draws["beta[2]"] = vec(samples(ch, :beta)[:, 2, :])
    draws["sigma"]   = vec(samples(ch, :sigma))
    return draws
end

# ═════════════════════════════════════════════════════════════════════════════
# 4. Kid Score ~ Mom IQ (kidiq-kidscore_momiq)
# ═════════════════════════════════════════════════════════════════════════════

kidscore_momiq((; beta, sigma), (; kid_score, mom_iq)) =
    cauchy_lpdf(sigma, 0.0, 2.5) + line_lpdf(kid_score, mom_iq, beta, sigma)
kidscore_momiq_params(d) = (beta = Reals(2), sigma = Positive())

function build_kidscore_momiq(data_dict)
    d = (;
        N         = Int(data_dict["N"]),
        kid_score = _to_float_vec(data_dict["kid_score"]),
        mom_iq    = _to_float_vec(data_dict["mom_iq"]),
    )
    return Model(kidscore_momiq, kidscore_momiq_params(d), d)
end

function extract_kidscore_momiq_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    draws["beta[1]"] = vec(samples(ch, :beta)[:, 1, :])
    draws["beta[2]"] = vec(samples(ch, :beta)[:, 2, :])
    draws["sigma"]   = vec(samples(ch, :sigma))
    return draws
end

# ═════════════════════════════════════════════════════════════════════════════
# 5. Autoregressive AR(K) (arK-arK)
# ═════════════════════════════════════════════════════════════════════════════

function ark((; alpha, beta, sigma), (; K, T, y))
    lp = normal_lpdf(alpha, 0.0, 10.0) + multi_normal_diag_lpdf(beta, 0.0, 10.0) + cauchy_lpdf(sigma, 0.0, 2.5)
    for t in K+1:T
        mu = alpha
        for k in 1:K
            mu += beta[k] * y[t-k]
        end
        lp += normal_lpdf(y[t], mu, sigma)
    end
    return lp
end
ark_params(d) = (alpha = Reals(), beta = Reals(d.K), sigma = Positive())

function build_ark(data_dict)
    d = (;
        K = Int(data_dict["K"]),
        T = Int(data_dict["T"]),
        y = _to_float_vec(data_dict["y"]),
    )
    return Model(ark, ark_params(d), d)
end

function extract_ark_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    draws["alpha"] = vec(samples(ch, :alpha))
    K = size(samples(ch, :beta), 2)
    for k in 1:K
        draws["beta[$k]"] = vec(samples(ch, :beta)[:, k, :])
    end
    draws["sigma"] = vec(samples(ch, :sigma))
    return draws
end

# ═════════════════════════════════════════════════════════════════════════════
# 6. Low-Dimensional Gaussian Mixture (low_dim_gauss_mix-low_dim_gauss_mix)
# ═════════════════════════════════════════════════════════════════════════════

log_add_exp(a, b) = a > b ? a + log1p(exp(b - a)) : b + log1p(exp(a - b))

function low_dim_gauss_mix((; mu, sigma1, sigma2, theta), (; y))
    lp = normal_lpdf(sigma1, 0.0, 2.0) + normal_lpdf(sigma2, 0.0, 2.0)
    lp += multi_normal_diag_lpdf(mu, 0.0, 2.0) + beta_lpdf(theta, 5.0, 5.0)
    log_w1, log_w2 = value(log(theta)), value(log(compl(theta)))
    for x in y
        lp += log_add_exp(log_w1 + normal_lpdf(x, mu[1], sigma1), log_w2 + normal_lpdf(x, mu[2], sigma2))
    end
    return lp
end
low_dim_gauss_mix_params(d) = (mu = Ordered(2), sigma1 = Positive(), sigma2 = Positive(), theta = UnitInterval())

function build_low_dim_gauss_mix(data_dict)
    d = (;
        N = Int(data_dict["N"]),
        y = _to_float_vec(data_dict["y"]),
    )
    return Model(low_dim_gauss_mix, low_dim_gauss_mix_params(d), d)
end

function extract_low_dim_gauss_mix_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    draws["mu[1]"]    = vec(samples(ch, :mu)[:, 1, :])
    draws["mu[2]"]    = vec(samples(ch, :mu)[:, 2, :])
    draws["sigma[1]"] = vec(samples(ch, :sigma1))
    draws["sigma[2]"] = vec(samples(ch, :sigma2))
    draws["theta"]    = vec(samples(ch, :theta))
    return draws
end

# ═════════════════════════════════════════════════════════════════════════════
# Model registry
# ═════════════════════════════════════════════════════════════════════════════

struct PDBTestModel
    posterior_name::String
    build::Function
    extract_draws::Function
end

# ═════════════════════════════════════════════════════════════════════════════
# 7. Flat-Prior Linear Regression (generic)
# ═════════════════════════════════════════════════════════════════════════════

flat_linreg((; beta, sigma), (; X, y)) = linreg_lpdf(y, X, beta, sigma)
flat_linreg_params(d) = (beta = Reals(d.D), sigma = Positive())

function extract_flat_linreg_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    D = size(samples(ch, :beta), 2)
    for d in 1:D
        draws["beta[$d]"] = vec(samples(ch, :beta)[:, d, :])
    end
    draws["sigma"] = vec(samples(ch, :sigma))
    return draws
end

# ─── FlatLinReg build helpers ────────────────────────────────────────────────

function _standardize(x::Vector{Float64})
    m = sum(x) / length(x)
    s = sqrt(sum((xi - m)^2 for xi in x) / (length(x) - 1))
    return (x .- m) ./ s, m, s
end

function _build_flat_linreg(X::Matrix{Float64}, y::Vector{Float64})
    N = length(y)
    D = size(X, 2)
    d = (; N=N, D=D, X=X, y=y)
    return Model(flat_linreg, flat_linreg_params(d), d)
end

# earnings-log10earn_height
function build_log10earn_height(data_dict)
    earn   = _to_float_vec(data_dict["earn"])
    height = _to_float_vec(data_dict["height"])
    N = length(earn)
    y = log10.(earn)
    X = hcat(ones(N), height)
    return _build_flat_linreg(X, y)
end

# earnings-logearn_height
function build_logearn_height(data_dict)
    earn   = _to_float_vec(data_dict["earn"])
    height = _to_float_vec(data_dict["height"])
    N = length(earn)
    y = log.(earn)
    X = hcat(ones(N), height)
    return _build_flat_linreg(X, y)
end

# earnings-logearn_height_male
function build_logearn_height_male(data_dict)
    earn   = _to_float_vec(data_dict["earn"])
    height = _to_float_vec(data_dict["height"])
    male   = _to_float_vec(data_dict["male"])
    N = length(earn)
    y = log.(earn)
    X = hcat(ones(N), height, male)
    return _build_flat_linreg(X, y)
end

# earnings-logearn_interaction
function build_logearn_interaction(data_dict)
    earn   = _to_float_vec(data_dict["earn"])
    height = _to_float_vec(data_dict["height"])
    male   = _to_float_vec(data_dict["male"])
    N = length(earn)
    y = log.(earn)
    inter = height .* male
    X = hcat(ones(N), height, male, inter)
    return _build_flat_linreg(X, y)
end

# earnings-logearn_interaction_z
function build_logearn_interaction_z(data_dict)
    earn   = _to_float_vec(data_dict["earn"])
    height = _to_float_vec(data_dict["height"])
    male   = _to_float_vec(data_dict["male"])
    N = length(earn)
    y = log.(earn)
    z_height, _, _ = _standardize(height)
    inter = z_height .* male
    X = hcat(ones(N), z_height, male, inter)
    return _build_flat_linreg(X, y)
end

# earnings-logearn_logheight_male
function build_logearn_logheight_male(data_dict)
    earn   = _to_float_vec(data_dict["earn"])
    height = _to_float_vec(data_dict["height"])
    male   = _to_float_vec(data_dict["male"])
    N = length(earn)
    y = log.(earn)
    X = hcat(ones(N), log.(height), male)
    return _build_flat_linreg(X, y)
end

# mesquite-mesquite
function build_mesquite(data_dict)
    weight        = _to_float_vec(data_dict["weight"])
    diam1         = _to_float_vec(data_dict["diam1"])
    diam2         = _to_float_vec(data_dict["diam2"])
    canopy_height = _to_float_vec(data_dict["canopy_height"])
    total_height  = _to_float_vec(data_dict["total_height"])
    density       = _to_float_vec(data_dict["density"])
    group         = _to_float_vec(data_dict["group"])
    N = length(weight)
    y = weight
    X = hcat(ones(N), diam1, diam2, canopy_height, total_height, density, group)
    return _build_flat_linreg(X, y)
end

# mesquite-logmesquite
function build_logmesquite(data_dict)
    weight        = _to_float_vec(data_dict["weight"])
    diam1         = _to_float_vec(data_dict["diam1"])
    diam2         = _to_float_vec(data_dict["diam2"])
    canopy_height = _to_float_vec(data_dict["canopy_height"])
    total_height  = _to_float_vec(data_dict["total_height"])
    density       = _to_float_vec(data_dict["density"])
    group         = _to_float_vec(data_dict["group"])
    N = length(weight)
    y = log.(weight)
    X = hcat(ones(N), log.(diam1), log.(diam2), log.(canopy_height),
             log.(total_height), log.(density), group)
    return _build_flat_linreg(X, y)
end

# mesquite-logmesquite_logva
function build_logmesquite_logva(data_dict)
    weight        = _to_float_vec(data_dict["weight"])
    diam1         = _to_float_vec(data_dict["diam1"])
    diam2         = _to_float_vec(data_dict["diam2"])
    canopy_height = _to_float_vec(data_dict["canopy_height"])
    group         = _to_float_vec(data_dict["group"])
    N = length(weight)
    y = log.(weight)
    X = hcat(ones(N), log.(diam1 .* diam2 .* canopy_height),
             log.(diam1 .* diam2), group)
    return _build_flat_linreg(X, y)
end

# mesquite-logmesquite_logvas
function build_logmesquite_logvas(data_dict)
    weight        = _to_float_vec(data_dict["weight"])
    diam1         = _to_float_vec(data_dict["diam1"])
    diam2         = _to_float_vec(data_dict["diam2"])
    canopy_height = _to_float_vec(data_dict["canopy_height"])
    total_height  = _to_float_vec(data_dict["total_height"])
    density       = _to_float_vec(data_dict["density"])
    group         = _to_float_vec(data_dict["group"])
    N = length(weight)
    y = log.(weight)
    X = hcat(ones(N), log.(diam1 .* diam2 .* canopy_height),
             log.(diam1 .* diam2), log.(diam1 ./ diam2),
             log.(total_height), log.(density), group)
    return _build_flat_linreg(X, y)
end

# mesquite-logmesquite_logvash
function build_logmesquite_logvash(data_dict)
    weight        = _to_float_vec(data_dict["weight"])
    diam1         = _to_float_vec(data_dict["diam1"])
    diam2         = _to_float_vec(data_dict["diam2"])
    canopy_height = _to_float_vec(data_dict["canopy_height"])
    total_height  = _to_float_vec(data_dict["total_height"])
    group         = _to_float_vec(data_dict["group"])
    N = length(weight)
    y = log.(weight)
    X = hcat(ones(N), log.(diam1 .* diam2 .* canopy_height),
             log.(diam1 .* diam2), log.(diam1 ./ diam2),
             log.(total_height), group)
    return _build_flat_linreg(X, y)
end

# mesquite-logmesquite_logvolume
function build_logmesquite_logvolume(data_dict)
    weight        = _to_float_vec(data_dict["weight"])
    diam1         = _to_float_vec(data_dict["diam1"])
    diam2         = _to_float_vec(data_dict["diam2"])
    canopy_height = _to_float_vec(data_dict["canopy_height"])
    N = length(weight)
    y = log.(weight)
    X = hcat(ones(N), log.(diam1 .* diam2 .* canopy_height))
    return _build_flat_linreg(X, y)
end

# nes1972-nes through nes2000-nes (same model, different data years)
function build_nes(data_dict)
    partyid7     = _to_float_vec(data_dict["partyid7"])
    real_ideo    = _to_float_vec(data_dict["real_ideo"])
    race_adj     = _to_float_vec(data_dict["race_adj"])
    age_discrete = _to_float_vec(data_dict["age_discrete"])
    educ1        = _to_float_vec(data_dict["educ1"])
    gender       = _to_float_vec(data_dict["gender"])
    income       = _to_float_vec(data_dict["income"])
    N = length(partyid7)
    y = partyid7
    age30_44 = Float64.(age_discrete .== 2.0)
    age45_64 = Float64.(age_discrete .== 3.0)
    age65up  = Float64.(age_discrete .== 4.0)
    X = hcat(ones(N), real_ideo, race_adj, age30_44, age45_64, age65up,
             educ1, gender, income)
    return _build_flat_linreg(X, y)
end

# kidiq_with_mom_work-kidscore_interaction_c
function build_kidscore_interaction_c(data_dict)
    kid_score = _to_float_vec(data_dict["kid_score"])
    mom_hs    = _to_float_vec(data_dict["mom_hs"])
    mom_iq    = _to_float_vec(data_dict["mom_iq"])
    N = length(kid_score)
    y = kid_score
    c_mom_hs = mom_hs .- (sum(mom_hs) / N)
    c_mom_iq = mom_iq .- (sum(mom_iq) / N)
    inter = c_mom_hs .* c_mom_iq
    X = hcat(ones(N), c_mom_hs, c_mom_iq, inter)
    return _build_flat_linreg(X, y)
end

# kidiq_with_mom_work-kidscore_interaction_c2
function build_kidscore_interaction_c2(data_dict)
    kid_score = _to_float_vec(data_dict["kid_score"])
    mom_hs    = _to_float_vec(data_dict["mom_hs"])
    mom_iq    = _to_float_vec(data_dict["mom_iq"])
    N = length(kid_score)
    y = kid_score
    c_mom_hs = mom_hs .- 0.5
    c_mom_iq = mom_iq .- 100.0
    inter = c_mom_hs .* c_mom_iq
    X = hcat(ones(N), c_mom_hs, c_mom_iq, inter)
    return _build_flat_linreg(X, y)
end

# kidiq_with_mom_work-kidscore_interaction_z
function build_kidscore_interaction_z(data_dict)
    kid_score = _to_float_vec(data_dict["kid_score"])
    mom_hs    = _to_float_vec(data_dict["mom_hs"])
    mom_iq    = _to_float_vec(data_dict["mom_iq"])
    N = length(kid_score)
    y = kid_score
    mean_hs = sum(mom_hs) / N
    std_hs  = sqrt(sum((x - mean_hs)^2 for x in mom_hs) / (N - 1))
    mean_iq = sum(mom_iq) / N
    std_iq  = sqrt(sum((x - mean_iq)^2 for x in mom_iq) / (N - 1))
    z_mom_hs = (mom_hs .- mean_hs) ./ (2.0 * std_hs)
    z_mom_iq = (mom_iq .- mean_iq) ./ (2.0 * std_iq)
    inter = z_mom_hs .* z_mom_iq
    X = hcat(ones(N), z_mom_hs, z_mom_iq, inter)
    return _build_flat_linreg(X, y)
end

# kidiq_with_mom_work-kidscore_mom_work
function build_kidscore_mom_work(data_dict)
    kid_score = _to_float_vec(data_dict["kid_score"])
    mom_work  = _to_float_vec(data_dict["mom_work"])
    N = length(kid_score)
    y = kid_score
    work2 = Float64.(mom_work .== 2.0)
    work3 = Float64.(mom_work .== 3.0)
    work4 = Float64.(mom_work .== 4.0)
    X = hcat(ones(N), work2, work3, work4)
    return _build_flat_linreg(X, y)
end

# sblri-blr (same model as BLR but different data)
function build_sblri_blr(data_dict)
    d = (;
        N = Int(data_dict["N"]),
        D = Int(data_dict["D"]),
        X = Float64.(data_dict["X"] isa AbstractMatrix ? data_dict["X"] : _to_float_mat(data_dict["X"])),
        y = _to_float_vec(data_dict["y"]),
    )
    return Model(blr, blr_params(d), d)
end

# ═════════════════════════════════════════════════════════════════════════════
# 8. Cauchy-Sigma Linear Regression (generic)
# ═════════════════════════════════════════════════════════════════════════════

cauchy_sigma_linreg((; beta, sigma), (; X, y)) =
    cauchy_lpdf(sigma, 0.0, 2.5) + linreg_lpdf(y, X, beta, sigma)
cauchy_sigma_linreg_params(d) = (beta = Reals(d.D), sigma = Positive())

function extract_cauchy_sigma_linreg_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    D = size(samples(ch, :beta), 2)
    for d in 1:D
        draws["beta[$d]"] = vec(samples(ch, :beta)[:, d, :])
    end
    draws["sigma"] = vec(samples(ch, :sigma))
    return draws
end

# kidiq-kidscore_interaction
function build_kidscore_interaction(data_dict)
    kid_score = _to_float_vec(data_dict["kid_score"])
    mom_hs    = _to_float_vec(data_dict["mom_hs"])
    mom_iq    = _to_float_vec(data_dict["mom_iq"])
    N = length(kid_score)
    y = kid_score
    inter = mom_hs .* mom_iq
    X = hcat(ones(N), mom_hs, mom_iq, inter)
    D = size(X, 2)
    d = (; N=N, D=D, X=X, y=y)
    return Model(cauchy_sigma_linreg, cauchy_sigma_linreg_params(d), d)
end

# kidiq-kidscore_momhs
function build_kidscore_momhs(data_dict)
    kid_score = _to_float_vec(data_dict["kid_score"])
    mom_hs    = _to_float_vec(data_dict["mom_hs"])
    N = length(kid_score)
    y = kid_score
    X = hcat(ones(N), mom_hs)
    D = size(X, 2)
    d = (; N=N, D=D, X=X, y=y)
    return Model(cauchy_sigma_linreg, cauchy_sigma_linreg_params(d), d)
end

# kidiq-kidscore_momhsiq
function build_kidscore_momhsiq(data_dict)
    kid_score = _to_float_vec(data_dict["kid_score"])
    mom_hs    = _to_float_vec(data_dict["mom_hs"])
    mom_iq    = _to_float_vec(data_dict["mom_iq"])
    N = length(kid_score)
    y = kid_score
    X = hcat(ones(N), mom_hs, mom_iq)
    D = size(X, 2)
    d = (; N=N, D=D, X=X, y=y)
    return Model(cauchy_sigma_linreg, cauchy_sigma_linreg_params(d), d)
end

# ═════════════════════════════════════════════════════════════════════════════
# 9. Kilpisjarvi (linear regression with custom Normal priors)
# ═════════════════════════════════════════════════════════════════════════════

function kilpisjarvi((; alpha, beta, sigma), (; x, y, pmualpha, psalpha, pmubeta, psbeta))
    lp = normal_lpdf(alpha, pmualpha, psalpha) + normal_lpdf(beta, pmubeta, psbeta)
    for i in eachindex(y)
        lp += normal_lpdf(y[i], alpha + beta * x[i], sigma)
    end
    return lp
end
kilpisjarvi_params(d) = (alpha = Reals(), beta = Reals(), sigma = Positive())

function build_kilpisjarvi(data_dict)
    d = (;
        N        = Int(data_dict["N"]),
        x        = _to_float_vec(data_dict["x"]),
        y        = _to_float_vec(data_dict["y"]),
        pmualpha = Float64(data_dict["pmualpha"]),
        psalpha  = Float64(data_dict["psalpha"]),
        pmubeta  = Float64(data_dict["pmubeta"]),
        psbeta   = Float64(data_dict["psbeta"]),
    )
    return Model(kilpisjarvi, kilpisjarvi_params(d), d)
end

function extract_kilpisjarvi_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    draws["alpha"] = vec(samples(ch, :alpha))
    draws["beta"]  = vec(samples(ch, :beta))
    draws["sigma"] = vec(samples(ch, :sigma))
    return draws
end

# ═════════════════════════════════════════════════════════════════════════════
# 10. Diamonds (brms-style, student-t priors, centered predictors)
# ═════════════════════════════════════════════════════════════════════════════

function diamonds((; b, Intercept, sigma), (; Xc, Y))
    lp = multi_normal_diag_lpdf(b, 0.0, 1.0)
    lp += student_t_lpdf(Intercept, 3.0, 8.0, 10.0) + student_t_lpdf(sigma, 3.0, 0.0, 10.0)
    for i in eachindex(Y)
        lp += normal_lpdf(Y[i], Intercept + row_dot(Xc, i, b), sigma)
    end
    return lp
end
diamonds_params(d) = (b = Reals(d.Kc), Intercept = Reals(), sigma = Positive())

# We need to thread means_X from build to extract. Use a module-level Ref.
const _diamonds_means_X = Ref{Vector{Float64}}(Float64[])

function build_diamonds(data_dict)
    N = Int(data_dict["N"])
    K = Int(data_dict["K"])
    X_raw = Float64.(data_dict["X"] isa AbstractMatrix ? data_dict["X"] : _to_float_mat(data_dict["X"]))
    Y = _to_float_vec(data_dict["Y"])
    # Center predictors (columns 2:K, since column 1 is intercept in brms)
    Kc = K - 1
    Xc = Matrix{Float64}(undef, N, Kc)
    means_X = Vector{Float64}(undef, Kc)
    for j in 1:Kc
        col = X_raw[:, j + 1]
        means_X[j] = sum(col) / N
        Xc[:, j] = col .- means_X[j]
    end
    _diamonds_means_X[] = means_X
    d = (; N=N, Kc=Kc, Xc=Xc, Y=Y)
    return Model(diamonds, diamonds_params(d), d)
end

function extract_diamonds_draws(ch::Chains)
    means_X = _diamonds_means_X[]
    draws = Dict{String, Vector{Float64}}()
    Kc = size(samples(ch, :b), 2)
    for d in 1:Kc
        draws["b[$d]"] = vec(samples(ch, :b)[:, d, :])
    end
    draws["Intercept"] = vec(samples(ch, :Intercept))
    draws["sigma"]     = vec(samples(ch, :sigma))
    # Derived: b_Intercept = Intercept - dot(means_X, b)
    b_intercept = copy(draws["Intercept"])
    for d in 1:Kc
        b_intercept .-= means_X[d] .* draws["b[$d]"]
    end
    draws["b_Intercept"] = b_intercept
    return draws
end

# ═════════════════════════════════════════════════════════════════════════════
# 11. ARMA(1,1) (arma-arma11)
# ═════════════════════════════════════════════════════════════════════════════

function arma11((; mu, phi, theta, sigma), (; T, y))
    lp = normal_lpdf(mu, 0.0, 10.0) + normal_lpdf(phi, 0.0, 2.0) + normal_lpdf(theta, 0.0, 2.0)
    lp += cauchy_lpdf(sigma, 0.0, 2.5)
    err = y[1] - (mu + phi * mu)
    lp += normal_lpdf(err, 0.0, sigma)
    for t in 2:T
        err = y[t] - (mu + phi * y[t-1] + theta * err)
        lp += normal_lpdf(err, 0.0, sigma)
    end
    return lp
end
arma11_params(d) = (mu = Reals(), phi = Reals(), theta = Reals(), sigma = Positive())

function build_arma11(data_dict)
    d = (;
        T = Int(data_dict["T"]),
        y = _to_float_vec(data_dict["y"]),
    )
    return Model(arma11, arma11_params(d), d)
end

function extract_arma11_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    draws["mu"]    = vec(samples(ch, :mu))
    draws["phi"]   = vec(samples(ch, :phi))
    draws["theta"] = vec(samples(ch, :theta))
    draws["sigma"] = vec(samples(ch, :sigma))
    return draws
end

# ═════════════════════════════════════════════════════════════════════════════
# 12. GARCH(1,1) (garch-garch11)
#     Reparameterized: beta1_frac ∈ (0,1), beta1 = beta1_frac*(1-alpha1)
#     Jacobian: target += log(1 - alpha1)
# ═════════════════════════════════════════════════════════════════════════════

function garch11((; mu, alpha0, alpha1, beta1_frac), (; T, y, sigma1))
    beta1 = beta1_frac * compl(alpha1)          # Stan declares beta1 < 1 - alpha1
    lp = value(log(compl(alpha1)))              # Jacobian of that change of variables
    sigma = pos(sigma1)
    lp += normal_lpdf(y[1], mu, sigma)
    for t in 2:T
        # positive because alpha0 > 0, which the types cannot see through the square
        sigma = sqrt(pos(alpha0 + alpha1 * (y[t-1] - mu)^2 + beta1 * sigma^2))
        lp += normal_lpdf(y[t], mu, sigma)
    end
    return lp
end
garch11_params(d) = (mu = Reals(), alpha0 = Positive(), alpha1 = UnitInterval(), beta1_frac = UnitInterval())

function build_garch11(data_dict)
    d = (;
        T      = Int(data_dict["T"]),
        y      = _to_float_vec(data_dict["y"]),
        sigma1 = Float64(data_dict["sigma1"]),
    )
    return Model(garch11, garch11_params(d), d)
end

function extract_garch11_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    draws["mu"]     = vec(samples(ch, :mu))
    draws["alpha0"] = vec(samples(ch, :alpha0))
    draws["alpha1"] = vec(samples(ch, :alpha1))
    # Recover beta1 = beta1_frac * (1 - alpha1)
    beta1_frac = vec(samples(ch, :beta1_frac))
    alpha1     = draws["alpha1"]
    draws["beta1"] = beta1_frac .* (1.0 .- alpha1)
    return draws
end

# ═════════════════════════════════════════════════════════════════════════════
# 13. HMM Example (hmm_example-hmm_example)
#     K=2 HMM with Normal(mu[k], 1) emissions, forward algorithm
#     Stan params: theta1 (simplex[2]), theta2 (simplex[2]), mu (positive_ordered[2])
#     Reference params: mu[1], mu[2], theta1[1], theta1[2], theta2[1], theta2[2]
#     Note: sigma is fixed at 1.0 in the Stan model (not a parameter)
# ═════════════════════════════════════════════════════════════════════════════

# Two-state HMM with uniform initial weights. `emit(t, k)` is the log density of
# observation t in state k; p1 and p2 are the probabilities of moving to state 1.
@inline function hmm2_lpdf(emit::F, n, p1, p2) where F
    l11, l12 = value(log(p1)), value(log(compl(p1)))
    l21, l22 = value(log(p2)), value(log(compl(p2)))
    a1, a2 = @inline(emit(1, 1)), @inline(emit(1, 2))
    for t in 2:n
        b1 = log_add_exp(a1 + l11, a2 + l21) + @inline(emit(t, 1))
        b2 = log_add_exp(a1 + l12, a2 + l22) + @inline(emit(t, 2))
        a1, a2 = b1, b2
    end
    return log_add_exp(a1, a2)
end

# positive_ordered[2] in Stan: exp of an ordered vector, with the Jacobian of exp.
function hmm_example((; mu_raw, theta1_1, theta2_1), (; N, y))
    mu1, mu2 = exp(mu_raw[1]), exp(mu_raw[2])
    lp = value(mu_raw[1] + mu_raw[2])
    lp += normal_lpdf(mu1, 3.0, 1.0) + normal_lpdf(mu2, 10.0, 1.0)
    return lp + hmm2_lpdf((t, k) -> normal_lpdf(y[t], k == 1 ? mu1 : mu2, 1.0), N, theta1_1, theta2_1)
end
hmm_example_params(d) = (mu_raw = Ordered(2), theta1_1 = UnitInterval(), theta2_1 = UnitInterval())

function build_hmm_example(data_dict)
    d = (;
        N = Int(data_dict["N"]),
        y = _to_float_vec(data_dict["y"]),
    )
    return Model(hmm_example, hmm_example_params(d), d)
end

function extract_hmm_example_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    # mu is positive_ordered = exp(mu_raw)
    raw1 = vec(samples(ch, :mu_raw)[:, 1, :])
    raw2 = vec(samples(ch, :mu_raw)[:, 2, :])
    draws["mu[1]"] = exp.(raw1)
    draws["mu[2]"] = exp.(raw2)
    # theta1 simplex: [theta1_1, 1-theta1_1]
    draws["theta1[1]"] = vec(samples(ch, :theta1_1))
    draws["theta1[2]"] = 1.0 .- draws["theta1[1]"]
    # theta2 simplex: [theta2_1, 1-theta2_1]
    draws["theta2[1]"] = vec(samples(ch, :theta2_1))
    draws["theta2[2]"] = 1.0 .- draws["theta2[1]"]
    return draws
end

# ═════════════════════════════════════════════════════════════════════════════
# 14. HMM Drive 0 (bball_drive_event_0-hmm_drive_0)
#     K=2 HMM with Exponential emissions (rate parameterization in Stan)
#     Stan params: theta1 (simplex[2]), theta2 (simplex[2]),
#                  phi (positive_ordered[2]), lambda (positive_ordered[2])
#     Data: N, K, u (1/speed), v (hoop distance), alpha (2x2 Dirichlet hyperparams)
#     Reference params: phi[1], phi[2], lambda[1], lambda[2],
#                       theta1[1], theta1[2], theta2[1], theta2[2]
# ═════════════════════════════════════════════════════════════════════════════

function hmm_drive_0((; phi_raw, lambda_raw, theta1_1, theta2_1), d)
    phi1, phi2 = exp(phi_raw[1]), exp(phi_raw[2])
    lambda1, lambda2 = exp(lambda_raw[1]), exp(lambda_raw[2])
    lp = value(phi_raw[1] + phi_raw[2] + lambda_raw[1] + lambda_raw[2])      # Jacobian of exp
    lp += beta_lpdf(theta1_1, d.alpha11, d.alpha12) + beta_lpdf(theta2_1, d.alpha21, d.alpha22)
    lp += normal_lpdf(phi1, 0.0, 1.0) + normal_lpdf(phi2, 3.0, 1.0)
    lp += normal_lpdf(lambda1, 0.0, 1.0) + normal_lpdf(lambda2, 3.0, 1.0)
    # Stan's rates are the inverse of the mean that exponential_lpdf takes
    emit(t, k) = k == 1 ? exponential_lpdf(d.u[t], inv(phi1)) + exponential_lpdf(d.v[t], inv(lambda1)) :
                          exponential_lpdf(d.u[t], inv(phi2)) + exponential_lpdf(d.v[t], inv(lambda2))
    return lp + hmm2_lpdf(emit, d.N, theta1_1, theta2_1)
end
hmm_drive_0_params(d) = (phi_raw = Ordered(2), lambda_raw = Ordered(2), theta1_1 = UnitInterval(), theta2_1 = UnitInterval())

function build_hmm_drive_0(data_dict)
    alpha = Float64.(data_dict["alpha"] isa AbstractMatrix ? data_dict["alpha"] : _to_float_mat(data_dict["alpha"]))
    d = (;
        N = Int(data_dict["N"]),
        u = _to_float_vec(data_dict["u"]),
        v = _to_float_vec(data_dict["v"]),
        alpha11 = alpha[1, 1],
        alpha12 = alpha[1, 2],
        alpha21 = alpha[2, 1],
        alpha22 = alpha[2, 2],
    )
    return Model(hmm_drive_0, hmm_drive_0_params(d), d)
end

function extract_hmm_drive_0_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    # phi and lambda are positive_ordered = exp(raw)
    draws["phi[1]"]    = exp.(vec(samples(ch, :phi_raw)[:, 1, :]))
    draws["phi[2]"]    = exp.(vec(samples(ch, :phi_raw)[:, 2, :]))
    draws["lambda[1]"] = exp.(vec(samples(ch, :lambda_raw)[:, 1, :]))
    draws["lambda[2]"] = exp.(vec(samples(ch, :lambda_raw)[:, 2, :]))
    # theta1 simplex: [theta1_1, 1-theta1_1]
    draws["theta1[1]"] = vec(samples(ch, :theta1_1))
    draws["theta1[2]"] = 1.0 .- draws["theta1[1]"]
    # theta2 simplex: [theta2_1, 1-theta2_1]
    draws["theta2[1]"] = vec(samples(ch, :theta2_1))
    draws["theta2[2]"] = 1.0 .- draws["theta2[1]"]
    return draws
end

# ═════════════════════════════════════════════════════════════════════════════
# 15. HMM Drive 1 (bball_drive_event_1-hmm_drive_1)
#     K=2 HMM with Normal emissions
#     Stan params: theta1 (simplex[2]), theta2 (simplex[2]),
#                  phi (ordered[2]), lambda (ordered[2])
#     Data: N, K, u, v, alpha (2x2), tau, rho
#     Reference params: phi[1], phi[2], lambda[1], lambda[2],
#                       theta1[1], theta1[2], theta2[1], theta2[2]
# ═════════════════════════════════════════════════════════════════════════════

function hmm_drive_1((; phi, lambda, theta1_1, theta2_1), d)
    lp = beta_lpdf(theta1_1, d.alpha11, d.alpha12) + beta_lpdf(theta2_1, d.alpha21, d.alpha22)
    lp += normal_lpdf(phi[1], 0.0, 1.0) + normal_lpdf(phi[2], 3.0, 1.0)
    lp += normal_lpdf(lambda[1], 0.0, 1.0) + normal_lpdf(lambda[2], 3.0, 1.0)
    emit(t, k) = normal_lpdf(d.u[t], phi[k], d.tau) + normal_lpdf(d.v[t], lambda[k], d.rho)
    return lp + hmm2_lpdf(emit, d.N, theta1_1, theta2_1)
end
hmm_drive_1_params(d) = (phi = Ordered(2), lambda = Ordered(2), theta1_1 = UnitInterval(), theta2_1 = UnitInterval())

function build_hmm_drive_1(data_dict)
    alpha = Float64.(data_dict["alpha"] isa AbstractMatrix ? data_dict["alpha"] : _to_float_mat(data_dict["alpha"]))
    d = (;
        N = Int(data_dict["N"]),
        u = _to_float_vec(data_dict["u"]),
        v = _to_float_vec(data_dict["v"]),
        alpha11 = alpha[1, 1],
        alpha12 = alpha[1, 2],
        alpha21 = alpha[2, 1],
        alpha22 = alpha[2, 2],
        tau = Float64(data_dict["tau"]),
        rho = Float64(data_dict["rho"]),
    )
    return Model(hmm_drive_1, hmm_drive_1_params(d), d)
end

function extract_hmm_drive_1_draws(ch::Chains)
    draws = Dict{String, Vector{Float64}}()
    draws["phi[1]"]    = vec(samples(ch, :phi)[:, 1, :])
    draws["phi[2]"]    = vec(samples(ch, :phi)[:, 2, :])
    draws["lambda[1]"] = vec(samples(ch, :lambda)[:, 1, :])
    draws["lambda[2]"] = vec(samples(ch, :lambda)[:, 2, :])
    # theta1 simplex: [theta1_1, 1-theta1_1]
    draws["theta1[1]"] = vec(samples(ch, :theta1_1))
    draws["theta1[2]"] = 1.0 .- draws["theta1[1]"]
    # theta2 simplex: [theta2_1, 1-theta2_1]
    draws["theta2[1]"] = vec(samples(ch, :theta2_1))
    draws["theta2[2]"] = 1.0 .- draws["theta2[1]"]
    return draws
end

# ═════════════════════════════════════════════════════════════════════════════
# Model registry
# ═════════════════════════════════════════════════════════════════════════════

const POSTERIORDB_MODELS = [
    # ── Original 6 models ──
    PDBTestModel("eight_schools-eight_schools_noncentered",
                 build_eight_schools, extract_eight_schools_draws),
    PDBTestModel("sblrc-blr",
                 build_blr, extract_blr_draws),
    PDBTestModel("earnings-earn_height",
                 build_earn_height, extract_earn_height_draws),
    PDBTestModel("kidiq-kidscore_momiq",
                 build_kidscore_momiq, extract_kidscore_momiq_draws),
    PDBTestModel("arK-arK",
                 build_ark, extract_ark_draws),
    PDBTestModel("low_dim_gauss_mix-low_dim_gauss_mix",
                 build_low_dim_gauss_mix, extract_low_dim_gauss_mix_draws),
    # ── Flat-prior linear regression models ──
    PDBTestModel("earnings-log10earn_height",
                 build_log10earn_height, extract_flat_linreg_draws),
    PDBTestModel("earnings-logearn_height",
                 build_logearn_height, extract_flat_linreg_draws),
    PDBTestModel("earnings-logearn_height_male",
                 build_logearn_height_male, extract_flat_linreg_draws),
    PDBTestModel("earnings-logearn_interaction",
                 build_logearn_interaction, extract_flat_linreg_draws),
    PDBTestModel("earnings-logearn_interaction_z",
                 build_logearn_interaction_z, extract_flat_linreg_draws),
    PDBTestModel("earnings-logearn_logheight_male",
                 build_logearn_logheight_male, extract_flat_linreg_draws),
    PDBTestModel("mesquite-mesquite",
                 build_mesquite, extract_flat_linreg_draws),
    PDBTestModel("mesquite-logmesquite",
                 build_logmesquite, extract_flat_linreg_draws),
    PDBTestModel("mesquite-logmesquite_logva",
                 build_logmesquite_logva, extract_flat_linreg_draws),
    PDBTestModel("mesquite-logmesquite_logvas",
                 build_logmesquite_logvas, extract_flat_linreg_draws),
    PDBTestModel("mesquite-logmesquite_logvash",
                 build_logmesquite_logvash, extract_flat_linreg_draws),
    PDBTestModel("mesquite-logmesquite_logvolume",
                 build_logmesquite_logvolume, extract_flat_linreg_draws),
    PDBTestModel("nes1972-nes", build_nes, extract_flat_linreg_draws),
    PDBTestModel("nes1976-nes", build_nes, extract_flat_linreg_draws),
    PDBTestModel("nes1980-nes", build_nes, extract_flat_linreg_draws),
    PDBTestModel("nes1984-nes", build_nes, extract_flat_linreg_draws),
    PDBTestModel("nes1988-nes", build_nes, extract_flat_linreg_draws),
    PDBTestModel("nes1992-nes", build_nes, extract_flat_linreg_draws),
    PDBTestModel("nes1996-nes", build_nes, extract_flat_linreg_draws),
    PDBTestModel("nes2000-nes", build_nes, extract_flat_linreg_draws),
    PDBTestModel("kidiq_with_mom_work-kidscore_interaction_c",
                 build_kidscore_interaction_c, extract_flat_linreg_draws),
    PDBTestModel("kidiq_with_mom_work-kidscore_interaction_c2",
                 build_kidscore_interaction_c2, extract_flat_linreg_draws),
    PDBTestModel("kidiq_with_mom_work-kidscore_interaction_z",
                 build_kidscore_interaction_z, extract_flat_linreg_draws),
    PDBTestModel("kidiq_with_mom_work-kidscore_mom_work",
                 build_kidscore_mom_work, extract_flat_linreg_draws),
    PDBTestModel("sblri-blr",
                 build_sblri_blr, extract_blr_draws),
    # ── Cauchy-sigma linear regression models ──
    PDBTestModel("kidiq-kidscore_interaction",
                 build_kidscore_interaction, extract_cauchy_sigma_linreg_draws),
    PDBTestModel("kidiq-kidscore_momhs",
                 build_kidscore_momhs, extract_cauchy_sigma_linreg_draws),
    PDBTestModel("kidiq-kidscore_momhsiq",
                 build_kidscore_momhsiq, extract_cauchy_sigma_linreg_draws),
    # ── Individual models ──
    PDBTestModel("kilpisjarvi_mod-kilpisjarvi",
                 build_kilpisjarvi, extract_kilpisjarvi_draws),
    PDBTestModel("diamonds-diamonds",
                 build_diamonds, extract_diamonds_draws),
    PDBTestModel("arma-arma11",
                 build_arma11, extract_arma11_draws),
    PDBTestModel("garch-garch11",
                 build_garch11, extract_garch11_draws),
    # ── HMM models ──
    PDBTestModel("hmm_example-hmm_example",
                 build_hmm_example, extract_hmm_example_draws),
    PDBTestModel("bball_drive_event_0-hmm_drive_0",
                 build_hmm_drive_0, extract_hmm_drive_0_draws),
    PDBTestModel("bball_drive_event_1-hmm_drive_1",
                 build_hmm_drive_1, extract_hmm_drive_1_draws),
]
