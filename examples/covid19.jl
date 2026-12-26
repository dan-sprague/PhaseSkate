# Transmission and intervention effects in the first COVID-19 wave, 14 European countries.
#
# This is the semi-mechanistic model of Flaxman et al., "Estimating the effects of
# non-pharmaceutical interventions on COVID-19 in Europe", Nature 584, 257–261 (2020),
# https://doi.org/10.1038/s41586-020-2405-7. It is a translation of `covid19imperial_v2.stan`
# (MIT licence, Imperial College London) and uses the ECDC death counts up to 1 April 2020
# that posteriordb distributes with it.
#
# It is included as a real model with an awkward likelihood, not as epidemiological advice:
# the model's assumptions, in particular how it attributes changes in transmission to
# individual interventions, have been debated in print since publication.
#
#   julia -e 'using Pkg; Pkg.add("PosteriorDB")'   # only needed for the data
#   julia --project=. -t5 examples/covid19.jl

using PhaseSkate
using PosteriorDB: PosteriorDB

# Σ_{j<i} x[j, m] * kernel[i-j]: contribution of all earlier days to day i.
function convolve(x, m, kernel, i)
    s = zero(x[1, m])
    for j in 1:i-1
        s += x[j, m] * kernel[i-j]
    end
    return s
end

function epidemic((; mu, alpha_hier, kappa, y, phi, tau, ifr_noise), d, (; R, infections, total, deaths))
    lp  = exponential_lpdf(tau, 1 / 0.03)                  # `exponential_lpdf` takes the mean
    lp += normal_lpdf(phi, 0.0, 5.0) + normal_lpdf(kappa, 0.0, 0.5)
    for a in alpha_hier
        lp += gamma_lpdf(a, 0.1667, 1.0)
    end

    for m in 1:d.M                                         # countries
        lp += exponential_lpdf(y[m], tau)
        lp += normal_lpdf(mu[m], 3.28, kappa)
        lp += normal_lpdf(ifr_noise[m], 1.0, 0.1)

        for i in d.N0+1:d.N[m]                             # reproduction number by day
            effect = zero(kappa)
            for p in 1:d.P
                effect += d.X[i, p, m] * (alpha_hier[p] - log(1.05) / 6)
            end
            R[i, m] = mu[m] * exp(-effect)
        end

        for i in 1:d.N0                                    # seeded infections
            infections[i, m] = y[m]
            total[i, m] = pos(Float64(i)) * y[m]
        end
        for i in d.N0+1:d.N[m]                             # renewal equation
            susceptible = 1 - total[i-1, m] / d.pop[m]
            susceptible > 0 || return -Inf                 # more infections than people
            infections[i, m] = R[i, m] * pos(susceptible) * pos(convolve(infections, m, d.SI, i))
            total[i, m] = total[i-1, m] + infections[i, m]
        end

        for i in d.EpidemicStart[m]:d.N[m]                 # observed deaths
            deaths[i, m] = ifr_noise[m] * pos(convolve(infections, m, view(d.f, :, m), i))
            lp += neg_binomial_2_lpdf(d.deaths[i, m], deaths[i, m], phi)
        end
    end
    return lp
end

# Working arrays, day × country. Reused between evaluations, so gradients do not allocate.
epidemic_scratch(d) = (; R = Positive(d.N2, d.M), infections = Positive(d.N2, d.M),
    total = Positive(d.N2, d.M), deaths = Positive(d.N2, d.M))

epidemic_params(d) = (
    mu = Positive(d.M),            # reproduction number before interventions
    alpha_hier = Positive(d.P),    # intervention effects (shifted)
    kappa = Positive(),
    y = Positive(d.M),             # seeded daily infections
    phi = Positive(),              # overdispersion of deaths
    tau = Positive(),
    ifr_noise = Positive(d.M),     # country-level noise on the fatality ratio
)

function load_ecdc(name = "ecdc0401-covid19imperial_v2")
    raw = PosteriorDB.load(PosteriorDB.dataset(PosteriorDB.posterior(PosteriorDB.database(), name)))
    return (; M = raw["M"], N2 = raw["N2"], P = raw["P"], N0 = raw["N0"], N = raw["N"], EpidemicStart = raw["EpidemicStart"],
        pop = Float64.(raw["pop"]), SI = raw["SI"], f = raw["f"], deaths = raw["deaths"],
        X = permutedims(Float64.(raw["X"]), (2, 3, 1)))      # day × intervention × country
end

if abspath(PROGRAM_FILE) == @__FILE__
    data = load_ecdc()
    model = Model(epidemic, epidemic_params(data), data; scratch = epidemic_scratch(data))
    chains = sample(model, 1000; warmup = 1000, chains = 4, seed = 1)
end
