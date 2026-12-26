# COVID-19 example

`examples/covid19.jl` is a translation of the model in Flaxman et al., *Estimating the effects of
non-pharmaceutical interventions on COVID-19 in Europe*, [Nature 584, 257–261
(2020)](https://doi.org/10.1038/s41586-020-2405-7). The data are ECDC death counts for 14 countries up to 1 April 2020,
as distributed with [posteriordb](https://github.com/stan-dev/posteriordb).

It's here because it's a real published model, it's awkward to fit, and the authors' Stan code is available to compare
against. It isn't epidemiological advice: people still argue about how the model credits individual interventions.

## The model

Each day's infections depend on all earlier days. Deaths are a delayed fraction of infections, with negative binomial
noise. There are 51 parameters.

```julia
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
```

## Compared with Stan

One Stan run against four PhaseSkate runs with different seeds. Each used 4 chains, 2,000 warmup iterations, 2,000 draws
and a target acceptance rate of 0.95. PhaseSkate used its default dense metric, Stan its default diagonal one.

| | PhaseSkate | Stan |
|---|---|---|
| Median effective sample size | 6,900 to 8,800 | 5,411 |
| Lowest effective sample size | 760 to 1,600 | 1,957 |
| Divergences, of 8,000 draws | 11 to 44 | 0 |

- **Gradients** agree to about 2e-15 (relative), checked at six random points. The log densities differ by a constant,
  because Stan drops some normalising terms.
- **Posterior means** agree within Monte Carlo error in three of the four runs. In the other, one mean of 51 was
  3.8 standard errors off. It didn't happen again with the other seeds.
- **The slow parameters** are two of the intervention effects, which mix worse than in Stan.
- **The divergences** are unexplained.

This is one model on one machine, not a benchmark, so there are no timings.

## Running it

```
julia -e 'using Pkg; Pkg.add("PosteriorDB")'   # only needed for the data
julia --project=. -t5 examples/covid19.jl
```
