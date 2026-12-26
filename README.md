# PhaseSkate

PhaseSkate is an experimental Bayesian inference package written in Julia. Models are plain Julia functions, differentiated with [Enzyme.jl](https://github.com/EnzymeAD/Enzyme.jl) and sampled using [DynamicHMC.jl](https://github.com/tpapp/DynamicHMC.jl). I wanted a reliable, simple interface into Enzyme differentiation.

Type stability is enforced during model construction to avoid dynamic dispatch and enable efficient gradient evaluation with Enzyme. At construction, PhaseSkate inspects the model's type-inferred Julia IR and rejects unresolved dispatch and calls whose argument types don't guarantee the required domain.

PhaseSkate is early in development. For established, general-purpose Bayesian inference, I recommend [Stan](https://mc-stan.org) or [Turing.jl](https://turinglang.org).

## Example

The eight schools model, using a non-centered parameterization:

```julia
using PhaseSkate

function schools((; mu, tau, z), (; y, sigma))
    lp = normal_lpdf(mu, 0.0, 5.0) + cauchy_lpdf(tau, 0.0, 5.0)
    for j in eachindex(y)
        lp += normal_lpdf(z[j], 0.0, 1.0)
        lp += normal_lpdf(y[j], mu + tau * z[j], sigma[j])
    end
    return lp
end

data = (y     = [28.0, 8.0, -3.0, 7.0, -1.0, 1.0, 18.0, 12.0],
        sigma = [15.0, 10.0, 16.0, 11.0, 9.0, 11.0, 10.0, 18.0])

model = Model(schools, (mu = Reals(), tau = Positive(), z = Reals(8)), data)

ch = sample(model, 2000; warmup = 1000, chains = 4)

mean(ch, :mu)
ci(ch, :tau)
min_ess(ch)
```

Start Julia with `-t5` to run chains in parallel.

## Parameter domains

PhaseSkate uses Julia's type system to track parameter domains (`Reals`, `Positive`, `Simplex`, etc.) and validate arguments to probability densities before sampling.

For example, passing an unconstrained real as a standard deviation produces an error during model construction:

```julia
Model(
    (θ, d) -> normal_lpdf(0.0, θ.mu, θ.log_sigma),
    (mu = Reals(), log_sigma = Reals())
)
# DomainTypeError: `normal_lpdf` needs `σ` in Positive,
# but it is only known to be in Reals.
```

Replacing `θ.log_sigma` with `exp(θ.log_sigma)` resolves the error. Parameter transformations and their Jacobian adjustments are handled automatically.

See [Writing models](docs/src/models.md) for supported domains, model construction, and writing allocation-free log densities.

## Performance and validation

Gradient evaluations are allocation-free for all included examples and posteriordb models.

PhaseSkate has been tested against:

- **41 models from [posteriordb](https://github.com/stan-dev/posteriordb):** posterior means are within 0.05 posterior standard deviations of the reference values, in one run per model.
- **COVID-19 model ([Flaxman et al., 2020](https://doi.org/10.1038/s41586-020-2405-7), 51 parameters):** gradients agree with the original Stan implementation, and posterior estimates agree closely across four runs of an earlier version, with one outlying posterior mean. With a target acceptance rate of 0.95, PhaseSkate has around 20 divergences per 8,000 draws, compared with none in Stan. They appear to come from a small, narrow second region of the posterior, and there were none in one run at 0.99. See the [full comparison](docs/src/covid19.md).

These results are encouraging, but validation on larger and more challenging models is still needed.

## Current limitations

- NUTS and continuous parameter spaces only.
- A limited set of built-in probability densities. Custom densities can be written in Julia, subject to Enzyme compatibility.
- Several seconds or more of compilation per new model.
- `exponential_lpdf` is parameterized by its mean rather than its rate, unlike Stan.
- Testing has been limited to Julia 1.12 and 1.13 on a single machine.

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/dan-sprague/PhaseSkate")
```

Additional models are available in the [examples](examples/) directory.

## AI Usage Statement

This package was implemented by Claude under my direction. My interest was in answering the question posed at the beginning of this README and exploring a different approach to Bayesian programming in Julia, while juggling everything else in my life.

Hopefully others find it useful. If not, I'll keep working on it anyway!


## License

MIT
