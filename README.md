# PhaseSkate

PhaseSkate is an experiment. You write a log posterior as a plain Julia function,
[Enzyme](https://github.com/EnzymeAD/Enzyme.jl) differentiates it, and a NUTS sampler uses the gradient.
That's all there is to it: no modelling language, no macros.

If you need something dependable, use [Stan](https://mc-stan.org) or [Turing.jl](https://turinglang.org).
They do much more and are far better tested.

## Example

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

ch = sample(model, 2000; warmup = 1000, chains = 4)   # start Julia with -t5 for parallel chains
mean(ch, :mu)
ci(ch, :tau)
min_ess(ch)
```

## Types

You say where each parameter lives (`Reals`, `Positive`, `Simplex` and so on), and Julia's type system keeps
track of it. If a standard deviation could be negative, you find out before sampling:

```julia
Model((θ, d) -> normal_lpdf(0.0, θ.mu, θ.log_sigma), (mu = Reals(), log_sigma = Reals()))
# DomainTypeError: `normal_lpdf` needs `σ` in Positive, but it is only known to be in Reals.
```

Use `exp(θ.log_sigma)` and it works. Transforms and Jacobians are handled for you. The types can't tell you
whether it's the right model.

[Writing models](docs/src/models.md) has the details, including how to keep gradients from allocating.
The gradients of all the examples and posteriordb models here don't allocate.

## Does it work?

- **COVID-19 model** ([Flaxman et al., 2020](https://doi.org/10.1038/s41586-020-2405-7), 51 parameters):
  the gradients match the original Stan program, and so do the posteriors, with one stray mean in one of four runs.
  Each run had a few divergences (11 to 44 in 8,000 draws). Stan had none, and I don't know why yet.
  [Full comparison](docs/src/covid19.md).
- **41 models from [posteriordb](https://github.com/stan-dev/posteriordb)**: posterior means are within
  0.06 standard deviations of the reference values.

Most of these models are small, so they don't say much about big or strange ones.

## Limitations

- NUTS only, and continuous parameters only.
- There's a fixed set of densities. You can write your own in Julia, but Enzyme may not handle everything.
- Each new model takes a few seconds or more to compile.
- `exponential_lpdf` takes the mean, not the rate as in Stan.
- Tested on Julia 1.12 and 1.13, on one machine.

## Install

```julia
using Pkg
Pkg.add(url = "https://github.com/dan-sprague/PhaseSkate")
```

There are more models in [`examples`](examples).

## License

MIT
