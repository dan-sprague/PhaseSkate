# PhaseSkate

PhaseSkate is an experiment. You write a log posterior as a plain Julia function,
[Enzyme](https://github.com/EnzymeAD/Enzyme.jl) differentiates it, and a NUTS sampler uses the gradient.
There's no modelling language and no macros.

```julia
using PhaseSkate

function regression((; alpha, beta, sigma), (; x, y))
    lp = normal_lpdf(alpha, 0.0, 10.0) + normal_lpdf(beta, 0.0, 10.0) + exponential_lpdf(sigma, 1.0)
    for i in eachindex(y)
        lp += normal_lpdf(y[i], alpha + beta * x[i], sigma)
    end
    return lp
end

x = randn(100)
y = 1.0 .+ 2.0 .* x .+ 0.5 .* randn(100)
model = Model(regression, (alpha = Reals(), beta = Reals(), sigma = Positive()), (; x, y))
ch = sample(model, 2000; warmup = 1000, chains = 4)
```

If you need something dependable, use Stan or Turing.jl. They do much more and are far better tested.

- [Getting started](getting_started.md): install, fit, inspect
- [Writing models](models.md): parameters, the type checks, scratch arrays
- [Sampler](samplers.md): options and diagnostics
- [COVID-19 example](covid19.md): a published model, compared with its Stan original
- [posteriordb comparison](posteriordb.md): 41 posteriors against reference draws
