# Getting started

## Install

```julia
using Pkg
Pkg.add(url = "https://github.com/dan-sprague/PhaseSkate")
```

You need Julia 1.11 or later. It's tested on 1.12 and 1.13.

## Define a model

A model is a function that takes the parameters and the data and returns the log density.

```julia
using PhaseSkate

function normal_model((; mu, sigma), (; y))
    lp = normal_lpdf(mu, 0.0, 10.0) + exponential_lpdf(sigma, 1.0)
    for i in eachindex(y)
        lp += normal_lpdf(y[i], mu, sigma)
    end
    return lp
end

data = (; y = 3.0 .+ 2.0 .* randn(100))
model = Model(normal_model, (mu = Reals(), sigma = Positive()), data)
```

`Model` checks the function's types right away. [Writing models](models.md) explains how.

## Sample

```julia
ch = sample(model, 2000; warmup = 1000, chains = 4, seed = 1)
```

Chains run in parallel if Julia has at least one more thread than there are chains (`julia -t5` for four).
Otherwise they take turns. The first call is slower because it compiles the gradient.

## Inspect

```julia
ch                       # summary table: mean, sd, interval, R-hat, ESS
mean(ch, :mu)
ci(ch, :mu; level = 0.9)
samples(ch, :mu)         # raw draws
min_ess(ch)
```

Before trusting the results, look at R-hat, the effective sample sizes, and the divergence count printed after sampling.
