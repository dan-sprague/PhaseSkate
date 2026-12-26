# Sampler

Sampling is done by the NUTS in [DynamicHMC.jl](https://github.com/tpapp/DynamicHMC.jl). PhaseSkate gives it the Enzyme
gradient, runs the warmup, and turns the draws back into named parameters. Warmup follows Stan's schedule, but the metric
is dense by default for models of up to 500 parameters.

```julia
sample(model, num_samples;
    warmup = 1000,      # 0, or at least 20; the metric is tuned from 60
    chains = 4,
    δ = 0.8,            # target acceptance rate; raise it if there are divergences
    max_depth = 10,
    metric = :auto,     # :dense, :diagonal, or :auto (dense up to 500 parameters)
    ad = :auto,         # :forward, :reverse, or :auto (forward up to 20 parameters)
    seed = nothing,
)
```

Each chain starts at the best of ten random points, because a chain that starts somewhere extreme can get stuck. Warmup
tunes the step size and metric. Points where the log density or gradient isn't finite are rejected.

The gradient itself doesn't allocate, but DynamicHMC does allocate a few vectors per step.

## Diagnostics

Print the result to see R-hat and effective sample size for each parameter. Values worth a second look (R-hat above
1.01, ESS below 400) are highlighted.

The number of divergences is printed after sampling but not saved, so note it at the time.

```julia
diagnostics(ch)      # the table as vectors
min_ess(ch)
thin(ch, 500)        # 500 draws per chain
```

## Simulation-based calibration

[`sbc`](@ref) simulates data from the prior, fits the model to it, and checks that the true values rank uniformly
among the draws.
