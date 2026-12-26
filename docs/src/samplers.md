# Sampler

There's one sampler: NUTS, modelled on Stan's. It picks draws, checks for U-turns and schedules warmup the same way.
The main difference is that it uses a dense metric by default for models of up to 500 parameters.

```julia
sample(model, num_samples;
    warmup = 1000,
    chains = 4,
    δ = 0.8,            # target acceptance rate; raise it if there are divergences
    max_depth = 10,
    metric = :auto,     # :dense, :diagonal, or :auto (dense up to 500 parameters)
    ad = :auto,         # :forward, :reverse, or :auto (forward up to 20 parameters)
    seed = nothing,
)
```

Warmup tunes the step size and metric. Points where the log density or gradient isn't finite are rejected.

## Diagnostics

Print the result to see R-hat and effective sample size for each parameter. Values worth a second look (R-hat above
1.01, ESS below 400) are highlighted.

Divergences are printed while sampling but not saved, so note them at the time.

```julia
diagnostics(ch)      # the table as vectors
min_ess(ch)
thin(ch, 500)        # 500 draws per chain
```

## Simulation-based calibration

[`sbc`](@ref) simulates data from the prior, fits the model to it, and checks that the true values rank uniformly
among the draws.
