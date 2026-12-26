## Sampling with DynamicHMC.jl. This file connects its NUTS to the Enzyme gradient of a model.

import DynamicHMC, LogDensityProblems
using LinearAlgebra: Diagonal, Symmetric, I

"Models with up to this many parameters use forward mode by default, larger ones reverse mode."
const FORWARD_MODE_THRESHOLD = 20

"""Pick forward or reverse mode, compile the gradient, and check that it works."""
function _make_grad(model; ad = :auto)
    dim = model.dim
    ad in (:auto, :forward, :reverse) || throw(ArgumentError("sample: ad must be :auto, :forward or :reverse, got :$ad"))
    forward = ad == :forward || (ad == :auto && dim ≤ FORWARD_MODE_THRESHOLD)
    ∇! = if forward
        seeds = ntuple(i -> (v = zeros(dim); v[i] = 1.0; v), dim)
        (g, m, q) -> ∇logp_forward!(g, m, q, seeds)
    else
        ∇logp_reverse!
    end
    println("Compiling gradient ($(forward ? "forward" : "reverse") mode, $dim parameters)")
    q = randn(dim)
    isfinite(log_prob(model, q)) || fill!(q, 0.0)
    _, ok = ∇!(zeros(dim), model, q)
    ok || error("Could not compute the gradient at a test point. See the message above.")
    return ∇!
end

"""A model and its gradient, as DynamicHMC wants to see them."""
struct Target{M,G}
    model::M
    ∇!::G
end
LogDensityProblems.capabilities(::Type{<:Target}) = LogDensityProblems.LogDensityOrder{1}()
LogDensityProblems.dimension(t::Target) = t.model.dim
LogDensityProblems.logdensity(t::Target, q) = log_prob(t.model, q)
function LogDensityProblems.logdensity_and_gradient(t::Target, q)
    g = zeros(length(q))                    # DynamicHMC keeps the gradient, so each call needs its own
    lp, ok = t.∇!(g, t.model, q)
    # DynamicHMC stops with an error if a step overflows, so reject points steep enough to cause that.
    ok && all(x -> abs(x) < 1e100, g) && return lp, g
    return -Inf, fill!(g, 0.0)
end

"""
Stan's warmup schedule as `(steps, window)` pairs. The step size is tuned throughout. After each pair
the metric is estimated from the last `window` draws and the step size search starts again.
"""
function _warmup_schedule(warmup)
    warmup == 0 && return Tuple{Int,Int}[]
    warmup < 60 && return [(warmup, 0)]     # too short to estimate a metric
    first_steps, last_steps = warmup >= 150 ? (75, 50) : (15warmup ÷ 100, 20)
    left = warmup - first_steps - last_steps
    windows, window = Int[], 25
    while left >= 3window                   # room for this window and one twice as long
        push!(windows, window)
        left -= window
        window *= 2
    end
    push!(windows, left)
    steps = copy(windows)
    steps[1] += first_steps
    return [collect(zip(steps, windows)); (last_steps, 0)]
end

"""Metric from warmup draws (parameters × draws). With few draws per parameter the covariance is shrunk towards
its diagonal, because it is noisy or singular. With enough draws it is left almost alone: strong correlations are
what a dense metric is for, and even 1% of shrinkage hides them."""
function _kinetic_energy(draws, metric)
    dim, n = size(draws)
    v = max.(vec(var(draws; dims = 2)), 1e-10)          # still positive if a chain did not move
    metric == :dense || return DynamicHMC.GaussianKineticEnergy(Diagonal(v))
    shrink = n > 2dim ? 1e-3 * 5 / (n + 5) : 5 / (n + 5)
    return DynamicHMC.GaussianKineticEnergy(Symmetric((1 - shrink) * cov(draws; dims = 2) + shrink * Diagonal(v)))
end

"""Run one chain. Returns the draws after warmup (parameters × draws) and the number of divergences."""
function _run_chain(rng, model, num_samples, warmup, ∇!; ϵ, max_depth, δ, metric)
    dim = model.dim
    target = Target(model, ∇!)
    usable(q) = isfinite(first(LogDensityProblems.logdensity_and_gradient(target, q)))

    # Start at the best of a few random points. A chain that starts where the density is extreme can get stuck.
    starts = [randn(rng, dim) for _ in 1:10]
    q = argmax(q -> (lp = log_prob(model, q); isnan(lp) ? -Inf : lp), starts)
    usable(q) || fill!(q, 0.0)
    usable(q) || error("sample: no starting point with a finite log density and gradient was found.")

    options = (; algorithm = DynamicHMC.NUTS(; max_depth), reporter = DynamicHMC.NoProgressReport())
    search(ϵ) = DynamicHMC.InitialStepsizeSearch(; initial_ϵ = ϵ)
    κ = DynamicHMC.GaussianKineticEnergy(Diagonal(ones(dim)))
    for (steps, window) in _warmup_schedule(warmup)
        tune = DynamicHMC.TuningNUTS{Nothing}(steps, DynamicHMC.DualAveraging(; δ))
        stage = DynamicHMC.mcmc_keep_warmup(rng, target, 0; initialization = (; q, κ),
                                            warmup_stages = (search(ϵ), tune), options...)
        q, ϵ = stage.final_warmup_state.Q.q, stage.final_warmup_state.ϵ
        if window > 0
            draws = last(stage.warmup).results.posterior_matrix
            κ = _kinetic_energy(view(draws, :, steps-window+1:steps), metric)
        end
    end

    # Without warmup there is no tuned step size, so search for one.
    fixed = warmup == 0 ? (initialization = (; q, κ), warmup_stages = (search(ϵ),)) :
                          (initialization = (; q, κ, ϵ), warmup_stages = ())
    result = DynamicHMC.mcmc_with_warmup(rng, target, num_samples; fixed..., options...)
    diverged(s) = DynamicHMC.Diagnostics.is_divergent(s.termination)
    return result.posterior_matrix, count(diverged, result.tree_statistics)
end

"""
    sample(model, num_samples; warmup=1000, chains=4, δ=0.8, max_depth=10, metric=:auto, ad=:auto, seed=nothing, ϵ=0.1) → Chains

Sample a model with the No-U-Turn sampler from [DynamicHMC.jl](https://github.com/tpapp/DynamicHMC.jl).

# Arguments
- `model`: A `ModelLogDensity`, usually from [`Model`](@ref).
- `num_samples`: Number of draws per chain after warmup.
- `warmup`: Number of warmup steps per chain, used to tune the step size and, from 60 steps, the metric.
  Either 0 or at least 20.
- `chains`: Number of chains. They run in parallel if Julia has at least `chains + 1` threads.
- `δ`: Target acceptance rate.
- `max_depth`: Maximum tree depth.
- `metric`: `:dense`, `:diagonal`, or `:auto` (dense up to 500 parameters).
- `ad`: `:forward`, `:reverse`, or `:auto` (forward up to $FORWARD_MODE_THRESHOLD parameters).
- `seed`: Seed for reproducible draws.
- `ϵ`: Where the search for the initial step size starts.
"""
function sample(model, num_samples; ϵ = 0.1, max_depth = 10, warmup = 1000, ad = :auto, chains = 4,
                seed = nothing, δ = 0.8, metric = :auto)
    num_samples > 0 || throw(ArgumentError("sample: num_samples must be > 0, got $num_samples"))
    warmup == 0 || warmup >= 20 || throw(ArgumentError("sample: warmup must be 0 or at least 20, got $warmup"))
    chains > 0 || throw(ArgumentError("sample: chains must be > 0, got $chains"))
    metric in (:auto, :dense, :diagonal) || throw(ArgumentError("sample: metric must be :auto, :dense or :diagonal, got :$metric"))
    metric == :auto && (metric = model.dim ≤ 500 ? :dense : :diagonal)

    ∇! = _make_grad(model; ad)
    rng = seed === nothing ? Xoshiro() : Xoshiro(seed)
    seeds = [rand(rng, UInt64) for _ in 1:chains]
    models = [_fork(model) for _ in 1:chains]      # each chain needs its own buffers
    run(c) = _run_chain(Xoshiro(seeds[c]), models[c], num_samples, warmup, ∇!; ϵ, max_depth, δ, metric)

    println("Sampling $chains chain(s): $warmup warmup steps, $num_samples draws, $metric metric")
    results = if Threads.nthreads() > chains
        fetch.([Threads.@spawn run(c) for c in 1:chains])
    else
        chains > 1 && @warn "Running chains one after another. Start Julia with -t$(chains + 1) to run them in parallel."
        [run(c) for c in 1:chains]
    end

    divergences = sum(last, results)
    println("Done: $divergences divergent transition(s) in $(chains * num_samples) draws\n")
    result = Chains([first(r) for r in results], model.constrain)
    show(stdout, MIME"text/plain"(), result)
    println()
    return result
end
