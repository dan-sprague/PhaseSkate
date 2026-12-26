## Sampling with AdvancedHMC.jl. This file connects its NUTS to the Enzyme gradient of a model.

import AdvancedHMC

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

"""Run one chain. Returns the draws after warmup (parameters × draws) and the number of divergences."""
function _run_chain(rng, model, num_samples, warmup, ∇!; ϵ, max_depth, δ, metric)
    dim = model.dim
    g = zeros(dim)
    logp(q) = log_prob(model, q)
    function logp_and_grad(q)
        lp, ok = ∇!(g, model, q)
        return (ok ? lp : -Inf), copy(g)        # AdvancedHMC keeps the gradient, so it needs its own copy
    end

    # Start at the best of a few random points. A chain that starts where the density is extreme can get stuck.
    starts = [randn(rng, dim) for _ in 1:10]
    q = argmax(q -> (lp = logp(q); isnan(lp) ? -Inf : lp), starts)
    isfinite(logp_and_grad(q)[1]) || fill!(q, 0.0)

    M = metric == :dense ? AdvancedHMC.DenseEuclideanMetric(dim) : AdvancedHMC.DiagEuclideanMetric(dim)
    hamiltonian = AdvancedHMC.Hamiltonian(M, logp, logp_and_grad)
    ϵ₀ = AdvancedHMC.find_good_stepsize(rng, hamiltonian, q; initial_step_size = ϵ)
    integrator = AdvancedHMC.Leapfrog(ϵ₀)
    kernel = AdvancedHMC.HMCKernel(AdvancedHMC.Trajectory{AdvancedHMC.MultinomialTS}(
        integrator, AdvancedHMC.GeneralisedNoUTurn(; max_depth)))

    # Stan's warmup schedule, shrunk in proportion when warmup is short
    init_buffer, term_buffer, window_size =
        warmup >= 150 ? (75, 50, 25) : max.(1, (15warmup ÷ 100, 10warmup ÷ 100, 10warmup ÷ 100))
    adaptor = AdvancedHMC.StanHMCAdaptor(
        AdvancedHMC.MassMatrixAdaptor(M), AdvancedHMC.StepSizeAdaptor(δ, integrator);
        init_buffer, term_buffer, window_size)

    draws, stats = AdvancedHMC.sample(rng, hamiltonian, kernel, q, warmup + num_samples, adaptor, warmup;
        drop_warmup = true, progress = false, verbose = false)
    return reduce(hcat, draws), count(s -> s.numerical_error, stats)
end

"""
    sample(model, num_samples; warmup=1000, chains=4, δ=0.8, max_depth=10, metric=:auto, ad=:auto, seed=nothing, ϵ=0.1) → Chains

Sample a model with the No-U-Turn sampler from [AdvancedHMC.jl](https://github.com/TuringLang/AdvancedHMC.jl).

# Arguments
- `model`: A `ModelLogDensity`, usually from [`Model`](@ref).
- `num_samples`: Number of draws per chain after warmup.
- `warmup`: Number of warmup steps per chain, used to tune the step size and metric.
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
    warmup >= 0 || throw(ArgumentError("sample: warmup must be >= 0, got $warmup"))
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
