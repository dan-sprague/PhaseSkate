## ── Domain signatures for the densities ──────────────────────────────────────
#
# Each entry states the domain of every argument. For each function we generate the
# methods in which at least one argument comes from a parameter; they check domains
# and forward plain Float64s to the implementation in lpdfs.jl.

"""Marks an argument that must be observed data, never a parameter (counts, categories)."""
abstract type Observed end

@inline _need(::Type{D}, x::In{<:D}, f, a) where {D<:Reals} = x.val
@inline _need(::Type{D}, ::In{E}, f, a) where {D,E} = _domain_error(f, a, D, E)
@inline function _need(::Type{D}, x::_Raw, ::Val{F}, ::Val{A}) where {D<:Reals,F,A}
    _contains(D, x) || _value_error(F, A, D)
    Float64(x)
end
@inline _need(::Type{Observed}, x::_Raw, f, a) = x

@inline _need(::Type{D}, x::ParamArray{S,<:D}, f, a) where {D<:Reals,S} = x.data
@inline _need(::Type{D}, ::ParamArray{S,E}, f, a) where {D<:Reals,S,E} = _domain_error(f, a, D, E)
@inline _need(::Type{T}, x::ParamArray{<:T}, f, a) where {T<:Structure} = x.data
@inline _need(::Type{T}, ::ParamArray{S}, f, a) where {T<:Structure,S} = _domain_error(f, a, T, S)
@inline _need(::Type{T}, x::AbstractArray{<:_Raw}, f, a) where {T} = x
@inline function _need(::Type{D}, x::AbstractArray{<:_Raw}, ::Val{F}, ::Val{A}) where {D<:Positive,F,A}
    for v in x
        _contains(D, v) || _value_error(F, A, D)
    end
    x
end

# When every argument is a plain number nothing is known about where it came from, so only values
# that can never be right are errors. Zero and NaN are not: `exp` can underflow in a hand-written model.
@inline _impossible(::Type, x) = false
@inline _impossible(::Type{Positive}, x) = x < 0
@inline _impossible(::Type{UnitInterval}, x) = x < 0 || x > 1
@inline function _check_plain(::Type{D}, x, ::Val{F}, ::Val{A}) where {D,F,A}
    for v in x
        _impossible(D, v) && _value_error(F, A, D)
    end
end

const _PVec = ParamArray{<:Structure,<:Reals,1}
const _PMat = ParamArray{<:Structure,<:Reals,2}
const _DVec = AbstractVector{Float64}
const _DMat = AbstractMatrix{Float64}
# slot kinds => (types from parameters, types from data)
const _SCALAR = ((In,), (_Raw,))
const _VECTOR = ((_PVec,), (_DVec,))
const _EITHER = ((In, _PVec), (_Raw, _DVec))
const _MATRIX = ((_PMat,), (_DMat,))

const _SIGNATURES = [
    (:normal_lpdf,            [(:x,Reals), (:μ,Reals), (:σ,Positive)]),
    (:cauchy_lpdf,            [(:x,Reals), (:μ,Reals), (:γ,Positive)]),
    (:laplace_lpdf,           [(:x,Reals), (:μ,Reals), (:b,Positive)]),
    (:logistic_lpdf,          [(:x,Reals), (:μ,Reals), (:s,Positive)]),
    (:student_t_lpdf,         [(:x,Reals), (:ν,Positive), (:μ,Reals), (:σ,Positive)]),
    (:exponential_lpdf,       [(:x,Positive), (:mean,Positive)]),
    (:gamma_lpdf,             [(:x,Positive), (:α,Positive), (:β,Positive)]),
    (:lognormal_lpdf,         [(:x,Positive), (:μ,Reals), (:σ,Positive)]),
    (:beta_lpdf,              [(:x,UnitInterval), (:α,Positive), (:β,Positive)]),
    (:weibull_lpdf,           [(:x,Positive), (:α,Positive), (:σ,Positive)]),
    (:weibull_lccdf,          [(:x,Positive), (:α,Positive), (:σ,Positive)]),
    (:weibull_logsigma_lpdf,  [(:x,Positive), (:α,Positive), (:log_σ,Reals)]),
    (:weibull_logsigma_lccdf, [(:x,Positive), (:α,Positive), (:log_σ,Reals)]),
    (:poisson_lpdf,           [(:y,Observed), (:λ,Positive)]),
    (:neg_binomial_2_lpdf,    [(:y,Observed), (:μ,Positive), (:ϕ,Positive)]),
    (:bernoulli_logit_lpdf,   [(:y,Observed), (:α,Reals)]),
    (:binomial_lpdf,          [(:y,Observed), (:n,Observed), (:p,UnitInterval)]),
    (:binomial_logit_lpdf,    [(:y,Observed), (:n,Observed), (:α,Reals)]),
    (:beta_binomial_lpdf,     [(:y,Observed), (:n,Observed), (:α,Positive), (:β,Positive)]),
    (:multi_normal_diag_lpdf, [(:x,Reals,_VECTOR), (:μ,Reals,_EITHER), (:σ,Positive,_EITHER)]),
    (:multi_normal_cholesky_lpdf, [(:x,Reals,_VECTOR), (:μ,Reals,_EITHER), (:L,CovCholesky,_MATRIX)]),
    (:dirichlet_lpdf,         [(:x,Simplex,_VECTOR), (:α,Positive,_EITHER)]),
    (:lkj_corr_cholesky_lpdf, [(:L,CorrCholesky,_MATRIX), (:η,Positive)]),
    (:categorical_logit_lpdf, [(:y,Observed), (:α,Reals,_VECTOR)]),
]

for (f, sig) in _SIGNATURES
    names = [s[1] for s in sig]
    kinds = [length(s) == 3 ? s[3] : _SCALAR for s in sig]
    choices = [vcat([(T, true) for T in k[1]], [(T, false) for T in k[2]]) for k in kinds]
    for combo in Iterators.product(choices...)
        # σ::Vector with scalar μ has no implementation
        f === :multi_normal_diag_lpdf && !(combo[2][1] <: AbstractArray) &&
            combo[3][1] <: AbstractArray && continue
        args = [:($n::$(c[1])) for (n, c) in zip(names, combo)]
        if !any(last, combo)
            # The first argument is the outcome (outside the support is -Inf, not an error).
            f === :lkj_corr_cholesky_lpdf && continue
            checked = [(n, s[2]) for (n, s) in zip(names[2:end], sig[2:end]) if s[2] <: Positive]
            isempty(checked) && continue
            checks = [:(_check_plain($d, $n, Val($(QuoteNode(f))), Val($(QuoteNode(n))))) for (n, d) in checked]
            # Wider than the method being defined, so `invoke` reaches the one in lpdfs.jl.
            wide = [c[1] <: AbstractVector ? AbstractVector{<:AbstractFloat} : c[1] <: AbstractMatrix ? AbstractMatrix{<:AbstractFloat} : Real for c in combo]
            @eval @inline function $f($(args...))
                $(checks...)
                @inline invoke($f, Tuple{$(wide...)}, $(names...))
            end
            continue
        end
        vals = [:(_need($(s[2]), $n, Val($(QuoteNode(f))), Val($(QuoteNode(n))))) for (n, s) in zip(names, sig)]
        # Inlined at the call: Enzyme heap-allocates a tape for calls that are not.
        @eval @inline $f($(args...)) = @inline $f($(vals...))
    end
end

@inline _need(::Type{Observed}, ::In{E}, f, a) where E = _domain_error(f, a, Observed, E)

# The forward solve needs a work vector. Without one, `multi_normal_cholesky_lpdf` allocates it.
for M in (:Real, :AbstractVector)      # one method each: a Union would be ambiguous
    @eval @inline function multi_normal_cholesky_lpdf(x::AbstractVector, μ::$M, L::AbstractMatrix,
                                                work::ParamArray{Unstructured,Reals,1})
        f = Val(:multi_normal_cholesky_lpdf)
        n = length(x)
        (length(work) >= n && size(L, 1) == n == size(L, 2) && (μ isa Real || length(μ) == n)) ||
            _size_error(:multi_normal_cholesky_lpdf)
        @inline multi_normal_cholesky_lpdf(_need(Reals, x, f, Val(:x)), _need(Reals, μ, f, Val(:μ)),
                                   _need(CovCholesky, L, f, Val(:L)), work.data)
    end
end

@inline log_sum_exp(x::ParamArray) = In{Reals}(@inline log_sum_exp(x.data))
@inline correlated_topic_lpdf(x, eta::ParamArray, log_phi::ParamArray, lse_phi::ParamArray) =
    @inline correlated_topic_lpdf(x, eta.data, log_phi.data, lse_phi.data)

@inline function uniform_lpdf(x::In, lo::_Raw, hi::_Raw)
    lo < hi || throw(ArgumentError("uniform_lpdf: lo must be < hi"))
    lo <= x.val <= hi ? -log(hi - lo) : -Inf
end

# Mixture weights must be a simplex; the result is a log-density, so plain Float64.
# `f` is inlined on purpose: a closure over both data and parameters that survives to
# LLVM is something Enzyme's static activity analysis rejects.
@inline function log_mix(f::F, w::ParamArray{Simplex}) where F
    acc = log(w.data[1]) + @inline(f(1))
    for j in 2:length(w)
        lp = log(w.data[j]) + @inline(f(j))
        acc = acc > lp ? acc + log1p(exp(lp - acc)) : lp + log1p(exp(acc - lp))
    end
    return acc
end
@inline log_mix(f, ::ParamArray{S}) where S = _domain_error(Val(:log_mix), Val(:weights), Simplex, S)
