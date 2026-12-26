## ── Domains: what a parameter value is allowed to be, carried in its type ────
#
# Every number derived from a parameter is an `In{D}`, where `D` is the smallest
# domain we can *prove* it lies in. Arithmetic propagates the proof; densities
# demand it. Plain Float64/Int values are data or literals: they carry no proof,
# so densities check them by value instead.

"""Real line. `Reals()`, `Reals(n)`, `Reals(n, m)` declare unconstrained parameters."""
abstract type Reals end
"""`x > 0`. `Positive()` and `Positive(n)` declare positive parameters."""
abstract type Positive <: Reals end
"""`0 < x < 1`. `UnitInterval()` and `UnitInterval(n)` declare probabilities."""
abstract type UnitInterval <: Positive end

"""Structure of a parameter array, beyond the domain of its elements."""
abstract type Structure end
abstract type Unstructured <: Structure end
"""`Simplex(k)` declares a k-vector of positive weights summing to 1."""
abstract type Simplex <: Structure end
"""`Ordered(k)` declares a strictly increasing k-vector."""
abstract type Ordered <: Structure end
"""Lower-triangular Cholesky factor of a covariance matrix."""
abstract type CovCholesky <: Structure end
"""`CorrCholesky(d)` declares the d×d Cholesky factor of a correlation matrix."""
abstract type CorrCholesky <: CovCholesky end

"""A `Float64` proven to lie in domain `D`. Use [`value`](@ref) to drop the proof."""
struct In{D<:Reals} <: Real
    val::Float64
end

"""Array of `In{D}` with structure `S`, backed by Float64 storage."""
struct ParamArray{S<:Structure, D<:Reals, N, A<:AbstractArray{Float64,N}} <: AbstractArray{In{D},N}
    data::A
end
ParamArray{S,D}(a::A) where {S,D,N,A<:AbstractArray{Float64,N}} = ParamArray{S,D,N,A}(a)

const _Raw = Union{Float64, Int}
const _Slice = Union{Colon, AbstractRange{Int}}

"""    value(x)

Strip the domain from `x`, returning plain `Float64` data. This is the explicit escape hatch."""
@inline value(x::In) = x.val
@inline value(x::ParamArray) = x.data
@inline value(x::_Raw) = Float64(x)
@inline value(x::AbstractArray) = x

Base.size(x::ParamArray) = size(x.data)
Base.IndexStyle(::Type{<:ParamArray{S,D,N,A}}) where {S,D,N,A} = IndexStyle(A)
@noinline _size_error(f::Symbol) = throw(DimensionMismatch("`$f`: sizes do not match"))
@noinline _index_error(i::Int, n::Int) = throw(BoundsError("array of length $n", i))
# Checks pass numbers, not the array: an error path that boxes the array makes Enzyme allocate.
@inline _check(x, i::Int) = 1 <= i <= length(x) || _index_error(i, length(x))
@inline _check(x, i::Int, j::Int) = (1 <= i <= size(x, 1) || _index_error(i, size(x, 1));
                                     1 <= j <= size(x, 2) || _index_error(j, size(x, 2)))
@inline _check(x, I::Int...) = checkbounds(x, I...)
Base.@propagate_inbounds function Base.getindex(x::ParamArray{S,D}, i::Int) where {S,D}
    @boundscheck _check(x, i)
    In{D}(@inbounds x.data[i])
end
Base.@propagate_inbounds function Base.getindex(x::ParamArray{S,D,N}, I::Vararg{Int,N}) where {S,D,N}
    @boundscheck _check(x, I...)
    In{D}(@inbounds x.data[I...])
end
@inline Base.iterate(x::ParamArray, i::Int=1) = i <= length(x) ? ((@inbounds x[i]), i + 1) : nothing
@inline _store(::Type{Reals}, v::_Raw) = Float64(v)
@inline _store(::Type{D}, v::Real) where D = _need(D, v, Val(:setindex!), Val(:value))
# Buffers: only values proven to be in the element domain can be stored.
Base.@propagate_inbounds Base.setindex!(x::ParamArray{Unstructured,D}, v::Real, i::Int) where D =
    (@boundscheck(_check(x, i)); @inbounds(x.data[i] = _store(D, v)); x)
Base.@propagate_inbounds Base.setindex!(x::ParamArray{Unstructured,D,N}, v::Real, I::Vararg{Int,N}) where {D,N} =
    (@boundscheck(_check(x, I...)); @inbounds(x.data[I...] = _store(D, v)); x)
# Slices are views (no copy). A slice of a structured array is no longer structured.
@inline function Base.view(x::ParamArray{S,D,N}, I::Vararg{Union{Int,_Slice},M}) where {S,D,N,M}
    M == N || M == 1 || throw(DimensionMismatch("$M indices for a $N-dimensional array"))
    ntuple(d -> _check_slice(M == 1 ? length(x) : size(x, d), I[d]), Val(M))
    ParamArray{Unstructured,D}(@inbounds view(x.data, I...))
end
@inline _check_slice(n::Int, ::Colon) = nothing
@inline _check_slice(n::Int, i::Int) = (1 <= i <= n || _index_error(i, n); nothing)
@inline _check_slice(n::Int, r::AbstractRange{Int}) =
    (isempty(r) || (_check_slice(n, first(r)); _check_slice(n, last(r))); nothing)
@inline Base.getindex(x::ParamArray, i::_Slice) = view(x, i)
@inline Base.getindex(x::ParamArray, i::_Slice, j::Union{Int,_Slice}) = view(x, i, j)
@inline Base.getindex(x::ParamArray, i::Int, j::_Slice) = view(x, i, j)

## ── Errors ───────────────────────────────────────────────────────────────────

"""Thrown by [`Model`](@ref) when a model fails its type checks, for example a scale not known to be positive."""
struct DomainTypeError <: Exception
    msg::String
end
Base.showerror(io::IO, e::DomainTypeError) = print(io, "DomainTypeError: ", e.msg)

# `Model` looks for calls to this function in typed code, so it must not inline.
# The write keeps the compiler from deleting the call when a `try` block would swallow the error.
const _DOMAIN_ERRORS = Ref(0)
@noinline function _domain_error(::Val{F}, ::Val{A}, ::Type{Want}, ::Type{Got}) where {F,A,Want,Got}
    _DOMAIN_ERRORS[] += 1
    throw(DomainTypeError(_domain_msg(F, A, Want, Got)))
end
_domain_msg(F, A, Want, Got) =
    "`$F` needs `$A` in $(nameof(Want)), but it is only known to be in $(nameof(Got))." * _hint(Want)
_hint(::Type) = ""
_hint(::Type{Positive}) = " If it is always positive, write `pos(...)`."
_hint(::Type{UnitInterval}) = " For `1 - p` write `compl(p)`; if it is always in [0, 1], write `unit(...)`."
@noinline _value_error(f::Symbol, a::Symbol, D) =
    throw(DomainError(a, "`$f` needs `$a` in $(nameof(D))"))

_contains(::Type{Reals}, x) = !isnan(x)
_contains(::Type{Positive}, x) = x > 0
_contains(::Type{UnitInterval}, x) = 0 <= x <= 1

"""    pos(x), unit(x)

Claim that `x` is positive / in [0, 1], for facts the types cannot prove. The value is checked.
If `x` came from parameters and the claim is false, the result is `NaN`, so the sampler rejects
that point (rounding can cause this far from the posterior). For plain data it is an error."""
@inline pos(x::In) = In{Positive}(x.val > 0 ? x.val : NaN)
@inline unit(x::In) = In{UnitInterval}(0 <= x.val <= 1 ? x.val : NaN)
@inline pos(x::_Raw) = (v = value(x); v > 0 || _value_error(:pos, :x, Positive); In{Positive}(v))
@inline unit(x::_Raw) = (v = value(x); 0 <= v <= 1 || _value_error(:unit, :x, UnitInterval); In{UnitInterval}(v))

## ── Arithmetic: each result gets the smallest domain that always holds ───────

_plus(::Type{<:Reals}, ::Type{<:Reals}) = Reals
_plus(::Type{<:Positive}, ::Type{<:Positive}) = Positive
_times(::Type{<:Reals}, ::Type{<:Reals}) = Reals
_times(::Type{<:Positive}, ::Type{<:Positive}) = Positive
_times(::Type{UnitInterval}, ::Type{UnitInterval}) = UnitInterval

@inline Base.:+(a::In{D}, b::In{E}) where {D,E} = In{_plus(D,E)}(a.val + b.val)
@inline Base.:*(a::In{D}, b::In{E}) where {D,E} = In{_times(D,E)}(a.val * b.val)
@inline Base.:/(a::In{D}, b::In{E}) where {D,E} = In{_plus(D,E)}(a.val / b.val)
@inline Base.:-(a::In, b::In) = In{Reals}(a.val - b.val)
for op in (:+, :-, :*, :/)
    @eval @inline Base.$op(a::In, b::_Raw) = In{Reals}($op(a.val, b))
    @eval @inline Base.$op(a::_Raw, b::In) = In{Reals}($op(a, b.val))
end
@inline Base.:+(a::In) = a
@inline Base.:-(a::In) = In{Reals}(-a.val)
@inline Base.inv(a::In{D}) where D = In{_plus(D,D)}(inv(a.val))
@inline Base.:^(a::In{<:Positive}, b::Union{In,_Raw}) = In{Positive}(a.val ^ (b isa In ? b.val : b))
@inline Base.:^(a::In{<:Positive}, n::Int) = In{Positive}(a.val ^ n)
@inline Base.:^(a::In, n::Int) = In{Reals}(a.val ^ n)
@inline Base.literal_pow(::typeof(^), a::In, ::Val{n}) where n = a ^ n

@inline Base.exp(a::In) = In{Positive}(exp(a.val))
for f in (:abs, :abs2, :tanh, :sin, :cos, :expm1)
    @eval @inline Base.$f(a::In) = In{Reals}($f(a.val))
end
for (f, D) in ((:log, Reals), (:log1p, Positive), (:sqrt, Positive))
    @eval @inline Base.$f(a::In{<:Positive}) = In{$D}($f(a.val))
    @eval @inline Base.$f(a::In{D}) where D = _domain_error(Val($(QuoteNode(f))), Val(:x), Positive, D)
end

"""    logistic(x)  — inverse logit, `Reals → UnitInterval`"""
@inline logistic(a::In) = In{UnitInterval}(_logistic(a.val))
@inline logistic(a::_Raw) = _logistic(Float64(a))
"""    compl(p)  — `1 - p`, keeping the proof that it is a probability"""
@inline compl(p::In{UnitInterval}) = In{UnitInterval}(1.0 - p.val)
@inline compl(p::In{D}) where D = _domain_error(Val(:compl), Val(:p), UnitInterval, D)
"""    logit(p)  — `UnitInterval → Reals`"""
@inline logit(p::In{UnitInterval}) = In{Reals}(log(p.val) - log1p(-p.val))
@inline logit(p::In{D}) where D = _domain_error(Val(:logit), Val(:p), UnitInterval, D)

# max(x, c) >= x, so it keeps positivity; clamping a probability needs valid bounds.
@inline Base.max(a::In{<:Positive}, c::_Raw) = In{Positive}(max(a.val, c))
@inline Base.max(a::In, c::_Raw) = In{Reals}(max(a.val, c))
@inline Base.min(a::In, c::_Raw) = In{Reals}(min(a.val, c))
@inline Base.max(a::In{D}, b::In{E}) where {D,E} = In{_plus(D,E)}(max(a.val, b.val))
@inline Base.min(a::In{D}, b::In{E}) where {D,E} = In{_plus(D,E)}(min(a.val, b.val))
@inline function Base.clamp(a::In{UnitInterval}, lo::Float64, hi::Float64)
    0 <= lo <= hi <= 1 || _value_error(:clamp, :bounds, UnitInterval)
    In{UnitInterval}(clamp(a.val, lo, hi))
end

for op in (:<, :<=, :(==), :isless)
    @eval @inline Base.$op(a::In, b::In) = $op(a.val, b.val)
    @eval @inline Base.$op(a::In, b::_Raw) = $op(a.val, b)
    @eval @inline Base.$op(a::_Raw, b::In) = $op(a, b.val)
end
Base.zero(::Type{In{Reals}}) = In{Reals}(0.0)
Base.zero(::In) = In{Reals}(0.0)
Base.show(io::IO, x::In{D}) where D = print(io, x.val, "::", nameof(D))

Base.:*(X::AbstractMatrix{Float64}, b::ParamArray{<:Structure,<:Reals,1}) =
    ParamArray{Unstructured,Reals}(X * b.data)

"""    mul!(buffer, X, b)  — `X * b` written into a scratch buffer, without allocating"""
@inline function mul!(out::ParamArray{Unstructured,Reals,1}, X::AbstractMatrix{Float64},
                      b::ParamArray{<:Structure,<:Reals,1})
    y, v = out.data, b.data
    (size(X, 1) == length(y) && size(X, 2) == length(v)) || _size_error(:mul!)
    fill!(y, 0.0)
    @inbounds for j in axes(X, 2), i in axes(X, 1)
        y[i] += X[i, j] * v[j]
    end
    return out
end

diag_pre_multiply(s::ParamArray{<:Structure,<:Positive,1}, L::ParamArray{CorrCholesky}) =
    ParamArray{CovCholesky,Reals}(s.data .* L.data)
"""    diag_pre_multiply!(buffer, sigma, L)  — `Diagonal(sigma) * L` without allocating

`buffer` is a `Reals(d, d)` scratch array. Returns it marked as a covariance Cholesky factor."""
@inline function diag_pre_multiply!(out::ParamArray{Unstructured,Reals,2}, s::ParamArray{<:Structure,<:Positive,1},
                                    L::ParamArray{CorrCholesky})
    A, v, B = out.data, s.data, L.data
    (size(A) == size(B) && size(B, 1) == length(v)) || _size_error(:diag_pre_multiply!)
    @inbounds for j in axes(B, 2), i in axes(B, 1)
        A[i, j] = v[i] * B[i, j]
    end
    return ParamArray{CovCholesky,Reals}(A)
end
diag_pre_multiply!(::ParamArray, ::ParamArray{<:Structure,D,1}, ::ParamArray) where D =
    _domain_error(Val(:diag_pre_multiply!), Val(:sigma), Positive, D)
diag_pre_multiply(::ParamArray{<:Structure,D,1}, ::ParamArray) where D =
    _domain_error(Val(:diag_pre_multiply), Val(:sigma), Positive, D)
