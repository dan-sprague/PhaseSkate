## ── Native models: a Julia function plus parameter specs ─────────────────────

"""
    ParamSpec{V}

Describes one parameter whose value has type `V`. A new kind of parameter implements

- `nfree(spec)::Int` — number of unconstrained coordinates
- `buffer(spec)` — reusable Float64 array for the value, or `nothing` (the default)
- `read_param(spec, q, o, buf)::Tuple{V, Float64}` — value and log-Jacobian from `q[o:o+nfree-1]`

There is a single `read_param` for both sampling and output, so they cannot disagree.
`Model` checks that it returns the declared `V`.
"""
abstract type ParamSpec{V} end
buffer(::ParamSpec) = nothing

"""Float64 array whose elements are `transform(c, v[i])`, computed on access."""
struct Transformed{C<:Constraint, N, V<:AbstractArray{Float64,N}} <: AbstractArray{Float64,N}
    c::C
    v::V
end
Base.size(x::Transformed) = size(x.v)
Base.IndexStyle(::Type{<:Transformed{C,N,V}}) where {C,N,V} = IndexStyle(V)
Base.@propagate_inbounds Base.getindex(x::Transformed, i::Int) = transform(x.c, x.v[i])
Base.@propagate_inbounds Base.getindex(x::Transformed{C,N}, I::Vararg{Int,N}) where {C,N} = transform(x.c, x.v[I...])

"""`dims`-shaped window into the unconstrained vector, starting after `offset`."""
struct Block{N} <: AbstractArray{Float64,N}
    q::Vector{Float64}
    offset::Int
    dims::NTuple{N,Int}
end
Base.size(x::Block) = x.dims
Base.IndexStyle(::Type{<:Block}) = IndexLinear()
Base.@propagate_inbounds function Base.getindex(x::Block, i::Int)
    @boundscheck _check(x, i)
    @inbounds x.q[x.offset + i]
end

struct ScalarSpec{D, C<:Constraint} <: ParamSpec{In{D}}
    c::C
end
struct ArraySpec{D, C<:Constraint, N} <: ParamSpec{ParamArray{Unstructured,D,N}}
    c::C
    dims::NTuple{N,Int}
end
struct SimplexSpec <: ParamSpec{ParamArray{Simplex,UnitInterval,1}}
    k::Int
end
struct OrderedSpec <: ParamSpec{ParamArray{Ordered,Reals,1}}
    k::Int
end
struct CorrCholeskySpec <: ParamSpec{ParamArray{CorrCholesky,Reals,2}}
    d::Int
end

_size(n::Int, min=1) = n >= min ? n : throw(ArgumentError("parameter size must be ≥ $min, got $n"))
_spec(D, c::C) where C = ScalarSpec{D,C}(c)
_spec(D, c::C, dims::Vararg{Int,N}) where {C,N} = ArraySpec{D,C,N}(c, map(_size, dims))

Reals(dims::Int...) = _spec(Reals, IdentityConstraint(), dims...)
Positive(dims::Int...) = _spec(Positive, LowerBounded(0.0), dims...)
UnitInterval(dims::Int...) = _spec(UnitInterval, Bounded(0.0, 1.0), dims...)
Simplex(k::Int) = SimplexSpec(_size(k, 2))
Ordered(k::Int) = OrderedSpec(_size(k))
CorrCholesky(d::Int) = CorrCholeskySpec(_size(d, 2))

_domain_between(lo, hi) = lo >= 0 ? (hi <= 1 ? UnitInterval : Positive) : Reals
"""    Above(lo, dims...)  — parameters with `x > lo`"""
Above(lo::Real, dims::Int...) = _spec(_domain_between(lo, Inf), LowerBounded(Float64(lo)), dims...)
"""    Below(hi, dims...)  — parameters with `x < hi`"""
Below(hi::Real, dims::Int...) = _spec(Reals, UpperBounded(Float64(hi)), dims...)
"""    Between(lo, hi, dims...)  — parameters with `lo < x < hi`"""
Between(lo::Real, hi::Real, dims::Int...) =
    _spec(_domain_between(lo, hi), Bounded(Float64(lo), Float64(hi)), dims...)

nfree(::ScalarSpec) = 1
nfree(s::ArraySpec) = prod(s.dims)
nfree(s::SimplexSpec) = s.k - 1
nfree(s::OrderedSpec) = s.k
nfree(s::CorrCholeskySpec) = s.d * (s.d - 1) ÷ 2

buffer(s::SimplexSpec) = zeros(s.k)
buffer(s::OrderedSpec) = zeros(s.k)
buffer(s::CorrCholeskySpec) = zeros(s.d, s.d)

@inline read_param(s::ScalarSpec{D}, q, o, _) where D =
    (In{D}(transform(s.c, q[o])), log_abs_det_jacobian(s.c, q[o]))
@inline _block(q, o, dims) = Block(q, o - 1, dims)
@inline read_param(s::ArraySpec{D,IdentityConstraint}, q, o, _) where D =
    (ParamArray{Unstructured,D}(_block(q, o, s.dims)), 0.0)
@inline function read_param(s::ArraySpec{D}, q, o, _) where D
    lj = 0.0
    for i in o:o+nfree(s)-1
        lj += log_abs_det_jacobian(s.c, q[i])
    end
    (ParamArray{Unstructured,D}(Transformed(s.c, _block(q, o, s.dims))), lj)
end
@inline function read_param(s::SimplexSpec, q, o, x)
    lj = simplex_transform!(x, _block(q, o, (s.k - 1,)))
    (ParamArray{Simplex,UnitInterval}(x), lj)
end
@inline function read_param(s::OrderedSpec, q, o, x)
    lj = ordered_transform!(x, _block(q, o, (s.k,)))
    (ParamArray{Ordered,Reals}(x), lj)
end
@inline function read_param(s::CorrCholeskySpec, q, o, L)
    lj = corr_cholesky_transform!(L, _block(q, o, (nfree(s),)), s.d)
    (ParamArray{CorrCholesky,Reals}(L), lj)
end

@inline _read_all(::Tuple{}, ::Tuple{}, q, o, lj) = ((), lj)
@inline function _read_all(specs::Tuple, bufs::Tuple, q, o, lj)
    s = first(specs)
    v, l = read_param(s, q, o, first(bufs))
    rest, total = _read_all(Base.tail(specs), Base.tail(bufs), q, o + nfree(s), lj + l)
    ((v, rest...), total)
end

# Scratch arrays are declared with the same words as parameters.
_scratch(s::ArraySpec{D}) where D = ParamArray{Unstructured,D}(zeros(s.dims))
_scratch(s) = throw(DomainTypeError("scratch must be declared as an array, e.g. Reals(n) or Positive(n, m); got $(typeof(s))"))

"""The model itself, with nothing mutable in it."""
struct Program{F, N, S<:Tuple, D}
    f::F
    specs::S
    data::D
end
# Held in a Ref so that each call passes a pointer; a bare tuple would be boxed every time.
_new_work(specs::Tuple, scratch::NamedTuple) = Ref((map(buffer, specs), map(_scratch, scratch)))
@inline function _evaluate(m::Program{F,N}, q, work) where {F,N}
    bufs, scratch = work[]
    vals, lj = _read_all(m.specs, bufs, q, 1, 0.0)
    θ = NamedTuple{N}(vals)
    lp = isempty(scratch) ? (@inline m.f(θ, m.data)) : (@inline m.f(θ, m.data, scratch))
    return _logdensity(lp) + lj
end

"""Program plus its buffers (`work`) and their derivatives (`shadows`, one per forward seed).
Buffers are overwritten by every evaluation, so concurrent use needs `_fork`."""
struct LogJoint{P<:Program, SC<:NamedTuple, W, K} <: Function
    program::P
    scratch::SC
    work::W
    shadows::NTuple{K,W}
end
function LogJoint(p::Program, scratch::NamedTuple, nshadow::Int)
    LogJoint(p, scratch, _new_work(p.specs, scratch), ntuple(_ -> _new_work(p.specs, scratch), nshadow))
end
@inline (m::LogJoint)(q::Vector{Float64}) = _evaluate(m.program, q, m.work)

"""Copy of a model with its own buffers. `sample` gives one to each chain."""
_fork(m::ModelLogDensity) = m
_fork(m::ModelLogDensity{<:LogJoint}) = _fork(m, length(m.ℓ.shadows))
_fork(m::ModelLogDensity{<:LogJoint}, n::Int) =
    ModelLogDensity(m.dim, LogJoint(m.ℓ.program, m.ℓ.scratch, n), m.constrain)

_clear!(::Nothing) = nothing
_clear!(x::Array{Float64}) = (fill!(x, 0.0); nothing)
_clear!(x::ParamArray) = _clear!(x.data)
_clear!(x::Base.RefValue) = _clear!(x[])
# Unrolled: looping or recursing over a mixed tuple allocates.
@generated _clear!(x::Union{Tuple,NamedTuple}) =
    Expr(:block, (:(_clear!(getfield(x, $i))) for i in 1:fieldcount(x))..., nothing)

_has_buffers(::Type{Base.RefValue{T}}) where T = _has_buffers(T)
_has_buffers(::Type{Nothing}) = false
_has_buffers(::Type{T}) where {T<:Union{Tuple,NamedTuple}} = any(_has_buffers, fieldtypes(T))
_has_buffers(::Type) = true
# Decided at compile time, so that the call to Enzyme is type-stable.
@generated _needs_shadow(::Type{W}) where W = _has_buffers(W)

function ∇logp_reverse!(g::Vector{Float64}, m::ModelLogDensity{<:LogJoint{P,SC,W}}, q::Vector{Float64}) where {P,SC,W}
    ℓ = m.ℓ
    fill!(g, 0.0)
    shadow = first(ℓ.shadows)
    _clear!(shadow)
    work = _needs_shadow(W) ? Enzyme.Duplicated(ℓ.work, shadow) : Enzyme.Const(ℓ.work)
    _, lp = Enzyme.autodiff(Enzyme.ReverseWithPrimal, Enzyme.Const(_evaluate), Enzyme.Active,
                            Enzyme.Const(ℓ.program), Enzyme.Duplicated(q, g), work)
    return _accept(g, lp)
end

function ∇logp_forward!(g::Vector{Float64}, m::ModelLogDensity{<:LogJoint{P,SC,W,K}}, q::Vector{Float64},
                        seeds::NTuple{N,Vector{Float64}}) where {P,SC,W,K,N}
    K == N || return ∇logp_forward!(g, _fork(m, N), q, seeds)
    ℓ = m.ℓ
    foreach(_clear!, ℓ.shadows)
    work = _needs_shadow(W) ? Enzyme.BatchDuplicated(ℓ.work, ℓ.shadows) : Enzyme.Const(ℓ.work)
    ds, lp = Enzyme.autodiff(Enzyme.ForwardWithPrimal, Enzyme.Const(_evaluate),
                             Enzyme.Const(ℓ.program), Enzyme.BatchDuplicated(q, seeds), work)
    @inbounds for i in 1:N
        g[i] = ds[i]
    end
    return _accept(g, lp)
end

# A non-finite density or gradient is a rejected point. Errors are not caught: they are bugs.
function _accept(g, lp)
    isfinite(lp) && all(isfinite, g) && return lp, true
    fill!(g, 0.0)
    return -Inf, false
end

@inline _logdensity(lp::Float64) = lp
@noinline _logdensity(::T) where T = throw(DomainTypeError(
    "the model must return a Float64 log-density, got $T. Accumulate `_lpdf` terms; " *
    "wrap a parameter-derived term in `value(...)` if you really mean to add it."))

struct Constrain{N, S<:Tuple} <: Function
    specs::S
end
(c::Constrain{N})(q::AbstractVector{Float64}) where N =
    NamedTuple{N}(map(_plain, first(_read_all(c.specs, map(buffer, c.specs), Vector{Float64}(q), 1, 0.0))))
_plain(x::In) = x.val
_plain(x::ParamArray) = collect(x.data)

"""
    Model(f, params::NamedTuple, data=(;); scratch=(;)) → ModelLogDensity

Build a model from a plain function `f(params, data)::Float64` returning the log joint density.

```julia
function schools((; mu, tau, z), (; y, sigma))
    lp = normal_lpdf(mu, 0.0, 5.0) + cauchy_lpdf(tau, 0.0, 5.0)
    for j in eachindex(y)
        lp += normal_lpdf(z[j], 0.0, 1.0)
        lp += normal_lpdf(y[j], mu + tau * z[j], sigma[j])
    end
    return lp
end
m = Model(schools, (mu = Reals(), tau = Positive(), z = Reals(8)), (; y, sigma))
```

Before returning, `Model` checks that data types are concrete, that every spec honours the
[`ParamSpec`](@ref) contract, and that the typed code of `f` has no domain errors and no
dynamic dispatch, including in branches and loops that do not run. Jacobians are automatic.

If the model needs working arrays, declare them in `scratch` with the same words, for example
`scratch = (eta = Reals(n),)`, and take them as a third argument: `f(params, data, scratch)`.
They are allocated once per chain. Fill them before reading: they keep old values between calls.
"""
function Model(f::F, params::NamedTuple{N}, data=(;); scratch::NamedTuple=(;)) where {F,N}
    isempty(params) && throw(ArgumentError("Model needs at least one parameter"))
    for (name, s) in pairs(params)
        s isa ParamSpec || throw(DomainTypeError(
            "parameter `$name` must be a ParamSpec such as Reals() or Positive(), got $(typeof(s))"))
        _check_spec(name, s)
    end
    _check_concrete("data", typeof(data))
    specs = values(params)
    dim = sum(nfree, specs)
    program = Program{F,N,typeof(specs),typeof(data)}(f, specs, data)
    ℓ = LogJoint(program, scratch, dim <= FORWARD_MODE_THRESHOLD ? dim : 1)
    _audit(ℓ, dim)
    return ModelLogDensity(dim, ℓ, Constrain{N,typeof(specs)}(specs))
end

function _check_spec(name, s::ParamSpec{V}) where V
    got = Base.promote_op(read_param, typeof(s), Vector{Float64}, Int, typeof(buffer(s)))
    ok = got !== Union{} && isconcretetype(got) && got <: Tuple{V,Float64}
    ok || throw(DomainTypeError(
        "parameter `$name`: read_param(::$(typeof(s)), q, o, buf) must return Tuple{$V, Float64}, inferred $got"))
end

function _check_concrete(path, T)
    isconcretetype(T) || throw(DomainTypeError("`$path` has abstract type $T; model data must be concretely typed"))
    if T <: AbstractArray
        isconcretetype(eltype(T)) || throw(DomainTypeError("`$path` has abstract element type $(eltype(T))"))
    elseif isstructtype(T) && !(T <: Union{AbstractString,Symbol,Function})
        for (n, FT) in zip(fieldnames(T), fieldtypes(T))
            _check_concrete("$path.$n", FT)
        end
    end
end

## ── Static audit of the typed code ───────────────────────────────────────────

function _audit(ℓ, dim)
    issues = String[]
    _audit_code!(issues, Set{Any}(), Tuple{typeof(ℓ), Vector{Float64}})
    if !isempty(issues)
        throw(DomainTypeError(join(unique(issues), "\n  ")))
    end
    R = Base.promote_op(ℓ, Vector{Float64})
    if R !== Float64
        ℓ(zeros(dim))      # raises the underlying error, e.g. a misspelled field
        throw(DomainTypeError("the log joint must infer to Float64, inferred $R"))
    end
    ℓ(zeros(dim))          # surfaces invalid data values now rather than while sampling
    return nothing
end

_unwrap_type(T) = T isa Core.Const ? typeof(T.val) : T
_trusted(m::Module) = Base.moduleroot(m) in (Base, Core, parentmodule(dot))

# Builtins that call another function. If one is left after optimization, that call was not resolved.
const _DISPATCHING_BUILTINS = (:_apply_iterate, :invokelatest, :_call_latest, :invoke_in_world, :_call_in_world, :_call_in_world_total)
_holds_abstract(@nospecialize(T)) = T isa DataType && T <: AbstractArray && !isconcretetype(eltype(T))

function _audit_code!(issues, seen, sig)
    sig in seen && return
    push!(seen, sig)
    for (ci, _) in Base.code_typed_by_type(sig)
        ci isa Core.CodeInfo || continue
        for st in ci.code
            ex = st isa Expr && st.head === :(=) ? st.args[2] : st
            ex isa Expr || continue
            if ex.head === :invoke
                target = ex.args[1]
                mi = target isa Core.MethodInstance ? target : target.def
                mi isa Core.MethodInstance || (mi = mi.def)
                meth = mi.def
                meth isa Method || continue
                if meth.name === :_domain_error
                    P = Base.unwrap_unionall(mi.specTypes).parameters
                    push!(issues, _domain_msg(P[2].parameters[1], P[3].parameters[1],
                                              P[4].parameters[1], P[5].parameters[1]))
                elseif meth.name === :_logdensity
                    T = Base.unwrap_unionall(mi.specTypes).parameters[2]
                    push!(issues, "the model must return a Float64 log-density, got $T. " *
                                  "Wrap a parameter-derived term in `value(...)` to add it deliberately.")
                elseif !_trusted(meth.module)
                    _audit_code!(issues, seen, mi.specTypes)
                elseif any(_holds_abstract, Base.unwrap_unionall(mi.specTypes).parameters)
                    push!(issues, "dynamic dispatch in the model: `$(meth.name)` is called on an array with abstract element type")
                end
            elseif ex.head === :call
                fn = ex.args[1]
                fn isa GlobalRef && (fn = getglobal(fn.mod, fn.name))
                fn isa QuoteNode && (fn = fn.value)
                fn isa Union{Core.Builtin, Core.IntrinsicFunction} && !(nameof(fn) in _DISPATCHING_BUILTINS) && continue
                name = nameof(fn isa Function ? fn : identity) === :_apply_iterate ? "a function with splatted arguments (`f(xs...)`)" :
                       fn isa Function || fn isa Type ? "`$fn`" : "a function that is not known by type (a recursive closure?)"
                push!(issues, "dynamic dispatch in the model: call to $name could not be resolved from types")
            end
        end
    end
end
