# =========================================================================
# A HOST-SIDE CHECK OF TWO GPU KERNEL RULES (see docs/src/gpu_roadmap.md, "Rules for kernel bodies"), without CUDA or
# any other package (Julia's own reflection), for the tests of this package and of physics packages:
#
# - a run-time index into a fixed-size vector (an `SVector`, a tuple) that is part of the kernel arguments: on a GPU the
#   compiler then copies all arguments of the kernel to local memory;
# - a call the Julia compiler did not inline (a closure without `@inline`, a large function): if it gets anything that
#   lives in the arguments it gets a pointer into them, with the same copy.
#
# A recording backend of the tests (`record_launch!`) runs a computation on the Polyester backend and records every
# kernel body with the types of its arguments as a kernel sees them (`kernel_view`; a launch over (particle, block) pairs
# is the linear launch of `_pairs_linear_body!`). `kernel_ir_findings` looks at the optimised Julia IR of every recorded kernel (`code_typed`,
# the inlining is the one the GPU compiler starts from) and returns what it finds, with the source line. Arrays are
# read through pointers and are fine; a static vector built in the kernel is not an argument (a run-time index into it
# costs a small local array, not the copy of all arguments, and is not reported).
#
# The GPU compiler's own inlining (LLVM) can differ, so this is a guard against the patterns, not a measurement: the
# registers and the local memory of the CUDA kernels need the compiler probe (see the roadmap).
# =========================================================================

"""
    HyperCloudCore.record_launch!(launches::Vector, body, args::Tuple)

Records the kernel body of a launch with the types of its arguments as a kernel sees them (`kernel_view`), once per
instance, into `launches`, for `HyperCloudCore.kernel_ir_findings`. A test defines the backend
that calls it (a method of `foreach_particle` here would be a fourth one, and the calls of `foreach_particle` on the
abstract backend would no longer be inferred: they allocate):

```julia
struct RecordingBackend <: HyperCloudCore.ExecutionBackend
    launches::Vector{Any}
end
HyperCloudCore.foreach_particle(body::F, b::RecordingBackend, N::Int, args::Tuple) where {F} =
    (HyperCloudCore.record_launch!(b.launches, body, args); foreach_particle(body, PolyesterBackend(), N, args))
```
Not exported (a development tool).
"""
function record_launch!(launches::Vector, body, args::Tuple)
    key = (body, Tuple{Int, map(typeof, kernel_view(args))...})
    any(==(key), launches) || push!(launches, key)
    return launches
end

# The wrapped body is recorded by type. Only singleton types have an instance available from that type.
_kernel_type_name(T) = string(nameof(Base.issingletontype(T) ? T.instance : T))

"The name of the kernel body of a recorded launch (the body of a pairs launch, of a listed launch, the launch's own)."
function kernel_label(body, types::Type)
    name = string(nameof(body))
    p = types.parameters
    if body === _pairs_linear_body! && length(p) >= 3
        inner = p[3]                                                  # (q, N, body, args)
        name = _kernel_type_name(inner)
        name in ("_block_pairs_body!", "_listed_pairs_body!") && (name *= ">" * _kernel_type_name(p[4].parameters[end - 1]))
    elseif body === _listed_body! && length(p) >= 3
        name *= ">" * _kernel_type_name(p[3])                         # (k, indices, body, args)
    end
    return name
end

_isgetfield(f) = f isa GlobalRef && f.name === :getfield                       # (Core.getfield, from any module)
# Where an SSA value comes from: an argument of the kernel through field accesses with constant positions, also through
# the tuples and structs the kernel builds from such values (`BlockOf(eq, b)`, the mapped argument tuple of a block
# launch) (`true`), or anything else (`false`)
function _from_argument(ci, x, depth = 0)
    code = ci.code
    depth > 64 && return false
    x isa Core.Argument && return x.n >= 2
    x isa Core.SSAValue || return false
    st = code[x.id]
    st isa Core.PiNode && return _from_argument(ci, st.val, depth + 1)
    Meta.isexpr(st, :call) && length(st.args) >= 3 && _isgetfield(st.args[1]) || return false
    idx = st.args[3]
    (idx isa Core.SSAValue || idx isa Core.Argument) && return false             # (itself a run-time access)
    base = st.args[2]
    # a field of a tuple or struct built in the kernel: where that field's value comes from
    if base isa Core.SSAValue
        bst = code[base.id]
        if Meta.isexpr(bst, :new) || (Meta.isexpr(bst, :call) && bst.args[1] isa GlobalRef && bst.args[1].name === :tuple)
            T = Core.Compiler.widenconst(ci.ssavaluetypes[base.id])
            k = idx isa QuoteNode ? idx.value : idx
            k isa Symbol && (k = findfirst(==(k), fieldnames(T)))
            k isa Int || return false
            off = Meta.isexpr(bst, :new) ? 1 : 1                                 # (args[1] is the type / `tuple`)
            k + off <= length(bst.args) || return false
            return _from_argument(ci, bst.args[k + off], depth + 1)
        end
    end
    return _from_argument(ci, base, depth + 1)
end

# The source of statement `k`: the innermost frame in a file of the packages or the tests (not Base, StaticArrays), with its caller
function _line(ci, k)
    frames = try
        Base.IRShow.buildLineInfoNode(ci.debuginfo, ci.parent, k)
    catch
        return "?"
    end
    isempty(frames) && return "?"
    own(f) = (s = string(f.file); occursin("HyperCloud", s) || occursin("/test/", s))
    i = findlast(own, frames)
    i === nothing && (i = length(frames))
    name(f) = f.method isa Core.MethodInstance ? f.method.def.name : f.method
    str(f) = string(name(f), " ", basename(string(f.file)), ":", f.line)
    return i > 1 ? str(frames[i]) * " < " * str(frames[i - 1]) : str(frames[i])
end

const _COLD_CALLS = r"throw|error|Error|boundserror|domerr|_bounds"

"""
    HyperCloudCore.kernel_ir_findings(launches::Vector; skip = nothing) -> Vector{NamedTuple}

Per recorded kernel instance (label not matching the regex `skip`): `(label, dynamic, calls)`, the source lines of the run-time
indices into static vectors of the arguments and the names (with lines) of the calls that were not inlined (without the
error paths). Not exported (a development tool; a package's tests use it as `HyperCloudCore.kernel_ir_findings`):

```julia
rb = RecordingBackend(Any[])                     # (see `record_launch!`)
set_backend!(rb); ts(eq, pg, bs, t, dt); set_backend!(PolyesterBackend())
filter(f -> !isempty(f.dynamic), HyperCloudCore.kernel_ir_findings(rb.launches))
```
"""
function kernel_ir_findings(launches::Vector; skip = nothing)
    out = NamedTuple[]
    for (body, types) in launches
        label = kernel_label(body, types)
        skip !== nothing && occursin(skip, label) && continue
        ci, _ = only(Base.code_typed_by_type(Tuple{typeof(body), types.parameters...}; optimize = true, debuginfo = :source))
        code = ci.code
        dyn = String[]; calls = String[]
        for (k, st) in enumerate(code)
            Meta.isexpr(st, :invoke) && begin
                mi = st.args[1]
                mi = mi isa Core.CodeInstance ? mi.def : mi
                name = string(mi.def.name)
                occursin(_COLD_CALLS, name) || push!(calls, name * " at " * _line(ci, k))
                continue
            end
            Meta.isexpr(st, :call) && length(st.args) >= 3 || continue
            _isgetfield(st.args[1]) || continue
            idx = st.args[3]
            (idx isa Core.SSAValue || idx isa Core.Argument) || continue
            base = st.args[2]
            T = base isa Core.SSAValue ? ci.ssavaluetypes[base.id] : base isa Core.Argument ? ci.slottypes[base.n] : Any
            T = Core.Compiler.widenconst(T)
            (T <: Tuple && !(T <: Tuple{})) || continue                              # (a static vector's data)
            _from_argument(ci, base) && push!(dyn, _line(ci, k))
        end
        push!(out, (label = label, dynamic = unique(dyn), calls = unique(calls)))
    end
    return out
end
