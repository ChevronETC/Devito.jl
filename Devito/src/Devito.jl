module Devito

using PythonCall, Strided
import PythonCall: Py, pynew, pyisnull, pycopy!

# Compatibility: PythonCall doesn't auto-convert Py<->Julia like PyCall did
# Override == to return Bool instead of Py (needed for @test compatibility).
# NOTE: Do not redefine == / != for (Py, Py), (Py, Number) or (Number, Py):
# PythonCall already owns those methods and overwriting them makes the module
# non-precompilable ("Method overwriting is not permitted during precompilation").
Base.:(==)(x::Py, y::AbstractString) = pytruth(PythonCall.pyeq(x, Py(y)))
Base.:(==)(x::AbstractString, y::Py) = pytruth(PythonCall.pyeq(Py(x), y))
Base.:(==)(x::Py, ::Nothing) = pyis(x, pybuiltins.None)
Base.:(==)(::Nothing, y::Py) = pyis(y, pybuiltins.None)

# Allow getindex on Py dicts with Julia strings
Base.getindex(x::Py, k::AbstractString) = x.__getitem__(k)

# PythonCall provides no generic `convert(::Type{Py}, x)` (PyCall did, via
# `convert(::Type{PyObject}, x) = PyObject(x)`). Devito's wrapper types are held
# in `o::Py` struct fields and passed to Python calls -- both of which convert
# via `convert(Py, x)` (e.g. `Pointer(indexed(f))`). Provide the same fallback
# that defers to the `Py(x)` constructors defined for those wrapper types.
Base.convert(::Type{Py}, x::Py) = x
Base.convert(::Type{Py}, x) = Py(x)

const numpy = pynew()
const sympy = pynew()
const os = pynew()
const devito = pynew()
const differentiable = pynew()
const devitopro = pynew()
const seismic = pynew()
const utils = pynew()
const enriched = pynew()
const devitotuner = pynew()

include("cso.jl")

has_devitopro() = !pyis(devitopro, devito)

# Helper to convert Julia types to numpy dtype objects for passing to Python constructors
function _to_numpy_dtype(T::Type)
    T === Float32 && return numpy.float32
    T === Float64 && return numpy.float64
    T === Int8 && return numpy.int8
    T === UInt8 && return numpy.uint8
    T === Int16 && return numpy.int16
    T === UInt16 && return numpy.uint16
    T === Int32 && return numpy.int32
    T === Int64 && return numpy.int64
    T === ComplexF32 && return numpy.complex64
    T === ComplexF64 && return numpy.complex128
    return Py(T)
end
_to_numpy_dtype(::Type{FloatX{m, M, T, UInt8}}) where {m, M, T} = devitopro.Float8(m, M, dcmptype=_to_numpy_dtype(T))
_to_numpy_dtype(::Type{FloatX{m, M, T, UInt16}}) where {m, M, T} = devitopro.Float16(m, M, dcmptype=_to_numpy_dtype(T))

# Process kwargs to convert :dtype values from Julia types to numpy dtypes
function _process_kwargs(nt::NamedTuple)
    if :dtype in keys(nt) && nt.dtype isa Type
        return merge(nt, (dtype=_to_numpy_dtype(nt.dtype),))
    end
    return nt
end

function __init__()
    try
        pycopy!(numpy, pyimport("numpy"))
        pycopy!(sympy, pyimport("sympy"))
        pycopy!(os, pyimport("os"))
        pycopy!(devito, pyimport("devito"))
        pycopy!(differentiable, pyimport("devito.finite_differences.differentiable"))
        try
            pycopy!(devitopro, pyimport("devitopro"))
        catch e
            pycopy!(devitopro, pyimport("devito"))
        end
        pycopy!(seismic, pyimport("examples.seismic"))

        if has_devitopro()
            pycopy!(enriched, pyimport("devitopro.types.enriched"))
            try
                pycopy!(devitotuner, pyimport("devitotuner"))
            catch
                # devitotuner is optional; tuner_enabled errors if used when it is unavailable
            end
        end

        # Utilities. Need to both load and also add to PYTHONPATH
        # so that spawned python subprocesses find it as well
        ppath = get(ENV, "PYTHONPATH", "")
        upath = join(split(@__DIR__, "/")[1:end-1], "/")
        sys = pyimport("sys")
        sys.path.insert(0, upath)
        pycopy!(utils, pyimport("src"))

    catch e
        @warn "Unable to pyimport one or more Python modules.  If Devito was added to an existing environment, then resolution may have not triggered: try running `using CondaPkg; CondaPkg.resolve(force=true)` to force a resolve"
        if get(ENV, "JULIA_REGISTRYCI_AUTOMERGE", "false") == "true"
        else
            throw(e)
        end
    end
end

function numpy_eltype(o::Py)
    if pyhasattr(o, "compression")
        try
            return _numpy_eltype(o.compression)
        catch
            # Compression is None or actual compression backend
            return _numpy_eltype(o.dtype)
        end
    else
        return _numpy_eltype(o.dtype)
    end
end

function _numpy_eltype(dtype)
    if pyeq(Bool, dtype, numpy.float32)
        return Float32
    elseif pyeq(Bool, dtype, numpy.float64)
        return Float64
    elseif pyeq(Bool, dtype, numpy.int8)
        return Int8
    elseif pyeq(Bool, dtype, numpy.uint8)
        return UInt8
    elseif pyeq(Bool, dtype, numpy.int16)
        return Int16
    elseif pyeq(Bool, dtype, numpy.uint16)
        return UInt16
    elseif pyeq(Bool, dtype, numpy.int32)
        return Int32
    elseif pyeq(Bool, dtype, numpy.int64)
        return Int64
    elseif pyeq(Bool, dtype, numpy.complex64)
        return ComplexF32
    elseif pyeq(Bool, dtype, numpy.complex128)
        return ComplexF64
    elseif pyisinstance(dtype, devitopro.data.FloatX)
        dcmtype = _numpy_eltype(dtype.dcmptype)
        comptype = _numpy_eltype(dtype.nptype)
        return FloatX{convert(dcmtype, pyconvert(dcmtype, dtype.m.data)), convert(dcmtype, pyconvert(dcmtype, dtype.M.data)), dcmtype, comptype}
    else
        error("Unsupported NumPy data type: $(dtype)")
    end
end

abstract type DevitoMPI end
struct DevitoMPIFalse <: DevitoMPI end
struct DevitoMPITrue <: DevitoMPI end

"""
    configuration!(key, value)

Configure Devito.  Examples include
```julia
configuration!("log-level", "DEBUG")
configuration!("language", "openmp")
configuration!("mpi", false)
```
"""
function configuration!(key, value)
    devito.configuration.__setitem__(key, value)
    devito.configuration.__getitem__(key)
end
configuration(key) = devito.configuration.__getitem__(key)
configuration() = devito.configuration

switchconfig(;kw...) = devito.switchconfig(;kw...)

"""
    python_environment!(name, value)

Set environment variable `name` to `string(value)` for both Julia (`ENV`) and
Python (`os.environ`). Python copies the environment when it starts, so setting
only `ENV` is invisible to Python code. Values devito has already read, such as
its `configuration` (initialized at import), are not updated; use [`configuration!`](@ref).
"""
function python_environment!(name::AbstractString, value)
    # Assigning to os.environ also calls putenv, which is what ENV reads.
    os.environ[name] = string(value)
    ENV[name] = string(value)
    nothing
end

"""
    python_environment([name])

Get environment variable `name` from the python environment (`os.environ`).  If `name`
is omitted, then returns a dictionary corresponding to the environment.
"""
python_environment(name::AbstractString) = pyconvert(String, os.environ[name])
python_environment() = pyconvert(Dict{String,String}, os.environ)

"""
    mpi_is_initialized_for_decoupler()

return `true` if MPI is initialized or `false` otherwise.  It will be initialized as a side-effect of turning
the Devito decoupler on.
"""
mpi_is_initialized_for_decoupler() = pytruth(devito.MPI.Is_initialized())

"""
    mpi_initialize_for_decoupler()

Initialize MPI the way turning the Devito decoupler on does, unless it is already initialized.
Devito then finalizes MPI at exit.
"""
mpi_initialize_for_decoupler() = (devito.mpi.devito_mpi_init(); nothing)

cleanup_decoupler() = devitopro.decoupler.decoupler.cleanup_decoupler()

_reverse(argument::Tuple) = reverse(argument)
_reverse(argument) = argument

function reversedims(arguments)
    _arguments = collect(arguments)
    keys = first.(_arguments)
    values = @. _reverse(last(_arguments))    
    (; zip(keys, values)...)
 end

struct DevitoArray{T,N,A<:AbstractArray{T,N}} <: AbstractArray{T,N}
    o::Py # Python object for the numpy array
    p::A # copy-free
end

function DevitoArray{T,N}(o) where {T,N}
    p = unsafe_wrap(Array{T,N}, Ptr{T}(pyconvert(UInt, o.__array_interface__["data"][0])), reverse(pyconvert(NTuple{N,Int}, o.shape)); own=false)
    DevitoArray{T,N,Array{T,N}}(o, p)
end

function DevitoArray(o)
    T = numpy_eltype(o)
    N = pyconvert(Int, pybuiltins.len(o.shape))
    DevitoArray{T,N}(o)
end

Base.size(x::DevitoArray{T,N}) where {T,N} = size(x.p)
Base.parent(x::DevitoArray) = x.p

Base.getindex(x::DevitoArray{T,N,A}, i) where {T,N,A<:Array} = getindex(parent(x), i)
Base.getindex(x::DevitoArray{T,N,A}, I::Vararg{Int,N}) where {T,N,A<:StridedView} = getindex(parent(x), I...)
Base.setindex!(x::DevitoArray{T,N,A}, v, i) where {T,N,A<:Array} = setindex!(parent(x), v, i)
Base.setindex!(x::DevitoArray{T,N,A}, v, I::Vararg{Int,N}) where {T,N,A<:StridedView} = setindex!(parent(x), v, I...)
Base.IndexStyle(::Type{<:DevitoArray{<:Any,<:Any,<:Array}}) = IndexLinear()
Base.IndexStyle(::Type{<:DevitoArray{<:Any,<:Any,<:StridedView}}) = IndexCartesian()

Base.view(x::DevitoArray{T,N,Array{T,N}}, I::Vararg{Any}) where {T,N} = DevitoArray(x.o, sview(x.p, I...))

function copyto_resort_array!(_y::Vector{T}, y::Array{T,N}, topology, decomposition) where {T,N}
    i = 1
    for block_idx in CartesianIndices(topology)
        idxs = CartesianIndices(ntuple(idim->decomposition[idim] === nothing ? size(y, idim) : length(decomposition[idim][block_idx.I[idim]]), N))
        for _idx in idxs
            idx = CartesianIndex(ntuple(idim->decomposition[idim] === nothing ? _idx.I[idim] : decomposition[idim][block_idx.I[idim]][_idx.I[idim]], N))
            _y[i] = y[idx]
            i += 1
        end
    end
    _y
end

function helix_helper(tup::NTuple{N,Int}) where {N}
    wrapper = (1,)
    for i in 2:N
        wrapper = (wrapper..., wrapper[1]*tup[i-1])
    end
    return wrapper
end

shift_localindicies(i::Int, indices::Union{UnitRange{Int},Vector{Int}}) = i - indices[1] + 1

shift_localindicies(i::Int, indices::Int) = i - indices + 1

#
# Dimension
#
abstract type AbstractDimension end

# here is Devito's dimension type hierarchy:
# https://github.com/devitocodes/devito/blob/02bbefb7e380d299a2508fef2923c1a4fbd5c59d/devito/types/dimension.py

# Python <-> Julia quick-and-dirty type/struct for dimensions 
for (M,F) in ((:devito,:SpaceDimension), 
              (:devito,:SteppingDimension), 
              (:devito,:TimeDimension), 
              (:devito,:ConditionalDimension),
              (:devito,:Dimension),
              (:devito,:Spacing),
              (:devito,:DefaultDimension))
    @eval begin
        struct $F <: AbstractDimension
            o::Py
        end
        Py(x::$F) = x.o
        Base.convert(::Type{$F}, x::Py) = $F(x)
        $F(args...; kwargs...) = $F($M.$F(args...; _process_kwargs((; kwargs...))...))
        export $F
    end
end

# subdimensions, generated using subdimension helper functions for simplicity 
abstract type AbstractSubDimension <: AbstractDimension end
for (M,F,G) in ((:devito,:SubDimensionLeft,:left), 
                (:devito,:SubDimensionRight, :right), 
                (:devito,:SubDimensionMiddle, :middle))
    @eval begin
        struct $F <: AbstractSubDimension
            o::Py
        end
        Py(x::$F) = x.o
        Base.convert(::Type{$F}, x::Py) = $F(x) 
        $F(args...; kwargs...) = $F($M.SubDimension.$G(args...; kwargs...))
        export $F
    end
end

"""
    SubDimensionLeft(args...; kwargs...)

Creates middle a SubDimension.  Equivalent to devito.SubDimension.left helper function.

# Example
```julia
x = SpaceDimension(name="x")
xm = SubDimensionLeft(name="xl", parent=x, thickness=2)
```
"""
function SubDimensionLeft end

"""
    SubDimensionRight(args...; kwargs...)

Creates right a SubDimension.  Equivalent to devito.SubDimension.right helper function.

# Example
```julia
x = SpaceDimension(name="x")
xr = SubDimensionRight(name="xr", parent=x, thickness=3)
```
"""
function SubDimensionRight end

"""
    SubDimensionMiddle(args...; kwargs...)

Creates middle a SubDimension.  Equivalent to devito.SubDimension.middle helper function.

# Example
```julia
x = SpaceDimension(name="x")
xm = SubDimensionMiddle(name="xm", parent=x, thickness_left=2, thickness_right=3)
```
"""
function SubDimensionMiddle end

"""
    thickness(x::AbstractSubDimension)

Returns a tuple of a tuple containing information about the left and right thickness of a SubDimension and a symbol corresponding to each side's thickness.

# Example
```julia
x = SpaceDimension(name="x")
xr = SubDimensionRight(name="xr", parent=x, thickness=2)
thickness(xr)
```
"""
thickness(x::AbstractSubDimension) = x.o.thickness

"""
    parent(x::AbstractSubDimension)

Returns the parent dimension of a subdimension.

# Example
```julia
x = SpaceDimension(name="x")
xr = SubDimensionRight(name="xr", parent=x, thickness=2)
parent(xr)
````
"""
Base.parent(x::AbstractSubDimension) = x.o.parent

# Python <-> Julia quick-and-dirty type/struct mappings
for (M,F) in ((:devito,:Eq), (:devito,:Injection), (:devito, :Inc))

    @eval begin
        struct $F
            o::Py
        end
        Py(x::$F) = x.o
        Base.convert(::Type{$F}, x::Py) = $F(x)
        $F(args...; kwargs...) = $F($M.$F(args...; kwargs...))
        export $F
    end
end

Base.:(==)(x::Eq,y::Eq) = pyeq(Bool, x.o, y.o)

struct Operator
    o::Py

    function Operator(args...; kwargs...)
        # Convert opt kwarg: if it's a tuple containing a Julia Dict,
        # convert the Dict to a Python dict so devito's isinstance() checks work.
        kw = Dict{Symbol,Any}(kwargs)
        if haskey(kw, :opt) && kw[:opt] isa Tuple
            kw[:opt] = tuple((v isa Dict ? pydict(v) : v for v in kw[:opt])...)
        end
        if :name ∈ keys(kw)
            new(devito.Operator(args...; kw...))
        else
            new(devito.Operator(args...; name="Kernel", kw...))
        end
    end
    
    function Operator(op::Py)
        if pyhasattr(op, "apply") && pyhasattr(op, "ccode")
            new(op)
        else
            error("PyObject is not an operator")
        end
    end
    
end
Py(x::Operator) = x.o
Base.convert(::Type{Operator}, x::Py) = Operator(x)
export Operator

"""
    Operator(expressions...[; optional named arguments])

Generate, JIT-compile and run C code starting from an ordered sequence of symbolic expressions,
and where you provide a list of `expressions` defining the computation.

See: https://www.devitoproject.org/devito/operator.html?highlight=operator#devito.operator.operator.Operator""

# Optional named arguments
* `name::String` Name of the Operator, defaults to "Kernel".
* `subs::Dict` Symbolic substitutions to be applied to expressions.
* `opt::String` The performance optimization level. Defaults to configuration["opt"].
* `language::String` The target language for shared-memory parallelism. Defaults to configuration["language"].
* `platform::String` The architecture the code is generated for. Defaults to configuration["platform"].
* `compiler::String` The backend compiler used to jit-compile the generated code. Defaults to configuration["compiler"].

# Example
Assuming that one has constructed the following Devito expressions: `stencil_p`, `src_term` and `rec_term`,
```julia
op = Operator([stencil_p, src_term, rec_term]; name="opIso")
```
"""
function Operator end

struct Constant{T}
    o::Py
end

"""
    Constant(args...; kwargs...)

Symbol representing a constant, scalar value in symbolic equations. 
A Constant carries a scalar value.

# kwargs
* `name::String` Name of the symbol.
* `value::Real` Value associated with the symbol.  Defaults to 0.
* `dtype::Type{AbstractFloat}` choose from `Float32` or `Float64`.  Default is `Float32`
"""
function Constant(args...; kwargs...)
    o = devito.Constant(args...; _process_kwargs((; kwargs...))...)
    T = numpy_eltype(o)
    Constant{T}(o)
end

function Constant(o::Py)
    if pyhasattr(o, "is_const") && pytruth(o.is_const)
        T = numpy_eltype(o)
        Constant{T}(o)
    else
        error("PyObject is not a Constant")
    end
end

Py(x::Constant{T}) where {T} = x.o
Base.convert(::Type{Constant}, x::Py) = Constant(x)

"""
    data(x::Constant{T})

Returns `value(x::Constant{T})`.  See `value` documentation for more information.
"""
data(x::Constant) = value(x)

"""
    value(x::Constant)

Returns the value of a devito constant. Can not be used to change constant value, for that use value!(x,y)
"""
value(x::Constant{T}) where {T} = pyconvert(T,x.o._value)

"""
    isconst(x::Constant)

True if the symbol value cannot be modified within an Operator (and thus its value is provided by the user directly from Python-land), False otherwise.
"""
Base.isconst(x::Constant) = pytruth(x.o.is_const)

"""
    value!(x::Constant{T},y::T)

Change the numerical value of a constant, x, after creation to y, after converting y to datatype T of constant x.
"""
function value!(x::Constant{T},y::Real) where {T}
    x.o.data = Py(convert(T,y))
end

"""
    SpaceDimension(;kwargs...)

Construct a space dimension that defines the extend of a physical grid.

See https://www.devitoproject.org/devito/dimension.html?highlight=spacedimension#devito.types.dimension.SpaceDimension.

# Example
```julia
x = SpaceDimension(name="x", spacing=Constant(name="h_x", value=5.0))
````
"""
function SpaceDimension end

Base.:(==)(x::AbstractDimension,y::AbstractDimension) = pyeq(Bool, x.o, y.o)

# 2025-09-03 JKW this is covered in the metaprogramming for dimensions above
# Py(x::AbstractDimension) = x.o

"""
    ConditionalDimension(;kwargs)

Symbol defining a non-convex iteration sub-space derived from a parent Dimension, implemented by the compiler generating conditional "if-then" code within the parent Dimension's iteration space.

See: https://www.devitoproject.org/devito/dimension.html?highlight=conditional#devito.types.dimension.ConditionalDimension

# Example 
```julia
size, factor = 16, 4
i  = SpaceDimension(name="i")
grid = Grid(shape=(size,),dimensions=(i,))
ci = ConditionalDimension(name="ci", parent=i, factor=factor)
g  = Devito.Function(name="g", grid=grid, shape=(size,), dimensions=(i,))
f  = Devito.Function(name="f", grid=grid, shape=(div(size,factor),), dimensions=(ci,))
op = Operator([Eq(g, 1), Eq(f, g)],name="Cond")
```
"""
function ConditionalDimension end


factor(x::ConditionalDimension) = pyconvert(Union{Int,Nothing}, x.o.factor)
export factor
Base.parent(x::Union{ConditionalDimension,SteppingDimension}) = x.o.parent

#
# Grid
#
struct Grid{T,N}
    o::Py
end

"""
    Grid(; shape[, optional key-word arguments...])

Construct a grid that can be used in the construction of a Devito Functions.

See: https://www.devitoproject.org/devito/grid.html?highlight=grid#devito.types.Grid

# Example
```julia
x = SpaceDimension(name="x", spacing=Constant(name="h_x", value=5.0))
z = SpaceDimension(name="z", spacing=Constant(name="h_z", value=5.0))
grid = Grid(
    dimensions = (x,z), # z is fast (row-major)
    shape = (251,501),
    origin = (0.0,0.0),
    extent = (1250.0,2500.0),
    dtype = Float32)
```
"""
function Grid(args...; kwargs...)
    o = devito.Grid(args...; _process_kwargs(reversedims(kwargs))...)
    T = numpy_eltype(o)
    N = pyconvert(Int, pybuiltins.len(o.shape))
    Grid{T,N}(o)
end

Py(x::Grid) = x.o

Base.:(==)(x::Grid{T,N},y::Grid{T,N}) where{T,N} = pyeq(Bool, x.o, y.o)
Base.size(grid::Grid{T,N}) where {T,N} = reverse(pyconvert(NTuple{N,Int}, grid.o.shape))
extent(grid::Grid{T,N}) where {T,N} = reverse(pyconvert(NTuple{N,T}, grid.o.extent))

"""
    origin(grid)

returns the tuple corresponding to the grid's origin
"""
origin(grid::Grid{T,N}) where {T,N} = reverse(pyconvert(NTuple{N,T}, grid.o.origin))
size_with_halo(grid::Grid{T,N}, h) where {T,N} = ntuple(i->size(grid)[i] + h[i][1] + h[i][2], N)
Base.size(grid::Grid, i::Int) = size(grid)[i]
Base.ndims(grid::Grid{T,N}) where {T,N} = N
Base.eltype(grid::Grid{T}) where {T} = T

spacing(x::Grid{T,N}) where {T,N} = reverse(pyconvert(NTuple{N,T}, x.o.spacing))
function spacing_map(x::Grid{T,N}) where {T,N}
    pymap = x.o.spacing_map
    d = Dict{Py, T}()
    for k in pymap
        d[k] = pyconvert(T, pymap.__getitem__(k))
    end
    d
end

#
# SubDomain
#

abstract type AbstractSubDomain{N} end

struct SubDomain{N} <: AbstractSubDomain{N}
    o::Py
end

Py(x::AbstractSubDomain) = x.o

"""
    subdomains(grid)

returns subdomains associated with a Devito grid
"""
function subdomains(x::Grid{T,N}) where {T,N}
    dictpre =  x.o.subdomains
    dict = Dict()
    for key in dictpre
        dict[pyconvert(String, key)] = SubDomain{N}(dictpre.__getitem__(key))
    end
    return dict
end

"""
    interior(x::grid)

returns the interior subdomain of a Devito grid
"""
interior(x::Grid{T,N}) where {T,N} = SubDomain{N}(x.o.interior)

Base.:(==)(x::AbstractSubDomain,y::AbstractSubDomain) = pyeq(Bool, x.o, y.o)

#
# Functions
#

abstract type DiscreteFunction{T,N,M} end

# Py equality for Devito wrapper types
Base.:(==)(x::Py, y::Union{AbstractDimension,DiscreteFunction,Constant,AbstractSubDomain,Grid,Eq,Inc,Injection,Operator}) = pytruth(PythonCall.pyeq(x, Py(y)))
Base.:(==)(x::Union{AbstractDimension,DiscreteFunction,Constant,AbstractSubDomain,Grid,Eq,Inc,Injection,Operator}, y::Py) = pytruth(PythonCall.pyeq(Py(x), y))

struct Function{T,N,M} <: DiscreteFunction{T,N,M}
    o::Py
end

ismpi_distributed(o::Py) = pyis(o._distributor, pybuiltins.None) || (pyconvert(Int, o._distributor.nprocs) == 1) ? DevitoMPIFalse : DevitoMPITrue 

"""
    Devito.Function(; kwargs...)

Tensor symbol representing a discrete function in symbolic equations.

See: https://www.devitoproject.org/devito/function.html?highlight=function#devito.types.Function

# Example
```
x = SpaceDimension(name="x", spacing=Constant(name="h_x", value=5.0))
z = SpaceDimension(name="z", spacing=Constant(name="h_z", value=5.0))
grid = Grid(
    dimensions = (x,z),
    shape = (251,501), # assume x is first, z is second (i.e. z is fast in python)
    origin = (0.0,0.0),
    extent = (1250.0,2500.0),
    dtype = Float32)

b = Devito.Function(name="b", grid=grid, space_order=8)
```
"""
function Function(args...; kwargs...)
    o = devitopro.Function(args...; _process_kwargs(reversedims(kwargs))...)
    T = numpy_eltype(o)
    N = pyconvert(Int, pybuiltins.len(o.dimensions))
    M = ismpi_distributed(o)
    Function{T,N,M}(o)
end

function Function(o::Py)
    # ensure pyobject corresponds to a devito function
    isafunction = pyhasattr(o, "is_Function") && pytruth(o.is_Function)
    isatimefunction = pyhasattr(o, "is_TimeFunction") && pytruth(o.is_TimeFunction)
    isasparsefunction = pyhasattr(o, "is_SparseFunction") && pytruth(o.is_SparseFunction)
    if (isafunction && ~(isatimefunction || isasparsefunction))
        T = numpy_eltype(o)
        N = pyconvert(Int, pybuiltins.len(o.dimensions))
        M = ismpi_distributed(o)
        return Function{T,N,M}(o)
    else
        error("PyObject is not a devito.Function")
    end
end

struct SubFunction{T,N,M} <: DiscreteFunction{T,N,M}
    o::Py
end

struct TimeFunction{T,N,M} <: DiscreteFunction{T,N,M}
    o::Py
end

"""
    TimeFunction(; kwargs...)

Tensor symbol representing a discrete function in symbolic equations.

See https://www.devitoproject.org/devito/timefunction.html?highlight=timefunction#devito.types.TimeFunction.
# Example
```julia
x = SpaceDimension(name="x", spacing=Constant(name="h_x", value=5.0))
z = SpaceDimension(name="z", spacing=Constant(name="h_z", value=5.0))
grid = Grid(
    dimensions = (x,z),
    shape = (251,501), # assume x is first, z is second (i.e. z is fast in python)
    origin = (0.0,0.0),
    extent = (1250.0,2500.0),
    dtype = Float32)

p = TimeFunction(name="p", grid=grid, time_order=2, space_order=8)
```
"""
function TimeFunction(args...; lazy=false, allowpro=true, kwargs...)
    if lazy & allowpro & has_devitopro()
        o = devitopro.TimeFunction(args...; _process_kwargs(reversedims(kwargs))...)
    elseif ~has_devitopro() | !allowpro
        o = devito.TimeFunction(args...; _process_kwargs(reversedims(kwargs))...)
    else
        # this is inelegant, TODO: find better way to handle layers.  
        # Issue is that PyCall interpets the layers as tuple, eliminating key metadata.
        # TODO: Generate MFE and submit as issue to PyCall
        o = utils.serializedtimefunc(; _process_kwargs(Devito.reversedims(kwargs))...)
    end
    T = numpy_eltype(o)
    N = pyconvert(Int, pybuiltins.len(o.dimensions))
    M = ismpi_distributed(o)
    TimeFunction{T,N,M}(o)
end

function TimeFunction(o::Py)
    # ensure pyobject corresponds to a devito timefunction
    isatimefunction = pyhasattr(o, "is_TimeFunction") && pytruth(o.is_TimeFunction)
    if (isatimefunction)
        T = numpy_eltype(o)
        N = pyconvert(Int, pybuiltins.len(o.dimensions))
        M = ismpi_distributed(o)
        return TimeFunction{T,N,M}(o)
    else
        error("PyObject is not a devito.TimeFunction")
    end
end

function serial2str(x::TimeFunction)
    mypath = ""
    if pyhasattr(x.o, "_fnbase")
        mypath = pyconvert(String, pybuiltins.str(x.o._fnbase))
    else
        @warn "Object doesn't have serialized path!"
    end
    return mypath
end

str2serial(y::String) = utils.str2path(y)

function convert_resort_array!(_y::Array{T,N}, y::Vector{T}, topology, decomposition) where {T,N}
    i = 1
    for block_idx in CartesianIndices(topology)
        idxs = CartesianIndices(ntuple(idim->decomposition[idim] === nothing ? size(_y, idim) : length(decomposition[idim][block_idx.I[idim]]), N))
        for _idx in idxs
            idx = CartesianIndex(ntuple(idim->decomposition[idim] === nothing ? _idx.I[idim] : decomposition[idim][block_idx.I[idim]][_idx.I[idim]], N))
            _y[idx] = y[i]
            i += 1
        end
    end
    _y
end

abstract type SparseDiscreteFunction{T,N,M} <:  DiscreteFunction{T,N,M} end

struct SparseTimeFunction{T,N,M} <: SparseDiscreteFunction{T,N,M}
    o::Py
end

"""
    SparseTimeFunction(; kwargs...)

Tensor symbol representing a space- and time-varying sparse array in symbolic equations.

See: https://www.devitoproject.org/devito/sparsetimefunction.html?highlight=sparsetimefunction

# Example
```julia
x = SpaceDimension(name="x", spacing=Constant(name="h_x", value=5.0))
z = SpaceDimension(name="z", spacing=Constant(name="h_z", value=5.0))
grid = Grid(
    dimensions = (x,z),
    shape = (251,501), # assume x is first, z is second (i.e. z is fast in python)
    origin = (0.0,0.0),
    extent = (1250.0,2500.0),
    dtype = Float32)

time_range = 0.0f0:0.5f0:1000.0f0
src = SparseTimeFunction(name="src", grid=grid, npoint=1, nt=length(time_range))
```
"""
function SparseTimeFunction(args...; kwargs...)
    o = devito.SparseTimeFunction(args...; _process_kwargs(reversedims(kwargs))...)
    T = numpy_eltype(o)
    N = pyconvert(Int, pybuiltins.len(o.shape))
    M = ismpi_distributed(o)
    SparseTimeFunction{T,N,M}(o)
end

function SparseTimeFunction(o::Py)
    if pyhasattr(o, "is_SparseTimeFunction") && pytruth(o.is_SparseTimeFunction)
        T = numpy_eltype(o)
        N = pyconvert(Int, pybuiltins.len(o.shape))
        M = ismpi_distributed(o)
        return SparseTimeFunction{T,N,M}(o)
    else
        error("PyObject is not a devito.SparseTimeFunction")
    end     
end

struct SparseFunction{T,N,M} <: SparseDiscreteFunction{T,N,M}
    o::Py
end

"""
    SparseFunction(; kwargs...)

Tensor symbol representing a sparse array in symbolic equations.

See: https://www.devitoproject.org/devito/sparsefunction.html

# Example
```julia
x = SpaceDimension(name="x", spacing=Constant(name="h_x", value=5.0))
z = SpaceDimension(name="z", spacing=Constant(name="h_z", value=5.0))
grid = Grid(
    dimensions = (x,z),
    shape = (251,501), # assume x is first, z is second (i.e. z is fast in python)
    origin = (0.0,0.0),
    extent = (1250.0,2500.0),
    dtype = Float32)

src = SparseFunction(name="src", grid=grid, npoint=1)
```
"""
function SparseFunction(args...; kwargs...)
    o = devito.SparseFunction(args...; _process_kwargs(reversedims(kwargs))...)
    T = numpy_eltype(o)
    N = pyconvert(Int, pybuiltins.len(o.shape))
    M = ismpi_distributed(o)
    SparseFunction{T,N,M}(o)
end

function SparseFunction(o::Py)
    isasparse = pyhasattr(o, "is_SparseFunction") && pytruth(o.is_SparseFunction)
    isasparsetime = pyhasattr(o, "is_SparseTimeFunction") && pytruth(o.is_SparseTimeFunction)
    if isasparse && !isasparsetime
        T = numpy_eltype(o)
        N = pyconvert(Int, pybuiltins.len(o.shape))
        M = ismpi_distributed(o)
        return SparseFunction{T,N,M}(o)
    else
        error("PyObject is not a devito.SparseFunction")
    end     
end

function CoordSlowSparseFunction(args...; kwargs...)
    return SparseFunction(utils.coordslowsparse(args...; _process_kwargs(reversedims(kwargs))...))
end

Py(x::DiscreteFunction) = x.o

"""
    grid(f::DiscreteFunction)

Return the grid corresponding to the discrete function `f`.
"""
grid(x::Function{T,N}) where {T,N} = Grid{T,N}(x.o.grid)
grid(x::TimeFunction{T,N}) where {T,N} = Grid{T,N-1}(x.o.grid)

function grid(x::SparseDiscreteFunction{T}) where {T}
    N = pyconvert(Int, pybuiltins.len(x.o.grid.shape))
    Grid{T,N}(x.o.grid)
end

"""
    halo(x::DiscreteFunction)

Return the Devito "outer" halo size corresponding to the discrete function `f`.
"""
halo(x::DiscreteFunction{T,N}) where {T,N} = reverse(pyconvert(NTuple{N,Tuple{Int,Int}}, x.o.halo))

"""
    inhalo(x::DiscreteFunction)

Return the Devito "inner" halo size used for domain decomposition, and corresponding to
the discrete function `f`.
"""
inhalo(x::DiscreteFunction{T,N}) where {T,N} = reverse(pyconvert(NTuple{N,Tuple{Int,Int}}, x.o._size_inhalo))

"""
    size(x::DiscreteFunction)

Return the shape of the grid for the discrete function `x`.
"""
Base.size(x::DiscreteFunction{T,N}) where {T,N} = reverse(pyconvert(NTuple{N,Int}, x.o.shape))

"""
    ndims(x::DiscreteFunction)

Return the number of dimensions corresponding to the discrete function `x`.
"""
Base.ndims(x::DiscreteFunction{T,N}) where {T,N} = N

"""
    size_with_halo(x::DiscreteFunction)

Return the size of the grid associated with `x`, inclusive of the Devito "outer" halo.
"""
size_with_halo(x::DiscreteFunction{T,N}) where{T,N} = reverse(pyconvert(NTuple{N,Int}, x.o.shape_with_halo))

"""
    size_with_inhalo(x::DiscreteFunction)

Return the size of the grid associated with `z`, inclusive the the Devito "inner" and "outer" halos.
"""
size_with_inhalo(x::DiscreteFunction{T,N}) where {T,N} = reverse(pyconvert(NTuple{N,Int}, x.o._shape_with_inhalo))

size_with_halo(x::SparseDiscreteFunction) = size(x)

"""
    csize_allocated(x::DiscreteFunction, dim::AbstractDimension)

Symbolic extent of `x`'s allocated data field along dimension `dim` — Devito's FULL data
region (domain + halo + padding). Returns the devito C-code expression (e.g. `b_vec->size[1]`,
an `IndexedPointer`), *not* a Julia integer; use it where devito expects such an expression
(e.g. as a `CCall` argument).
"""
csize_allocated(x::DiscreteFunction, dim::AbstractDimension) =
    x.o._C_get_field(devito.data.FULL, Py(dim)).size

function in_range(i::Int, ranges)
    for rang in enumerate(ranges)
        if i ∈ rang[2]
            return rang[1]
        end
    end
    error("Outside Valid Ranges")
end

localmask(x::DiscreteFunction{T,N}) where {T,N} = ntuple(i->pyconvert(Int,x.o._mask_domain[N-i].start)+1:pyconvert(Int,x.o._mask_domain[N-i].stop), N)
localmask_with_halo(x::DiscreteFunction{T,N}) where {T,N} = ntuple(i->pyconvert(Int,x.o._mask_outhalo[N-i].start)+1:pyconvert(Int,x.o._mask_outhalo[N-i].stop), N)
localmask_with_inhalo(x::DiscreteFunction{T,N}) where {T,N} = ntuple(i->pyconvert(Int,x.o._mask_inhalo[N-i].start)+1:pyconvert(Int,x.o._mask_inhalo[N-i].stop), N)

localindices(x::DiscreteFunction{T,N,DevitoMPIFalse}) where {T,N} = localmask(x)
localindices_with_halo(x::DiscreteFunction{T,N,DevitoMPIFalse}) where {T,N} = localmask_with_halo(x)
localindices_with_inhalo(x::DiscreteFunction{T,N,DevitoMPIFalse}) where {T,N} = localmask_with_inhalo(x)

"""
    space_order(x::Union{TimeFunction,Function})

Returns the space order for spatial derivatives defined on the associated TimeFunction or Function
"""
space_order(x::Union{TimeFunction,Function}) = pyconvert(Int, x.o.space_order)

"""
    forward(x::TimeFunction)

Returns the symbol for the time-forward state of the `TimeFunction`.

See: https://www.devitoproject.org/devito/timefunction.html?highlight=forward#devito.types.TimeFunction.forward
"""
forward(x::TimeFunction) = x.o.forward

"""
    backward(x::TimeFunction)

Returns the symbol for the time-backward state of the `TimeFunction`.

See: https://www.devitoproject.org/devito/timefunction.html?highlight=forward#devito.types.TimeFunction.backward
"""
backward(x::TimeFunction) = x.o.backward

"""
    time_dim(x::Union{Grid,TimeFunction})

Returns the time dimension for the associated object.
"""
time_dim(x::Union{Grid,TimeFunction}) = dimension(x.o.time_dim)

"""
    stepping_dim(x::Grid)

Returns the stepping dimension for the associated grid.
"""
stepping_dim(x::Grid) = dimension(x.o.stepping_dim)
export time_dim, stepping_dim

"""
    subs(f::DiscreteFunction{T,N,M},dict::Dict)

Perform substitution on the dimensions of Devito Discrete Function f based on a dictionary.

# Example
```julia
    grid = Grid(shape=(10,10,10))
    z,y,x = dimensions(grid)
    f = Devito.Function(grid=grid, name="f", staggered=x)
    subsdict = Dict(x=>x-spacing(x)/2)
    g = subs(f,subsdict)
```
"""
subs(f::DiscreteFunction{T,N,M},dict::Dict) where {T,N,M} = f.o.subs(dict)
subs(o::Py,dict::Dict) = o.subs(dict)

"""
    evaluate(x::Py)

Evaluate a PythonCall expression
"""
evaluate(x::Py) = x.evaluate

"""
    data(x::DiscreteFunction)

Return the data associated with the grid that corresponds to the discrete function `x`.  This is the
portion of the grid that excludes the halo.  In the case of non-MPI Devito, this returns an array
of type `DevitoArray`.  In the case of the MPI Devito, this returns an array of type `DevitoMPIArray`.

The `data` can be converted to an `Array` via `convert(Array, data(x))`.  In the case where `data(x)::DevitoMPIArray`,
this also *collects* the data onto MPI rank 0.
"""
data(x::DiscreteFunction{T,N,DevitoMPIFalse}) where {T,N} = view(DevitoArray{T,N}(x.o._data_allocated), localindices(x)...)

"""
    data_with_halo(x::DiscreteFunction)

Return the data associated with the grid that corresponds to the discrete function `x`.  This is the
portion of the grid that excludes the inner halo and includes the outer halo.  In the case of non-MPI
Devito, this returns an array of type `DevitoArray`.  In the case of the MPI Devito, this returns an
array of type `DevitoMPIArray`.

The `data` can be converted to an `Array` via `convert(Array, data(x))`.  In the case where `data(x)::DevitoMPIArray`,
this also *collects* the data onto MPI rank 0.
"""
data_with_halo(x::DiscreteFunction{T,N,DevitoMPIFalse}) where {T,N} = view(DevitoArray{T,N}(x.o._data_allocated), localindices_with_halo(x)...)

"""
    data_with_inhalo(x::DiscreteFunction)

Return the data associated with the grid that corresponds to the discrete function `x`.  This is the
portion of the grid that includes the inner halo and includes the outer halo.  In the case of non-MPI
Devito, this returns an array of type `DevitoArray`.  In the case of the MPI Devito, this returns an
array of type `DevitoMPIArray`.

The `data` can be converted to an `Array` via `convert(Array, data(x))`.  In the case where `data(x)::DevitoMPIArray`,
this also *collects* the data onto MPI rank 0.
"""
data_with_inhalo(x::DiscreteFunction{T,N,DevitoMPIFalse}) where {T,N} = view(data_allocated(x), localindices_with_inhalo(x)...)

function data_with_inhalo(x::SparseDiscreteFunction{T,N,DevitoMPIFalse}) where {T,N}
    d = DevitoArray{T,N}(x.o._data_allocated)
    d
end


"""
    data_allocated(x::DiscreteFunction)

Return the data associated with the grid that corresponds to the discrete function `x`.  This is the
portion of the grid that includes the inner halo and includes the outer halo.  We expect this to be
equivalent to `data_with_inhalo`.

The `data` can be converted to an `Array` via `convert(Array, data(x))`.  In the case where `data(x)::DevitoMPIArray`,
this also *collects* the data onto MPI rank 0.
"""
data_allocated(x::DiscreteFunction{T,N,DevitoMPIFalse}) where {T,N} = DevitoArray{T,N}(x.o._data_allocated)

function one_based_decomposition(decomposition)
    for idim = 1:length(decomposition)
        if decomposition[idim] !== nothing
            for ipart = 1:length(decomposition[idim])
                decomposition[idim][ipart] .+= 1
            end
        end
    end
    decomposition
end

# Convert nested decomposition tuples of PyArrays to Julia Vectors
_to_julia_vectors(t::Tuple) = ntuple(i -> Vector{Int}(t[i]), length(t))

function getdecomp(x::DiscreteFunction)
    decomppre = reverse(pyconvert(Tuple, x.o._decomposition))
    funcshape = reverse(pyconvert(Tuple, x.o.shape))
    decompout = ()
    # if the decomp at a level is nothing, replace it with decomp over whole dim
    for i in 1:length(decomppre)
        if pyis(Py(decomppre[i]), pybuiltins.None)
            decompout = (decompout..., ([0:pyconvert(Int, funcshape[i])-1;],))
        else
            decompout = (decompout..., _to_julia_vectors(decomppre[i]))
        end
    end
    return decompout
end

function getdecompwithhalo(x::DiscreteFunction)
    decomppre = reverse(pyconvert(Tuple, x.o._decomposition_outhalo))
    funcshape = reverse(pyconvert(Tuple, x.o.shape_with_halo))
    decompout = ()
    # if the decomp at a level is nothing, replace it with decomp over whole dim
    for i in 1:length(decomppre)
        if pyis(Py(decomppre[i]), pybuiltins.None)
            decompout = (decompout..., ([0:pyconvert(Int, funcshape[i])-1;],))
        else
            decompout = (decompout..., _to_julia_vectors(decomppre[i]))
        end
    end
    return decompout
end

function topology(x::DiscreteFunction)
    # this checks for non-distributor dimensions and tacks them on in the right position
    distributordims = reverse(pyconvert(Tuple, x.o._distributor.dimensions))
    functiondims    = reverse(pyconvert(Tuple, x.o.dimensions))
    topopre = reverse(pyconvert(Tuple, x.o._distributor.topology))
    topoout = ()
    j = 1
    for i in 1:length(functiondims)
        if (j <= length(distributordims)) && pyeq(Bool, Py(functiondims[i]), Py(distributordims[j]))
            topoout = (topoout..., topopre[j])
            j = j+1
        else
            topoout = (topoout..., 1)
        end
    end
    return topoout
end

function mycoords(x::DiscreteFunction)
    # this checks for non-distributor dimensions and tacks them on in the right position
    distributordims = reverse(pyconvert(Tuple, x.o._distributor.dimensions))
    functiondims    = reverse(pyconvert(Tuple, x.o.dimensions))
    mycoordspre = reverse(pyconvert(Tuple, x.o._distributor.mycoords)) .+ 1
    mycoordsout = ()
    j = 1
    for i in 1:length(functiondims)
        if (j <= length(distributordims)) && pyeq(Bool, Py(functiondims[i]), Py(distributordims[j]))
            mycoordsout = (mycoordsout..., mycoordspre[j])
            j = j+1
        else
            mycoordsout = (mycoordsout..., 1)
        end
    end
    return mycoordsout
end

decomposition(x::DiscreteFunction) = one_based_decomposition(getdecomp(x))
decomposition_with_halo(x::DiscreteFunction) = one_based_decomposition(getdecompwithhalo(x))

data_with_halo(x::SparseDiscreteFunction{T,N,M}) where {T,N,M} = data_with_inhalo(x)
data(x::SparseDiscreteFunction{T,N,M}) where {T,N,M} = data_with_inhalo(x)
data(x::SubFunction{T,N,M}) where {T,N,M} = data_allocated(x)
# -->

"""
    coordinates(x::SparseDiscreteFunction)

Returns a Devito function associated with the coordinates of a sparse time function.
Note 1: contrary to typical Julia convention, coordinate order is from slow-to-fast (Python ordering).
Thus, for a 3D grid, the sparse time function coordinates would be ordered x,y,z.
Note 2: we need to handle complex data types, because coordinats are purely real
"""
coordinates(x::SparseDiscreteFunction{T,N,M}) where {T,N,M} = SubFunction{T,2,M}(x.o.coordinates)
coordinates(x::SparseDiscreteFunction{Complex{T},N,M}) where {T,N,M} = SubFunction{T,2,M}(x.o.coordinates)

"""
    coordinates_data(x::SparseDiscreteFunction)

Returns a Devito array associated with the coordinates of a sparse time function.
Note that contrary to typical Julia convention, coordinate order is from slow-to-fast (Python ordering).
Thus, for a 3D grid, the sparse time function coordinates would be ordered x,y,z.
"""
coordinates_data(x::SparseDiscreteFunction{T,N,M}) where {T,N,M} = data(coordinates(x))

export DevitoArray, localindices, SubFunction
function dimension(o::Py)
    if pyhasattr(o, "is_Dimension")
        if pytruth(o.is_Conditional)
            return ConditionalDimension(o)
        elseif pytruth(o.is_Stepping)
            return SteppingDimension(o)
        elseif pytruth(o.is_Space)
            return SpaceDimension(o)
        elseif pytruth(o.is_Time)
            return TimeDimension(o)
        elseif pytruth(o.is_Default)
            return DefaultDimension(o)
        elseif pytruth(o.is_Dimension)
            return Dimension(o)
        end
    end
    error("not implemented")
end

"""
    dimensions(x::Union{Grid,DiscreteFunction})

Returns a tuple with the dimensions associated with the Devito grid.
"""
function dimensions(x::Union{Grid{T,N},DiscreteFunction{T,N},AbstractSubDomain{N}}) where {T,N}
    ntuple(i->dimension(x.o.dimensions[N-i]), N)
end

"""
    inject(x::SparseDiscreteFunction; kwargs...)

Generate equations injecting an arbitrary expression into a field.

See: Generate equations injecting an arbitrary expression into a field.

# Example
```julia
x = SpaceDimension(name="x", spacing=Constant(name="h_x", value=5.0))
z = SpaceDimension(name="z", spacing=Constant(name="h_z", value=5.0))
grid = Grid(
    dimensions = (x,z),
    shape = (251,501), # assume x is first, z is second (i.e. z is fast in python)
    origin = (0.0,0.0),
    extent = (1250.0,2500.0),
    dtype = Float32)

time_range = 0.0f0:0.5f0:1000.0f0
src = SparseTimeFunction(name="src", grid=grid, npoint=1, nt=length(time_range))
src_term = inject(src; field=forward(p), expr=2*src)
```
"""
inject(x::SparseDiscreteFunction, args...; kwargs...) = Injection(Py(x).inject(args...; kwargs...))

"""
    interpolate(x::SparseDiscreteFunction; kwargs...)

Generate equations interpolating an arbitrary expression into self.

See: https://www.devitoproject.org/devito/sparsetimefunction.html#devito.types.SparseTimeFunction.interpolate

# Example
```julia
x = SpaceDimension(name="x", spacing=Constant(name="h_x", value=5.0))
z = SpaceDimension(name="z", spacing=Constant(name="h_z", value=5.0))
grid = Grid(
    dimensions = (z,x),
    shape = (501,251), # assume z is first, x is second
    origin = (0.0,0.0),
    extent = (2500.0,1250.0),
    dtype = Float32)

p = TimeFunction(name="p", grid=grid, time_order=2, space_order=8)

time_range = 0.0f0:0.5f0:1000.0f0
nz,nx,δz,δx = size(grid)...,spacing(grid)...
rec = SparseTimeFunction(name="rec", grid=grid, npoint=nx, nt=length(time_range))
rec_coords = coordinates_data(rec)
rec_coords[1,:] .= 10.0
rec_coords[2,:] .= δx*(0:nx-1)


rec_term = interpolate(rec, expr=p)
```
"""
interpolate(x::SparseDiscreteFunction; kwargs...) = Py(x).interpolate(; kwargs...)

"""
apply(    operator::Operator; kwargs...)

Execute the Devito operator, `Operator`.

See: https://www.devitoproject.org/devito/operator.html?highlight=apply#devito.operator.operator.Operator.apply

Note that this returns a `summary::Dict` of the action of applying the operator.  This contains information
such as the number of floating point operations executed per second.
"""
function apply(x::Operator, args...; kwargs...)
    _summary = Py(x).apply(args...; kwargs...)

    _pyconvert_maybe(::Type{T}, x) where {T} = pyis(x, pybuiltins.None) ? zero(T) : pyconvert(T, x)

    summary = Dict()
    for item in _summary.items()
        k = item[0]
        v = item[1]
        summary[k] = Dict(
            "time"=>_pyconvert_maybe(Float64, v[0]),
            "gflopss"=>_pyconvert_maybe(Float64, v[1]),
            "gpointss"=>_pyconvert_maybe(Float64, v[2]),
            "oi"=>_pyconvert_maybe(Float64, v[3]),
            "ops"=>_pyconvert_maybe(Float64, v[4]),
            "itershape"=>v[5])
    end

    summary["globals"] = Dict()
    if pycontains(_summary.globals, "fdlike")
        fdlike = _summary.globals.__getitem__("fdlike")
        summary["globals"]["fdlike"] = Dict(
            "time"=>_pyconvert_maybe(Float64, fdlike[0]),
            "gflopss"=>_pyconvert_maybe(Float64, fdlike[1]),
            "gpointss"=>_pyconvert_maybe(Float64, fdlike[2]),
            "oi"=>_pyconvert_maybe(Float64, fdlike[3]),
            "ops"=>_pyconvert_maybe(Float64, fdlike[4]),
            "itershape"=>fdlike[5])
    end

    if pycontains(_summary.globals, "vanilla")
        vanilla = _summary.globals.__getitem__("vanilla")
        summary["globals"]["vanilla"] = Dict(
            "time"=>_pyconvert_maybe(Float64, vanilla[0]),
            "gflopss"=>_pyconvert_maybe(Float64, vanilla[1]),
            "gpointss"=>_pyconvert_maybe(Float64, vanilla[2]),
            "oi"=>_pyconvert_maybe(Float64, vanilla[3]),
            "ops"=>_pyconvert_maybe(Float64, vanilla[4]),
            "itershape"=>vanilla[5])
    end
    summary
end

"""
    operator_timers(op::Operator)

Return an applied `Operator`'s Python profiler timers as a `Dict{String,Any}`. Top-level
values are elapsed seconds (`Float64`) — e.g. the devito-pro decoupler's `"decoupler-prepare"`
and `"decoupler-execute"` entries — or nested per-section timer dicts.
"""
function operator_timers(op::Operator)
    timers = Dict{String,Any}()
    for item in op.o._profiler.py_timers.items()
        timers[pyconvert(String, item[0])] = pyconvert(Any, item[1])
    end
    timers
end

"""
    operator_options(op::Operator)

Return an `Operator`'s compilation options as a `Dict{String,Any}` (mirrors the Python
operator's `_options`).
"""
function operator_options(op::Operator)
    options = Dict{String,Any}()
    for item in op.o._options.items()
        options[pyconvert(String, item[0])] = pyconvert(Any, item[1])
    end
    options
end

"""
    DevReal(x)
    DevImag(x)
    DevConj(x)

Symbolic real part, imaginary part, and conjugate of a complex-typed Devito expression `x`,
returned as devito symbolic nodes from `devito.finite_differences.differentiable` (*not* Julia
numbers). Use them inside Devito equations on complex-typed `Function`s: they emit correct C
code, whereas `sympy.re`/`im`/`conjugate` hit a devito assumption bug
(`AbstractSymbol._eval_is_imaginary` is `True` for complex dtypes, so sympy treats the Function
as purely imaginary).
"""
DevReal(x) = differentiable.Real(x)
DevImag(x) = differentiable.Imag(x)
DevConj(x) = differentiable.Conj(x)

# derivative function
"""
    Derivative(x::Union{Constant, Number}, args...; kwargs...)

Returns the derivative of a constant or number, which is zero.
"""
Derivative(x::Union{Constant, Number}, args...; kwargs...) = Py(0)


"""
    Derivative(x::Union{DiscreteFunction,Py}, args...; kwargs...)


    An unevaluated Derivative, which carries metadata (Dimensions,
    derivative order, etc) describing how the derivative will be expanded
    upon evaluation.

    Parameters
    ----------
    expr : expr-like
        Expression for which the Derivative is produced.
    dims : Dimension or tuple of Dimension
        Dimenions w.r.t. which to differentiate.
    fd_order : int or tuple of int, optional
        Coefficient discretization order. Note: this impacts the width of
        the resulting stencil. Defaults to 1.
    deriv_order: int or tuple of int, optional
        Derivative order. Defaults to 1.
    side : Side or tuple of Side, optional
        Side of the finite difference location, centered (at x), left (at x - 1)
        or right (at x +1). Defaults to ``centered``.
    transpose : Transpose, optional
        Forward (matvec=direct) or transpose (matvec=transpose) mode of the
        finite difference. Defaults to ``direct``.
    subs : dict, optional
        Substitutions to apply to the finite-difference expression after evaluation.
    x0 : dict, optional
        Origin (where the finite-difference is evaluated at) for the finite-difference
        scheme, e.g. Dict(x=> x, y => y + spacing(y)/2).

    Examples
    --------
    Creation

    ```julia
    using Devito
    grid = Grid((10, 10))
    y, x = dimensions(grid)
    u = Devito.Function(name="u", grid=grid, space_order=2)
    Derivative(u, x)
    
    # You can also specify the order as a keyword argument

    Derivative(u, x, deriv_order=2)
    
    # Or as a tuple

    Derivative(u, (x, 2))
    ```
    
"""
function Derivative(x::Union{DiscreteFunction,Py}, args...; kwargs...)
    # Convert x0 Dict keys from Julia AbstractDimension to Python Py objects
    kw = Dict{Symbol,Any}(kwargs)
    if haskey(kw, :x0) && kw[:x0] isa Dict
        # Build a native Python dict explicitly to avoid JlWrap issues
        py_x0 = pydict()
        for (k, v) in kw[:x0]
            py_x0[Py(k)] = Py(v)
        end
        kw[:x0] = py_x0
    end
    # Convert args that are AbstractDimension to Py
    py_args = map(a -> a isa AbstractDimension ? Py(a) : a, args)
    devito.Derivative(Py(x), py_args...; kw...)
end

# metaprograming for various derivative shorthands
for F in (:dx,:dy,:dz,:dxr,:dyr,:dzr,:dxl,:dyl,:dzl,:dxc,:dyc,:dzc,:dx2,:dy2,:dz2,:dxdy,:dxdz,:dydz,:laplacian)
    @eval begin
        $F(x::Union{DiscreteFunction,Py}, args...; kwargs...) = ( pyhasattr(Py(x),$(string(F))) ? Py(x).$F(args...; kwargs...) : Py(0) )
        $F(x::Union{Constant,Number}, args...; kwargs...) = Py(0)
        export $F
    end
end
"""
    dx(f::Union{DiscreteFunction,Py,Constant,Number}, args...; kwargs...)

Returns the symbol for the first derivative with respect to x if f is a Function with dimension x.
Otherwise returns 0.  Thus, the derivative of a function with respect to a dimension it doesn't have is zero, as is the derivative of a constant.
"""
function dx end

"""
    dy(f::DiscreteFunction, args...; kwargs...)

Returns the symbol for the first derivative with respect to y if f is a Function with dimension y.
Otherwise returns 0.  Thus, the derivative of a function with respect to a dimension it doesn't have is zero, as is the derivative of a constant.
"""
function dy end

"""
    dz(f::DiscreteFunction, args...; kwargs...)

Returns the symbol for the first derivative with respect to z if f is a Function with dimension z.
Otherwise returns 0.  Thus, the derivative of a function with respect to a dimension it doesn't have is zero, as is the derivative of a constant.
"""

function dz end

"""
    dxl(f::DiscreteFunction, args...; kwargs...)

Returns the symbol for the first backward one-sided derivative with respect to x if f is a Function with dimension x.
Otherwise returns 0.  Thus, the derivative of a function with respect to a dimension it doesn't have is zero, as is the derivative of a constant.
"""
function dxl end

"""
    dyl(f::DiscreteFunction, args...; kwargs...)

Returns the symbol for the first backward one-sided derivative with respect to y if f is a Function with dimension y.
Otherwise returns 0.  Thus, the derivative of a function with respect to a dimension it doesn't have is zero, as is the derivative of a constant.
"""
function dyl end

"""
    dzl(f::DiscreteFunction, args...; kwargs...)

Returns the symbol for the first backward one-sided derivative with respect to z if f is a Function with dimension y.
Otherwise returns 0.  Thus, the derivative of a function with respect to a dimension it doesn't have is zero, as is the derivative of a constant.
"""
function dzl end

"""
    dxr(f::DiscreteFunction, args...; kwargs...)

Returns the symbol for the first forward one-sided derivative with respect to x if f is a Function with dimension x.
Otherwise returns 0.  Thus, the derivative of a function with respect to a dimension it doesn't have is zero, as is the derivative of a constant.
"""
function dxr end

"""
    dyr(f::DiscreteFunction, args...; kwargs...)

Returns the symbol for the first forward one-sided derivative with respect to y if f is a Function with dimension y.
Otherwise returns 0.  Thus, the derivative of a function with respect to a dimension it doesn't have is zero, as is the derivative of a constant.
"""
function dyr end

"""
    dzr(f::DiscreteFunction, args...; kwargs...)

Returns the symbol for the first forward one-sided derivative with respect to z if f is a Function with dimension z.
Otherwise returns 0.  Thus, the derivative of a function with respect to a dimension it doesn't have is zero, as is the derivative of a constant.
"""
function dz end

"""
    dx2(f::Union{DiscreteFunction,Py,Constant,Number}, args...; kwargs...)

Returns the symbol for the second derivative with respect to x if f is a Function with dimension x.
Otherwise returns 0.  Thus, the derivative of a function with respect to a dimension it doesn't have is zero, as is the derivative of a constant.
"""
function dx2 end

"""
    dy2(f::DiscreteFunction, args...; kwargs...)

Returns the symbol for the second derivative with respect to y if f is a Function with dimension y.
Otherwise returns 0.  Thus, the derivative of a function with respect to a dimension it doesn't have is zero, as is the derivative of a constant.
"""
function dy2 end

# metaprograming for various derivatives
for F in (:dt,:dt2)
    @eval begin
        $F(x::Union{TimeFunction,Py}, args...; kwargs...) = Py(x).$F(args...; kwargs...)
        export $F
    end
end

"""
    dt(f::TimeFunction, args...; kwargs...)

Returns the symbol for the first time derivative of a time function
"""
function dt end

"""
    dt2(f::TimeFunction, args...; kwargs...)

Returns the symbol for the second time derivative of a time function
"""
function dt2 end

# metaprogramming for basic operations
for F in ( :+, :-, :*, :/, :^)
    @eval begin
        Base.$F(x::Real,y::Union{DiscreteFunction,Constant,AbstractDimension}) = $F(Py(x),Py(y))
        Base.$F(x::Union{DiscreteFunction,Constant,AbstractDimension}, y::Union{DiscreteFunction,Constant,AbstractDimension}) = $F(Py(x),Py(y))
        Base.$F(x::Union{DiscreteFunction,Constant,AbstractDimension}, y::Py) = $F(x.o,y)
        Base.$F(x::Py, y::Union{DiscreteFunction,Constant,AbstractDimension}) = $F(x,y.o)
        Base.$F(x::Union{DiscreteFunction,Constant,AbstractDimension}, y::Real) = $F(Py(x),Py(y))
    end
end

Base.:(-)(x::Union{AbstractDimension,DiscreteFunction,Py,Constant}) = -1*x
Base.:(+)(x::Union{AbstractDimension,DiscreteFunction,Py,Constant}) = x

# metaprogramming to access Devito dimension boolean attributes
for F in (:is_Dimension, :is_Space, :is_Time, :is_Default, :is_Custom, :is_Derived, :is_NonlinearDerived, :is_Sub, :is_Conditional, :is_Stepping, :is_Modulo, :is_Incr)
    @eval begin
        $F(x::AbstractDimension) = pytruth(x.o.$F)
        export $F
    end
end
# metaprogramming for devito conditionals
for (M,F) in ((:devito,:Ne),(:devito,:Gt),(:devito,:Ge),(:devito,:Lt),(:devito,:Le),(:devito,:CondEq),(:devito,:CondNe))
    @eval begin
        $F(x::Union{Real,DiscreteFunction,Py,AbstractDimension},y::Union{Real,DiscreteFunction,Py,AbstractDimension}) = $M.$F(Py(x),Py(y))
        export $F
    end
end

# metaprogramming for symbolic operations on Devito dimensions
for F in (:symbolic_min, :symbolic_max, :spacing, :symbolic_size)
    @eval begin
        $F(x::AbstractDimension) = Py(x).$F
        export $F
    end
end

"""
    symbolic_min(x::Dimension)

Symbol defining the minimum point of the Dimension
"""
function symbolic_min end

"""
    symbolic_max(x::Dimension)

Symbol defining the maximum point of the Dimension
"""
function symbolic_max end

"""
    spacing(x::Dimension)

Symbol representing the physical spacing along the Dimension.
"""
function spacing end

"""
    is_Derived(x::Dimension)

Returns true when dimension is derived, false when it is not
"""
function is_Derived end

"""
    symbolic_size(x::Dimension)

Symbol defining the size of the Dimension
"""
function symbolic_size end

# metaprograming for Devito functions taking variable number of arguments
for (M,F) in ((:devito,:Min), (:devito,:Max), (:sympy,:And))
    @eval begin
        $F(args...) = $M.$F((Py.(args))...)
        export $F
    end
end

"""
    Min(args...)

Can be used in a Devito.Eq to return the minimum of a collection of arguments
Example:
```julia
    eqmin = Eq(f,Min(g,1))
```
Is equivalent to f = Min(g,1) for Devito functions f,g
"""
function Min end

"""
    Max(args...)

Can be used in a Devito.Eq to return the minimum of a collection of arguments
Example:
```julia
    eqmax = Eq(f,Max(g,1))
```
Is equivalent to f = Max(g,1) for Devito functions f,g
"""
function Max end

# metaprograming for Devito mathematical operations ( more exist and may be added as required, find them at https://github.com/devitocodes/devito/blob/a8a33dc55ac3be008644c58a76b671028625679a/devito/finite_differences/elementary.py )

# these are broken out into four groups to help keep track of how they behave for unit testing

# functions defined on real numbers with equivalent in base
for F in (:cos, :sin, :tan, :sinh, :cosh, :tanh, :exp, :floor)
    @eval begin
        Base.$F(x::Union{AbstractDimension,DiscreteFunction,Py,Constant}) = devito.$F(Py(x))
    end
end
# functions defined on real numbers who are written differently in base
for F in (:Abs,:ceiling)
    @eval begin
        $F(x::Union{AbstractDimension,DiscreteFunction,Py,Constant}) = devito.$F(Py(x))
        export $F
    end
end
# functions defined on positive numbers with equivalent in base
for F in (:sqrt,)
    @eval begin
        Base.$F(x::Union{AbstractDimension,DiscreteFunction,Py,Constant}) = devito.$F(Py(x))
    end
end
# functions defined on positive numbers who are written differently in base
for F in (:ln,)
    @eval begin
        $F(x::Union{AbstractDimension,DiscreteFunction,Py,Constant}) = devito.$F(Py(x))
        export $F
    end
end

""" 
    Mod(x::AbstractDimension,y::Int)

Perform Modular division on a dimension
"""
Mod(x::Union{AbstractDimension,Py},y::Int) = sympy.Mod(Py(x),Py(y))
export Mod

"""function to return the sympy Or"""
sympy_or() = sympy.Or

"""Get symbolic representation for function index object"""
function Base.getindex(x::Union{TimeFunction,Function},args...)
   return utils.indexobj(x,reverse(args)...)
end

# helper functions for mapping arguments to python
shiftarg(x::Int) = x-1
shiftarg(x) = x

function pygetindex(x::Py,args...)
   return utils.indexobj(x,reverse(shiftarg.(args))...)
end

struct IndexedData
    o::Py
end

"""
The wrapped IndexedData object.
"""
indexed(x::DiscreteFunction) = IndexedData(x)
IndexedData(x::DiscreteFunction) = IndexedData(x.o.indexed)
Py(x::IndexedData) = x.o

Base.getindex(x::IndexedData,args...) = Indexed(pygetindex(x.o, args...))

struct Indexed
    o::Py
    Indexed(o) = ( pyhasattr(o, "is_Indexed") && pytruth(o.is_Indexed) ? new(o) : error("not indexed"))
end

Py(x::Indexed) = x.o

"""
    ccode(x::Operator; filename="")

Print the ccode associated with a devito operator.  
If filename is provided, writes ccode to disk using that filename
"""
function ccode(x::Operator; filename="")
   utils.ccode(x.o,filename)
   return nothing
end

"""
    SubDomain(name, instructions)

Create a subdomain by passing a list of instructions for each dimension.
Using an instruction with (nothing,) implies that the whole dimension should be used for that subdomain, as will ("middle",0,0)

Examples:
```julia
instructions = ("left",2),("middle",3,3)
SubDomain("subdomain_name",instructions)
```
or 
```julia
instructions = [("right",4),("middle",1,2)]
SubDomain("subdomain_name",instructions)
```
or
```julia
SubDomain("subdomain_name",("right",2),("left",1))
```
"""
SubDomain(name::String, instructions::Vector) = SubDomain(name, instructions...)
SubDomain(name::String, instructions::Tuple{Vararg{Tuple}}) = SubDomain(name, instructions...)

function SubDomain(name::String, instructions...)
    # copy and reverse instructions
    instructions = reverse(instructions)
    N = length(instructions)
    return SubDomain{N}(utils.subdom(name,instructions))    
end

struct Buffer
    o::Py
end

"""
    Buffer(value::Int)
Construct a devito buffer.  This may be used as a save= keyword argument in the construction of TimeFunctions.
"""
Buffer(value::Int) = Buffer(devito.Buffer(value))
Py(x::Buffer) = x.o

"""
    nsimplify(expr::Py; constants=(), tolerance=none, full=false, rational=none, rational_conversion="base10")

Wrapper around `sympy.nsimplify`.
Find a simple representation for a number or, if there are free symbols or
if ``rational=True``, then replace Floats with their Rational equivalents. If
no change is made and rational is not False then Floats will at least be
converted to Rationals.

# Explanation
For numerical expressions, a simple formula that numerically matches the
given numerical expression is sought (and the input should be possible
to evalf to a precision of at least 30 digits).
Optionally, a list of (rationally independent) constants to
include in the formula may be given.
A lower tolerance may be set to find less exact matches. If no tolerance
is given then the least precise value will set the tolerance (e.g. Floats
default to 15 digits of precision, so would be tolerance=10**-15).
With ``full=True``, a more extensive search is performed
(this is useful to find simpler numbers when the tolerance
is set low).
When converting to rational, if rational_conversion='base10' (the default), then
convert floats to rationals using their base-10 (string) representation.
When rational_conversion='exact' it uses the exact, base-2 representation.

See https://github.com/sympy/sympy/blob/52f606a503cea5e9588de14150ccb9f7f9ed4752/sympy/simplify/simplify.py .

# Examples:
```julia
nsimplify(π) # PyObject 314159265358979/100000000000000
```
```julia
nsimplify(π; tolerance=0.1) # PyObject 22/7
```
"""
nsimplify(expr::Py; constants=(), tolerance=nothing, full=false, rational=nothing, rational_conversion="base10") = sympy.nsimplify(expr, constants=constants, tolerance=tolerance, full=full, rational=rational, rational_conversion=rational_conversion)

nsimplify(x::Number; kwargs...) = nsimplify(Py(x); kwargs...)

"""
    solve(eq::Py, target::Py; kwargs...)

Algebraically rearrange an Eq w.r.t. a given symbol.
This is a wrapper around ``devito.solve``, which in turn is a wrapper around ``sympy.solve``.

# Parameters
* `eq::Py` expr-like. The equation to be rearranged.
* `target::Py` The symbol w.r.t. which the equation is rearranged. May be a `Function` or any other symbolic object.

## kwargs
* Symbolic optimizations applied while rearranging the equation. For more information. refer to `sympy.solve.__doc__`.
"""
solve(eq::Py, target::Py; kwargs...) = devito.solve(eq, target, kwargs...)

"""
    name(x::Union{SubDomain, DiscreteFunction, TimeFunction, Function, Constant, AbstractDimension, Operator})

returns the name of the Devito object
"""
name(x::Union{SubDomain, DiscreteFunction, Constant, AbstractDimension, Operator}) = pyconvert(String, x.o.name)

Base.isequal(x::Union{SubDomain, DiscreteFunction, Constant, AbstractDimension, Operator, Grid, Eq, Inc, Injection, SparseDiscreteFunction}, y::Union{SubDomain, DiscreteFunction, Constant, AbstractDimension, Operator, Grid, Eq, Inc, Injection, SparseDiscreteFunction}) = pyeq(Bool, Py(x), Py(y))

Base.hash(x::Union{SubDomain, DiscreteFunction, Constant, AbstractDimension, Operator, Grid, Eq, Inc, Injection}) = reinterpret(UInt, pyconvert(Int, pybuiltins.hash(Py(x))))

# metaprogramming for unary ops
for F in (:Byref, :Deref, :Cast)
    @eval begin
        struct $F
            o::Py
        end
        $F(base::Union{DiscreteFunction,IndexedData,Indexed,String}, kwargs...) = $F(devito.symbolics.$F(base, kwargs...))
        Py(x::$F) = x.o
        Base.convert(::Type{$F}, x::Py) = $F(x)
        export $F 
    end
end

"""
Symbolic representation of the C notation `&expr`.
"""
function Byref end

"""
Symbolic representation of the C notation `*expr`.
"""
function Deref end

"""
Symbolic representation of the C notation `(type)expr`.
"""
function Cast end

# metaprograming for various devito types for use in C
for F in (:Pointer,)
    @eval begin
        struct $F
            o::Py
        end
        $F(args...; kwargs...) = $F(devito.types.$F(args...; kwargs...))
        Py(x::$F) = x.o
        Base.convert(::Type{$F}, x::Py) = $F(x)
        export $F 
    end
end

"""
Symbolic representation of a pointer in C
"""
function Pointer end

# DevitoPro Stuff

struct ABox{N} <: Devito.AbstractSubDomain{N}
    o::Py
end

function ABox(src::Union{Devito.SparseTimeFunction,Nothing}, rcv::Union{Devito.SparseTimeFunction,Nothing}, vp::Devito.Function{T,N}, space_order::Int; kwargs...) where {T,N}
    if ~has_devitopro()
        error("ABox only supported with DevitoPro")
    end
    o = devitopro.ABox(src, rcv, vp, space_order; kwargs...)
    ABox{N}(o)
end

intersection(box::ABox{N}, sub::Devito.SubDomain{N}) where {N} = ABox{N}(Py(box).intersection(Py(sub)))

vp(abox::ABox) = pyis(abox.o.vp, pybuiltins.None) ? nothing : Devito.Function(abox.o.vp)
eps(abox::ABox) = pyis(abox.o.eps, pybuiltins.None) ? nothing : Devito.Function(abox.o.eps)
src(abox::ABox) = pyis(abox.o.src, pybuiltins.None) ? nothing : Devito.SparseTimeFunction(abox.o.src)
rcv(abox::ABox) = pyis(abox.o.rcv, pybuiltins.None) ? nothing : Devito.SparseTimeFunction(abox.o.rcv)
grid(abox::ABox) = Devito.grid(vp(abox))
function subdomains(abox::ABox{N}) where {N}
    dict = Dict()
    for dom in abox.o._subdomains
        dict[pyconvert(String, dom.name)] = SubDomain{N}(dom)
    end
    return dict
end
compute(abox::ABox; dt) = pyconvert(Array, abox.o._compute(; dt=dt))

export ABox

struct CCall
    o::Py
end

Py(x::CCall) = x.o

function CCall(name::String; header=nothing, header_dirs = (), libs = (), lib_dirs = (), target = "host", types = ())
    if ~has_devitopro()
        error("CCall only supported with DevitoPro")
    end
    cls = pytype(uppercasefirst(name), (devitopro.CCall,), pydict(Dict(
        "name" => name,
        "header" => header,
        "header_dirs" => header_dirs,
        "libs" => libs,
        "lib_dirs" => lib_dirs,
        "target" => target,
        "types" => types,
    )))
    CCall(cls)
end

name(x::CCall) = pyconvert(String, x.o.name)
header(x::CCall) = pyconvert(Union{String,Nothing}, x.o.header)
header_dirs(x::CCall) = pyconvert(Vector{String}, x.o.header_dirs)
libs(x::CCall) = pyconvert(Vector{String}, x.o.libs)
lib_dirs(x::CCall) = pyconvert(Vector{String}, x.o.lib_dirs)
target(x::CCall) = x.o.target
types(x::CCall) = x.o.types

(f::CCall)(args...; kwargs...) = f.o(args...; kwargs...)

export CCall

# Autotuning (devitotuner; DevitoPro only)

_pydict_maybe(x) = x === nothing ? nothing : pydict(x)

# devitotuner raises DevitotunerAccomplished when a sweep finishes; a non-compilable variant
# raises devito's CompilationError. Both mean "this tuning run is finished/skipped".
function _is_tuning_signal(e)
    e isa PythonCall.PyException || return false
    pyisinstance(e._v, devitotuner.exceptions.DevitotunerAccomplished) ||
        pyisinstance(e._v, devito.exceptions.CompilationError)
end

"""
    tuner_enabled(f, opname, outfile; opt, target, options, skip, fixed, errfile, mode)

Run `f` (a zero-arg function, typically a `do` block that builds and `apply`s an `Operator`)
inside devitotuner's `tuner_enabled` context manager, autotuning the operator named `opname`
and writing results to `outfile`. DevitoPro only.

devitotuner raises `DevitotunerAccomplished` when a sweep completes, and devito raises
`CompilationError` for a non-compilable variant; both are caught here (the run is treated as
finished/skipped) so callers need no Python-level exception handling. Returns `f()`'s value on
a normal run, or `nothing` when such a signal was caught.

`options`, `skip` and `fixed` accept a Julia `Dict`; the remaining keywords mirror
`devitotuner.tuner_enabled`.

# Example
```julia
summary = tuner_enabled("MyOperator_nlfwd", "results.json"; fixed=Dict("cire-schedule" => 0)) do
    op = Operator(eqns, subs=smap, name="MyOperator_nlfwd")
    apply(op)
end
```
"""
function tuner_enabled(f, opname::AbstractString, outfile::AbstractString;
                       opt=nothing, target=nothing, options=nothing, skip=nothing,
                       fixed=nothing, errfile=nothing, mode=nothing)
    pyisnull(devitotuner) && error("tuner_enabled requires devitotuner, which is only available with DevitoPro")
    cm = devitotuner.tuner_enabled(opname, outfile; opt=opt, target=target,
        options=_pydict_maybe(options), skip=_pydict_maybe(skip),
        fixed=_pydict_maybe(fixed), errfile=errfile, mode=mode)
    cm.__enter__()
    result = nothing
    try
        result = f()
    catch e
        _is_tuning_signal(e) || rethrow(e)
    finally
        cm.__exit__(pybuiltins.None, pybuiltins.None, pybuiltins.None)
    end
    result
end
export tuner_enabled

export Buffer, Constant, CoordSlowSparseFunction, Derivative, DevConj, DevImag, DevReal, DiscreteFunction, Grid
export Function, SparseFunction, SparseTimeFunction, SubDomain, TimeFunction, apply
export backward, ccode, configuration, configuration!, switchconfig, python_environment, python_environment!, coordinates, cleanup_decoupler, mpi_initialize_for_decoupler, mpi_is_initialized_for_decoupler, coordinates_data
export data, data_allocated, data_with_halo, data_with_inhalo, dimension, dimensions
export dx, dy, dz, evaluate, extent, forward, grid, halo, indexed, inject, interpolate
export localindices, localindices_with_halo, localindices_with_inhalo, name
export nsimplify, origin, csize_allocated, size_with_halo, simplify, solve, space_order, spacing, spacing_map
export step, subdomains, subs, thickness, value, value!

end
