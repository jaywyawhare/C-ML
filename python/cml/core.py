"""Core CML functionality."""

from __future__ import annotations
from typing import Union, Optional, Tuple
import functools
import operator
import numpy as np
from cml._cml_lib import ffi, lib


def _get_lib():
    """Return the loaded CFFI ``lib`` handle (compat accessor used by submodules)."""
    return lib


def _get_ffi():
    """Return the CFFI ``ffi`` instance."""
    return ffi


def _lends_temporaries(op):
    """Decorate an op built from several C ops so the graph frees the intermediate results."""
    @functools.wraps(op)
    def call(*args, **kwargs):
        """Run ``op`` while its results are lent to the graph."""
        lent = lib.tensor_lend_results(1)
        try:
            return op(*args, **kwargs)
        finally:
            lib.tensor_lend_results(lent)
    return call


DEVICE_CPU = 0
DEVICE_CUDA = 1
DEVICE_METAL = 2
DEVICE_ROCM = 3
DEVICE_SIM_GPU = 4
DEVICE_AUTO = 5

DEVICE_NAMES = {
    DEVICE_CPU: "CPU",
    DEVICE_CUDA: "CUDA",
    DEVICE_METAL: "Metal",
    DEVICE_ROCM: "ROCm",
    DEVICE_SIM_GPU: "SimGPU",
    DEVICE_AUTO: "Auto",
}

DTYPE_FLOAT32 = 0
DTYPE_FLOAT64 = 1
DTYPE_INT32 = 2
DTYPE_INT64 = 3
DTYPE_BOOL = 4
DTYPE_FLOAT16 = 5
DTYPE_BFLOAT16 = 6
DTYPE_INT8 = 7
DTYPE_UINT8 = 8
DTYPE_INT16 = 9
DTYPE_UINT16 = 10
DTYPE_UINT32 = 11
DTYPE_UINT64 = 12
DTYPE_COMPLEX64 = 17
DTYPE_COMPLEX128 = 18

DTYPE_NAMES = {
    DTYPE_FLOAT32: "float32",
    DTYPE_FLOAT64: "float64",
    DTYPE_INT32: "int32",
    DTYPE_INT64: "int64",
    DTYPE_BOOL: "bool",
    DTYPE_FLOAT16: "float16",
    DTYPE_BFLOAT16: "bfloat16",
    DTYPE_INT8: "int8",
    DTYPE_UINT8: "uint8",
    DTYPE_INT16: "int16",
    DTYPE_UINT16: "uint16",
    DTYPE_UINT32: "uint32",
    DTYPE_UINT64: "uint64",
    DTYPE_COMPLEX64: "complex64",
    DTYPE_COMPLEX128: "complex128",
}

DTYPE_TO_NUMPY = {
    DTYPE_FLOAT32: np.float32,
    DTYPE_FLOAT64: np.float64,
    DTYPE_INT32: np.int32,
    DTYPE_INT64: np.int64,
    DTYPE_BOOL: np.bool_,
    DTYPE_FLOAT16: np.float16,
    DTYPE_INT8: np.int8,
    DTYPE_UINT8: np.uint8,
    DTYPE_INT16: np.int16,
    DTYPE_UINT16: np.uint16,
    DTYPE_UINT32: np.uint32,
    DTYPE_UINT64: np.uint64,
    DTYPE_COMPLEX64: np.complex64,
    DTYPE_COMPLEX128: np.complex128,
}

NUMPY_TO_DTYPE = {v: k for k, v in DTYPE_TO_NUMPY.items()}

_PARALLEL_COPY_BYTES = 1 << 20


def init():
    """Initialize the CML C runtime; call once before creating tensors."""
    lib.cml_init()


def reset_graph():
    """Reset the global autograd/IR state and drop all execution caches.

    Training resets its own step graph. Call this only between training different models,
    after releasing the previous one (``del model, opt``), never mid-step.
    """
    lib.cml_reset_ir_context()


def cleanup():
    """Tear down the CML C runtime and release its global resources."""
    lib.cml_cleanup()


def seed(s):
    """Seed both the C RNG and numpy's RNG for reproducible results."""
    lib.cml_seed(int(s))
    np.random.seed(s)


def get_device():
    """Return the current default device id used for new tensors."""
    return lib.cml_get_default_device()


def set_device(device: int):
    """Set the default device for new tensors; warns and keeps CPU if unavailable."""
    try:
        lib.cml_set_default_device(device)
    except (AttributeError, Exception):
        if device != DEVICE_CPU:
            import warnings
            warnings.warn(f"Device {DEVICE_NAMES.get(device, device)} not available, using CPU")


def get_dtype():
    """Return the current default dtype id used for new tensors."""
    return lib.cml_get_default_dtype()


def set_dtype(dtype):
    """Set the default dtype for new tensors."""
    lib.cml_set_default_dtype(dtype)


def _make_config(dtype=None, device=None):
    """Build a C ``TensorConfig`` for a factory call, defaulting dtype to the
    global default and leaving device unset (C side picks the default)."""
    config = ffi.new("TensorConfig*")
    if dtype is not None:
        config.dtype = dtype
        config.has_dtype = True
    else:
        config.dtype = lib.cml_get_default_dtype()
        config.has_dtype = True
    if device is not None:
        config.device = device
        config.has_device = True
    else:
        config.has_device = False
    return config


def _coerce_shape(shape):
    """Normalize a shape arg (int or sequence) to a list of ints."""
    if isinstance(shape, int):
        shape = [shape]
    return list(shape)


def _validate_shape(shape):
    """Coerce and validate a shape: non-empty, all int, all non-negative."""
    shape = _coerce_shape(shape)
    if not shape:
        raise ValueError("shape must be non-empty")
    for i, dim in enumerate(shape):
        if not isinstance(dim, int):
            raise TypeError(f"shape[{i}] must be int, got {type(dim).__name__}")
        if dim < 0:
            raise ValueError(f"shape[{i}] must be non-negative, got {dim}")
    return shape


def _validate_dtype(dtype):
    """Resolve a dtype (None, name string, or id) to a supported dtype id;
    defaults to float32 and raises on anything unrecognized."""
    if dtype is None:
        return DTYPE_FLOAT32
    if isinstance(dtype, str):
        name = dtype.lower()
        rev = {v: k for k, v in DTYPE_NAMES.items()}
        if name not in rev:
            raise ValueError(f"unsupported dtype string: {dtype!r}")
        return rev[name]
    if dtype not in DTYPE_TO_NUMPY:
        raise ValueError(f"unsupported dtype id: {dtype}")
    return dtype


def _create(lib_fn, shape, dtype, device, *extra_args):
    """Shared factory helper: validate shape/dtype, build config, and wrap the
    C tensor returned by ``lib_fn``. ``extra_args`` are appended after config."""
    shape = _validate_shape(shape)
    dtype = _validate_dtype(dtype)
    shape_array = ffi.new("int[]", shape)
    config = _make_config(dtype, device)
    args = [shape_array, len(shape), config] + list(extra_args)
    return Tensor(lib_fn(*args))


_CMP_UOPS = {
    operator.lt: "uop_cmplt",
    operator.gt: "uop_cmpgt",
    operator.le: "uop_cmple",
    operator.ge: "uop_cmpge",
    operator.ne: "uop_cmpne",
}


def _cmp(self, other, op):
    """Lazy elementwise comparison as a float32 0/1 mask (the C op yields bool)."""
    other = Tensor._as_operand(other, DTYPE_FLOAT32)
    if other is None:
        return NotImplemented
    mask = _wrap(getattr(lib, _CMP_UOPS[op])(self._tensor, other._tensor))
    return _wrap(lib.cml_cast(mask._tensor, DTYPE_FLOAT32))


def tensor(data, dtype=None, device=None, requires_grad=False) -> "Tensor":
    """PyTorch/numpy-style tensor factory.

    ``cml.tensor([[1, 2], [3, 4]])`` builds a tensor from (nested) lists, a
    scalar, a tuple, or a numpy array.
    """
    return Tensor(data, dtype=dtype, device=device, requires_grad=requires_grad)


@_lends_temporaries
def einsum(equation: str, *operands) -> "Tensor":
    """NumPy-style ``einsum("ij,jk->ik", a, b)`` over Tensor operands."""
    ops = [o if isinstance(o, Tensor) else Tensor(o) for o in operands]
    arr = ffi.new("Tensor*[]", [o._tensor for o in ops])
    out = lib.cml_einsum(equation.encode(), arr, len(ops))
    if out == ffi.NULL:
        raise ValueError(f"einsum: invalid equation {equation!r} or operand shapes")
    return Tensor(out)


def where(condition, x, y) -> "Tensor":
    """NumPy/torch-style ``where(cond, x, y)``."""
    ct = condition if isinstance(condition, Tensor) \
        else Tensor(np.asarray(condition, dtype=np.float32))
    xt = x if isinstance(x, Tensor) else Tensor(np.asarray(x, dtype=np.float32))
    yt = y if isinstance(y, Tensor) else Tensor(np.asarray(y, dtype=np.float32))
    return Tensor(lib.cml_where(ct._tensor, xt._tensor, yt._tensor))


def scatter_add(index, src, dim, dim_size) -> "Tensor":
    """Segment-sum: add each `src` element into a fresh zero tensor of length
    `dim_size` at the position in `index` along `dim` - equivalent to
    ``torch.zeros(dim_size).scatter_add_(dim, index, src)``."""
    idx = index if isinstance(index, Tensor) else Tensor(index)
    s = src if isinstance(src, Tensor) else Tensor(src)
    return Tensor(lib.uop_scatter_add(idx._tensor, s._tensor, int(dim), int(dim_size)))


_PROMOTE_RANK = {
    DTYPE_BOOL: 0,
    DTYPE_INT8: 1,
    DTYPE_UINT8: 2,
    DTYPE_INT32: 3,
    DTYPE_INT64: 4,
    DTYPE_FLOAT16: 5,
    DTYPE_BFLOAT16: 6,
    DTYPE_FLOAT32: 7,
    DTYPE_FLOAT64: 8,
}


def result_type(a, b) -> int:
    """DType produced by a binary op mixing dtypes ``a`` and ``b`` (torch
    ``torch.result_type``). Accepts dtype ids or Tensors."""
    da = a.dtype if isinstance(a, Tensor) else a
    db = b.dtype if isinstance(b, Tensor) else b
    ra = _PROMOTE_RANK.get(da)
    rb = _PROMOTE_RANK.get(db)
    if ra is None or rb is None:
        raise ValueError(f"result_type: unsupported dtype(s): {da}, {db}")
    return da if ra >= rb else db


def pad(x, pad_widths, mode: str = "constant", value: float = 0.0) -> "Tensor":
    """Pad a tensor (``torch.nn.functional.pad``-style).

    Accepts either an int (symmetric padding on every dim), a flat sequence of
    2*ndim ints interpreted as ``(before, after)`` pairs starting from the LAST
    dim (torch order), or a nested sequence of per-dim ``(before, after)``
    pairs in dim order (numpy order).
    """
    t = x if isinstance(x, Tensor) else Tensor(x)
    return t.pad(pad_widths, mode=mode, value=value)


_new = object.__new__
_CData = ffi.CData
_pin = lib.tensor_pin
_arith = lib.cml_arith
_arith_float = lib.cml_arith_float
_arith_int = lib.cml_arith_int
_ARITH_FNS = (lib.cml_add, lib.cml_sub, lib.cml_mul, lib.cml_div)


def _wrap(c_tensor) -> "Tensor":
    """Wrap a new reference to a C tensor returned by an op."""
    out = _new(Tensor)
    out._tensor = c_tensor
    _pin(c_tensor)
    return out


_COPY_CONFIGS = {dt: ffi.new("TensorConfig*", {"dtype": dt, "has_dtype": True})
                 for dt in DTYPE_TO_NUMPY}


def _copy_array(arr, dtype=None):
    """New C tensor holding a copy of a numpy array as ``dtype`` (default float32)."""
    dtype = _validate_dtype(dtype)
    arr = np.ascontiguousarray(arr, DTYPE_TO_NUMPY[dtype])
    if arr.size == 0:
        raise ValueError("from_numpy: array must contain at least one element")
    c_tensor = lib.tensor_from_data(ffi.from_buffer(arr), arr.shape, arr.ndim, _COPY_CONFIGS[dtype])
    if not c_tensor:
        raise RuntimeError("Failed to create tensor from numpy array")
    lib.tensor_track_writes(c_tensor)
    return c_tensor


class Tensor:
    _tensor = None
    _shape_cache: Optional[Tuple[int, ...]] = None
    _borrowed = False

    def __init__(self, data=None, dtype=None, device=None, requires_grad=False):
        """Create a tensor from a scalar, (nested) list, tuple or numpy array.

        An existing C tensor handle (a CFFI pointer) is wrapped as is.
        """
        if isinstance(data, _CData):
            self._tensor = data
            _pin(data)
            return
        if data is None:
            self._tensor = ffi.NULL
            return

        self._tensor = _copy_array(data if isinstance(data, np.ndarray) else np.asarray(data), dtype)
        _pin(self._tensor)
        if requires_grad:
            self.requires_grad = True
        if device is not None:
            moved = self.to(device=device)
            if moved is not self:
                self._tensor, moved._tensor = moved._tensor, self._tensor

    @classmethod
    def borrow(cls, c_tensor):
        """Wrap a C tensor handle owned elsewhere (e.g. a module parameter); never released here."""
        obj = cls.__new__(cls)
        obj._borrowed = True
        obj._tensor = c_tensor if c_tensor is not None else ffi.NULL
        return obj

    def __del__(self, _release=lib.tensor_release):
        """Release this wrapper's external reference to the C tensor (unless borrowed)."""
        c_tensor = self._tensor
        if c_tensor is not None and not self._borrowed:
            _release(c_tensor)

    @staticmethod
    def _as_operand(other, dtype=None):
        """Coerce a binary-op operand to a Tensor, or None for unsupported types.

        A scalar becomes a 1-element tensor of ``dtype``, except that a float scalar
        meeting an integral dtype becomes float32.
        """
        if isinstance(other, Tensor):
            return other
        if isinstance(other, (bool, int, float)):
            if dtype is None:
                dtype = DTYPE_FLOAT32
            elif isinstance(other, float) and dtype not in (DTYPE_FLOAT32, DTYPE_FLOAT64):
                dtype = DTYPE_FLOAT32
            scalar = (lib.tensor_scalar if dtype in (DTYPE_FLOAT32, DTYPE_FLOAT64)
                      else lib.tensor_scalar_int)
            try:
                shared = scalar(other, dtype)
            except OverflowError:
                shared = None
            if shared:
                return Tensor.borrow(shared)
            if dtype in DTYPE_TO_NUMPY:
                return Tensor.from_numpy(
                    np.array([other], dtype=np.dtype(DTYPE_NAMES[dtype])),
                    dtype=dtype)
            return Tensor.from_numpy(
                np.array([float(other)], dtype=np.float32)).cast(dtype)
        return None

    def _promoted_dtype(self, other):
        """Common dtype of a binary op with ``other``, or None if unsupported.

        Python scalars adopt the tensor's dtype, except that a float scalar widens an
        integral tensor to float32 (torch's rule)."""
        if isinstance(other, Tensor):
            return result_type(self.dtype, other.dtype)
        if not isinstance(other, (bool, int, float)):
            return None
        if isinstance(other, float) and self.dtype not in (DTYPE_FLOAT32, DTYPE_FLOAT64):
            return DTYPE_FLOAT32
        return self.dtype

    @staticmethod
    def _cast_operand(x, dt):
        """``x`` as a tensor of dtype ``dt``; scalars become a 1-element tensor."""
        if not isinstance(x, Tensor):
            return Tensor._as_operand(x, dt)
        return x if x.dtype == dt else x.cast(dt)

    def _arith(self, op, other, reflected=False):
        """``self <op> other``, or ``other <op> self``, in one C call when no promotion is needed."""
        try:
            if isinstance(other, Tensor):
                c = _arith(op, self._tensor, other._tensor)
            elif isinstance(other, float):
                c = _arith_float(op, self._tensor, other, reflected)
            elif isinstance(other, int):
                c = _arith_int(op, self._tensor, other, reflected)
            else:
                return NotImplemented
        except OverflowError:
            c = None
        if not c:
            return self._binary(other, _ARITH_FNS[op], reflected)
        out = _new(Tensor)
        out._tensor = c
        return out

    def _binary(self, other, lib_fn, reflected=False):
        """``self <op> other`` with both operands promoted to one dtype."""
        dt = self._promoted_dtype(other)
        if dt is None:
            return NotImplemented
        a = Tensor._cast_operand(self, dt)
        b = Tensor._cast_operand(other, dt)
        if reflected:
            a, b = b, a
        return Tensor(lib_fn(a._tensor, b._tensor))

    def __add__(self, other):
        """Elementwise add (torch.Tensor.add / ``+``)."""
        return self._arith(0, other)

    def __radd__(self, other):
        """Reflected add; addition commutes, so equals ``__add__``."""
        return self._arith(0, other)

    def __sub__(self, other):
        """Elementwise subtract (torch.Tensor.sub / ``-``)."""
        return self._arith(1, other)

    def __rsub__(self, other):
        """Reflected subtract: ``other - self``."""
        return self._arith(1, other, True)

    def __mul__(self, other):
        """Elementwise multiply (torch.Tensor.mul / ``*``)."""
        return self._arith(2, other)

    def __rmul__(self, other):
        """Reflected multiply; multiplication commutes, so equals ``__mul__``."""
        return self._arith(2, other)

    def __truediv__(self, other):
        """Elementwise true division (torch.Tensor.div / ``/``)."""
        return self._arith(3, other)

    def __rtruediv__(self, other):
        """Reflected division: ``other / self``."""
        return self._arith(3, other, True)

    def __matmul__(self, other):
        """Matrix product (torch.Tensor.matmul / ``@``)."""
        if isinstance(other, Tensor):
            return Tensor(lib.cml_matmul(self._tensor, other._tensor))
        return NotImplemented

    @property
    def shape(self) -> Tuple[int, ...]:
        """Shape as a tuple of ints; ``()`` for a null tensor. Cached after first read."""
        if self._shape_cache is not None:
            return self._shape_cache
        if not self._tensor:
            return ()
        ndim = self._tensor.ndim
        if ndim == 0:
            self._shape_cache = ()
            return ()
        shape_ptr = self._tensor.shape
        if shape_ptr == ffi.NULL:
            return ()
        self._shape_cache = tuple(shape_ptr[0:ndim])
        return self._shape_cache

    @property
    def ndim(self) -> int:
        """Number of dimensions; 0 for a null tensor."""
        if not self._tensor:
            return 0
        return self._tensor.ndim

    @property
    def numel(self) -> int:
        """Total element count (torch.Tensor.numel)."""
        if not self._tensor:
            return 0
        return self._tensor.numel

    @property
    def size(self) -> int:
        """Total element count; alias of ``numel`` (note: not torch's shape accessor)."""
        return self.numel

    @property
    def dtype(self) -> int:
        """Dtype id of this tensor; float32 for a null tensor."""
        if not self._tensor:
            return DTYPE_FLOAT32
        return self._tensor.dtype

    @property
    def device(self) -> int:
        """Device id this tensor lives on; CPU for a null tensor."""
        if not self._tensor:
            return DEVICE_CPU
        return self._tensor.device

    @property
    def requires_grad(self) -> bool:
        """Whether autograd tracks this tensor (torch.Tensor.requires_grad)."""
        if not self._tensor:
            return False
        return self._tensor.requires_grad

    @requires_grad.setter
    def requires_grad(self, value: bool):
        """Enable/disable autograd tracking for this tensor."""
        if self._tensor:
            lib.cml_set_requires_grad(self._tensor, value)

    def requires_grad_(self, requires_grad: bool = True) -> "Tensor":
        """In-place set of ``requires_grad``; returns self (torch.Tensor.requires_grad_)."""
        self.requires_grad = requires_grad
        return self

    @property
    def grad(self) -> Optional["Tensor"]:
        """Accumulated gradient as a non-owning view, or None if unset."""
        if not self._tensor:
            return None
        grad_ptr = self._tensor.grad
        if grad_ptr == ffi.NULL:
            return None
        return _TensorView(grad_ptr)

    @property
    def is_contiguous(self) -> bool:
        """Whether the underlying buffer is C-contiguous (torch.Tensor.is_contiguous)."""
        if not self._tensor:
            return True
        return lib.tensor_is_contiguous(self._tensor)

    def is_scalar(self) -> bool:
        """Whether this is a scalar (0-d) tensor."""
        if not self._tensor:
            return False
        return lib.tensor_is_scalar(self._tensor)

    def item(self) -> float:
        """Return the single element as a Python float (torch.Tensor.item); raises
        unless the tensor has exactly one element."""
        if self.numel != 1:
            raise ValueError(
                f"only one element tensors can be converted to Python scalars, got {self.numel} elements"
            )
        return lib.tensor_get_float(self._tensor, 0)

    def reshape(self, *new_shape):
        """Return a tensor with the same data and a new shape (torch.Tensor.reshape).
        Accepts dims as varargs or a single list/tuple."""
        if len(new_shape) == 1 and isinstance(new_shape[0], (list, tuple)):
            new_shape = new_shape[0]
        shape_array = ffi.new("int[]", new_shape)
        return Tensor(lib.cml_reshape(self._tensor, shape_array, len(new_shape)))

    def view(self, *new_shape) -> "Tensor":
        """Reshape alias (torch.Tensor.view)."""
        return self.reshape(*new_shape)

    def slice(self, start: int, stop: int) -> "Tensor":
        """Contiguous slice [start, stop) along dim 0, like tensor[start:stop]."""
        nd = self.ndim
        shape = self.shape
        if nd < 1:
            raise ValueError("slice requires at least a 1-D tensor")
        n = shape[0]
        if start < 0:
            start += n
        if stop < 0:
            stop += n
        start = max(0, min(start, n))
        stop = max(start, min(stop, n))
        starts = ffi.new("int[]", [start] + [0] * (nd - 1))
        ends = ffi.new("int[]", [stop] + list(shape[1:]))
        return Tensor(lib.uop_shrink(self._tensor, starts, ends, nd))

    def index_select(self, indices, dim: int = 0) -> "Tensor":
        """Slices along ``dim`` at the given indices (torch.index_select)."""
        idx = indices if isinstance(indices, Tensor) else Tensor([float(i) for i in indices])
        return Tensor(lib.tensor_index_select(self._tensor, int(dim), idx._tensor))

    def narrow(self, dim: int, start: int, length: int) -> "Tensor":
        """``length`` elements of ``dim`` starting at ``start`` (torch.narrow)."""
        return Tensor(lib.tensor_narrow(self._tensor, int(dim), int(start), int(length)))

    def movedim(self, source: int, destination: int) -> "Tensor":
        """Move the axis at ``source`` to ``destination`` (torch.movedim)."""
        return Tensor(lib.tensor_movedim(self._tensor, int(source), int(destination)))

    def swapaxes(self, axis0: int, axis1: int) -> "Tensor":
        """Swap two axes (torch.swapaxes / np.swapaxes)."""
        return Tensor(lib.tensor_swapaxes(self._tensor, int(axis0), int(axis1)))

    def transpose(self, dim0=0, dim1=1):
        """Swap two dimensions (torch.Tensor.transpose)."""
        return Tensor(lib.cml_transpose(self._tensor, dim0, dim1))

    @property
    def T(self) -> "Tensor":
        """Transpose of the first two dims (torch.Tensor.T for 2-D tensors)."""
        return self.transpose(0, 1)

    def _tiled(self, lib_fn, repeats) -> "Tensor":
        """Apply a tiling op; ``repeats`` is the varargs tuple or a 1-tuple of a sequence."""
        if len(repeats) == 1 and isinstance(repeats[0], (list, tuple)):
            repeats = tuple(repeats[0])
        arr = ffi.new("int[]", [int(r) for r in repeats])
        return Tensor(lib_fn(self._tensor, arr, len(repeats)))

    def repeat(self, *repeats) -> "Tensor":
        """Tile the tensor `repeats[d]` times along each dim (torch.Tensor.repeat / np.tile)."""
        return self._tiled(lib.cml_repeat, repeats)

    def tile(self, *repeats) -> "Tensor":
        """Alias of repeat: tile along each dim."""
        return self._tiled(lib.uop_tile, repeats)

    def tril(self, diagonal: int = 0) -> "Tensor":
        """Lower-triangular part, zeroing everything above the k-th diagonal."""
        return Tensor(lib.cml_tril(self._tensor, int(diagonal)))

    def triu(self, diagonal: int = 0) -> "Tensor":
        """Upper-triangular part, zeroing everything below the k-th diagonal."""
        return Tensor(lib.cml_triu(self._tensor, int(diagonal)))

    def diag(self, offset: int = 0) -> "Tensor":
        """Diagonal of a 2-D tensor, or a diagonal matrix from a 1-D tensor."""
        return Tensor(lib.uop_diag(self._tensor, int(offset)))

    def trace(self) -> "Tensor":
        """Sum along the main diagonal of a 2-D tensor."""
        return Tensor(lib.uop_trace(self._tensor))

    def gather(self, dim: int, index) -> "Tensor":
        """Gather along `dim`: whole slices for a 1-D index, else per element (torch.gather)."""
        idx = index if isinstance(index, Tensor) else Tensor(index)
        return Tensor(lib.tensor_gather(self._tensor, idx._tensor, int(dim)))

    def permute(self, *dims) -> "Tensor":
        """Reorder dimensions (torch.Tensor.permute / np.transpose)."""
        if len(dims) == 1 and isinstance(dims[0], (list, tuple)):
            dims = tuple(dims[0])
        perm = ffi.new("int[]", [int(d) for d in dims])
        params = ffi.new("PermuteParams*", {"perm": perm, "num_dims": len(dims)})
        return Tensor(lib.uop_permute(self._tensor, params))

    def expand(self, *shape) -> "Tensor":
        """Broadcast to a larger shape without copying (torch.Tensor.expand)."""
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        ns = ffi.new("int[]", [int(d) for d in shape])
        params = ffi.new("ExpandParams*", {"new_shape": ns, "new_ndim": len(shape)})
        return Tensor(lib.uop_expand(self._tensor, params))

    def log_softmax(self, dim: int = 1) -> "Tensor":
        """Log of the softmax along `dim` (log(softmax(x)))."""
        return self.softmax(dim).log()

    def norm(self, p: int = 2, dim=None) -> "Tensor":
        """L2 (Frobenius) norm over all elements, or along `dim` if given."""
        if p != 2:
            raise NotImplementedError("Tensor.norm currently supports p=2 only")
        sq = self * self
        if dim is None:
            return Tensor(lib.uop_sum(sq._tensor, ffi.NULL)).sqrt()
        return sq.sum(dim).sqrt()

    def outer(self, other: "Tensor") -> "Tensor":
        """Outer product of two 1-D tensors -> [len(self), len(other)]."""
        o = other if isinstance(other, Tensor) else Tensor(other)
        a = self.reshape(self.numel, 1)
        b = o.reshape(1, o.numel)
        return a * b

    def sum(self, dim=-1, keepdim=False):
        """Sum over ``dim`` (torch.Tensor.sum)."""
        return Tensor(lib.cml_sum(self._tensor, dim, keepdim))

    def mean(self, dim=-1, keepdim=False):
        """Arithmetic mean over ``dim`` (torch.Tensor.mean)."""
        return Tensor(lib.cml_mean(self._tensor, dim, keepdim))

    def max(self, dim=-1, keepdim=False):
        """Maximum values over ``dim`` (torch.Tensor.max; values only)."""
        return Tensor(lib.cml_max(self._tensor, dim, keepdim))

    def min(self, dim=-1, keepdim=False):
        """Minimum values over ``dim`` (torch.Tensor.min; values only)."""
        return Tensor(lib.cml_min(self._tensor, dim, keepdim))

    def prod(self, dim=-1, keepdim=False):
        """Product over ``dim`` (torch.Tensor.prod)."""
        return Tensor(lib.cml_prod(self._tensor, dim, keepdim))

    def argmax(self, dim=-1):
        """Indices of the maxima along ``dim`` (torch.Tensor.argmax)."""
        return Tensor(lib.cml_argmax(self._tensor, dim))

    def argmin(self, dim=-1):
        """Indices of the minima along ``dim`` (torch.Tensor.argmin)."""
        return Tensor(lib.cml_argmin(self._tensor, dim))

    def var(self, dim=-1, unbiased=True, keepdim=False):
        """Variance over ``dim`` (torch.Tensor.var); ``unbiased`` uses Bessel's N-1."""
        return Tensor(lib.cml_var(self._tensor, dim, unbiased, keepdim))

    def std(self, dim=-1, unbiased=True, keepdim=False):
        """Standard deviation over ``dim`` (torch.Tensor.std)."""
        return Tensor(lib.cml_std(self._tensor, dim, unbiased, keepdim))

    def softmax(self, dim=1):
        """Softmax along ``dim`` (torch.Tensor.softmax)."""
        return Tensor(lib.cml_softmax(self._tensor, dim))

    def pow(self, other):
        """Elementwise power (torch.Tensor.pow); tensor or scalar exponent."""
        if isinstance(other, Tensor):
            return Tensor(lib.cml_pow(self._tensor, other._tensor))
        return self.__pow__(other)

    def clamp(self, min_val, max_val):
        """Clamp elements into ``[min_val, max_val]`` (torch.Tensor.clamp)."""
        return Tensor(lib.cml_clamp(self._tensor, float(min_val), float(max_val)))

    def clone(self):
        """Deep copy that stays in the autograd graph (torch.Tensor.clone)."""
        return Tensor(lib.cml_clone(self._tensor))

    def detach(self):
        """Return a view detached from the autograd graph (torch.Tensor.detach)."""
        return Tensor(lib.cml_detach(self._tensor))

    def contiguous(self) -> "Tensor":
        """Return a C-contiguous copy, or self if already contiguous."""
        if self.is_contiguous:
            return self
        return Tensor(lib.cml_contiguous(self._tensor))

    def squeeze(self, dim: Optional[int] = None) -> "Tensor":
        """Remove size-1 dims, or just ``dim`` if given (torch.Tensor.squeeze)."""
        if dim is None:
            dim = -1
        return Tensor(lib.cml_squeeze(self._tensor, dim))

    def unsqueeze(self, dim: int) -> "Tensor":
        """Insert a size-1 dim at ``dim`` (torch.Tensor.unsqueeze)."""
        return Tensor(lib.cml_unsqueeze(self._tensor, dim))

    def flip(self, dim: int) -> "Tensor":
        """Reverse the order of elements along ``dim`` (torch.Tensor.flip)."""
        return Tensor(lib.cml_flip(self._tensor, dim))

    def sort(self, dim: int = -1, descending: bool = False) -> "Tensor":
        """Sorted values along ``dim`` (torch.Tensor.sort; values only)."""
        return Tensor(lib.cml_sort(self._tensor, dim, descending))

    def cast(self, dtype: int) -> "Tensor":
        """Cast to another dtype (torch.Tensor.to with a dtype)."""
        return Tensor(lib.cml_cast(self._tensor, dtype))

    @property
    def real(self) -> "Tensor":
        """Real part of a complex tensor as a real tensor (torch.Tensor.real)."""
        return Tensor(lib.tensor_real(self._tensor))

    @property
    def imag(self) -> "Tensor":
        """Imaginary part of a complex tensor as a real tensor (torch.Tensor.imag)."""
        return Tensor(lib.tensor_imag(self._tensor))

    def conj(self) -> "Tensor":
        """Complex conjugate (torch.Tensor.conj)."""
        return Tensor(lib.tensor_conj(self._tensor))

    def abs(self) -> "Tensor":
        """Elementwise absolute value, or the magnitude of a complex tensor (torch.Tensor.abs)."""
        is_complex = self.dtype in (DTYPE_COMPLEX64, DTYPE_COMPLEX128)
        return Tensor((lib.tensor_abs if is_complex else lib.uop_abs)(self._tensor))

    def angle(self) -> "Tensor":
        """Element-wise phase angle of a complex tensor (torch.Tensor.angle)."""
        return Tensor(lib.tensor_angle(self._tensor))

    def dot(self, other: "Tensor") -> "Tensor":
        """Dot product of two 1-D tensors (torch.Tensor.dot)."""
        return Tensor(lib.cml_dot(self._tensor, other._tensor))

    def matmul(self, other: "Tensor") -> "Tensor":
        """Matrix product (torch.Tensor.matmul)."""
        return Tensor(lib.cml_matmul(self._tensor, other._tensor))

    def where(self, condition, other):
        """torch-style ``self.where(cond, other)``: cond ? self : other."""
        if not isinstance(condition, Tensor):
            condition = Tensor(np.asarray(condition, dtype=np.float32))
        if not isinstance(other, Tensor):
            other = Tensor(np.asarray(other, dtype=np.float32))
        return Tensor(lib.cml_where(condition._tensor, self._tensor, other._tensor))

    def roll(self, shift: int, axis: int = 0) -> "Tensor":
        """NumPy-style circular shift along ``axis``."""
        return Tensor(lib.cml_roll(self._tensor, int(shift), int(axis)))

    def copysign(self, other) -> "Tensor":
        """Magnitude of self with the sign of ``other``, elementwise (torch.copysign)."""
        if not isinstance(other, Tensor):
            other = Tensor(np.asarray(other, dtype=np.float32))
        return Tensor(lib.cml_copysign(self._tensor, other._tensor))

    def logaddexp(self, other) -> "Tensor":
        """Numerically-stable log(exp(self) + exp(other)), elementwise (torch.logaddexp)."""
        if not isinstance(other, Tensor):
            other = Tensor(np.asarray(other, dtype=np.float32))
        return Tensor(lib.cml_logaddexp(self._tensor, other._tensor))

    def one_hot(self, num_classes: int) -> "Tensor":
        """``self`` holds integer class indices; returns one-hot encoding with
        a new trailing axis of size ``num_classes``."""
        return Tensor(lib.cml_one_hot(self._tensor, int(num_classes)))

    def cumsum(self, dim: int = -1) -> "Tensor":
        """Cumulative sum along ``dim`` (torch.Tensor.cumsum)."""
        return Tensor(lib.cml_cumsum(self._tensor, dim))

    def cumprod(self, dim: int = -1) -> "Tensor":
        """Cumulative product along ``dim`` (torch.Tensor.cumprod)."""
        return Tensor(lib.cml_cumprod(self._tensor, dim))

    def logcumsumexp(self, dim: int = -1) -> "Tensor":
        """Numerically-stable log of the cumulative sum of exp along ``dim``
        (torch.logcumsumexp)."""
        return Tensor(lib.cml_logcumsumexp(self._tensor, dim))

    def argsort(self, dim: int = -1, descending: bool = False) -> "Tensor":
        """Indices that sort the tensor along ``dim`` (torch.Tensor.argsort)."""
        return Tensor(lib.cml_argsort(self._tensor, dim, descending))

    @_lends_temporaries
    def topk(self, k: int, dim: int = -1, largest: bool = True,
             sorted: bool = True) -> Tuple["Tensor", "Tensor"]:
        """torch-style top-k: returns ``(values, indices)``."""
        idx_ptr = ffi.new("Tensor**")
        values = lib.cml_topk_with_indices(self._tensor, int(k), dim, largest, idx_ptr)
        if values == ffi.NULL:
            raise ValueError(f"topk: invalid k={k} or dim={dim} for shape {self.shape}")
        indices = Tensor(idx_ptr[0]) if idx_ptr[0] != ffi.NULL else None
        return Tensor(values), indices

    def masked_select(self, mask) -> "Tensor":
        """Select elements where ``mask`` (broadcastable bool tensor/array) is
        true; returns a flat 1-D tensor (torch.masked_select semantics)."""
        if not isinstance(mask, Tensor):
            mask = Tensor(np.asarray(mask, dtype=np.float32))
        return Tensor(lib.cml_masked_select(self._tensor, mask._tensor))

    def median(self, dim: Optional[int] = None):
        """Median along ``dim``, or the global median when ``dim`` is None.
        numpy semantics: for even counts the two central values are averaged
        (``torch.median`` instead returns the lower one)."""
        n = self.numel
        if n == 0:
            raise ValueError("median of an empty tensor")
        if dim is None:
            s = self.flatten().sort(-1)
            if n % 2:
                v = lib.tensor_get_float(s._tensor, n // 2)
            else:
                v = 0.5 * (lib.tensor_get_float(s._tensor, n // 2 - 1)
                           + lib.tensor_get_float(s._tensor, n // 2))
            return Tensor.from_numpy(
                np.array([v], dtype=np.float32))
        shp = self.shape
        d = dim + len(shp) if dim < 0 else dim
        cnt = shp[d]
        s = self.sort(d)
        mid = cnt // 2
        if cnt % 2:
            out = s.narrow(d, mid, 1)
        else:
            out = s.narrow(d, mid - 1, 2).mean(d)
        return out.squeeze(d)

    def unique(self) -> "Tensor":
        """Sorted unique values of ``self`` (eager composition over numpy,
        like ``log10``)."""
        u = np.unique(self.numpy())
        return Tensor.from_numpy(u.astype(np.float32))

    def pad(self, pad_widths, mode: str = "constant", value: float = 0.0) -> "Tensor":
        """Pad this tensor. See module-level ``cml.pad`` for the accepted
        ``pad_widths`` forms; ``mode`` is one of ``constant``/``reflect``/
        ``replicate`` (``edge`` is accepted as an alias of ``replicate``,
        ``symmetric`` is not supported)."""
        nd = self.ndim
        if nd < 1:
            raise ValueError("pad requires at least a 1-D tensor")
        if isinstance(pad_widths, (int, np.integer)):
            pairs = [(int(pad_widths), int(pad_widths))] * nd
        elif isinstance(pad_widths, (list, tuple)) and len(pad_widths) > 0 \
                and isinstance(pad_widths[0], (list, tuple)):
            if len(pad_widths) != nd:
                raise ValueError(f"pad: expected {nd} (before, after) pairs, "
                                 f"got {len(pad_widths)}")
            pairs = [(int(p[0]), int(p[1])) for p in pad_widths]
        else:
            flat = [int(w) for w in pad_widths]
            if len(flat) % 2 != 0 or len(flat) > 2 * nd:
                raise ValueError(f"pad: expected up to {2 * nd} ints (even count) "
                                 f"for a {nd}-D tensor, got {len(flat)}")
            tail = [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)][::-1]
            pairs = [(0, 0)] * (nd - len(tail)) + tail
        widths = ffi.new("int[]", [w for p in pairs for w in p])
        m = mode.lower()
        if m == "constant":
            return Tensor(lib.cml_pad(self._tensor, widths, nd, float(value)))
        if m == "reflect":
            return Tensor(lib.cml_pad_reflect(self._tensor, widths, nd))
        if m in ("replicate", "edge"):
            return Tensor(lib.cml_pad_replicate(self._tensor, widths, nd))
        raise ValueError(f"pad: unsupported mode {mode!r}")

    def relu(self):
        """ReLU activation, max(x, 0) (torch.Tensor.relu)."""
        return Tensor(lib.cml_relu(self._tensor))

    def sigmoid(self):
        """Logistic sigmoid, 1 / (1 + exp(-x)) (torch.Tensor.sigmoid)."""
        return Tensor(lib.cml_sigmoid(self._tensor))

    def tanh(self):
        """Hyperbolic tangent (torch.Tensor.tanh)."""
        return Tensor(lib.cml_tanh(self._tensor))

    def exp(self):
        """Elementwise exponential (torch.Tensor.exp)."""
        return Tensor(lib.cml_exp(self._tensor))

    def log(self):
        """Natural logarithm (torch.Tensor.log)."""
        return Tensor(lib.cml_log(self._tensor))

    def sqrt(self):
        """Elementwise square root (torch.Tensor.sqrt)."""
        return Tensor(lib.cml_sqrt(self._tensor))

    def sin(self):
        """Elementwise sine (torch.Tensor.sin)."""
        return Tensor(lib.cml_sin(self._tensor))

    def cos(self):
        """Elementwise cosine (torch.Tensor.cos)."""
        return Tensor(lib.cml_cos(self._tensor))

    def log2(self) -> "Tensor":
        """Base-2 logarithm (torch.Tensor.log2)."""
        return Tensor(lib.cml_log2(self._tensor))

    def tan(self) -> "Tensor":
        """Elementwise tangent (torch.Tensor.tan)."""
        return Tensor(lib.cml_tan(self._tensor))

    def asin(self) -> "Tensor":
        """Elementwise arcsine (torch.Tensor.asin)."""
        return Tensor(lib.cml_asin(self._tensor))

    def acos(self) -> "Tensor":
        """Elementwise arccosine (torch.Tensor.acos)."""
        return Tensor(lib.cml_acos(self._tensor))

    def atan(self) -> "Tensor":
        """Elementwise arctangent (torch.Tensor.atan)."""
        return Tensor(lib.cml_atan(self._tensor))

    def rsqrt(self) -> "Tensor":
        """Reciprocal square root, 1 / sqrt(x) (torch.Tensor.rsqrt)."""
        return Tensor(lib.cml_rsqrt(self._tensor))

    def erf(self) -> "Tensor":
        """Gauss error function (torch.Tensor.erf)."""
        return Tensor(lib.cml_erf(self._tensor))

    def exp2(self) -> "Tensor":
        """Base-2 exponential, 2**x (torch.Tensor.exp2)."""
        return Tensor(lib.cml_exp2(self._tensor))

    def sign(self) -> "Tensor":
        """Elementwise sign, -1/0/+1 (torch.Tensor.sign)."""
        return Tensor(lib.cml_sign(self._tensor))

    def ceil(self) -> "Tensor":
        """Round up to the nearest integer (torch.Tensor.ceil)."""
        return Tensor(lib.cml_ceil(self._tensor))

    def floor(self) -> "Tensor":
        """Round down to the nearest integer (torch.Tensor.floor)."""
        return Tensor(lib.cml_floor(self._tensor))

    def square(self) -> "Tensor":
        """Elementwise square, x**2 (torch.Tensor.square)."""
        return Tensor(lib.cml_square(self._tensor))

    def round(self, decimals: int = 0) -> "Tensor":
        """Round to the nearest integer (torch.Tensor.round); ``decimals`` is ignored."""
        return Tensor(lib.cml_round(self._tensor))

    def sinh(self) -> "Tensor":
        """Hyperbolic sine (torch.Tensor.sinh)."""
        return Tensor(lib.uop_sinh(self._tensor))

    def cosh(self) -> "Tensor":
        """Hyperbolic cosine (torch.Tensor.cosh)."""
        return Tensor(lib.uop_cosh(self._tensor))

    def asinh(self) -> "Tensor":
        """Inverse hyperbolic sine (torch.Tensor.asinh)."""
        return Tensor(lib.uop_asinh(self._tensor))

    def acosh(self) -> "Tensor":
        """Inverse hyperbolic cosine (torch.Tensor.acosh)."""
        return Tensor(lib.uop_acosh(self._tensor))

    def atanh(self) -> "Tensor":
        """Inverse hyperbolic tangent (torch.Tensor.atanh)."""
        return Tensor(lib.uop_atanh(self._tensor))

    def trunc(self) -> "Tensor":
        """Truncate toward zero to an integer (torch.Tensor.trunc)."""
        return Tensor(lib.uop_trunc(self._tensor))

    def erfc(self) -> "Tensor":
        """Complementary error function, 1 - erf(x) (torch.Tensor.erfc)."""
        return Tensor(lib.uop_erfc(self._tensor))

    def isnan(self) -> "Tensor":
        """Mask of NaN elements (torch.Tensor.isnan)."""
        return Tensor(lib.uop_isnan(self._tensor))

    def isinf(self) -> "Tensor":
        """Mask of infinite elements (torch.Tensor.isinf)."""
        return Tensor(lib.uop_isinf(self._tensor))

    def isfinite(self) -> "Tensor":
        """Mask of finite elements (torch.Tensor.isfinite)."""
        return Tensor(lib.uop_isfinite(self._tensor))

    def logical_not(self) -> "Tensor":
        """Elementwise logical NOT (torch.Tensor.logical_not)."""
        return Tensor(lib.uop_logical_not(self._tensor))

    @_lends_temporaries
    def gelu(self) -> "Tensor":
        """GELU activation (torch.nn.functional.gelu)."""
        return Tensor(lib.uop_gelu(self._tensor))

    @_lends_temporaries
    def quick_gelu(self) -> "Tensor":
        """Quick GELU approximation, x * sigmoid(1.702 * x)."""
        return Tensor(lib.uop_quick_gelu(self._tensor))

    def relu6(self) -> "Tensor":
        """ReLU6 activation, min(max(x, 0), 6) (torch.nn.functional.relu6)."""
        return Tensor(lib.uop_relu6(self._tensor))

    @_lends_temporaries
    def hard_sigmoid(self) -> "Tensor":
        """Hard sigmoid approximation (torch.nn.functional.hardsigmoid)."""
        return Tensor(lib.uop_hard_sigmoid(self._tensor))

    def hard_tanh(self) -> "Tensor":
        """Hard tanh, clamping x to [-1, 1] (torch.nn.functional.hardtanh)."""
        return Tensor(lib.uop_hard_tanh(self._tensor))

    def softplus(self) -> "Tensor":
        """Softplus activation, log(1 + exp(x)) (torch.nn.functional.softplus)."""
        return Tensor(lib.uop_softplus(self._tensor))

    def softsign(self) -> "Tensor":
        """Softsign activation, x / (1 + |x|) (torch.nn.functional.softsign)."""
        return Tensor(lib.uop_softsign(self._tensor))

    def logsigmoid(self) -> "Tensor":
        """Log of the sigmoid (torch.nn.functional.logsigmoid)."""
        return Tensor(lib.uop_logsigmoid(self._tensor))

    def celu(self, alpha: float = 1.0) -> "Tensor":
        """CELU activation (torch.nn.functional.celu)."""
        return Tensor(lib.uop_celu(self._tensor, alpha))
    def silu(self) -> "Tensor":
        """SiLU / swish activation, x * sigmoid(x) (torch.nn.functional.silu)."""
        return Tensor(lib.cml_silu(self._tensor))
    def mish(self) -> "Tensor":
        """Mish activation, x * tanh(softplus(x)) (torch.nn.functional.mish)."""
        return Tensor(lib.cml_mish(self._tensor))
    def selu(self) -> "Tensor":
        """Scaled ELU activation (torch.nn.functional.selu)."""
        return Tensor(lib.cml_selu(self._tensor))
    def hardswish(self) -> "Tensor":
        """Hard-swish activation, x * relu6(x + 3) / 6 (torch.nn.functional.hardswish)."""
        return Tensor(lib.cml_hardswish(self._tensor))
    def elu(self, alpha: float = 1.0) -> "Tensor":
        """ELU activation: x if x > 0 else alpha * (exp(x) - 1) (torch.nn.functional.elu)."""
        return Tensor(lib.cml_elu(self._tensor, float(alpha)))

    @_lends_temporaries
    def leaky_relu(self, negative_slope: float = 0.01) -> "Tensor":
        """Leaky ReLU: x if x > 0 else negative_slope * x (torch.nn.functional.leaky_relu)."""
        return Tensor(lib.cml_leaky_relu(self._tensor, float(negative_slope)))

    @_lends_temporaries
    def lerp(self, end: "Tensor", weight: float) -> "Tensor":
        """self + weight * (end - self) for a scalar ``weight`` (torch.lerp)."""
        e = end if isinstance(end, Tensor) else Tensor(end)
        return Tensor(lib.cml_lerp(self._tensor, e._tensor, float(weight)))

    _SCATTER_REDUCE = {"sum": 0, "prod": 1, "mean": 2, "amax": 3, "amin": 4}

    def scatter_reduce(self, dim: int, index: "Tensor", src: "Tensor", reduce: str,
                       include_self: bool = True) -> "Tensor":
        """Reduce ``src`` into a copy of self at ``index`` along ``dim``
        (torch.Tensor.scatter_reduce; reduce is sum/prod/mean/amax/amin)."""
        if not include_self:
            raise NotImplementedError("scatter_reduce: only include_self=True is supported")
        if reduce not in self._SCATTER_REDUCE:
            raise ValueError(f"scatter_reduce: unknown reduce {reduce!r}")
        idx = index if isinstance(index, Tensor) else Tensor(index)
        s = src if isinstance(src, Tensor) else Tensor(src)
        return Tensor(lib.cml_scatter_reduce(self._tensor, int(dim), idx._tensor, s._tensor,
                                             self._SCATTER_REDUCE[reduce]))

    def unfold(self, dimension: int, size: int, step: int) -> "Tensor":
        """Sliding windows of ``size`` with stride ``step`` along ``dimension``,
        appended as a new last axis (torch.Tensor.unfold). The C op unfolds the
        last axis, so other axes are swapped there and back."""
        last = self.ndim - 1
        d = dimension + self.ndim if dimension < 0 else dimension
        if d == last:
            return Tensor(lib.cml_unfold(self._tensor, int(size), int(step)))
        moved = self.transpose(d, last)
        out = Tensor(lib.cml_unfold(moved._tensor, int(size), int(step)))
        return out.transpose(d, last)

    def minimum(self, other: "Tensor") -> "Tensor":
        """Elementwise minimum of two tensors (torch.minimum / np.minimum)."""
        o = other if isinstance(other, Tensor) else Tensor(other)
        return Tensor(lib.uop_minimum(self._tensor, o._tensor))

    def maximum(self, other: "Tensor") -> "Tensor":
        """Elementwise maximum of two tensors (torch.maximum / np.maximum)."""
        o = other if isinstance(other, Tensor) else Tensor(other)
        return Tensor(lib.uop_max(self._tensor, o._tensor))

    def _cmp_mask(self, other, cfn) -> "Tensor":
        """Run a C comparison wrapper and promote its bool result to a float 0/1
        mask (staying lazy), matching the rest of the Python comparison API."""
        o = Tensor._as_operand(other, DTYPE_FLOAT32)
        if o is None:
            o = Tensor(np.array([other], dtype=np.float32))
        return Tensor(cfn(self._tensor, o._tensor)).cast(DTYPE_FLOAT32)

    def lt(self, other) -> "Tensor":
        """Elementwise ``self < other`` as a 0/1 mask (torch.lt)."""
        return self._cmp_mask(other, lib.tensor_lt)

    def le(self, other) -> "Tensor":
        """Elementwise ``self <= other`` as a 0/1 mask (torch.le)."""
        return self._cmp_mask(other, lib.tensor_le)

    def gt(self, other) -> "Tensor":
        """Elementwise ``self > other`` as a 0/1 mask (torch.gt)."""
        return self._cmp_mask(other, lib.tensor_gt)

    def ge(self, other) -> "Tensor":
        """Elementwise ``self >= other`` as a 0/1 mask (torch.ge)."""
        return self._cmp_mask(other, lib.tensor_ge)

    def eq(self, other) -> "Tensor":
        """Elementwise ``self == other`` as a 0/1 mask (torch.eq); ``==`` itself is identity."""
        return self._cmp_mask(other, lib.tensor_eq)

    def ne(self, other) -> "Tensor":
        """Elementwise ``self != other`` as a 0/1 mask (torch.ne)."""
        return self._cmp_mask(other, lib.tensor_ne)

    def logical_and(self, other) -> "Tensor":
        """Elementwise logical AND as a 0/1 mask (torch.logical_and)."""
        o = other if isinstance(other, Tensor) else Tensor(other)
        return Tensor(lib.tensor_logical_and(self._tensor, o._tensor))

    def logical_or(self, other) -> "Tensor":
        """Elementwise logical OR as a 0/1 mask (torch.logical_or)."""
        o = other if isinstance(other, Tensor) else Tensor(other)
        return Tensor(lib.tensor_logical_or(self._tensor, o._tensor))

    def logical_xor(self, other) -> "Tensor":
        """Elementwise logical XOR as a 0/1 mask (torch.logical_xor)."""
        o = other if isinstance(other, Tensor) else Tensor(other)
        return Tensor(lib.tensor_logical_xor(self._tensor, o._tensor))

    def logical_not(self) -> "Tensor":
        """Elementwise logical NOT as a 0/1 mask (torch.logical_not)."""
        return Tensor(lib.tensor_logical_not(self._tensor))

    def bitwise_and(self, other) -> "Tensor":
        """Elementwise bitwise AND of integer tensors (torch.bitwise_and)."""
        o = other if isinstance(other, Tensor) else Tensor(other)
        return Tensor(lib.tensor_bitwise_and(self._tensor, o._tensor))

    def bitwise_or(self, other) -> "Tensor":
        """Elementwise bitwise OR of integer tensors (torch.bitwise_or)."""
        o = other if isinstance(other, Tensor) else Tensor(other)
        return Tensor(lib.tensor_bitwise_or(self._tensor, o._tensor))

    def bitwise_xor(self, other) -> "Tensor":
        """Elementwise bitwise XOR of integer tensors (torch.bitwise_xor)."""
        o = other if isinstance(other, Tensor) else Tensor(other)
        return Tensor(lib.tensor_bitwise_xor(self._tensor, o._tensor))

    def bitwise_not(self) -> "Tensor":
        """Elementwise bitwise NOT of an integer tensor (torch.bitwise_not)."""
        return Tensor(lib.tensor_bitwise_not(self._tensor))

    def masked_fill(self, mask: "Tensor", value: float) -> "Tensor":
        """Fill elements where `mask` is true with `value` (torch.masked_fill)."""
        m = mask if isinstance(mask, Tensor) else Tensor(mask)
        return Tensor(lib.uop_masked_fill(self._tensor, m._tensor, float(value)))

    def repeat_interleave(self, repeats: int, dim: int) -> "Tensor":
        """Repeat each element `repeats` times along `dim` (torch.repeat_interleave)."""
        return Tensor(lib.uop_repeat_interleave(self._tensor, int(repeats), int(dim)))

    def diagonal(self, offset: int = 0, dim1: int = 0, dim2: int = 1) -> "Tensor":
        """Diagonal along the plane spanned by dim1/dim2 (torch.diagonal)."""
        return Tensor(lib.cml_diagonal(self._tensor, int(offset), int(dim1), int(dim2)))

    def cummax(self, dim: int) -> "Tensor":
        """Cumulative maximum along `dim` (values only)."""
        return Tensor(lib.uop_cummax(self._tensor, int(dim)))

    def cummin(self, dim: int) -> "Tensor":
        """Cumulative minimum along `dim` (values only)."""
        return Tensor(lib.uop_cummin(self._tensor, int(dim)))

    def scatter(self, dim: int, index: "Tensor", src: "Tensor") -> "Tensor":
        """Write `src` into a copy of self at positions given by `index` along
        `dim` (torch.Tensor.scatter)."""
        idx = index if isinstance(index, Tensor) else Tensor(index)
        s = src if isinstance(src, Tensor) else Tensor(src)
        return Tensor(lib.uop_scatter(self._tensor, int(dim), idx._tensor, s._tensor))

    def fft(self, inverse: bool = False) -> "Tensor":
        """1-D FFT of a complex signal stored as ``[n, 2]`` (real, imag),
        returning ``[n, 2]``. Radix-2 Cooley-Tukey for power-of-two ``n``, naive
        DFT otherwise. ``inverse=True`` gives the 1/n-normalized inverse."""
        return Tensor(lib.cml_fft(self._tensor, 1 if inverse else 0))

    def ifft(self) -> "Tensor":
        """Inverse 1-D FFT; shorthand for ``fft(inverse=True)``."""
        return self.fft(inverse=True)

    def fft2(self, inverse: bool = False) -> "Tensor":
        """2-D FFT of a complex image stored as ``[H, W, 2]`` (real, imag),
        returning ``[H, W, 2]`` (separable: along W then H)."""
        return Tensor(lib.cml_fft2(self._tensor, 1 if inverse else 0))

    def ifft2(self) -> "Tensor":
        """Inverse 2-D FFT; shorthand for ``fft2(inverse=True)``."""
        return self.fft2(inverse=True)

    def add_(self, other: "Tensor") -> "Tensor":
        """In-place elementwise add; mutates and returns self (torch.add_)."""
        o = other if isinstance(other, Tensor) else Tensor(other)
        lib.cml_add_(self._tensor, o._tensor)
        return self

    def sub_(self, other: "Tensor") -> "Tensor":
        """In-place elementwise subtract; mutates and returns self."""
        o = other if isinstance(other, Tensor) else Tensor(other)
        lib.cml_sub_(self._tensor, o._tensor)
        return self

    def mul_(self, other: "Tensor") -> "Tensor":
        """In-place elementwise multiply; mutates and returns self."""
        o = other if isinstance(other, Tensor) else Tensor(other)
        lib.cml_mul_(self._tensor, o._tensor)
        return self

    def div_(self, other: "Tensor") -> "Tensor":
        """In-place elementwise divide; mutates and returns self."""
        o = other if isinstance(other, Tensor) else Tensor(other)
        lib.cml_div_(self._tensor, o._tensor)
        return self

    def _reduce(self, cfn, dim, keepdim):
        """Call a ReduceParams-taking C op. `dim` may be None (all dims), an int,
        or a sequence of ints. The param array is kept alive for the C call."""
        if dim is None:
            dims, n = ffi.NULL, 0
        else:
            dl = [dim] if isinstance(dim, int) else list(dim)
            dims, n = ffi.new("int[]", [int(d) for d in dl]), len(dl)
        params = ffi.new("ReduceParams*",
                         {"dims": dims, "num_dims": n, "keepdim": bool(keepdim)})
        return Tensor(cfn(self._tensor, params))

    def any(self, dim=None, keepdim: bool = False) -> "Tensor":
        """True where any element is nonzero, over `dim` (or all dims)."""
        return self._reduce(lib.uop_any, dim, keepdim)

    def all(self, dim=None, keepdim: bool = False) -> "Tensor":
        """True where all elements are nonzero, over `dim` (or all dims)."""
        return self._reduce(lib.uop_all, dim, keepdim)

    def logsumexp(self, dim, keepdim: bool = False) -> "Tensor":
        """Numerically-stable log(sum(exp(x))) along `dim` (torch.logsumexp)."""
        return self._reduce(lib.uop_logsumexp, dim, keepdim)

    def unflatten(self, dim: int, sizes) -> "Tensor":
        """Expand `dim` into several dims of the given `sizes` (torch.unflatten)."""
        arr = ffi.new("int[]", [int(s) for s in sizes])
        return Tensor(lib.uop_unflatten(self._tensor, int(dim), arr, len(sizes)))

    def log10(self) -> "Tensor":
        """Base-10 logarithm (torch.Tensor.log10)."""
        return Tensor(lib.uop_log10(self._tensor))

    def reciprocal(self) -> "Tensor":
        """Elementwise reciprocal, 1 / x (torch.Tensor.reciprocal)."""
        ones = Tensor.full(self.shape or [self.size], 1.0)
        return Tensor(lib.cml_div(ones._tensor, self._tensor))

    def numpy(self) -> np.ndarray:
        """Copy to a numpy array, as float32 for dtypes numpy lacks (torch.Tensor.numpy)."""
        t = self._tensor
        if not t:
            raise RuntimeError("Cannot convert null tensor to numpy")
        if t.dtype not in DTYPE_TO_NUMPY:
            return self.cast(DTYPE_FLOAT32).numpy()

        if t.numel == 0:
            return np.empty(self.shape, dtype=DTYPE_TO_NUMPY[t.dtype])

        data_ptr = ffi.NULL if lib.tensor_ensure_executed(t) else t.data
        if data_ptr == ffi.NULL:
            raise RuntimeError("Tensor data is null after execution")

        numel = t.numel
        arr = np.empty(self.shape or numel, dtype=DTYPE_TO_NUMPY[t.dtype])
        if arr.size != numel:
            raise ValueError(f"cannot reshape array of size {numel} into shape {self.shape}")
        if arr.nbytes < _PARALLEL_COPY_BYTES:
            ffi.memmove(arr, data_ptr, arr.nbytes)
        else:
            lib.threadpool_memcpy(ffi.from_buffer(arr), data_ptr, arr.nbytes)
        return arr

    def __array__(self, dtype=None) -> np.ndarray:
        """NumPy array protocol: lets ``np.asarray(tensor)`` work, optionally casting."""
        arr = self.numpy()
        if dtype is not None:
            arr = arr.astype(dtype)
        return arr

    @classmethod
    def from_numpy(cls, arr: np.ndarray, requires_grad: bool = False,
                   dtype: Optional[int] = None) -> "Tensor":
        """Build a tensor from a numpy array (torch.from_numpy); copies into a
        new C tensor and casts to ``dtype`` (default float32)."""
        if not isinstance(arr, np.ndarray):
            raise TypeError(f"from_numpy expects numpy.ndarray, got {type(arr).__name__}")
        tensor = cls(_copy_array(arr, dtype))
        if requires_grad:
            tensor.requires_grad_(True)
        return tensor

    def to(self, device: Union[int, str] = None, dtype: Union[int, str] = None) -> "Tensor":
        """Cast/move the tensor (torch.Tensor.to); only CPU is supported, so a
        device other than CPU raises. With ``dtype`` casts; otherwise clones."""
        if device is not None:
            dev = device.lower() if isinstance(device, str) else device
            if dev not in (DEVICE_CPU, "cpu"):
                raise NotImplementedError(
                    f"Tensor.to: only CPU tensors are supported, got device={device!r}"
                )
        if dtype is not None:
            return self.cast(dtype)
        return self.clone()

    def backward(self, gradient=None, retain_graph=False, create_graph=False):
        """Accumulate gradients back through the graph (torch.Tensor.backward)."""
        grad_ptr = gradient._tensor if gradient is not None else ffi.NULL
        lib.cml_backward(self._tensor, grad_ptr, retain_graph, create_graph)

    def flatten(self, start_dim: int = 0, end_dim: int = -1) -> "Tensor":
        """Collapse the dims from ``start_dim`` to ``end_dim`` into one (torch.Tensor.flatten)."""
        shape = list(self.shape)
        if end_dim < 0:
            end_dim = len(shape) + end_dim
        if start_dim < 0:
            start_dim = len(shape) + start_dim
        flat_size = 1
        for i in range(start_dim, end_dim + 1):
            flat_size *= shape[i]
        new_shape = shape[:start_dim] + [flat_size] + shape[end_dim + 1:]
        return self.reshape(new_shape)

    def __neg__(self) -> "Tensor":
        """Elementwise negation (unary ``-``)."""
        if self.dtype in _PROMOTE_RANK:
            return self * -1.0
        return self * Tensor.full(self.shape, -1.0)

    def __pos__(self) -> "Tensor":
        """Unary ``+``; returns self unchanged."""
        return self

    def __abs__(self) -> "Tensor":
        """Elementwise absolute value (``abs(t)`` / torch.Tensor.abs)."""
        return self.relu() + (-self).relu()

    def __eq__(self, other) -> bool:
        """True only if both wrap the same C tensor handle; use ``eq`` for elementwise equality."""
        if isinstance(other, Tensor):
            return self._tensor == other._tensor
        return False

    def __hash__(self) -> int:
        """Hash by the underlying C tensor pointer, consistent with ``__eq__``."""
        return hash(int(ffi.cast("uintptr_t", self._tensor)))

    def __lt__(self, other):
        """Elementwise less-than, returns a 0/1 mask (torch ``<``)."""
        return _cmp(self, other, operator.lt)

    def __gt__(self, other):
        """Elementwise greater-than, returns a 0/1 mask (torch ``>``)."""
        return _cmp(self, other, operator.gt)

    def __le__(self, other):
        """Elementwise less-or-equal, returns a 0/1 mask (torch ``<=``)."""
        return _cmp(self, other, operator.le)

    def __ge__(self, other):
        """Elementwise greater-or-equal, returns a 0/1 mask (torch ``>=``)."""
        return _cmp(self, other, operator.ge)

    def __ne__(self, other):
        """Elementwise not-equal, returns a 0/1 mask (torch ``!=``)."""
        return _cmp(self, other, operator.ne)

    def __pow__(self, power: Union[int, float]) -> "Tensor":
        """Elementwise power with a scalar exponent (``**`` / torch.Tensor.pow)."""
        power_tensor = Tensor.full(self.shape or [self.size], float(power))
        return Tensor(lib.cml_pow(self._tensor, power_tensor._tensor))

    def __mod__(self, other: Union[int, float, "Tensor"]) -> "Tensor":
        """Elementwise modulo against a scalar or tensor (``%`` / torch.Tensor.fmod)."""
        if isinstance(other, (int, float)):
            other_t = Tensor.full(self.shape or [self.size], float(other))
            return Tensor(lib.cml_mod(self._tensor, other_t._tensor))
        if isinstance(other, Tensor):
            return Tensor(lib.cml_mod(self._tensor, other._tensor))
        raise TypeError(f"Cannot compute modulo of Tensor and {type(other)}")

    def __floordiv__(self, other: Union[int, float, "Tensor"]) -> "Tensor":
        """Elementwise floor division (``//``); divides then floors the result."""
        if isinstance(other, (int, float)):
            other = Tensor.full(self.shape or [self.size], float(other))
        if isinstance(other, Tensor):
            return Tensor(lib.cml_div(self._tensor, other._tensor)).floor()
        raise TypeError("Floor division with tensors not supported")

    def __repr__(self) -> str:
        """Concise metadata summary (shape, dtype, device) without realizing data."""
        shape_str = str(self.shape) if self.shape else "()"
        dtype_str = DTYPE_NAMES.get(self.dtype, "unknown")
        device_str = DEVICE_NAMES.get(self.device, "unknown")
        grad_str = ", requires_grad=True" if self.requires_grad else ""
        return f"Tensor(shape={shape_str}, dtype={dtype_str}, device={device_str}{grad_str})"

    def __str__(self) -> str:
        """Human-readable form showing realized values, falling back to ``repr``."""
        try:
            return f"Tensor({self.numpy()})"
        except Exception:
            return repr(self)

    def __len__(self) -> int:
        """Size of the first dimension (``len(t)``); raises for a 0-d tensor."""
        shape = self.shape
        if not shape:
            raise TypeError("len() of unsized tensor")
        return shape[0]

    def _shrink_dim(self, dim: int, start: int, stop: int, step: int = 1) -> "Tensor":
        """Slice [start, stop) with a positive ``step`` along ``dim`` (lazy, one node)."""
        shp = self.shape
        starts = [0] * len(shp)
        ends = list(shp)
        starts[dim] = start
        ends[dim] = stop
        if step == 1:
            return Tensor(lib.uop_shrink(self._tensor,
                                         ffi.new("int[]", starts),
                                         ffi.new("int[]", ends), len(shp)))
        steps = [1] * len(shp)
        steps[dim] = step
        c_start, c_end, c_step = (ffi.new("int[]", v) for v in (starts, ends, steps))
        params = ffi.new("SliceParams*", {"start": c_start, "end": c_end,
                                          "step": c_step, "num_dims": len(shp)})
        return Tensor(lib.uop_slice(self._tensor, params))

    def _gather_indices(self, indices, dim: int) -> "Tensor":
        """Lazily gather along ``dim`` with an integer index array.

        uop_gather puts the index dims first, so ``dim`` is moved to the front and back."""
        idx = Tensor.from_numpy(
            np.asarray(indices, dtype=np.float32).reshape(-1))
        if dim == 0:
            return Tensor(lib.uop_gather(self._tensor, idx._tensor, 0))
        t = self
        for ax in range(dim, 0, -1):
            t = t.transpose(ax - 1, ax)
        g = Tensor(lib.uop_gather(t._tensor, idx._tensor, 0))
        for ax in range(1, dim + 1):
            g = g.transpose(ax - 1, ax)
        return g

    def _row_index(self, idx: int) -> int:
        """Non-negative index into dim 0; raises IndexError when out of range."""
        shape = self.shape
        if not shape:
            raise IndexError("0-d tensor cannot be indexed")
        if idx < 0:
            idx = shape[0] + idx
        if idx < 0 or idx >= shape[0]:
            raise IndexError(f"index {idx} out of range for dimension 0 with size {shape[0]}")
        return idx

    def _flat_index(self, idx: tuple) -> int:
        """Row-major offset of a full index tuple; raises IndexError when out of range."""
        flat_idx = 0
        stride = 1
        for i, size in reversed(list(enumerate(self.shape))):
            dim_idx = idx[i]
            if dim_idx < 0:
                dim_idx = size + dim_idx
            if dim_idx < 0 or dim_idx >= size:
                raise IndexError(
                    f"index {idx[i]} out of range for dimension {i} with size {size}")
            flat_idx += dim_idx * stride
            stride *= size
        return flat_idx

    def _basic_view(self, items) -> Optional["Tensor"]:
        """Index by in-range ints and unit-step slices as one shrink, else None."""
        shape = self.shape
        nd = len(shape)
        starts, ends, kept = [0] * nd, list(shape), []
        if len(items) > nd:
            return None
        for dim, item in enumerate(items):
            size = shape[dim]
            if isinstance(item, slice):
                start, stop, step = item.indices(size)
                if step != 1:
                    return None
                stop = max(start, stop)
                kept.append(stop - start)
            elif isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                start = int(item) + (size if item < 0 else 0)
                if not 0 <= start < size:
                    return None
                stop = start + 1
            else:
                return None
            starts[dim], ends[dim] = start, stop
        kept += shape[len(items):]
        if not kept:
            return None
        t = Tensor(lib.uop_shrink(self._tensor, starts, ends, nd))
        return t if len(kept) == nd else t.reshape(kept)

    def _paired_index(self, items) -> Optional["Tensor"]:
        """NumPy integer-array indexing over several dims as one flat gather, else None."""
        arraylike = (list, np.ndarray, Tensor)
        n_arraylike = sum(isinstance(it, arraylike) for it in items)
        n_int = sum(isinstance(it, (int, np.integer)) for it in items)
        if not n_arraylike or n_arraylike + n_int < 2:
            return None
        parsed, n_arrays = [], 0
        for item in items:
            if isinstance(item, (list, np.ndarray, Tensor)):
                arr = item.numpy() if isinstance(item, Tensor) else np.asarray(item)
                is_mask = arr.dtype == bool or (
                    arr.dtype.kind == "f" and arr.size > 0
                    and bool(((arr == 0) | (arr == 1)).all()))
                if arr.ndim == 0:
                    parsed.append(arr.astype(np.int64))
                    continue
                n_arrays += 1
                parsed.append(arr.astype(bool) if is_mask else arr.astype(np.int64))
            elif isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                parsed.append(np.asarray(item, dtype=np.int64))
            elif item is None or isinstance(item, slice):
                parsed.append(item)
            else:
                return None
        spots = [p for p, it in enumerate(parsed) if isinstance(it, np.ndarray)]
        if not n_arrays or (n_arrays == 1 and spots[-1] - spots[0] == len(spots) - 1):
            return None

        shape = self.shape
        basic, arrays, adv, dim = [], [], [], 0
        for item in parsed:
            if item is None:
                basic.append(None)
                continue
            mask = isinstance(item, np.ndarray) and item.dtype == bool
            span = item.ndim if mask else 1
            if dim + span > len(shape):
                raise IndexError(f"too many indices for tensor of dimension {len(shape)}")
            if isinstance(item, slice):
                basic.append(item)
            else:
                if mask and item.shape != shape[dim:dim + span]:
                    raise IndexError(
                        f"mask of shape {item.shape} does not match dimension {dim}")
                for arr in (np.nonzero(item) if mask else (item,)):
                    adv.append(len(basic))
                    arrays.append(arr)
                    basic.append(slice(None))
            dim += span
        basic += [slice(None)] * (len(shape) - dim)

        plain = all(isinstance(it, slice) and it == slice(None) for it in basic)
        t = self if plain else self[tuple(basic)]
        tshape = t.shape
        try:
            bshape = np.broadcast_shapes(*(a.shape for a in arrays))
        except ValueError:
            raise IndexError("index arrays could not be broadcast together") from None
        flat = np.zeros(bshape, dtype=np.int64)
        total = 1
        for arr, pos in zip(arrays, adv):
            size = tshape[pos]
            if np.any((arr < -size) | (arr >= size)):
                raise IndexError(f"index out of range for a dimension with size {size}")
            flat = flat * size + np.where(arr < 0, arr + size, arr)
            total *= size
        rest = [p for p in range(len(tshape)) if p not in adv]
        out_shape = list(bshape) + [tshape[p] for p in rest]
        before = adv[0] if adv[-1] - adv[0] == len(adv) - 1 else 0
        order = (list(range(len(bshape), len(bshape) + before)) + list(range(len(bshape)))
                 + list(range(len(bshape) + before, len(out_shape))))
        if not flat.size or 0 in out_shape:
            return self._shrink_dim(0, 0, 0).reshape([out_shape[p] for p in order])
        if adv + rest != list(range(len(tshape))):
            t = t.permute(adv + rest)
        t = t.reshape([total] + [tshape[p] for p in rest])
        index = Tensor.from_numpy(flat.reshape(-1), dtype=DTYPE_INT64)
        out = Tensor(lib.uop_gather(t._tensor, index._tensor, 0)).reshape(out_shape)
        return out.permute(order) if before else out

    def __getitem__(self, idx):
        """Index/slice the tensor (``t[...]``), numpy/torch-style.

        Supports ints, slices (including negative steps), Ellipsis, None
        (newaxis), and integer-array or boolean-mask advanced indexing. Scalar
        element access returns a Python float; everything else stays lazy.
        """
        if isinstance(idx, int):
            shape = self.shape
            idx = self._row_index(idx)
            if len(shape) == 1:
                return lib.tensor_get_float(self._tensor, idx)
            return self._shrink_dim(0, idx, idx + 1).squeeze(0)
        elif isinstance(idx, tuple):
            shape = self.shape
            if (len(idx) == len(shape)
                    and all(isinstance(i, int) and not isinstance(i, bool) for i in idx)):
                return lib.tensor_get_float(self._tensor, self._flat_index(idx))

        items = idx if isinstance(idx, tuple) else (idx,)
        nd = self.ndim

        n_ellipsis = sum(1 for it in items if it is Ellipsis)
        if n_ellipsis > 1:
            raise IndexError("an index can only have a single ellipsis ('...')")
        if n_ellipsis:
            pos = items.index(Ellipsis)
            fill = (slice(None),) * (nd + 1 - sum(it is not None for it in items))
            items = items[:pos] + fill + items[pos + 1:]

        view = self._basic_view(items)
        if view is not None:
            return view

        paired = self._paired_index(items)
        if paired is not None:
            return paired

        copies = any(not (it is None or isinstance(it, slice) and it.step in (None, 1))
                     for it in items)
        t = self
        dim = 0
        for item in items:
            if item is None:
                t = t.unsqueeze(dim)
                dim += 1
                continue
            shp = t.shape
            if dim >= len(shp):
                raise IndexError(
                    f"too many indices for tensor of dimension {len(shp)}")
            size = shp[dim]

            if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                i = int(item)
                if i < 0:
                    i += size
                if i < 0 or i >= size:
                    raise IndexError(
                        f"index {item} out of range for dimension {dim} with size {size}")
                t = t._shrink_dim(dim, i, i + 1).squeeze(dim)
                continue

            if isinstance(item, slice):
                s, e, st = item.indices(size)
                if st < 0:
                    t = t.flip(dim)
                    s, e, st = size - 1 - s, size - 1 - e, -st
                if not copies or (s, e, st) != (0, size, 1):
                    t = t._shrink_dim(dim, s, max(s, e), st)
                dim += 1
                continue

            if isinstance(item, (list, np.ndarray, Tensor)):
                if isinstance(item, Tensor):
                    arr = item.numpy()
                else:
                    arr = np.asarray(item)
                is_mask = arr.dtype == bool or (
                    arr.dtype.kind == "f" and arr.size > 0
                    and bool(((arr == 0) | (arr == 1)).all()))
                if is_mask:
                    if arr.ndim == len(t.shape) - dim:
                        mt = item if isinstance(item, Tensor) else \
                            Tensor.from_numpy(arr.astype(np.float32))
                        return Tensor(lib.cml_masked_select(t._tensor, mt._tensor))
                    sel = np.nonzero(arr.astype(bool))[0]
                    t = t._gather_indices(sel, dim)
                    dim += 1
                    continue
                elif arr.ndim == 0:
                    i = int(arr)
                    if i < 0:
                        i += size
                    if i < 0 or i >= size:
                        raise IndexError(f"index {arr} out of range for dimension {dim}")
                    t = t._shrink_dim(dim, i, i + 1).squeeze(dim)
                    continue
                elif arr.ndim >= 1:
                    sel = arr.astype(np.int64)
                    if np.any((sel < -size) | (sel >= size)):
                        raise IndexError(
                            f"index out of range for dimension {dim} with size {size}")
                    sel = np.where(sel < 0, sel + size, sel)
                    rest = tuple(t.shape[dim + 1:])
                    t = t._gather_indices(sel.reshape(-1), dim)
                    want = tuple(int(v) for v in arr.shape) + rest
                    if dim == 0 and t.shape != want:
                        t = t.reshape(want)
                    elif dim > 0:
                        want = tuple(t.shape[:dim]) + \
                            tuple(int(v) for v in arr.shape) + rest
                        if t.shape != want:
                            t = t.reshape(want)
                    dim += 1
                    continue

            return Tensor.from_numpy(self.numpy()[idx])

        return t

    def __setitem__(self, idx, value: float):
        """Assign into the tensor in place (``t[idx] = value``) by an int index or
        a full index tuple; a row index can take a scalar or a matching tensor."""
        if isinstance(idx, int):
            shape = self.shape
            idx = self._row_index(idx)
            if len(shape) == 1:
                lib.tensor_set_float(self._tensor, idx, float(value))
            else:
                row_size = 1
                for d in range(1, len(shape)):
                    row_size *= shape[d]
                flat_start = idx * row_size
                if isinstance(value, (int, float)):
                    status = lib.tensor_fill_range(self._tensor, flat_start, row_size, float(value))
                elif hasattr(value, '_tensor'):
                    if value.numel != row_size:
                        row = shape[1:]
                        try:
                            fits = np.broadcast_shapes(value.shape, row) == row
                        except ValueError:
                            fits = False
                        if not fits:
                            raise ValueError(
                                f"cannot assign shape {value.shape} to a row of shape {row}")
                        value = value.expand(row).contiguous()
                    status = lib.tensor_copy_range(self._tensor, flat_start, value._tensor)
                else:
                    raise TypeError(f"Cannot set tensor elements from {type(value)}")
                if status != 0:
                    raise RuntimeError("Failed to assign into tensor")
        elif isinstance(idx, tuple):
            shape = self.shape
            if len(idx) != len(shape):
                raise IndexError(f"too many indices for tensor of dimension {len(shape)}")
            lib.tensor_set_float(self._tensor, self._flat_index(idx), float(value))
        else:
            raise TypeError(f"indices must be integers or tuples, not {type(idx).__name__}")

    @staticmethod
    def zeros(shape, dtype=None, device=None):
        """Tensor of the given shape filled with zeros (torch.zeros)."""
        return _create(lib.cml_zeros, shape, dtype, device)

    @staticmethod
    def ones(shape, dtype=None, device=None):
        """Tensor of the given shape filled with ones (torch.ones)."""
        return _create(lib.cml_ones, shape, dtype, device)

    @staticmethod
    def randn(shape, dtype=None, device=None):
        """Tensor sampled from the standard normal distribution (torch.randn)."""
        return _create(lib.cml_randn, shape, dtype, device)

    @staticmethod
    def rand(shape, dtype=None, device=None):
        """Tensor sampled uniformly from [0, 1) (torch.rand)."""
        return _create(lib.cml_rand, shape, dtype, device)

    @staticmethod
    def full(shape, value, dtype=None, device=None):
        """Tensor of the given shape filled with ``value`` (torch.full)."""
        return _create(lib.cml_full, shape, dtype, device, float(value))

    @staticmethod
    def empty(shape, dtype=None, device=None):
        """Uninitialized tensor of the given shape (torch.empty)."""
        return _create(lib.cml_empty, shape, dtype, device)

    @staticmethod
    def logspace(start: float, end: float, steps: int = 50) -> "Tensor":
        """``steps`` points spaced evenly on a log10 scale (torch.logspace)."""
        return Tensor.from_numpy(np.logspace(start, end, steps, dtype=np.float32))

    @staticmethod
    def stack(tensors: list, dim: int = 0) -> "Tensor":
        """Stack tensors along a new dimension ``dim`` (torch.stack)."""
        tensors = list(tensors)
        if not tensors:
            raise ValueError("Need at least one tensor to stack")
        c_tensors = ffi.new("Tensor*[]", [t._tensor for t in tensors])
        return Tensor(lib.cml_stack(c_tensors, len(tensors), dim))

    @staticmethod
    def cat(tensors: list, dim: int = 0) -> "Tensor":
        """Concatenate tensors along an existing dimension ``dim`` (torch.cat)."""
        tensors = list(tensors)
        if not tensors:
            raise ValueError("Need at least one tensor")
        c_tensors = ffi.new("Tensor*[]", [t._tensor for t in tensors])
        return Tensor(lib.cml_concat(c_tensors, len(tensors), dim))

    @staticmethod
    def eye(n: int, m: Optional[int] = None, dtype=None, device=None) -> "Tensor":
        """Identity matrix of order ``n`` (torch.eye); ``m`` is currently ignored."""
        config = _make_config(dtype, device)
        return Tensor(lib.cml_eye(n, config))

    @staticmethod
    def arange(start: float, end: float = None, step: float = 1.0, dtype=None, device=None) -> "Tensor":
        """Evenly spaced values over [start, end) with the given step (torch.arange).
        Called with one positional value, that value is ``end`` and start is 0."""
        if end is None:
            end = float(start)
            start = 0.0
        config = _make_config(dtype, device)
        return Tensor(lib.cml_arange(float(start), float(end), float(step), config))

    @staticmethod
    def linspace(start: float, end: float, steps: int = 100, dtype=None, device=None) -> "Tensor":
        """``steps`` values spaced evenly over the closed interval [start, end] (torch.linspace)."""
        config = _make_config(dtype, device)
        return Tensor(lib.cml_linspace(float(start), float(end), int(steps), config))

    def float(self) -> "Tensor":
        """Cast to float32 (torch.Tensor.float)."""
        return self.cast(DTYPE_FLOAT32)

    def double(self) -> "Tensor":
        """Cast to float64 (torch.Tensor.double)."""
        return self.cast(DTYPE_FLOAT64)

    def half(self) -> "Tensor":
        """Cast to float16 (torch.Tensor.half)."""
        return self.cast(DTYPE_FLOAT16)

    def int(self) -> "Tensor":
        """Cast to int32 (torch.Tensor.int)."""
        return self.cast(DTYPE_INT32)

    def long(self) -> "Tensor":
        """Cast to int64 (torch.Tensor.long)."""
        return self.cast(DTYPE_INT64)

    def bool(self) -> "Tensor":
        """Cast to bool, by truthiness (torch.Tensor.bool)."""
        return self.cast(DTYPE_BOOL)

    def complex64(self) -> "Tensor":
        """Cast to complex64 (interleaved [re, im] of float32)."""
        return self.cast(DTYPE_COMPLEX64)

    def complex128(self) -> "Tensor":
        """Cast to complex128 (interleaved [re, im] of float64)."""
        return self.cast(DTYPE_COMPLEX128)


class _TensorView(Tensor):
    """Non-owning view; does not free the underlying C tensor."""

    def __init__(self, c_tensor):
        """Wrap an existing C tensor pointer as a non-owning view."""
        self._tensor = c_tensor
        self._shape_cache = None

    def __del__(self):
        """No-op: a view never frees the C tensor it borrows."""
        pass


class init_context:
    """Context manager that calls ``init()`` on entry and ``cleanup()`` on exit."""

    def __init__(self):
        """Create the context manager; the runtime is initialized on entry."""
        self._initialized = False

    def __enter__(self):
        """Initialize the CML C runtime and return self."""
        lib.cml_init()
        self._initialized = True
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Tear down the runtime on exit; never suppresses exceptions."""
        if self._initialized:
            lib.cml_cleanup()
        return False


class set_grad_enabled:
    """Context manager that sets autograd on/off and restores it on exit
    (torch.set_grad_enabled)."""

    def __init__(self, mode: bool):
        """Record the desired grad mode to apply on entry."""
        self._mode = mode
        self._prev = True

    def __enter__(self):
        """Apply the grad mode, saving the previous state for restoration."""
        self._prev = lib.cml_is_grad_enabled()
        if self._mode:
            lib.cml_enable_grad()
        else:
            lib.cml_no_grad()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Restore the previous grad mode; never suppresses exceptions."""
        if self._prev:
            lib.cml_enable_grad()
        else:
            lib.cml_no_grad()
        return False


class no_grad(set_grad_enabled):
    """Context manager that disables autograd within its block (torch.no_grad)."""

    def __init__(self):
        """Create a context that turns autograd off on entry."""
        super().__init__(False)


class enable_grad(set_grad_enabled):
    """Context manager that enables autograd within its block (torch.enable_grad)."""

    def __init__(self):
        """Create a context that turns autograd on on entry."""
        super().__init__(True)


def is_grad_enabled() -> bool:
    """Whether autograd is currently enabled (torch.is_grad_enabled)."""
    return lib.cml_is_grad_enabled()


def is_device_available(device: int) -> bool:
    """Whether the given device backend is compiled in and usable; CPU is always True."""
    if device == DEVICE_CPU:
        return True
    try:
        if device == DEVICE_CUDA:
            return bool(lib.device_cuda_available())
        elif device == DEVICE_METAL:
            return bool(lib.device_metal_available())
        elif device == DEVICE_ROCM:
            return bool(lib.device_rocm_available())
    except (AttributeError, Exception):
        pass
    return False
