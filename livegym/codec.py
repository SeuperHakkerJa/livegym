"""Wire serialization: msgpack with a NumPy ndarray extension type.

Array-like values (NumPy, PyTorch, JAX) are converted to contiguous NumPy
arrays and encoded as extension type 1: `msgpack([dtype_str, shape]) + bytes`.
"""

from __future__ import annotations

from typing import Any

import msgpack
import numpy as np

_NDARRAY_EXT = 1


def to_numpy(x: Any) -> Any:
    """Recursively convert PyTorch/JAX tensors and NumPy scalars to NumPy/Python values."""
    if isinstance(x, np.ndarray):
        return x
    mod = type(x).__module__
    if mod.startswith("torch"):
        return x.detach().cpu().numpy()
    if mod.startswith("jax") or mod.startswith("jaxlib"):
        return np.asarray(x)
    if isinstance(x, dict):
        return {k: to_numpy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_numpy(v) for v in x)
    if isinstance(x, np.generic):
        return x.item()
    return x


def _encode_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        arr = np.ascontiguousarray(obj)
        header = msgpack.packb([arr.dtype.str, list(arr.shape)])
        return msgpack.ExtType(_NDARRAY_EXT, header + arr.tobytes())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, tuple):
        return list(obj)
    converted = to_numpy(obj)
    if converted is not obj:
        return converted
    raise TypeError(f"livegym cannot encode {type(obj)!r}")


def _decode_ext(code: int, data: bytes) -> Any:
    if code != _NDARRAY_EXT:
        return msgpack.ExtType(code, data)
    unpacker = msgpack.Unpacker(raw=False)
    unpacker.feed(data)
    dtype, shape = next(unpacker)
    offset = unpacker.tell()
    return np.frombuffer(data, dtype=np.dtype(dtype), offset=offset).reshape(shape).copy()


def pack(obj: Any) -> bytes:
    return msgpack.packb(to_numpy(obj), default=_encode_default, use_bin_type=True)


def unpack(data: bytes) -> Any:
    return msgpack.unpackb(data, ext_hook=_decode_ext, raw=False, strict_map_key=False)


def index_batch(x: Any, i: int) -> Any:
    """Slice element `i` along the leading batch axis, recursively."""
    if isinstance(x, dict):
        return {k: index_batch(v, i) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(index_batch(v, i) for v in x)
    return x[i]


def jsonable(x: Any) -> Any:
    """Best-effort conversion to JSON-safe values for log files."""
    x = to_numpy(x)
    if isinstance(x, np.ndarray):
        return x.tolist() if x.size <= 64 else f"<array {x.dtype} {list(x.shape)}>"
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, (str, int, float, bool)) or x is None:
        return x
    return repr(x)
