"""Element-wise math that works on plain floats and on NumPy arrays.

A network runs on plain Python floats when every parameter and input is a
single number, and on NumPy arrays when some are arrays ("batches": one value
per model). These helpers pick ``math`` for floats, which is several times
faster, and ``numpy`` for arrays. Custom nodes and coupling functions that use
them work in both modes.

``observed`` flags follow the same rule: a node's ``observed`` is a plain bool,
or a boolean array when only some models in a batch saw their input.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "is_array", "exp", "log", "log1p", "tanh", "sqrt", "sigmoid", "where", "maximum", "minimum",
    "isfinite", "any_true", "all_true", "logical_or", "simplify_flag", "read_observation", "as_param",
]


def is_array(x) -> bool:
    return isinstance(x, np.ndarray)


def exp(x):
    return np.exp(x) if isinstance(x, np.ndarray) else math.exp(x)


def log(x):
    return np.log(x) if isinstance(x, np.ndarray) else math.log(x)


def log1p(x):
    return np.log1p(x) if isinstance(x, np.ndarray) else math.log1p(x)


def tanh(x):
    return np.tanh(x) if isinstance(x, np.ndarray) else math.tanh(x)


def sqrt(x):
    return np.sqrt(x) if isinstance(x, np.ndarray) else math.sqrt(x)


def sigmoid(x):
    """Numerically stable logistic function 1 / (1 + exp(-x))."""
    if isinstance(x, np.ndarray):
        e = np.exp(-np.abs(x))
        return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def where(cond, a, b):
    """``a`` where ``cond`` is true, else ``b``. A plain bool ``cond`` returns ``a`` or ``b`` unchanged."""
    if isinstance(cond, np.ndarray):
        return np.where(cond, a, b)
    return a if cond else b


def maximum(x, y):
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return np.maximum(x, y)
    return x if x > y else y


def minimum(x, y):
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return np.minimum(x, y)
    return x if x < y else y


def isfinite(x):
    return np.isfinite(x) if isinstance(x, np.ndarray) else math.isfinite(x)


def any_true(flag) -> bool:
    """True if a bool flag, or any element of a boolean array, is true."""
    return bool(flag.any()) if isinstance(flag, np.ndarray) else bool(flag)


def all_true(flag) -> bool:
    """True if a bool flag, or every element of a boolean array, is true."""
    return bool(flag.all()) if isinstance(flag, np.ndarray) else bool(flag)


def logical_or(flags):
    """Element-wise OR of bools and boolean arrays, simplified to a plain bool when possible."""
    out = False
    for f in flags:
        if isinstance(f, np.ndarray):
            out = f if out is False else np.logical_or(out, f)
        elif f:
            return True
    return simplify_flag(out)


def simplify_flag(flag):
    """Turn an all-true or all-false boolean array into a plain bool."""
    if isinstance(flag, np.ndarray):
        if flag.all():
            return True
        if not flag.any():
            return False
        return flag
    return bool(flag)


def read_observation(value):
    """``(value, observed)`` for one input on one trial.

    ``value`` is a number, None or NaN (missing), or an array with one entry per
    model of a batch (NaN entries are missing for that model). ``observed`` is a
    bool, or a boolean array when only some models have data.
    """
    if value is None:
        return float("nan"), False
    if not isinstance(value, (int, float)):
        arr = np.asarray(value, dtype=float)
        if arr.ndim:
            return arr, simplify_flag(~np.isnan(arr))
        value = float(arr)
    value = float(value)
    if math.isnan(value):
        return float("nan"), False
    return value, True


def as_param(value, name: str = "parameter"):
    """A parameter as a float, or as a float array for a batch of models."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    arr = np.array(value, dtype=float)
    if arr.ndim == 0:
        return float(arr)
    if arr.size == 0:
        raise ValueError(f"{name} is an empty array")
    return arr


def fmt(value) -> str:
    """Short display of a parameter: the number, or a range for a batch."""
    if isinstance(value, np.ndarray):
        return f"[{value.size} values {np.nanmin(value):g}..{np.nanmax(value):g}]"
    return f"{value:g}"
