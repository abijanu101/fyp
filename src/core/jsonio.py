"""Strict JSON for results files: undefined numbers (NaN, inf) are written as null, so any JSON
reader accepts the file (Python's json writes NaN, which strict parsers reject). Reading maps null
back to NaN, so numeric code that expects NaN for "undefined" keeps working.

  dumps(obj, **kw)  json.dumps with NaN/inf -> null, numpy scalars as numbers, allow_nan=False
  loads(text)       json.loads with null -> nan
"""

from __future__ import annotations

import json
import math

import numpy as np


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_clean(v) for v in o.tolist()]
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    return o


def dumps(obj, **kw) -> str:
    kw.setdefault("default", float)
    return json.dumps(_clean(obj), allow_nan=False, **kw)


def _restore(o):
    if isinstance(o, dict):
        return {k: _restore(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_restore(v) for v in o]
    return float("nan") if o is None else o


def loads(text: str):
    return _restore(json.loads(text))
