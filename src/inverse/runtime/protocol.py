"""Units, structured measurements and input validation shared by Houdini and the worker."""
import csv
import hashlib
import io
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np


class IBInputError(ValueError):
    """An ambiguity in the study must be fixed before starting any solves."""


class IBSolveError(RuntimeError):
    """A forward evaluation failed or could not be validated."""


class IBStopped(RuntimeError):
    """User cancellation or budget exhausted."""


def ib_require(ok, message):
    if not ok:
        raise IBInputError(message)


def ib_number(value, label, *, positive=False):
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        v = float("nan")
    ib_require(math.isfinite(v) and (not positive or v > 0),
               f"{label} needs a finite{' positive' if positive else ''} number. Got {value!r}.")
    return v


def ib_vector(values, label, size=3):
    ib_require(len(values) == size, f"{label} needs {size} components.")
    return np.array([ib_number(v, label) for v in values])


def ib_unit(v, label):
    a = np.asarray(v, dtype=float)
    length = np.linalg.norm(a, axis=-1, keepdims=True)
    ib_require(np.all(np.isfinite(length) & (length > 1e-14)), f"Zero or invalid {label}.")
    return a / length


def ib_name(value, label):
    v = str(value).strip()
    ib_require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9 _.+-]{0,79}", v),
               f"{label} needs a short name starting with a letter or digit. Got {v!r}.")
    return v


def ib_yes(value, label="enabled"):
    v = str(value).strip().lower()
    ib_require(v in ("", "1", "yes", "true", "0", "no", "false"),
               f"{label} expects yes or no.")
    return v in ("", "1", "yes", "true")


def ib_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def ib_atomic(path, text):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def ib_save(path, value):
    ib_atomic(path, json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def ib_file_sha(path):
    with Path(path).open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def ib_digest(spec, arrays):
    h = hashlib.sha256(ib_json(spec).encode())
    for name, value in sorted(arrays.items()):
        a = np.ascontiguousarray(value)
        ib_require(a.dtype.kind in "biuf", f"Expected numeric mesh data in {name}.")
        h.update(ib_json([name, a.shape, a.dtype.str]).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def ib_csv(path, rows, keys=None):
    if keys is None:
        keys = list(rows[0])
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            # Keep user-supplied labels inert when opened in a spreadsheet.
            w.writerow({k: ("'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                            else v) for k, v in row.items()})


def ib_aliases(mapping, label):
    aliases = {}
    for item in next(csv.reader([mapping], skipinitialspace=True, strict=True)):
        if not item.strip():
            continue
        key, sep, dest = item.rpartition("=")
        src, dst = key.strip().lower(), dest.strip().lower()
        ib_require(sep and src and dst and src not in aliases,
                   f"{label} needs unique header mappings like Load=fx, Elongation=ux.")
        aliases[src] = dst
    return aliases


def ib_table(text, label, mapping="", *, nodal=False):
    """Original=canonical headers. Unmapped columns are retained for explicit validation."""
    aliases = ib_aliases(mapping, label)
    text = text.lstrip("\ufeff").strip(" \r\n")  # A terminal tab encodes a missing component.
    ib_require(bool(text), f"Empty table in {label}.")
    dialect = "\t" if "\t" in text.splitlines()[0] else ","
    reader = csv.reader(io.StringIO(text), delimiter=dialect, strict=True)
    header = [v.strip().lower() for v in next(reader)]
    missing = set(aliases) - set(header)
    ib_require(not missing, f"{label} has no column {', '.join(sorted(missing))}.")
    fields = [aliases.get(v, v) for v in header]
    used = [k for k in fields if k != "-"]
    ib_require(used and all(used) and len(set(used)) == len(used),
               f"{label} has an empty or duplicated column name after mapping.")
    data = []
    positions = {"point", "x", "y", "z", "i", "j", "k"}
    expects_position = bool(positions.intersection(used))
    for line, values in enumerate(reader, 2):
        if not any(s.strip() for s in values):
            continue
        ib_require(len(fields) == len(values), f"{label} row {line} needs {len(fields)} columns.")
        row = {k: val.strip() for k, val in zip(fields, values) if val.strip() and k != "-"}
        if ib_yes(row.get("enabled", ""), f"{label} row {line} enabled"):
            for name in ("case", "role"):
                if name in used and name not in row:
                    hint = ("Specify a case for every nodal row or omit the case column." if nodal
                            else "Fill it or omit the column for defaults.")
                    raise IBInputError(f"{label} row {line} has a blank {name}. {hint}")
            if expects_position and not positions.intersection(row):
                ib_require("region" in row or row.get("scope") in ("surface", "volume"),
                           f"{label} row {line} has no marker location. Give coordinates or an explicit region.")
            data.append(row)
    ib_require(data, f"{label} has no enabled measurements or cases.")
    return data


_IB_LENGTH = {"m": 1., "cm": 1.e-2, "mm": 1.e-3, "um": 1.e-6, "µm": 1.e-6, "nm": 1.e-9}
_IB_FORCE = {"n": 1., "mn": .001, "kn": 1000., "un": 1.e-6, "µn": 1.e-6, "nn": 1.e-9, "MN": 1.e6}
_IB_STRESS = {"pa": 1., "kpa": 1.e3, "mpa": 1.e6, "gpa": 1.e9, "mmhg": 133.322387415,
              "cmh2o": 98.0665, "n/mm2": 1.e6, "bar": 1.e5, "mPa": 1.e-3}
_IB_OBS_KIND = {
    "tracked": "ratio", "nodal": "ratio", "indentation": "length", "probe_force": "force",
    "displacement": "length", "position": "length", "distance": "length", "extension": "length",
    "force": "force", "moment": "moment", "traction": "stress", "pressure": "stress",
    "contact_pressure": "stress", "nominal_stress": "stress", "volume": "volume",
    "volume_change": "volume", "cavity_volume": "volume", "area": "area", "area_change": "area",
    "green": "ratio", "small": "ratio", "log": "ratio", "almansi": "ratio", "jacobian": "ratio",
    "stretch": "ratio", "engineering": "ratio", "gauge": "ratio", "area_ratio": "ratio",
    "volume_ratio": "ratio", "image_green": "ratio", "image_small": "ratio",
    "image_log": "ratio", "image_almansi": "ratio", "image_engineering": "ratio",
}


def ib_symbol(unit):
    # Keep SI symbols with ambiguous prefixes distinct before accepting lowercase aliases.
    symbol = str(unit).strip().replace("μ", "µ").replace("²", "2").replace("³", "3").replace("^", "")
    symbol = symbol.replace("·", "").replace("*", "").replace(" ", "")
    if symbol == "mPa" or symbol.startswith("MN"):
        return symbol
    return symbol.lower()


class IBUnits:
    """Native mesh lengths and stresses. Force displays and applied totals use the chosen force unit."""
    def __init__(self, spec):
        self.labels = {k: str(spec.get(k, val)) for k, val in
                       (("length", "mm"), ("stress", "MPa"), ("force", "N"))}
        length, stress, force = [self.labels[k] for k in ("length", "stress", "force")]
        l, f, s = map(ib_symbol, (length, force, stress))
        ib_require(l in _IB_LENGTH and f in _IB_FORCE and s in _IB_STRESS, "Unknown model units.")
        self.labels.update(area=length+"2", volume=length+"3", ratio="1", moment=force+"·"+length)
        self.scale = {"length": _IB_LENGTH[l], "force": _IB_FORCE[f], "stress": _IB_STRESS[s]}
        self.force = self.scale["stress"] * self.scale["length"]**2 / self.scale["force"]
        self.thickness = ib_number(spec.get("thickness", 1.), "Plane thickness", positive=True)

    def factor(self, kind, unit):
        unit = ib_symbol(unit)
        if unit in ("", "model"):
            return 1.
        tables = {"length": _IB_LENGTH, "force": _IB_FORCE, "stress": _IB_STRESS}
        if kind in tables and unit in tables[kind]:
            return tables[kind][unit] / self.scale[kind]
        if kind == "ratio" and unit in ("1", "strain", "fraction", "%", "percent", "µε", "microstrain"):
            return {"%": .01, "percent": .01, "µε": 1e-6, "microstrain": 1e-6}.get(unit, 1.)
        if kind == "moment":
            for f, a in _IB_FORCE.items():
                for l, b in _IB_LENGTH.items():
                    if f + l == unit:
                        return a*b/(self.scale["force"]*self.scale["length"])
        if kind in ("area", "volume"):
            power = 2 if kind == "area" else 3
            unit = {"ml": "cm3", "ul": "mm3", "µl": "mm3", "l": "dm3"}.get(unit, unit)
            if unit.endswith(str(power)) and unit[:-1] in dict(_IB_LENGTH, dm=.1):
                return (dict(_IB_LENGTH, dm=.1)[unit[:-1]] / self.scale["length"])**power
        raise IBInputError(f"Unit {unit!r} cannot be converted to {self.labels[kind]}.")
