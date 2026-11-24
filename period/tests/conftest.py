"""Made-up stars with known periods, and a tiny arrow dataset in the real layout."""

from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pytest

from period.grid import frequency_grid

BASELINE = 1000.0  # days: irregular sampling over about three years
P_MIN, P_MAX = 0.1, 50.0  # a small grid (about 50,000 frequencies) keeps the tests fast


def shape(kind: str, phase: np.ndarray) -> np.ndarray:
    """A light-curve shape in magnitudes around 0, for phases in [0, 1)."""
    if kind == "sine":
        return 0.3 * np.sin(2 * np.pi * phase)
    if kind == "sawtooth":  # a fast rise and a slow decline
        return 0.6 * (phase - 0.5)
    if kind == "eclipse":  # two dips, half a period apart; the second is less deep
        out = np.zeros_like(phase)
        for centre, depth in ((0.25, 0.5), (0.75, 0.3)):
            d = np.abs(phase - centre)
            out += depth * np.exp(-0.5 * (d / 0.03) ** 2)  # fainter = larger magnitude
        return out
    raise ValueError(kind)


def make_bands(kind: str, period: float, seed: int = 0, sizes=None, noise: float = 0.02) -> dict:
    """One star: ``{band: (mjd, mag, err)}`` with a different mean per band."""
    rng = np.random.default_rng(seed)
    sizes = sizes or {"g_ZTF": 250, "r_ZTF": 300, "i_ZTF": 40}
    bands = {}
    for j, (name, n) in enumerate(sizes.items()):
        t = np.sort(rng.uniform(0.0, BASELINE, n)) + 58000.0
        y = 15.0 + 0.4 * j + shape(kind, np.mod(t / period, 1.0)) + noise * rng.normal(size=n)
        bands[name] = (t, y, np.full(n, noise))
    return bands


@pytest.fixture(scope="session")
def grid():
    return frequency_grid(BASELINE, p_min=P_MIN, p_max=P_MAX)


@pytest.fixture(scope="session")
def sine():
    return make_bands("sine", 0.737)


@pytest.fixture(scope="session")
def eclipse():
    return make_bands("eclipse", 1.613, seed=1, sizes={"g_ZTF": 500, "r_ZTF": 600})


@pytest.fixture(scope="session")
def sawtooth():
    return make_bands("sawtooth", 0.551, seed=2)


# --- a tiny dataset in the layout of PC_matches -------------------------------

_LIST = pa.list_(pa.float64())
_ZTF = pa.struct([("mjd", _LIST), ("mag", _LIST), ("mag_unc", _LIST), ("length", pa.int64()),
                  ("clean", pa.list_(pa.bool_()))])
_ATLAS = pa.struct([("mjd", _LIST), ("mag", _LIST), ("mag_unc", _LIST), ("length", pa.int64())])
SCHEMA = pa.schema([
    ("gaia_dr3_source_id", pa.string()),
    ("period", pa.float64()),
    ("class_str", pa.string()),
    ("superclass_str", pa.string()),
    ("lightcurve", pa.struct([("g_ZTF", _ZTF), ("r_ZTF", _ZTF), ("o_ATLAS", _ATLAS)])),
])


def band_cell(t, y, e, clean=None):
    cell = {"mjd": list(map(float, t)), "mag": list(map(float, y)),
            "mag_unc": list(map(float, e)), "length": len(t)}
    if clean is not None:
        cell["clean"] = [bool(c) for c in clean]
    return cell


def write_dataset(root, rows, split="test", n_files=2):
    """Write rows as arrow stream files, as ``datasets`` does on save_to_disk."""
    folder = root / split
    folder.mkdir(parents=True)
    names = []
    for i in range(n_files):
        part = rows[i * len(rows) // n_files : (i + 1) * len(rows) // n_files]
        name = f"data-{i:05d}-of-{n_files:05d}.arrow"
        table = pa.Table.from_pylist(part, schema=SCHEMA)
        with pa.OSFile(str(folder / name), "wb") as sink, pa.ipc.new_stream(sink, SCHEMA) as writer:
            writer.write_table(table)
        names.append({"filename": name})
    (folder / "state.json").write_text(json.dumps({"_data_files": names}))
    return root


PERIODS = (0.737, 1.31, 2.9, 0.412, 5.7, 0.93)


@pytest.fixture(scope="session")
def tiny_root(tmp_path_factory):
    """Six sine stars with two ZTF bands and one ATLAS band."""
    rows = []
    for i, p in enumerate(PERIODS):
        b = make_bands("sine", p, seed=10 + i,
                       sizes={"g_ZTF": 120, "r_ZTF": 160, "o_ATLAS": 90})
        rows.append({
            "gaia_dr3_source_id": str(1000 + i),
            "period": p,
            "class_str": "RRAB" if i % 2 else "EW",
            "superclass_str": "RR" if i % 2 else "ECL",
            "lightcurve": {
                "g_ZTF": band_cell(*b["g_ZTF"], clean=[True] * 120),
                "r_ZTF": band_cell(*b["r_ZTF"], clean=[True] * 160),
                "o_ATLAS": band_cell(*b["o_ATLAS"]),
            },
        })
    return write_dataset(tmp_path_factory.mktemp("tiny"), rows)
