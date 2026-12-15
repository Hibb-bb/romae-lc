"""When each survey observed: the number of points per 30 days in every band of a PC data set, over all
its stars (all splits). Two surveys can only be asked about each other inside one window when they observed
in the same years; this figure shows which pairs can.

    python -m experiments.eval.survey_coverage --data /projects/bfrf/data/PC_matches_v2/ZTF-ATLAS-ASASSN-min2
    -> OUT/coverage.json (the counts), OUT/coverage.pdf and .png

CPU only; reads the dates and nothing else."""

import argparse
import json
from pathlib import Path

import numpy as np

SURVEY_COLOUR = {"ZTF": "#0072B2", "ATLAS": "#D55E00", "ASASSN": "#009E73"}  # Okabe-Ito, safe for colour-blind readers
SURVEY_NAME = {"ZTF": "ZTF", "ATLAS": "ATLAS", "ASASSN": "ASAS-SN"}
ORDER = ("V_ASASSN", "g_ASASSN", "c_ATLAS", "o_ATLAS", "g_ZTF", "r_ZTF", "i_ZTF")
BIN = 30.0  # days


def count(data):
    """{band: (points per bin, stars with a point)}, the bin edges (MJD) and the number of stars."""
    import pyarrow.compute as pc
    from datasets import load_from_disk

    dd = load_from_disk(data)
    cols, n_stars = {}, 0
    for split in dd:
        lc = dd[split].data.table.column("lightcurve").combine_chunks()
        n_stars += len(lc)
        for band in [f.name for f in lc.type]:
            mjd = pc.struct_field(lc, [band, "mjd"])
            flat = pc.list_flatten(mjd).to_numpy(zero_copy_only=False)
            has = int(pc.sum(pc.greater(pc.list_value_length(mjd), 0)).as_py() or 0)
            t, n = cols.get(band, (np.empty(0), 0))
            cols[band] = (np.concatenate([t, flat[np.isfinite(flat)]]), n + has)
    lo = np.floor(min(t.min() for t, _ in cols.values() if len(t)) / BIN) * BIN
    hi = np.ceil(max(t.max() for t, _ in cols.values() if len(t)) / BIN) * BIN
    edges = np.arange(lo, hi + BIN, BIN)
    return {b: (np.histogram(t, edges)[0], n) for b, (t, n) in cols.items()}, edges, n_stars


def span(counts, edges, share=0.005):
    """First and last MJD between which all but ``share`` of a band's points fall at each end."""
    c = np.cumsum(counts) / max(counts.sum(), 1)
    return float(edges[np.searchsorted(c, share)]), float(edges[min(np.searchsorted(c, 1 - share) + 1, len(edges) - 1)])


def draw(res, out, window=250.0):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy.time import Time

    year = lambda mjd: Time(np.asarray(mjd, float), format="mjd").decimalyear
    edges = np.array(res["edges"])
    bands = [b for b in ORDER if b in res["bands"] and sum(res["bands"][b]["counts"])] + \
            [b for b in res["bands"] if b not in ORDER and sum(res["bands"][b]["counts"])]
    fig, ax = plt.subplots(figsize=(7.0, 0.42 * len(bands) + 1.0))
    x = year(np.repeat(edges, 2)[1:-1])
    for i, b in enumerate(bands):
        r = res["bands"][b]
        y0 = len(bands) - 1 - i
        col = SURVEY_COLOUR.get(b.split("_")[1], "#555555")
        h = np.repeat(np.array(r["counts"], float), 2)
        ax.fill_between(x, y0, y0 + 0.8 * h / h.max(), color=col, lw=0)
        ax.plot(year(r["span"]), [y0, y0], color=col, lw=1.2, solid_capstyle="butt")
        ax.text(-0.01, y0 + 0.3, f"{SURVEY_NAME.get(b.split('_')[1], b.split('_')[1])} {b.split('_')[0]}", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=9)
        ax.text(1.01, y0 + 0.3, f"{r['stars'] / 1000:.0f}k stars", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8, color="#555555")
    x0 = year(edges[0]) + 0.15
    ax.plot([x0, x0 + window / 365.25], [len(bands) - 0.05] * 2, color="black", lw=2, solid_capstyle="butt")
    ax.text(x0 + window / 365.25 + 0.1, len(bands) - 0.05, f"one window ({window:g} d)", va="center", fontsize=8)
    ax.set_ylim(-0.25, len(bands) + 0.25)
    ax.set_xlim(year(edges[0]), year(edges[-1]))
    ax.set_yticks([])
    ax.set_xlabel("year of observation")
    ax.grid(axis="x", color="#dddddd", lw=0.6)
    ax.set_axisbelow(True)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(Path(out) / f"coverage.{ext}", dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/projects/bfrf/data/PC_matches_v2/ZTF-ATLAS-ASASSN-min2")
    ap.add_argument("--out", default="experiments/results/survey_coverage")
    ap.add_argument("--window", type=float, default=250.0, help="the window length drawn as a scale bar, days")
    ap.add_argument("--redraw", action="store_true", help="draw again from coverage.json")
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    path = Path(a.out) / "coverage.json"
    if not a.redraw:
        hist, edges, n_stars = count(a.data)
        res = dict(data=a.data, bin_days=BIN, n_stars=n_stars, edges=edges.tolist(),
                   bands={b: dict(counts=c.tolist(), stars=n, points=int(c.sum()), span=span(c, edges)) for b, (c, n) in hist.items()})
        path.write_text(json.dumps(res))
    res = json.loads(path.read_text())
    from astropy.time import Time

    for b, r in res["bands"].items():
        if r["points"]:
            print(f"{b:10s} {r['stars']:6d} stars {r['points']:9d} points  {Time(r['span'][0], format='mjd').iso[:10]} to {Time(r['span'][1], format='mjd').iso[:10]}")
    draw(res, a.out, a.window)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
