"""The StarEmbed benchmark set (Hugging Face ``StarEmbed/ZTF_40k``) in the layout that :func:`src.load_pc` reads.

StarEmbed (arXiv 2510.06200): about 40,000 ZTF light curves of the Catalina periodic variable star catalogue,
seven classes, its own train / validation / test split, and an ``anom`` split of ten rare classes. The paper
uses the g and r bands only, so only these are written (``g_ZTF``, ``r_ZTF``).

Its rows: ``sourceid`` (a Catalina id), ``bands_data.<g|r|i>.{mjd, target, past_feat_dynamic_real}``
(magnitude and its error), ``period``, ``class_str``, ``ra``, ``dec``. A band can be missing (null).

Written rows: ``lightcurve.<band>.{mjd, mag, mag_unc}``, ``period``, ``class_str``, ``superclass_str``,
``sourceid``, ``ra``, ``dec``, ``split``, ``anom_flag``, and ``gaia_dr3_source_id``. The set has no Gaia id:
that field holds the Catalina id, because the loader takes the star's id from it. Do not match it to Gaia.

The three benchmark splits go to ``<out>``; the ``anom`` split goes to ``<out>_anom`` (as its ``test`` split),
so its classes do not enter the class list of the benchmark.

    python -m experiments.make_starembed --src /work/hdd/bfrf/hibb/starembed/ZTF_40k \
        --out /work/hdd/bfrf/hibb/starembed/ZTF_40k_pc
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

BANDS = {"g": "g_ZTF", "r": "r_ZTF"}
SUPER = {"EW": "ECL", "EA": "ECL", "RRab": "RR", "RRc": "RR", "RRd": "RR", "RS CVn": "ROT", "LPV": "LPV"}


def convert(rows: list[dict], split: str, anom: bool) -> list[dict]:
    out = []
    for r in rows:
        lc = {}
        for b, name in BANDS.items():
            d = (r["bands_data"] or {}).get(b)
            if d is None:
                lc[name] = {"mjd": [], "mag": [], "mag_unc": []}
                continue
            if not len(d["mjd"]) == len(d["target"]) == len(d["past_feat_dynamic_real"]):
                raise ValueError(f"{r['sourceid']} band {b}: times, magnitudes and errors differ in length")
            lc[name] = {"mjd": d["mjd"], "mag": d["target"], "mag_unc": d["past_feat_dynamic_real"]}
        out.append(
            {
                "gaia_dr3_source_id": r["sourceid"],
                "sourceid": r["sourceid"],
                "ra": r["ra"],
                "dec": r["dec"],
                "period": r["period"],
                "class_str": r["class_str"],
                "superclass_str": "ANOM" if anom else SUPER[r["class_str"]],
                "lightcurve": lc,
                "split": split,
                "anom_flag": anom,
            }
        )
    return out


def read(src: Path, split: str) -> list[dict]:
    import pyarrow.parquet as pq

    files = sorted(glob.glob(str(src / "data" / f"{split}-*.parquet")))
    if not files:
        raise FileNotFoundError(f"no {split}-*.parquet under {src / 'data'}")
    rows = []
    for f in files:
        rows += pq.read_table(f).to_pylist()
    return rows


def main(argv=None) -> None:
    import datasets

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, help="the downloaded StarEmbed/ZTF_40k folder")
    ap.add_argument("--out", required=True, help="the output folder (and <out>_anom for the anom split)")
    args = ap.parse_args(argv)
    src, out = Path(args.src), Path(args.out)
    for p in (out, Path(str(out) + "_anom")):
        if p.exists():
            raise SystemExit(f"{p} exists; this script does not overwrite")
    dd = {}
    for split in ("train", "validation", "test"):
        dd[split] = datasets.Dataset.from_list(convert(read(src, split), split, False))
        print(split, len(dd[split]), "stars")
    datasets.DatasetDict(dd).save_to_disk(str(out))
    anom = datasets.Dataset.from_list(convert(read(src, "anom"), "anom", True))
    print("anom", len(anom), "stars")
    datasets.DatasetDict({"test": anom}).save_to_disk(str(out) + "_anom")


if __name__ == "__main__":
    main()
