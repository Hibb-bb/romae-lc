"""Two survey sets cut down to the stars that are in both.

Each set is a folder in the layout that :func:`src.load_pc` reads (splits ``train``, ``validation``, ``test``;
one row per star with ``gaia_dr3_source_id``). A star is kept when its id is in the same split of both sets.
A star that sits in different splits of the two sets is left out and counted. The rows are not changed.

    python -m experiments.make_intersection --sets /projects/bfrf/data/PC_matches_v2/ZTFxPC \\
        /projects/bfrf/data/PC_matches_v2/ATLASxPC --out /work/hdd/bfrf/hibb/isect_ztf_atlas

writes ``<out>/ZTFxPC`` and ``<out>/ATLASxPC`` and a ``README.json`` with the counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ID = "gaia_dr3_source_id"
SPLITS = ("train", "validation", "test")


def common_ids(ids_a: dict, ids_b: dict) -> tuple[dict, int]:
    """``({split: ids in that split of both}, stars in both sets but in different splits)``."""
    keep = {s: set(ids_a[s]) & set(ids_b[s]) for s in ids_a if s in ids_b}
    both = set().union(*map(set, ids_a.values())) & set().union(*map(set, ids_b.values()))
    return keep, len(both) - sum(len(v) for v in keep.values())


def main(argv=None):
    import datasets

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs=2, required=True, help="the two set folders")
    ap.add_argument("--out", required=True, help="the cut sets are written to <out>/<name of the set folder>")
    a = ap.parse_args(argv)
    dds = [datasets.load_from_disk(p) for p in a.sets]
    ids = [{s: [str(i) for i in dd[s][ID]] for s in SPLITS if s in dd} for dd in dds]
    keep, crossed = common_ids(*ids)
    out = Path(a.out)
    counts = {}
    for path, dd, idd in zip(a.sets, dds, ids):
        name = Path(path).name
        cut = datasets.DatasetDict({s: dd[s].select([k for k, i in enumerate(idd[s]) if i in keep[s]]) for s in keep})
        cut.save_to_disk(str(out / name))
        counts[name] = {s: dict(before=len(idd[s]), kept=len(cut[s])) for s in keep}
        print(name, counts[name], flush=True)
    readme = dict(sets=list(a.sets), rule="a star is kept when its id is in the same split of both sets",
                  counts=counts, in_both_but_different_splits=crossed)  # fmt: skip
    (out / "README.json").write_text(json.dumps(readme, indent=1))
    print("in both sets but in different splits (left out):", crossed)


if __name__ == "__main__":
    main()
