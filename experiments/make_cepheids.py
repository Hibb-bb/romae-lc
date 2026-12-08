"""One data set with every Cepheid that has a ZTF light curve, from Chen et al. 2020 and from ZTFxPC.

    python -m experiments.make_cepheids --out /projects/bfrf/hibb/cepheids/CEP-ZTF-v0

Chen: class DCEP and T2CEP (1,461 stars). ZTFxPC: superclass CEP, all three splits (261 stars). No star
is in both. The result has one split, ``test``, in the layout of PC_matches, so every evaluation tool
reads it. ``period`` is the catalogue period, unchanged. The column ``source`` is chen, ours_train,
ours_validation or ours_test (the model saw the ours_train stars, with their periods, in training).
"""
import argparse
import collections
import glob
import json
import os

import pyarrow as pa
import pyarrow.compute as pc


def tables(folder):
    for f in sorted(glob.glob(folder + "/data-*.arrow")):
        with pa.memory_map(f) as src:
            yield pa.ipc.open_stream(src).read_all()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chen", default="/projects/bfrf/data/chen20_ztf_dr24")
    ap.add_argument("--pc", default=os.path.join(os.environ.get("PC_MATCHES", "/projects/bfrf/data/PC_matches"), "ZTFxPC"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import datasets

    parts, ref = [], None

    def add(t, source, mask):
        nonlocal ref
        t = t.filter(mask)
        if t.num_rows == 0:
            return
        t = t.drop_columns([c for c in ("superclass_str", "split") if c in t.column_names])
        t = t.append_column("superclass_str", pa.array(["CEP"] * t.num_rows)).append_column("source", pa.array([source] * t.num_rows))
        ref = ref or t.schema
        parts.append(t.select(ref.names).cast(ref))

    for shard in sorted(glob.glob(a.chen + "/shard_*")):
        for t in tables(shard):
            add(t, "chen", pc.is_in(t.column("class_str"), value_set=pa.array(["DCEP", "T2CEP"])))
        print(shard, sum(p.num_rows for p in parts), flush=True)
    for split in ("train", "validation", "test"):
        for t in tables(f"{a.pc}/{split}"):
            add(t, "ours_" + split, pc.equal(t.column("superclass_str"), "CEP"))
    ds = datasets.Dataset(pa.concat_tables(parts).combine_chunks())
    print(len(ds), dict(collections.Counter(ds["source"])), dict(collections.Counter(ds["class_str"])))
    datasets.DatasetDict({"test": ds}).save_to_disk(a.out)
    with open(os.path.join(a.out, "README.json"), "w") as fh:
        json.dump({"what": __doc__, "stars": len(ds), "source": dict(collections.Counter(ds["source"]))}, fh, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
