import csv, os
from collections import defaultdict
from common import ROOT, Group

REPO = "nebula/GenImage-arrow"


def raw_bytes(v):
    if isinstance(v, dict):
        return v["bytes"]
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    raise TypeError(f"image column is decoded ({type(v)}); cannot recover the original bytes")


def main():
    from datasets import Image as HFImage, load_from_disk
    from huggingface_hub import snapshot_download

    rows = list(csv.DictReader(open(os.path.join(ROOT, "data", "genimage", "anchors.csv"))))
    want = defaultdict(dict)
    for r in rows:
        want[r["source_path"].split("/")[0]][r["source_path"]] = (r["group"], r["stem"])
    groups = {g: Group("L0", "raw", g, flush_every=200) for g in {r["group"] for r in rows}}
    found = 0
    for gen in ("BigGAN", "ADM"):
        snap = snapshot_download(REPO, repo_type="dataset", allow_patterns=f"data/test/{gen}/*")
        ds = load_from_disk(os.path.join(snap, "data", "test", gen))
        if isinstance(ds.features["image"], HFImage):
            ds = ds.cast_column("image", HFImage(decode=False))
        for i, p in enumerate(ds["image_path"]):
            tg = want[gen].get(p)
            if tg is None:
                continue
            group, s = tg
            G = groups[group]
            if s in G:
                continue
            ext = os.path.splitext(p)[1].lower() or ".png"
            G.add_bytes(s + ext, raw_bytes(ds[i]["image"]))
            found += 1
    for G in groups.values():
        G.flush()
    print({g: len(G) for g, G in groups.items()}, "new:", found)


if __name__ == "__main__":
    main()
