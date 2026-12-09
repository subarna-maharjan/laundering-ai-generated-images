import argparse, csv, io, os, random
from PIL import Image
from common import ROOT, Group, center_crop

REPO = "nebula/GenImage-arrow"


def to_pil(v):
    if isinstance(v, Image.Image):
        return v
    if isinstance(v, dict):
        v = v["bytes"]
    return Image.open(io.BytesIO(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    from datasets import load_from_disk
    from huggingface_hub import snapshot_download

    out_csv = os.path.join(ROOT, "data", "genimage", "anchors.csv")
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    log = []
    real_pool = []
    for gen, group in [("BigGAN", "anchor_fake_biggan"), ("ADM", "anchor_fake_adm")]:
        snap = snapshot_download(REPO, repo_type="dataset", allow_patterns=f"data/test/{gen}/*")
        ds = load_from_disk(os.path.join(snap, "data", "test", gen))
        labels = ds["label"]
        fake_idx = [i for i, l in enumerate(labels) if l == 1]
        real_idx = [i for i, l in enumerate(labels) if l == 0]
        rng = random.Random(f"{a.seed}-{gen}")
        with Group("L0", "clean", group) as G:
            for i in sorted(rng.sample(fake_idx, a.n)):
                r = ds[i]
                img = to_pil(r["image"])
                s = f"{gen.lower()}_{i:06d}"
                if s not in G:
                    G.add(s, img.convert("RGB"), "jpg")
                log.append(dict(group=group, stem=s, source_path=r["image_path"], size=f"{img.size[0]}x{img.size[1]}"))
        real_pool += [(gen, ds, i) for i in real_idx]
        print(gen, "fakes:", len(fake_idx), "reals:", len(real_idx), flush=True)


    rng = random.Random(f"{a.seed}-imagenet")
    rng.shuffle(real_pool)
    seen, n = set(), 0
    G = Group("L0", "clean", "anchor_real_imagenet")
    for gen, ds, i in real_pool:
        if n >= a.n:
            break
        r = ds[i]
        name = os.path.basename(r["image_path"])
        if name in seen:
            continue
        img = to_pil(r["image"])
        img = img.convert("RGB")
        if min(img.size) < 256:
            continue
        seen.add(name)
        s = f"imagenet_{os.path.splitext(name)[0]}"
        if s not in G:
            G.add(s, center_crop(img, 256), "jpg")
        log.append(dict(group="anchor_real_imagenet", stem=s, source_path=r["image_path"],
                        size=f"{img.size[0]}x{img.size[1]}"))
        n += 1

    G.flush()
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    print("wrote", len(log), "anchors ->", out_csv)


if __name__ == "__main__":
    main()
