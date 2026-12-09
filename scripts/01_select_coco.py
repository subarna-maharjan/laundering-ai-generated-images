import argparse, csv, json, os, random, urllib.request
from concurrent.futures import ThreadPoolExecutor
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COCO = os.path.join(ROOT, "data", "coco")

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=1000)
ap.add_argument("--n_prompt", type=int, default=500, help="first n_prompt images are the generator prompts")
ap.add_argument("--seed", type=int, default=2026)
ap.add_argument("--min_side", type=int, default=384)
args = ap.parse_args()

caps = json.load(open(os.path.join(COCO, "annotations", "captions_val2017.json")))
imgs = {im["id"]: im for im in caps["images"]}
by_img = {}
for a in caps["annotations"]:
    by_img.setdefault(a["image_id"], []).append(a)

rng = random.Random(args.seed)
eligible = sorted(i for i, im in imgs.items()
                  if min(im["width"], im["height"]) >= args.min_side and i in by_img)
rng.shuffle(eligible)

out_dir = os.path.join(COCO, f"real_{args.n}")
os.makedirs(out_dir, exist_ok=True)

for d in os.listdir(COCO):
    if d.startswith("real_") and d != os.path.basename(out_dir):
        for f in os.listdir(os.path.join(COCO, d)):
            dst = os.path.join(out_dir, f)
            if not os.path.exists(dst):
                os.link(os.path.join(COCO, d, f), dst)

def fetch(iid):
    im = imgs[iid]
    path = os.path.join(out_dir, im["file_name"])
    if not os.path.exists(path):
        urllib.request.urlretrieve(im["coco_url"], path)
    return path


chosen, pos = [], 0
with ThreadPoolExecutor(16) as ex:
    while len(chosen) < args.n:
        batch = eligible[pos: pos + (args.n - len(chosen)) + 10]
        pos += len(batch)
        for iid, path in zip(batch, ex.map(fetch, batch)):
            if len(chosen) < args.n and Image.open(path).mode == "RGB":
                chosen.append(iid)


keep = {imgs[i]["file_name"] for i in chosen}
for f in os.listdir(out_dir):
    if f not in keep:
        os.remove(os.path.join(out_dir, f))


with open(os.path.join(COCO, "selection_order.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["order", "image_id", "file_name"])
    for k, iid in enumerate(eligible):
        w.writerow([k, iid, imgs[iid]["file_name"]])


split_rng = random.Random(args.seed + 1)
groups = [range(0, args.n_prompt), range(args.n_prompt, args.n)]
calib = set()
for g in groups:
    calib |= set(split_rng.sample(list(g), k=round(0.2 * len(g))))
rows = []
for idx, iid in enumerate(chosen):
    im = imgs[iid]
    a = random.Random(iid).choice(sorted(by_img[iid], key=lambda x: x["id"]))
    rows.append(dict(idx=idx, image_id=iid, file_name=im["file_name"],
                     width=im["width"], height=im["height"],
                     caption_id=a["id"], caption=" ".join(a["caption"].split()),
                     seed=iid, role="prompt" if idx < args.n_prompt else "extra_real",
                     split="calib" if idx in calib else "test"))
with open(os.path.join(COCO, f"captions_{args.n}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

print(f"selected {len(rows)} images -> {out_dir}")
print(f"captions -> {os.path.join(COCO, f'captions_{args.n}.csv')}")
