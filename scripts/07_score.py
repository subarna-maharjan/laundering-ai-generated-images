import argparse, csv, os, time
from collections import defaultdict
import numpy as np
import torch
from common import RESULTS, build_manifest, image_size, open_image
import detectors as D


class DS(torch.utils.data.Dataset):
    def __init__(self, paths, det):
        self.paths, self.det = paths, det

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.det.preprocess(open_image(self.paths[i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dets", nargs="*", default=D.ALL)
    ap.add_argument("--levels", nargs="*", default=None)
    ap.add_argument("--ops", nargs="*", default=None)
    ap.add_argument("--groups", nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=None, help="first N images per (level, op, group)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()

    rows = build_manifest(a.levels)
    os.makedirs(os.path.join(RESULTS, "scores"), exist_ok=True)
    if a.levels is None and a.ops is None and a.groups is None and a.limit is None:
        with open(os.path.join(RESULTS, "manifest.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if a.ops:
        rows = [r for r in rows if r["op"] in a.ops]
    if a.groups:
        rows = [r for r in rows if r["group"] in a.groups]
    if a.limit:
        cnt = defaultdict(int)
        keep = []
        for r in rows:
            k = (r["level"], r["op"], r["group"])
            if cnt[k] < a.limit:
                keep.append(r); cnt[k] += 1
        rows = keep

    for name in a.dets:
        out = os.path.join(RESULTS, "scores", f"{name}.csv")
        done = set()
        if os.path.exists(out):
            done = {r["path"] for r in csv.DictReader(open(out))}
        todo = [r["path"] for r in rows if r["path"] not in done]
        print(f"[{name}] {len(done)} scored, {len(todo)} to score", flush=True)
        if not todo:
            continue
        t0 = time.time()
        det = D.REGISTRY[name]()
        print(f"[{name}] loaded in {time.time() - t0:.0f}s", flush=True)


        by_size = defaultdict(list)
        for p in todo:
            by_size[image_size(p)].append(p)

        new = not os.path.exists(out)
        f = open(out, "a", newline="")
        w = csv.writer(f)
        if new:
            w.writerow(["path", "score"])
        n, t0 = 0, time.time()
        for size, paths in by_size.items():
            dl = torch.utils.data.DataLoader(DS(paths, det), batch_size=det.batch_size, num_workers=a.workers)
            k = 0
            for x in dl:
                s = det.forward(x.to(det.device)).float().cpu().numpy().reshape(-1)
                assert np.all(np.isfinite(s)), f"non-finite score in {paths[k:k + len(s)]}"
                for p, v in zip(paths[k:k + len(s)], s):
                    w.writerow([p, f"{v:.6g}"])
                k += len(s)
                n += len(s)
            f.flush()
            print(f"[{name}] {n}/{len(todo)} ({n / (time.time() - t0):.1f} img/s) last size {size}", flush=True)
        f.close()
        del det
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
