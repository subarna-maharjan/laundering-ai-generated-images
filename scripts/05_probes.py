import argparse, csv, os, time
import numpy as np
from common import (AE_NAMES, CROP, REAL_RAW, RESULTS, Group, Reencoder, center_crop, load_rgb,
                    read_captions, stem)


def psnr(a, b):
    mse = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
    return 10 * np.log10(255 ** 2 / max(mse, 1e-10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aes", nargs="*", default=AE_NAMES)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    rows = [r for r in read_captions() if r["role"] == "prompt"][: a.limit]
    os.makedirs(RESULTS, exist_ok=True)
    qpath = os.path.join(RESULTS, "probe_recon_quality.csv")
    new = not os.path.exists(qpath)
    qf = open(qpath, "a", newline="")
    qw = csv.writer(qf)
    if new:
        qw.writerow(["ae", "stem", "psnr_db"])

    for ae in a.aes:
        G = Group("L0", "clean", f"probe_{ae}", flush_every=25)
        todo = [r for r in rows if stem(r["image_id"]) not in G]
        print(f"[{ae}] {len(rows) - len(todo)} done, {len(todo)} to do", flush=True)
        if not todo:
            continue
        t0 = time.time()
        rec = Reencoder(ae)
        ps = []
        for r in todo:
            x = center_crop(load_rgb(os.path.join(REAL_RAW, r["file_name"])), CROP)
            y = rec(x)
            assert y.size == x.size
            p = psnr(x, y)
            ps.append(p)
            qw.writerow([ae, stem(r["image_id"]), f"{p:.3f}"])
            G.add(stem(r["image_id"]), y, "jpg")
        G.flush()
        qf.flush()
        print(f"[{ae}] {len(todo)} probes in {time.time() - t0:.0f}s; recon PSNR mean {np.mean(ps):.2f} dB "
              f"(min {np.min(ps):.2f}, max {np.max(ps):.2f})", flush=True)
        del rec
        import torch; torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
