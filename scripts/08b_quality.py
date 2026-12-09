import argparse, os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from common import IMAGES, RESULTS, build_manifest, open_image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_group", type=int, default=200, help="images per (op, group); 0 = all")
    a = ap.parse_args()
    import lpips
    lp = lpips.LPIPS(net="alex", verbose=False).cuda().eval()
    man = pd.DataFrame(build_manifest(["L1", "L2", "L3", "L4"]))
    man = man[~((man.level == "L4") & (man.kind == "real"))]
    if a.per_group:
        man = man.sample(frac=1, random_state=0).groupby(["op", "group"]).head(a.per_group)
    out = []
    for r in man.itertuples():
        try:
            ref = open_image(os.path.join(IMAGES, "L0", "clean", r.group + ".zip", r.stem + ".jpg"))
        except (KeyError, FileNotFoundError):
            continue
        x = open_image(r.path)
        if x.size != ref.size:
            x = x.resize(ref.size, Image.BICUBIC)
        A, Bv = np.asarray(ref, np.float64), np.asarray(x, np.float64)
        mse = np.mean((A - Bv) ** 2)
        psnr = 10 * np.log10(255 ** 2 / max(mse, 1e-10))
        ta = torch.from_numpy(A / 127.5 - 1).permute(2, 0, 1)[None].float().cuda()
        tb = torch.from_numpy(Bv / 127.5 - 1).permute(2, 0, 1)[None].float().cuda()
        with torch.inference_mode():
            d = lp(ta, tb).item()
        out.append(dict(level=r.level, op=r.op, group=r.group, kind=r.kind, stem=r.stem, psnr=psnr, lpips=d))
    df = pd.DataFrame(out)
    df.to_csv(os.path.join(RESULTS, "quality_per_image.csv"), index=False)
    os.makedirs(os.path.join(RESULTS, "tables"), exist_ok=True)
    t = df.groupby(["level", "op", "kind"]).agg(n=("psnr", "size"), psnr_mean=("psnr", "mean"),
                                                psnr_sd=("psnr", "std"), lpips_mean=("lpips", "mean"),
                                                lpips_sd=("lpips", "std")).reset_index()
    t.to_csv(os.path.join(RESULTS, "tables", "quality.csv"), index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
