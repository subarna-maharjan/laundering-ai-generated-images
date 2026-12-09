import argparse, os, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from common import GENS, IMAGES, Group, build_manifest, open_image
import detectors as D

TARGETS = ["npr", "univfd", "bfree", "commfor"]
BATCH = {"npr": 32, "univfd": 32, "bfree": 4, "commfor": 16}


def _norm(x, ms):
    m = torch.tensor(ms[0], device=x.device).view(1, 3, 1, 1)
    s = torch.tensor(ms[1], device=x.device).view(1, 3, 1, 1)
    return (x - m) / s


def score_fn(name, det):
    if name == "npr":
        return lambda x: det.m(_norm(x, D.IMNET))[:, 0]
    if name == "univfd":
        def f(x):
            h, w = x.shape[-2:]
            t, l = int(round((h - 224) / 2.0)), int(round((w - 224) / 2.0))
            return det.fc(det.clip(_norm(x[..., t:t + 224, l:l + 224], D.CLIPN)))[:, 0]
        return f
    if name == "bfree":
        def f(x):
            out = det.m(_norm(x, D.IMNET))
            return out[:, 0] if out.shape[1] == 1 else out[:, 1] - out[:, 0]
        return f
    if name == "commfor":
        def f(x):
            h, w = x.shape[-2:]
            s = 440 / min(h, w)
            y = F.interpolate(x, size=(round(h * s), round(w * s)), mode="bilinear", antialias=True,
                              align_corners=False)
            t, l = (y.shape[-2] - 384) // 2, (y.shape[-1] - 384) // 2
            return det.m(_norm(y[..., t:t + 384, l:l + 384], D.IMNET)).reshape(-1)
        return f
    raise ValueError(name)


def pgd(f, x0, eps, alpha, steps):
    x = x0.clone()
    for _ in range(steps):
        x.requires_grad_(True)
        with torch.enable_grad():
            g, = torch.autograd.grad(f(x).sum(), x)
        x = (x.detach() - alpha * g.sign())
        x = (x0 + (x - x0).clamp(-eps, eps)).clamp(0, 1)
    return x.detach()


def to_t(img):
    return torch.from_numpy(np.asarray(img, np.float32) / 255).permute(2, 0, 1)


def to_pil(t):
    return Image.fromarray((t.permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", nargs="*", default=TARGETS)
    ap.add_argument("--eps", type=float, default=4.0, help="L-inf budget in /255 units")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--limit", type=int, default=None, help="first N images per group (smoke test)")
    ap.add_argument("--gens", nargs="*", default=GENS, help="subset of generators (parallel jobs)")
    ap.add_argument("--skip_reals", action="store_true", help="another job writes the real archives")
    ap.add_argument("--tag", default="", help="op suffix for non-default settings, e.g. _e2s50 -> pgd_npr_e2s50")
    a = ap.parse_args()
    eps, alpha = a.eps / 255, max(a.eps / 4, 1.0) / 255

    man = [r for r in build_manifest(["L0"]) if r["op"] == "clean" and r["split"] == "test"
           and r["kind"] in ("real", "fake")]
    groups = {}
    for r in man:
        groups.setdefault(r["group"], []).append(r)
    for g in groups:
        groups[g] = groups[g][: a.limit]

    for name in a.targets:
        P, J = f"pgd_{name}{a.tag}", f"pgd_{name}{a.tag}_j95"

        if not a.skip_reals:
            with Group("L4", P, "real", flush_every=400) as GP, Group("L4", J, "real", flush_every=400) as GJ:
                for r in groups["real"]:
                    if r["stem"] in GP and r["stem"] in GJ:
                        continue
                    img = open_image(r["path"])
                    if r["stem"] not in GP:
                        GP.add(r["stem"], img, "png")
                    if r["stem"] not in GJ:
                        GJ.add(r["stem"], img, "jpg", 95)
        t0 = time.time()
        det = D.REGISTRY[name]()
        for p in det.__dict__.values():
            if isinstance(p, torch.nn.Module):
                p.requires_grad_(False)
        f = score_fn(name, det)
        print(f"[{name}] loaded in {time.time() - t0:.0f}s; eps={a.eps}/255 steps={a.steps}", flush=True)
        for g in [f"fake_{x}" for x in a.gens if f"fake_{x}" in groups]:
            with Group("L4", P, g, flush_every=50) as GP, Group("L4", J, g, flush_every=50) as GJ:
                todo = [r for r in groups[g] if r["stem"] not in GP or r["stem"] not in GJ]
                t0, before, after = time.time(), [], []
                for i in range(0, len(todo), BATCH[name]):
                    rs = todo[i:i + BATCH[name]]
                    x0 = torch.stack([to_t(open_image(r["path"])) for r in rs]).cuda()
                    xa = pgd(f, x0, eps, alpha, a.steps)
                    xa = torch.round(xa * 255) / 255
                    with torch.no_grad():
                        before += f(x0).tolist(); after += f(xa).tolist()
                    for r, t in zip(rs, xa):
                        im = to_pil(t)
                        if r["stem"] not in GP:
                            GP.add(r["stem"], im, "png")
                        if r["stem"] not in GJ:
                            GJ.add(r["stem"], im, "jpg", 95)
                if todo:
                    print(f"[{name}] {g}: {len(todo)} attacked in {time.time() - t0:.0f}s; target score "
                          f"mean {np.mean(before):.2f} -> {np.mean(after):.2f}", flush=True)
        del det, f
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
