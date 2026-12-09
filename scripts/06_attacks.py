import argparse, os, random, time, zlib
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import zipfile
from common import GENS, IMAGES, Group, open_image, read_captions, stem

L1 = ["jpeg90", "jpeg75", "jpeg50", "down75", "down50", "chain"]
L2 = ["screenshot", "color", "noise", "blur", "up2x"]
L3 = ["regen_low", "regen_med", "swap_sdxl", "swap_flux2"]
LEVEL_OF = {**{o: "L1" for o in L1}, **{o: "L2" for o in L2}, **{o: "L3" for o in L3}}
REGEN_STRENGTH = {"regen_low": 0.2, "regen_med": 0.4}
REGEN_RES = 768
SWAP_AE = {"swap_sdxl": "sdxl", "swap_flux2": "flux2_klein_9b"}


def rng_for(op, s):
    return random.Random(zlib.crc32(f"{op}/{s}".encode()))


def resize(img, f, method):
    w, h = img.size
    return img.resize((round(w * f), round(h * f)), method)


def cpu_op(op, img, s):
    if op.startswith("jpeg"):
        return img, "jpg", int(op[4:])
    if op == "down75":
        return resize(img, 0.75, Image.LANCZOS), "png", None
    if op == "down50":
        return resize(img, 0.50, Image.LANCZOS), "png", None
    if op == "chain":
        return resize(img, 0.75, Image.LANCZOS), "jpg", 75
    if op == "screenshot":
        big = resize(img, 1.5, Image.BILINEAR)
        return big.resize(img.size, Image.BOX), "png", None
    if op == "color":
        r = rng_for(op, s)
        img = ImageEnhance.Brightness(img).enhance(r.uniform(0.8, 1.2))
        img = ImageEnhance.Contrast(img).enhance(r.uniform(0.8, 1.2))
        img = ImageEnhance.Color(img).enhance(r.uniform(0.8, 1.2))
        return img, "png", None
    if op == "noise":
        g = np.random.default_rng(zlib.crc32(f"{op}/{s}".encode()))
        x = np.asarray(img, np.float32) + g.normal(0, 4.0, size=(img.size[1], img.size[0], 3))
        return Image.fromarray(np.clip(np.round(x), 0, 255).astype(np.uint8)), "png", None
    if op == "blur":
        return img.filter(ImageFilter.GaussianBlur(radius=1.0)), "png", None
    if op == "up2x":
        return resize(img, 2.0, Image.BICUBIC), "png", None
    raise ValueError(op)


class Regen:
    def __init__(self, device="cuda"):
        import torch
        from diffusers import StableDiffusionXLImg2ImgPipeline
        from common import MODELS
        self.torch = torch
        self.pipe = StableDiffusionXLImg2ImgPipeline.from_pretrained(
            os.path.join(MODELS, "sdxl_base_1.0"), torch_dtype=torch.float16, variant="fp16").to(device)
        self.pipe.upcast_vae()
        self.pipe.set_progress_bar_config(disable=True)

    def __call__(self, img, prompt, strength, seed):
        g = self.torch.Generator("cpu").manual_seed(seed)
        from PIL import Image
        w, h = img.size
        x = img.resize((REGEN_RES, REGEN_RES * h // w), Image.LANCZOS)
        y = self.pipe(prompt=prompt, image=x, strength=strength, num_inference_steps=30,
                      guidance_scale=5.0, generator=g, height=x.size[1], width=x.size[0]).images[0]
        return y.resize((w, h), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", nargs="*", default=["L1", "L2"])
    ap.add_argument("--ops", nargs="*", default=None, help="subset of ops (default: all ops of --levels)")
    ap.add_argument("--groups", nargs="*", default=None, help="default: real + every available fake_<gen>")
    ap.add_argument("--limit", type=int, default=None, help="first N images per group (smoke test)")
    a = ap.parse_args()

    ops = a.ops or [o for lv in a.levels for o in {"L1": L1, "L2": L2, "L3": L3}[lv]]
    src_root = os.path.join(IMAGES, "L0", "clean")
    groups = a.groups or ["real"] + [f"fake_{g}" for g in GENS if os.path.exists(os.path.join(src_root, f"fake_{g}.zip"))]
    caps = {stem(r["image_id"]): r["caption"] for r in read_captions()}
    regen, swaps = None, {}

    for op in ops:
        t0, n = time.time(), 0
        for group in groups:
            src = os.path.join(src_root, group + ".zip")
            with zipfile.ZipFile(src) as z:
                files = sorted(z.namelist())[: a.limit]
            if op in SWAP_AE and group == f"fake_{SWAP_AE[op]}":
                continue
            gpu = LEVEL_OF[op] == "L3"
            with Group(LEVEL_OF[op], op, group, flush_every=20 if gpu else 200) as G:
                for f in files:
                    s = os.path.splitext(f)[0]
                    if s in G:
                        continue
                    img = open_image(f"{src}/{f}")
                    if not gpu:
                        y, ext, q = cpu_op(op, img, s)
                        G.add(s, y, ext, q) if ext == "jpg" else G.add(s, y, "png")
                    elif op.startswith("regen_"):
                        if regen is None:
                            regen = Regen()
                        G.add(s, regen(img, caps[s], REGEN_STRENGTH[op], seed=int(s)), "png")
                    else:
                        ae = SWAP_AE[op]
                        if ae not in swaps:
                            from common import Reencoder
                            swaps[ae] = Reencoder(ae)
                        G.add(s, swaps[ae](img), "png")
                    n += 1
        print(f"[{op}] {n} new images in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
