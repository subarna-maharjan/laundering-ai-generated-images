import argparse, os, random, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from common import RESULTS, CAPTIONS, GENS, open_image

FIG = os.path.join(RESULTS, "figures")
INK, INK2, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
GEN_NAME = {"sdxl": "SDXL", "flux1_schnell": "FLUX.1 [schnell]", "flux2_klein_9b": "FLUX.2 [klein]",
            "qwen_image_2.1": "Qwen-Image-2.1", "glm_image": "GLM-Image", "janus_pro_7b": "Janus-Pro-7B"}
ATTACKS = [("L0", "clean", "Clean (L0)"), ("L1", "jpeg50", "L1: JPEG q50"), ("L1", "chain", "L1: share chain"),
           ("L2", "screenshot", "L2: screenshot"), ("L2", "color", "L2: color filter"), ("L2", "blur", "L2: blur"),
           ("L3", "regen_med", "L3: regen (0.4)"), ("L3", "swap_flux2", "L3: decoder swap")]
plt.rcParams.update({"figure.facecolor": SURF, "savefig.facecolor": SURF, "text.color": INK,
                     "font.size": 8, "axes.titlesize": 8})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  ", name)


def show(ax, im, title=None, sub=None):
    ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontweight="bold", pad=3)
    if sub:
        ax.set_xlabel(sub, color=INK2, labelpad=2)


def psnr(a, b):
    if a.size != b.size:
        a = a.resize(b.size, Image.BICUBIC)
    mse = np.mean((np.asarray(a, np.float64) - np.asarray(b, np.float64)) ** 2)
    return 99.0 if mse == 0 else 10 * np.log10(255 ** 2 / mse)


def zoom(im, k=96):
    w, h = im.size
    box = ((w - k) // 2, (h - k) // 2, (w + k) // 2, (h + k) // 2)
    return im.crop(box).resize((k * 4, k * 4), Image.NEAREST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stems", nargs="*", default=None, help="12-digit COCO ids (test split, role=prompt)")
    ap.add_argument("--attack_gen", default="sdxl")
    a = ap.parse_args()

    man = pd.read_csv(os.path.join(RESULTS, "manifest.csv"), dtype={"stem": str}, low_memory=False)
    path = {(r.level, r.op, r.group, r.stem): r.path for r in man.itertuples()}
    caps = pd.read_csv(CAPTIONS)
    caps["stem"] = caps.image_id.map(lambda i: f"{int(i):012d}")
    pool = caps[(caps.role == "prompt") & (caps.split == "test")]
    stems = a.stems or sorted(random.Random(2026).sample(list(pool.stem), 3))
    cap = dict(zip(caps.stem, caps.caption))
    P = lambda lvl, op, grp, s: open_image(path[(lvl, op, grp, s)])


    fig, axs = plt.subplots(len(stems), 7, figsize=(14, 2.25 * len(stems) + 0.3))
    for i, s in enumerate(stems):
        show(axs[i, 0], P("L0", "clean", "real", s), "Real (COCO)" if i == 0 else None)
        for j, g in enumerate(GENS):
            show(axs[i, j + 1], P("L0", "clean", f"fake_{g}", s), GEN_NAME[g] if i == 0 else None)
        axs[i, 0].set_ylabel("\n".join(textwrap.wrap(f'"{cap[s].strip()}"', 26)), fontsize=7, color=INK2,
                             rotation=0, ha="right", va="center", labelpad=6)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    save(fig, "fig10_examples_generators")


    s = stems[0]
    real = P("L0", "clean", "real", s)
    ims = [("Original", real)] + [(GEN_NAME[g], P("L0", "clean", f"probe_{g}", s)) for g in GENS]
    fig, axs = plt.subplots(2, 7, figsize=(14, 4.4))
    for j, (t, im) in enumerate(ims):
        show(axs[0, j], im, t, None if j == 0 else f"PSNR {psnr(im, real):.1f} dB")
        show(axs[1, j], zoom(im))
    axs[0, 0].set_ylabel("full 384 px", color=INK2); axs[1, 0].set_ylabel("centre 96 px, 4x", color=INK2)
    fig.suptitle("Decoder-only probes: the same real photo encoded and decoded by each generator's autoencoder",
                 fontsize=9, fontweight="bold", y=1.0)
    fig.subplots_adjust(wspace=0.04, hspace=0.12)
    save(fig, "fig11_examples_probes")


    g = a.attack_gen
    rows = [("Real photo", "real"), (f"Fake ({GEN_NAME[g]})", f"fake_{g}")]
    fig, axs = plt.subplots(2, len(ATTACKS), figsize=(16, 4.6))
    for i, (rname, grp) in enumerate(rows):
        clean = P("L0", "clean", grp, s)
        for j, (lvl, op, t) in enumerate(ATTACKS):
            key = (lvl, op, grp, s)
            if key not in path:
                axs[i, j].axis("off"); continue
            im = open_image(path[key])
            show(axs[i, j], im, t if i == 0 else None, None if op == "clean" else f"PSNR {psnr(im, clean):.1f} dB")
        axs[i, 0].set_ylabel(rname, fontweight="bold")
    fig.suptitle("The same edits are applied to real and AI-generated images (L3-edited reals count as AI-edited)",
                 fontsize=9, fontweight="bold", y=1.0)
    fig.subplots_adjust(wspace=0.04, hspace=0.1)
    save(fig, "fig12_examples_attacks")
    print("stems:", " ".join(stems))


if __name__ == "__main__":
    main()
