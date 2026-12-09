import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from common import RESULTS

TAB = os.path.join(RESULTS, "tables")
FIG = os.path.join(RESULTS, "figures")
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
DET_NAME = {"npr": "NPR", "univfd": "UnivFD", "aide": "AIDE", "aeroblade": "AEROBLADE",
            "bfree": "B-Free", "commfor": "CommFor"}
GEN_NAME = {"sdxl": "SDXL", "flux1_schnell": "FLUX.1", "flux2_klein_9b": "FLUX.2",
            "qwen_image_2.1": "Qwen-Img", "glm_image": "GLM-Img", "janus_pro_7b": "Janus-Pro", "ALL": "Pooled"}
DETS = ["npr", "univfd", "aide", "aeroblade", "bfree", "commfor"]
OPS = {"L1": ["jpeg90", "jpeg75", "jpeg50", "down75", "down50", "chain"],
       "L2": ["screenshot", "color", "noise", "blur", "up2x"],
       "L3": ["regen_low", "regen_med", "swap_sdxl", "swap_flux2"]}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
})


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("  ", name)


def read(name):
    p = os.path.join(TAB, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def dets_in(df, col="detector"):
    return [d for d in DETS if d in set(df[col])]


def fig_clean_heatmap():
    t = read("rq1_clean.csv")
    if t is None:
        return
    gens = [g for g in GEN_NAME if g in set(t.generator)]
    dets = dets_in(t)
    M = t.pivot(index="detector", columns="generator", values="auc").loc[dets, gens]
    tier = t.pivot(index="detector", columns="generator", values="tier").loc[dets, gens]
    fig, ax = plt.subplots(figsize=(1.0 * len(gens) + 1.6, 0.5 * len(dets) + 1.2))
    im = ax.imshow(M.values, cmap=BLUES, vmin=0.5, vmax=1.0, aspect="auto")
    ax.grid(False)
    for i in range(len(dets)):
        for j in range(len(gens)):
            v = M.values[i, j]
            mark = {"seen": "*", "related": "+"}.get(tier.values[i, j], "")
            ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}{mark}", ha="center", va="center", fontsize=8,
                    color="white" if v > 0.8 else INK)
    ax.set_xticks(range(len(gens)), [GEN_NAME[g] for g in gens], rotation=30, ha="right")
    ax.set_yticks(range(len(dets)), [DET_NAME[d] for d in dets])
    ax.axvline(len(gens) - 1.5, color=SURF, lw=3)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("ROC AUC"); cb.outline.set_visible(False)
    ax.set_title("Clean detection (aligned 384 crop, JPEG q95), test split")
    fig.text(0.01, -0.12, "* generator in detector's training data   + related decoder family   "
             "values < 0.5 = worse than chance (clipped to lightest color)", color=INK2, fontsize=7)
    save(fig, "fig1_clean_auc_heatmap")


def fig_format():
    t = read("rq1_format.csv")
    if t is None:
        return
    g = t.groupby("detector")[["auc_aligned", "auc_raw"]].mean()
    dets = [d for d in DETS if d in g.index]
    fig, ax = plt.subplots(figsize=(5.2, 0.42 * len(dets) + 1.0))
    y = np.arange(len(dets))
    for i, d in enumerate(dets):
        ax.plot([g.loc[d, "auc_aligned"], g.loc[d, "auc_raw"]], [i, i], color=GRID, lw=2, zorder=1)
    ax.scatter(g.loc[dets, "auc_aligned"], y, s=50, color=SERIES[0], label="aligned (both JPEG q95, 384)",
               zorder=2, edgecolor=SURF, linewidth=2)
    ax.scatter(g.loc[dets, "auc_raw"], y, s=50, color=SERIES[1], label="raw (fake PNG 1024 vs real COCO JPEG)",
               zorder=2, edgecolor=SURF, linewidth=2, marker="s")
    ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(y, [DET_NAME[d] for d in dets]); ax.invert_yaxis()
    ax.set_xlabel("ROC AUC (mean over generators)"); ax.set_xlim(0.2, 1.02)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, fontsize=8)
    ax.set_title("Format shortcut: same images, aligned vs raw files", pad=38)
    save(fig, "fig2_format_reliance")


def fig_attacks():
    t = read("rq3_attacks.csv")
    if t is None:
        return
    dets = dets_in(t)
    clean = t[(t.level == "L0")].set_index("detector").auc
    ncol = 3
    nrow = int(np.ceil(len(dets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 2.9 * nrow), sharey=True, squeeze=False)
    order = [(lv, op) for lv in ("L1", "L2", "L3") for op in OPS[lv]]
    for ax, d in zip(axes.flat, dets):
        s = t[t.detector == d].set_index(["level", "op"])
        x = 0
        for k, lv in enumerate(("L1", "L2", "L3")):
            ops = [op for op in OPS[lv] if (lv, op) in s.index]
            xs = np.arange(x, x + len(ops))
            vals = [s.loc[(lv, op), "auc"] for op in ops]
            lo = [s.loc[(lv, op), "auc_lo"] for op in ops]; hi = [s.loc[(lv, op), "auc_hi"] for op in ops]
            ax.bar(xs, vals, width=0.8, color=SERIES[k], label=lv, edgecolor=SURF, linewidth=1)
            if not np.isnan(lo).all():
                ax.errorbar(xs, vals, yerr=[np.array(vals) - lo, np.array(hi) - vals], fmt="none",
                            ecolor=INK2, elinewidth=0.7, capsize=1.5)
            ax.set_xticks(list(ax.get_xticks()) if False else [])
            for xx, op in zip(xs, ops):
                ax.text(xx, 0.02, op, rotation=90, ha="center", va="bottom", fontsize=6.5, color="white")
            x += len(ops) + 0.6
        if d in clean.index:
            ax.axhline(clean[d], color=INK, lw=1, ls="--")
            ax.text(x - 0.6, clean[d] + 0.015, "clean", ha="right", fontsize=7, color=INK2)
        ax.axhline(0.5, color=INK2, lw=0.6, ls=":")
        ax.set_ylim(0, 1.05); ax.set_title(DET_NAME[d]); ax.set_xticks([])
    for ax in axes.flat[len(dets):]:
        ax.axis("off")
    for ax in axes[:, 0]:
        ax.set_ylabel("ROC AUC")
    h = [plt.Rectangle((0, 0), 1, 1, color=SERIES[k]) for k in range(3)]
    fig.legend(h, ["L1 (compression / resize)", "L2 (screenshot, color, noise, blur, upscale)",
                   "L3 (AI regeneration / AE swap; vs unedited reals)"], loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 1.02), fontsize=8)
    fig.suptitle("AUC under each edit (identical edits on real and fake; 95% bootstrap CI)", y=1.06,
                 fontweight="bold")
    fig.tight_layout()
    save(fig, "fig3_attacks_by_detector")


def fig_ai_edited():
    t = read("rq3_ai_edited.csv")
    if t is None:
        return
    dets = dets_in(t)
    ops = [o for o in OPS["L3"] if o in set(t.op)]
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    w = 0.8 / len(ops)
    for k, op in enumerate(ops):
        s = t[t.op == op].set_index("detector").loc[dets, "ai_edited_flag_rate"]
        ax.bar(np.arange(len(dets)) + (k - (len(ops) - 1) / 2) * w, s.values, width=w * 0.92,
               color=SERIES[k], label=op, edgecolor=SURF, linewidth=1)
    ax.axhline(0.05, color=INK, lw=1, ls="--"); ax.text(len(dets) - 0.5, 0.07, "5% (untouched photos)",
                                                         ha="right", fontsize=7, color=INK2)
    ax.set_xticks(range(len(dets)), [DET_NAME[d] for d in dets])
    ax.set_ylabel("share flagged as AI"); ax.set_ylim(0, 1.05)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
    ax.set_title("Real photos lightly edited by AI are flagged as AI-generated", pad=24)
    save(fig, "fig4_ai_edited_reals")


def fig_probes():
    t = read("rq2_probes.csv")
    if t is None:
        return
    sp = read("rq2_spearman.csv")
    rho = {} if sp is None else dict(zip(sp.detector, zip(sp.spearman_rho, sp.p)))
    dets = dets_in(t)
    gens = ["sdxl", "flux1_schnell", "flux2_klein_9b", "qwen_image_2.1", "glm_image", "janus_pro_7b"]

    gcol = dict(zip(gens, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]))
    gmark = dict(zip(gens, ["o", "s", "^", "D", "v", "P"]))
    ncol = 6
    nrow = int(np.ceil(len(dets) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13.0, 2.9 * nrow), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, d in zip(axes, dets):
        s = t[t.detector == d].set_index("generator")
        ax.plot([0.2, 1.06], [0.2, 1.06], color=GRID, lw=1, zorder=1)
        for g in gens:
            if g not in s.index:
                continue
            r = s.loc[g]
            ax.scatter(r.probe_auc, r.gen_auc, s=52, marker=gmark[g], color=gcol[g],
                       edgecolor=SURF, linewidth=1.2, zorder=3, label=GEN_NAME[g])
        title = DET_NAME[d]
        ax.set_title(title, loc="left")
        if d in rho:
            rr, pp = rho[d]
            sig = pp < 0.05
            ax.text(0.97, 0.04, f"\u03c1 = {rr:+.2f}\n" + ("p < 0.05" if sig else "n.s."),
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, linespacing=1.3,
                    color=INK if sig else INK2, fontweight="bold" if sig else "normal")
        ax.set_xlim(0.2, 1.06); ax.set_ylim(0.2, 1.06)
        ax.set_xticks([0.25, 0.5, 0.75, 1.0]); ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    for ax in axes[len(dets):]:
        ax.set_visible(False)
    for ax in axes[(nrow - 1) * ncol:]:
        ax.set_xlabel("probe AUC")
    for ax in axes[::ncol]:
        ax.set_ylabel("generator AUC")
    h, l = axes[0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0.04, 1, 0.86), w_pad=1.2)
    fig.text(0.5, 0.0, "probe AUC = real photo passed through the decoder only;  "
             "generator AUC = full AI images from that generator", ha="center", va="bottom",
             fontsize=7.5, color=INK2)
    fig.legend(h, l, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 0.86), fontsize=8.5,
               handletextpad=0.3, columnspacing=1.4)
    fig.suptitle("Decoder-only probes vs full generator (grey line: probe = generator)",
                 y=1.0, fontweight="bold")
    save(fig, "fig5_probes_vs_generators")


def fig_pairs():
    t = read("rq4_pairs.csv")
    if t is None:
        return

    OFF = {("npr", "univfd"): (6, 0, "left"), ("npr", "aide"): (-7, 0, "right"),
           ("npr", "aeroblade"): (6, 0, "left"), ("npr", "bfree"): (6, 0, "left"),
           ("npr", "commfor"): (6, 0, "left"),
           ("univfd", "aide"): (6, -4, "left"), ("aide", "aeroblade"): (6, 2, "left"),
           ("univfd", "aeroblade"): (-6, 2, "right"), ("aide", "bfree"): (6, 0, "left"),
           ("univfd", "bfree"): (-6, 7, "right"), ("bfree", "commfor"): (6, -2, "left"),
           ("aeroblade", "bfree"): (0, 7, "center"), ("aeroblade", "commfor"): (6, -2, "left"),
           ("univfd", "commfor"): (2, -11, "center"), ("aide", "commfor"): (2, 7, "center")}
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.axhline(0, color=INK2, lw=0.9, zorder=1)
    npr = (t.det1 == "npr") | (t.det2 == "npr")
    for mask, col, mk, lab in [(~npr, SERIES[0], "o", "pair without NPR"),
                               (npr, SERIES[1], "s", "pair including NPR")]:
        ax.scatter(t[mask].kappa_mistakes, t[mask].gain_over_better, s=48, marker=mk, color=col,
                   edgecolor=SURF, linewidth=1.5, zorder=3, label=lab)
    for _, r in t.iterrows():
        dx, dy, ha = OFF.get((r.det1, r.det2), (5, 2, "left"))
        ax.annotate(f"{DET_NAME[r.det1]} + {DET_NAME[r.det2]}", (r.kappa_mistakes, r.gain_over_better),
                    fontsize=6.8, color=INK2, xytext=(dx, dy), textcoords="offset points",
                    ha=ha, va="center")
    for dy, txt in [(8, "\u2191 pair beats its better detector"), (-8, "\u2193 pair is worse than its better detector")]:
        ax.annotate(txt, (0.995, 0), xycoords=("axes fraction", "data"), xytext=(0, dy),
                    textcoords="offset points", ha="right", va="center", fontsize=7.5, color=INK2)
    p = os.path.join(TAB, "rq4_pairs_spearman.txt")
    if os.path.exists(p):
        txt = open(p).read().split(": ")[-1].strip().replace("rho", "Spearman \u03c1")
        ax.text(0.015, 0.03, txt + "  (no relationship)", transform=ax.transAxes, fontsize=7.5, color=INK2)
    ax.set_xlim(-0.08, 0.64)
    ax.set_xlabel("Cohen's \u03ba of the two detectors' mistakes  (low = they make different mistakes)")
    ax.set_ylabel("AUC gain of the averaged pair\nover its better member")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.08), fontsize=7.5)
    ax.set_title("Each dot = one pair of detectors (15 pairs): do pairs that err differently ensemble better?",
                 fontsize=9.5)
    save(fig, "fig6_pairs_kappa_vs_gain")


def fig_quality():
    q = read("quality.csv")
    t = read("rq3_attacks.csv")
    if q is None or t is None:
        return
    qq = q.groupby(["level", "op"]).psnr_mean.mean()
    dets = [d for d in ("commfor", "bfree", "univfd") if d in set(t.detector)]
    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    for k, d in enumerate(dets):
        s = t[(t.detector == d) & t.level.isin(["L1", "L2", "L3"])].set_index(["level", "op"])
        idx = [i for i in s.index if i in qq.index]
        ax.scatter([qq[i] for i in idx], s.loc[idx, "auc"], s=34, color=SERIES[k], label=DET_NAME[d],
                   edgecolor=SURF, linewidth=1.5, marker="os^"[k])
    ax.axhline(0.5, color=INK2, lw=0.6, ls=":")
    ax.set_xlabel("PSNR vs clean image (dB)  - right = less visible damage")
    ax.set_ylabel("ROC AUC"); ax.legend(fontsize=8)
    ax.set_title("Detection vs visible damage of each edit")
    save(fig, "fig7_auc_vs_psnr")


def fig_pgd():
    t = read("rq3_l4_pgd.csv")
    if t is None:
        return
    if "eps" in t:
        t = t[(t.eps == 4) & (t.steps == 10)]
    targets = [d for d in DETS if d in set(t.target)]
    dets = dets_in(t)
    fmts = [f for f in ("png", "jpeg95") if f in set(t.format)]
    fig, axes = plt.subplots(1, len(fmts), figsize=(4.6 * len(fmts) + 0.8, 0.55 * len(targets) + 1.6),
                             squeeze=False)
    for ax, fmt in zip(axes[0], fmts):
        M = t[t.format == fmt].pivot(index="target", columns="detector", values="auc").reindex(index=targets, columns=dets)
        im = ax.imshow(M.values, cmap=BLUES, vmin=0.0, vmax=1.0, aspect="auto")
        ax.grid(False)
        for i in range(len(targets)):
            for j in range(len(dets)):
                v = M.values[i, j]
                ax.text(j, i, "–" if np.isnan(v) else f"{v:.2f}", ha="center", va="center", fontsize=7.5,
                        color="white" if v > 0.6 else INK, fontweight="bold" if targets[i] == dets[j] else "normal")
                if targets[i] == dets[j]:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=INK, lw=1.2))
        ax.set_xticks(range(len(dets)), [DET_NAME[d] for d in dets], rotation=30, ha="right")
        ax.set_yticks(range(len(targets)), [DET_NAME[d] for d in targets])
        ax.set_xlabel("evaluated by")
        if ax is axes[0][0]: ax.set_ylabel("PGD target")
        else: ax.set_yticklabels([])
        ax.set_title("saved as PNG" if fmt == "png" else "re-saved as JPEG q95")
    cb = fig.colorbar(im, ax=axes[0].tolist(), fraction=0.03, pad=0.02); cb.set_label("ROC AUC"); cb.outline.set_visible(False)
    fig.suptitle("L4 white-box PGD (eps 4/255, 10 steps): boxed = attacked detector, others = transfer", y=1.02,
                 fontweight="bold")
    save(fig, "fig8_pgd_transfer")


def fig_pgd_budget():
    t = read("rq3_l4_pgd.csv")
    if t is None or "eps" not in t:
        return
    targets = [d for d in ("npr", "univfd") if d in set(t.target)]
    settings = [(e, s) for e, s in [(2, 50), (4, 10), (4, 50)] if ((t.eps == e) & (t.steps == s)).any()]
    if len(settings) < 2:
        return
    series = [("white-box, PNG", True, "png"), ("white-box, JPEG q95", True, "jpeg95"),
              ("transfer (mean of 5), PNG", False, "png"), ("transfer (mean of 5), JPEG q95", False, "jpeg95")]
    fig, axes = plt.subplots(1, len(targets), figsize=(4.4 * len(targets), 3.3), squeeze=False, sharey=True)
    w = 0.8 / len(series)
    for ax, tg in zip(axes[0], targets):
        for k, (lab, wb, fmt) in enumerate(series):
            vals = []
            for e, st in settings:
                q = t[(t.target == tg) & (t.eps == e) & (t.steps == st) & (t.format == fmt) & (t.white_box == wb)]
                vals.append(q.auc.mean() if len(q) else np.nan)
            ax.bar(np.arange(len(settings)) + (k - 1.5) * w, vals, w * 0.9, color=SERIES[k], label=lab,
                   hatch=None if wb else "//", edgecolor=SURF, linewidth=0.5)
        ax.axhline(0.5, color=INK2, lw=0.6, ls=":")
        ax.set_xticks(range(len(settings)), [f"eps {e}/255\n{s} steps" for e, s in settings])
        ax.set_title(f"PGD target: {DET_NAME[tg]}"); ax.set_ylim(0, 1)
    axes[0][0].set_ylabel("ROC AUC (attacked fakes vs reals)")
    axes[0][-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1))
    save(fig, "fig9_pgd_budget")


def main():
    print("figures ->", FIG)
    for f in (fig_clean_heatmap, fig_format, fig_attacks, fig_ai_edited, fig_probes, fig_pairs, fig_quality, fig_pgd, fig_pgd_budget):
        try:
            f()
        except Exception as e:
            print(f"   {f.__name__} skipped: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
