import argparse, itertools, os, re
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score
from common import GENS, RESULTS

DETS = ["npr", "univfd", "aide", "aeroblade", "bfree", "commfor"]
TAB = os.path.join(RESULTS, "tables")


SEEN = {("commfor", "sdxl"), ("commfor", "biggan"), ("commfor", "adm")}


RELATED = {("aide", "sdxl"), ("aeroblade", "sdxl"), ("bfree", "sdxl"), ("npr", "biggan"), ("univfd", "biggan")}


CUT = {"npr": 0.0, "univfd": 0.0, "aide": 0.0, "bfree": 0.0, "commfor": 0.0}


FAMILY = {"npr": "cnn", "aide": "cnn", "aeroblade": "cnn", "univfd": "vit", "bfree": "vit", "commfor": "vit"}


PUB_UNBIASED = {("npr", "biggan"): (56.9, 56.3), ("npr", "adm"): (46.9, 50.5),
                ("univfd", "biggan"): (96.7, 86.1), ("univfd", "adm"): (85.2, 64.4),
                ("aide", "biggan"): (73.1, 50.7), ("aide", "adm"): (61.2, 50.1),
                ("bfree", "biggan"): (94.1, 68.7), ("bfree", "adm"): (93.0, 79.8)}
PUB_ORIG_ACC = {("aide", "biggan"): 66.89, ("aide", "adm"): 78.54}


def tier(det, gen):
    if (det, gen) in SEEN:
        return "seen"
    if (det, gen) in RELATED:
        return "related"
    return "unseen"


def auc(y, s):
    return roc_auc_score(y, s) if len(set(y)) == 2 else np.nan


def boot_ci(y, s, fn, B, seed=0):
    if B <= 0 or len(set(y)) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    i0, i1 = np.where(y == 0)[0], np.where(y == 1)[0]
    vals = []
    for _ in range(B):
        idx = np.concatenate([rng.choice(i0, len(i0)), rng.choice(i1, len(i1))])
        vals.append(fn(y[idx], s[idx]))
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))


def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        k = i
        while k < n and z[k] == z[i]:
            k += 1
        t[i:k] = 0.5 * (i + k - 1) + 1
        i = k
    out = np.empty(n); out[j] = t
    return out


def delong(y, s1, s2):
    y = np.asarray(y); pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    m, n = len(pos), len(neg)
    preds = np.vstack([s1, s2])
    tx = np.array([_midrank(p[pos]) for p in preds]); ty = np.array([_midrank(p[neg]) for p in preds])
    tz = np.array([_midrank(np.concatenate([p[pos], p[neg]])) for p in preds])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(max(var, 1e-12))
    return aucs[0], aucs[1], 2 * stats.norm.sf(abs(z))


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def load():
    man = pd.read_csv(os.path.join(RESULTS, "manifest.csv"), dtype={"stem": str})
    dets = []
    for d in DETS:
        p = os.path.join(RESULTS, "scores", f"{d}.csv")
        if os.path.exists(p):
            sc = pd.read_csv(p).drop_duplicates("path", keep="last").rename(columns={"score": d})
            man = man.merge(sc, on="path", how="left")
            dets.append(d)
    return man, dets


def fit_calibration(df, dets):
    cal = df[(df.level == "L0") & (df.op == "clean") & (df.split == "calib") & df.kind.isin(["real", "fake"])]
    out = {}
    for d in dets:
        c = cal.dropna(subset=[d])
        tau = np.quantile(c.loc[c.kind == "real", d], 0.95)
        lr = LogisticRegression(C=1e6).fit(c[[d]].values, c.label.values)
        out[d] = dict(tau=tau, a=lr.coef_[0, 0], b=lr.intercept_[0])
    return out


def metrics(y, s, tau, B, seed=0, cut=None):
    y, s = np.asarray(y), np.asarray(s)
    r = dict(n_real=int((y == 0).sum()), n_fake=int((y == 1).sum()), auc=auc(y, s),
             ap=average_precision_score(y, s) if len(set(y)) == 2 else np.nan,
             tpr_at_tau=float((s[y == 1] > tau).mean()) if (y == 1).any() else np.nan,
             fpr_at_tau=float((s[y == 0] > tau).mean()) if (y == 0).any() else np.nan)
    r["auc_lo"], r["auc_hi"] = boot_ci(y, s, auc, B, seed)
    r["acc_default"] = float(((s > cut).astype(int) == y).mean()) if cut is not None else np.nan
    r["bacc_default"] = balanced_acc(y, s, cut)
    return r


def balanced_acc(y, s, cut):
    y, s = np.asarray(y), np.asarray(s)
    if cut is None or len(set(y)) < 2:
        return np.nan
    return float(((s[y == 1] > cut).mean() + (s[y == 0] <= cut).mean()) / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    B = a.boot
    os.makedirs(TAB, exist_ok=True)
    df, dets = load()
    print("detectors with scores:", dets)
    cal = fit_calibration(df, dets)
    pd.DataFrame(cal).T.to_csv(os.path.join(TAB, "calibration.csv"))
    test = df[df.split == "test"]
    gens = [g for g in GENS if (test.group == f"fake_{g}").any()]

    def cond(level, op):
        return test[(test.level == level) & (test.op == op)]

    clean = cond("L0", "clean")
    real_clean = clean[clean.kind == "real"]


    rows, dl = [], []
    for d in dets:
        for g in gens + ["ALL"]:
            fk = clean[clean.kind == "fake"] if g == "ALL" else clean[clean.group == f"fake_{g}"]
            sub = pd.concat([real_clean, fk]).dropna(subset=[d])
            rows.append(dict(detector=d, generator=g, tier="-" if g == "ALL" else tier(d, g),
                             **metrics(sub.label, sub[d], cal[d]["tau"], B, cut=CUT.get(d))))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "rq1_clean.csv"), index=False)

    sub = pd.concat([real_clean, clean[clean.kind == "fake"]]).dropna(subset=dets)
    res = [(d1, d2, *delong(sub.label.values, sub[d1].values, sub[d2].values))
           for d1, d2 in itertools.combinations(dets, 2)]
    if res:
        t = pd.DataFrame(res, columns=["det1", "det2", "auc1", "auc2", "p"]); t["p_holm"] = holm(t.p)
        t.to_csv(os.path.join(TAB, "rq1_delong.csv"), index=False)


    raw = cond("L0", "raw")
    if len(raw):
        rows = []
        for d in dets:
            for g in gens:
                s_clean = pd.concat([real_clean, clean[clean.group == f"fake_{g}"]]).dropna(subset=[d])
                s_raw = pd.concat([raw[raw.kind == "real"], raw[raw.group == f"fake_{g}"]]).dropna(subset=[d])
                rows.append(dict(detector=d, generator=g, auc_aligned=auc(s_clean.label, s_clean[d]),
                                 auc_raw=auc(s_raw.label, s_raw[d])))
        pd.DataFrame(rows).to_csv(os.path.join(TAB, "rq1_format.csv"), index=False)


    anc = clean[clean.kind.isin(["anchor_real", "anchor_fake"])]
    if len(anc):
        rows = []
        for d in dets:
            for g in sorted(anc[anc.kind == "anchor_fake"].source.unique()):
                sub = pd.concat([anc[anc.kind == "anchor_real"], anc[anc.source == g]]).dropna(subset=[d])
                rows.append(dict(detector=d, anchor=g, tier=tier(d, g), **metrics(sub.label, sub[d], cal[d]["tau"], B, cut=CUT.get(d))))
        pd.DataFrame(rows).to_csv(os.path.join(TAB, "rq1_anchor.csv"), index=False)


    rows = []
    for track, op in [("aligned", "clean"), ("raw", "raw")]:
        a_ = df[(df.level == "L0") & (df.op == op) & df.kind.isin(["anchor_real", "anchor_fake"])]
        if not len(a_):
            continue
        for d in dets:
            for g in sorted(a_[a_.kind == "anchor_fake"].source.unique()):
                sub = pd.concat([a_[a_.kind == "anchor_real"], a_[a_.source == g]]).dropna(subset=[d])
                if not len(sub):
                    continue
                y, sc = sub.label.values, sub[d].values
                c = CUT.get(d)
                pu = PUB_UNBIASED.get((d, g), (np.nan, np.nan))
                rows.append(dict(detector=d, anchor=g, track=track, n_real=int((y == 0).sum()),
                                 n_fake=int((y == 1).sum()), auc=auc(y, sc), bacc_default=balanced_acc(y, sc, c),
                                 real_acc_default=float((sc[y == 0] <= c).mean()) if c is not None else np.nan,
                                 fake_acc_default=float((sc[y == 1] > c).mean()) if c is not None else np.nan,
                                 acc_default=float(((sc > c).astype(int) == y).mean()) if c is not None else np.nan,
                                 pub_unbiased_auc=pu[0] / 100, pub_unbiased_bacc=pu[1] / 100,
                                 pub_original_acc=PUB_ORIG_ACC.get((d, g), np.nan) / 100))
    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(TAB, "rq1_genimage_sanity.csv"), index=False)


    rows = []
    prompt_real = real_clean[real_clean.role == "prompt"]
    for d in dets:
        for g in gens:
            pr = clean[clean.group == f"probe_{g}"]
            if not len(pr):
                continue
            orig = prompt_real[prompt_real.stem.isin(pr.stem)]
            sp = pd.concat([orig, pr]).dropna(subset=[d])
            sg = pd.concat([real_clean, clean[clean.group == f"fake_{g}"]]).dropna(subset=[d])
            rows.append(dict(detector=d, generator=g, tier=tier(d, g),
                             probe_auc=auc(sp.label, sp[d]), probe_auc_lo=boot_ci(sp.label.values, sp[d].values, auc, B)[0],
                             probe_auc_hi=boot_ci(sp.label.values, sp[d].values, auc, B)[1],
                             probe_flag_rate=float((pr[d].dropna() > cal[d]["tau"]).mean()),
                             gen_auc=auc(sg.label, sg[d]),
                             gen_tpr_at_tau=float((sg.loc[sg.label == 1, d] > cal[d]["tau"]).mean())))
    if rows:
        t = pd.DataFrame(rows); t.to_csv(os.path.join(TAB, "rq2_probes.csv"), index=False)
        sp_rows = []
        for d, g in t.groupby("detector"):
            r = stats.spearmanr(g.probe_auc, g.gen_auc) if len(g) >= 3 else (np.nan, np.nan)
            sp_rows.append(dict(detector=d, n_generators=len(g), spearman_rho=r[0], p=r[1]))
        pd.DataFrame(sp_rows).to_csv(os.path.join(TAB, "rq2_spearman.csv"), index=False)


    rows, rows_g, rows_e = [], [], []
    conds = sorted({(l, o) for l, o in zip(test.level, test.op) if l in ("L1", "L2", "L3", "L4")})
    base = {d: auc(*pd.concat([real_clean, clean[clean.kind == "fake"]]).dropna(subset=[d])[["label", d]].values.T)
            for d in dets}
    for lvl, op in [("L0", "clean")] + conds:
        c = cond(lvl, op)
        fk = c[c.kind == "fake"]


        rl = real_clean if lvl == "L3" else c[c.kind == "real"]
        for d in dets:
            sub = pd.concat([rl, fk]).dropna(subset=[d])
            if not len(fk.dropna(subset=[d])):
                continue
            m = metrics(sub.label, sub[d], cal[d]["tau"], B, cut=CUT.get(d))
            m["real_fpr_at_tau"] = float((c.loc[c.kind == "real", d].dropna() > cal[d]["tau"]).mean()) \
                if lvl != "L3" else np.nan
            rows.append(dict(detector=d, level=lvl, op=op, d_auc=m["auc"] - base[d], **m))
            for g in gens:
                sg = pd.concat([rl, fk[fk.group == f"fake_{g}"]]).dropna(subset=[d])
                if (sg.label == 1).any():
                    rows_g.append(dict(detector=d, level=lvl, op=op, generator=g,
                                       **metrics(sg.label, sg[d], cal[d]["tau"], 0, cut=CUT.get(d))))
            if lvl == "L3":
                ed = c.loc[c.kind == "real", d].dropna()
                rows_e.append(dict(detector=d, op=op, n=len(ed),
                                   ai_edited_flag_rate=float((ed > cal[d]["tau"]).mean()) if len(ed) else np.nan))
    pd.DataFrame(rows).to_csv(os.path.join(TAB, "rq3_attacks.csv"), index=False)


    rows_c = []
    png_real = cond("L2", "color"); png_real = png_real[png_real.kind == "real"]
    for lvl, op in [x for x in conds if x[0] == "L3"]:
        c = cond(lvl, op)
        for d in dets:
            fk = c[c.kind == "fake"].dropna(subset=[d])
            if not len(fk):
                continue
            a_png = pd.concat([png_real, fk]).dropna(subset=[d])
            a_both = c.dropna(subset=[d])
            rows_c.append(dict(detector=d, op=op, auc_vs_png_reals=auc(a_png.label, a_png[d]),
                               auc_both_edited=auc(a_both.label, a_both[d])))
    if rows_c:
        pd.DataFrame(rows_c).to_csv(os.path.join(TAB, "rq3_l3_controls.csv"), index=False)


    rows_p = []
    for lvl, op in [x for x in conds if x[0] == "L4"]:
        mt = re.fullmatch(r"pgd_([a-z]+?)(?:_e(\d+)s(\d+))?(_j95)?", op)
        target, eps, steps = mt.group(1), int(mt.group(2) or 4), int(mt.group(3) or 10)
        fmt = "jpeg95" if mt.group(4) else "png"
        c = cond(lvl, op)
        for d in dets:
            sub = c.dropna(subset=[d])
            if not (sub.label == 1).any():
                continue
            m = metrics(sub.label, sub[d], cal[d]["tau"], B, cut=CUT.get(d))
            rows_p.append(dict(target=target, eps=eps, steps=steps, format=fmt, detector=d, white_box=d == target,
                               clean_auc=base[d], d_auc=m["auc"] - base[d], **m))
    if rows_p:
        tp = pd.DataFrame(rows_p); tp.to_csv(os.path.join(TAB, "rq3_l4_pgd.csv"), index=False)

        tr = tp[~tp.white_box].copy()
        tr["same_family"] = [FAMILY[d] == FAMILY[t] for d, t in zip(tr.detector, tr.target)]
        fam = (tr.groupby(["target", "eps", "steps", "format", "same_family"])
                 .agg(n_detectors=("detector", "size"), mean_d_auc=("d_auc", "mean"),
                      detectors=("detector", lambda x: ",".join(x))).reset_index())
        fam.insert(1, "target_family", fam.target.map(FAMILY))
        fam.to_csv(os.path.join(TAB, "rq3_l4_family.csv"), index=False)
    pd.DataFrame(rows_g).to_csv(os.path.join(TAB, "rq3_attacks_by_gen.csv"), index=False)
    if rows_e:
        pd.DataFrame(rows_e).to_csv(os.path.join(TAB, "rq3_ai_edited.csv"), index=False)


    pool = test[test.level.isin(["L0", "L1", "L2", "L3"]) & test.kind.isin(["real", "fake"]) &
                ~((test.level == "L3") & (test.kind == "real"))]
    pool = pool[(pool.level != "L0") | (pool.op == "clean")].dropna(subset=dets)
    if len(dets) >= 2 and len(pool):
        P = {d: 1 / (1 + np.exp(-(cal[d]["a"] * pool[d].values + cal[d]["b"]))) for d in dets}
        dec = {d: (pool[d].values > cal[d]["tau"]).astype(int) for d in dets}
        y = pool.label.values
        err = {d: (dec[d] != y).astype(int) for d in dets}
        single = {d: auc(y, P[d]) for d in dets}
        rows = []
        for d1, d2 in itertools.combinations(dets, 2):
            ens = auc(y, (P[d1] + P[d2]) / 2)
            rows.append(dict(det1=d1, det2=d2, kappa_mistakes=cohen_kappa_score(err[d1], err[d2]),
                             auc1=single[d1], auc2=single[d2], auc_pair_mean=ens,
                             gain_over_better=ens - max(single[d1], single[d2])))
        t = pd.DataFrame(rows)
        r = stats.spearmanr(t.kappa_mistakes, t.gain_over_better)
        t.attrs["spearman"] = r
        t.to_csv(os.path.join(TAB, "rq4_pairs.csv"), index=False)
        with open(os.path.join(TAB, "rq4_pairs_spearman.txt"), "w") as f:
            f.write(f"Spearman(kappa of mistakes, gain over better member) over {len(t)} pairs: "
                    f"rho={r[0]:.3f}, p={r[1]:.3g}\n")
        rows = []

        pool4 = test[(test.level == "L4") & test.kind.isin(["real", "fake"])].dropna(subset=dets)
        if len(pool4):
            P = {d: np.concatenate([P[d], 1 / (1 + np.exp(-(cal[d]["a"] * pool4[d].values + cal[d]["b"])))])
                 for d in dets}
            dec = {d: np.concatenate([dec[d], (pool4[d].values > cal[d]["tau"]).astype(int)]) for d in dets}
            y = np.concatenate([y, pool4.label.values])
            pool = pd.concat([pool, pool4])
        pool = pool.reset_index(drop=True)
        clean_real_idx = np.where(((pool.level == "L0") & (pool.kind == "real")).values)[0]
        for (lvl, op), c in pool.groupby(["level", "op"]):
            idx = pool.index.get_indexer(c.index)
            if lvl == "L3":
                idx = np.concatenate([clean_real_idx, idx])
            yy = y[idx]
            best = max(dets, key=lambda d: single[d])
            mean_p = np.mean([P[d][idx] for d in dets], 0)
            vote = np.mean([dec[d][idx] for d in dets], 0)
            rows.append(dict(level=lvl, op=op, best_single=best, auc_best_single=auc(yy, P[best][idx]),
                             auc_mean_prob=auc(yy, mean_p), auc_majority_vote=auc(yy, vote),
                             acc_majority_vote=float(((vote > 0.5).astype(int) == yy).mean())))
        pd.DataFrame(rows).to_csv(os.path.join(TAB, "rq4_ensembles.csv"), index=False)

    print("tables ->", TAB)
    for f in sorted(os.listdir(TAB)):
        print("  ", f)


if __name__ == "__main__":
    main()
