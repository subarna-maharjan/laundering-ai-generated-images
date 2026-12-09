import argparse, os
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from common import RESULTS, build_manifest, open_image
import detectors as D

TRAIN_GENS = ["sdxl", "flux1_schnell", "qwen_image_2.1"]
TEST_GENS = ["flux2_klein_9b", "glm_image", "janus_pro_7b"]
TRAIN_OPS = ["jpeg75", "down50", "color", "blur", "regen_low", "swap_sdxl"]
HELDOUT_OPS = ["jpeg90", "jpeg50", "down75", "chain", "screenshot", "noise", "up2x", "regen_med", "swap_flux2"]


class Feats(torch.utils.data.Dataset):
    def __init__(self, paths, pre):
        self.paths, self.pre = paths, pre

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.pre(open_image(self.paths[i]))


def extract(paths, cache):
    have = {}
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=False)
        have = dict(zip(z["paths"].tolist(), z["feats"]))
    todo = [p for p in paths if p not in have]
    if todo:
        u = D.UnivFD()
        dl = torch.utils.data.DataLoader(Feats(todo, u.preprocess), batch_size=128, num_workers=6)
        out = []
        with torch.inference_mode():
            for x in dl:
                out.append(u.clip(x.cuda()).float().cpu().numpy())
        for p, f in zip(todo, np.concatenate(out)):
            have[p] = f
        np.savez(cache, paths=np.array(list(have)), feats=np.stack(list(have.values())))
    return np.stack([have[p] for p in paths])


def main():
    ap = argparse.ArgumentParser()
    ap.parse_args()
    man = pd.DataFrame(build_manifest(["L0", "L1", "L2", "L3"]))
    man = man[man.kind.isin(["real", "fake"]) & ((man.level != "L0") | (man.op == "clean"))]
    man = man[~((man.level == "L3") & (man.kind == "real"))]
    X = extract(man.path.tolist(), os.path.join(RESULTS, "clip_feats.npz"))
    man = man.reset_index(drop=True)

    def sel(split, gens, ops):
        m = (man.split == split) & ((man.kind == "real") | man.source.isin(gens)) & man.op.isin(ops)
        return np.where(m)[0]

    tr_aug = sel("calib", TRAIN_GENS, ["clean"] + TRAIN_OPS)
    tr_clean = sel("calib", TRAIN_GENS, ["clean"])
    models = {}
    for name, idx in [("retrain_aug", tr_aug), ("retrain_clean", tr_clean)]:
        sc = StandardScaler().fit(X[idx])
        clf = LogisticRegression(C=1.0, max_iter=5000).fit(sc.transform(X[idx]), man.label.values[idx])
        models[name] = (sc, clf)
        print(name, "trained on", len(idx), "images")

    univfd = None
    p = os.path.join(RESULTS, "scores", "univfd.csv")
    if os.path.exists(p):
        univfd = man.merge(pd.read_csv(p), on="path", how="left")["score"].values

    rows = []
    settings = {"seen_gens_clean": (TRAIN_GENS, ["clean"]), "heldout_gens_clean": (TEST_GENS, ["clean"]),
                "seen_gens_train_ops": (TRAIN_GENS, TRAIN_OPS), "seen_gens_heldout_ops": (TRAIN_GENS, HELDOUT_OPS),
                "heldout_gens_train_ops": (TEST_GENS, TRAIN_OPS), "heldout_gens_heldout_ops": (TEST_GENS, HELDOUT_OPS)}
    for sname, (gens, ops) in settings.items():
        idx = sel("test", gens, ops)
        y = man.label.values[idx]
        if len(set(y)) < 2:
            continue
        r = dict(setting=sname, n=len(idx))
        for name, (sc, clf) in models.items():
            r[f"auc_{name}"] = roc_auc_score(y, clf.decision_function(sc.transform(X[idx])))
        if univfd is not None and not np.isnan(univfd[idx]).any():
            r["auc_univfd"] = roc_auc_score(y, univfd[idx])
        rows.append(r)
    t = pd.DataFrame(rows)
    os.makedirs(os.path.join(RESULTS, "tables"), exist_ok=True)
    t.to_csv(os.path.join(RESULTS, "tables", "rq4_retrain.csv"), index=False)
    print(t.to_string())


if __name__ == "__main__":
    main()
