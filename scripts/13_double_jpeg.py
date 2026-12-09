import os
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from common import RESULTS, REAL_RAW

STD_LUMA = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                     14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                     49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], float)
DETS = ["npr", "univfd", "aide", "aeroblade", "bfree", "commfor"]


def jpeg_quality(path):
    with Image.open(path) as im:
        q = np.array(im.quantization[0], float)
    s = 100.0 * q.sum() / STD_LUMA.sum()
    return float(np.clip((200 - s) / 2 if s <= 100 else 5000 / s, 1, 100))


def main():
    man = pd.read_csv(os.path.join(RESULTS, "manifest.csv"), dtype={"stem": str}, low_memory=False)
    test = man[(man.split == "test") & (man.level == "L0") & (man.op == "clean")]
    reals = test[test.kind == "real"].copy()
    fakes = test[test.kind == "fake"].copy()
    reals["orig_q"] = [jpeg_quality(os.path.join(REAL_RAW, f"{s}.jpg")) for s in reals.stem]
    cal = pd.read_csv(os.path.join(RESULTS, "tables", "calibration.csv"), index_col=0)
    for d in DETS:
        sc = pd.read_csv(os.path.join(RESULTS, "scores", f"{d}.csv")).set_index("path").score
        reals[d] = reals.path.map(sc); fakes[d] = fakes.path.map(sc)
    med = reals.orig_q.median()
    lo, hi = reals[reals.orig_q < med], reals[reals.orig_q >= med]
    rows = []
    for d in DETS:
        tau = cal.loc[d, "tau"]
        auc = lambda r: roc_auc_score(np.r_[np.zeros(len(r)), np.ones(len(fakes))], np.r_[r[d], fakes[d]])
        rho, p = spearmanr(reals.orig_q, reals[d])
        rows.append(dict(detector=d, n_real=len(reals), q_median=med, q_min=reals.orig_q.min(), q_max=reals.orig_q.max(),
                         n_low=len(lo), n_high=len(hi), spearman_rho=rho, spearman_p=p,
                         fpr_low_q=float((lo[d] > tau).mean()), fpr_high_q=float((hi[d] > tau).mean()),
                         auc_low_q_reals=auc(lo), auc_high_q_reals=auc(hi)))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(RESULTS, "tables", "limit_double_jpeg.csv"), index=False)
    print("estimated original COCO JPEG quality:", reals.orig_q.describe().round(1).to_dict())
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
