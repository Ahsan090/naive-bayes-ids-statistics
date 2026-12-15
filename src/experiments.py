"""Experiments for the Naive Bayes re-evaluation on the CIC-IDS2017 Wednesday file.

Usage:  python -P src/experiments.py data/Wednesday.csv results
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, GaussianNB, MultinomialNB

SEED = 42
CLASSES = ["BENIGN", "DoS slowloris", "DoS Slowhttptest", "DoS Hulk",
           "DoS GoldenEye", "Heartbleed"]
K = len(CLASSES)
N_BINS = 10
N_BOOT = 10000


def load(path):
    d = pd.read_csv(path)
    d.columns = d.columns.str.strip()
    y = d.pop("Label").map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    d = d.replace([np.inf, -np.inf], np.nan)
    return d, y


# ---------------------------------------------------------------- transforms
def impute(Xtr, Xte):
    """Fill missing values with medians learned from the training part only."""
    med = np.nanmedian(Xtr, axis=0)
    return (np.where(np.isnan(Xtr), med, Xtr),
            np.where(np.isnan(Xte), med, Xte))


def signed_log(X):
    return np.sign(X) * np.log1p(np.abs(X))


def decile_bins(Xtr, Xte):
    edges = [np.unique(np.quantile(Xtr[:, j], np.linspace(0, 1, N_BINS + 1)[1:-1]))
             for j in range(Xtr.shape[1])]
    f = lambda X: np.column_stack(
        [np.searchsorted(e, X[:, j], side="left") for j, e in enumerate(edges)])
    return f(Xtr), f(Xte), [len(e) + 1 for e in edges]


# ---------------------------------------------------------------- models
MODELS = ["Majority", "GNB", "GNB-log", "BNB-zero", "BNB-median",
          "MNB-raw", "MNB-scaled", "CatNB-decile"]


def fit_predict(name, Xtr, ytr, Xte):
    """Return (predictions, posterior matrix with K columns)."""
    if name == "Majority":
        prior = np.bincount(ytr, minlength=K) / len(ytr)
        P = np.tile(prior, (len(Xte), 1))
        return P.argmax(1), P
    if name == "GNB":
        A, B, m = Xtr, Xte, GaussianNB()
    elif name == "GNB-log":
        A, B, m = signed_log(Xtr), signed_log(Xte), GaussianNB()
    elif name == "BNB-zero":
        A, B, m = Xtr, Xte, BernoulliNB(binarize=0.0)
    elif name == "BNB-median":
        med = np.median(Xtr, axis=0)
        A, B, m = (Xtr > med).astype(np.int8), (Xte > med).astype(np.int8), BernoulliNB(binarize=None)
    elif name == "MNB-raw":
        A, B, m = np.clip(Xtr, 0, None), np.clip(Xte, 0, None), MultinomialNB()
    elif name == "MNB-scaled":
        A, B = np.log1p(np.clip(Xtr, 0, None)), np.log1p(np.clip(Xte, 0, None))
        hi = A.max(0)
        hi[hi == 0] = 1
        A, B, m = A / hi, np.clip(B / hi, 0, 1), MultinomialNB()
    elif name == "CatNB-decile":
        A, B, ncat = decile_bins(Xtr, Xte)
        m = CategoricalNB(min_categories=ncat)
    m.fit(A, ytr)
    P = np.zeros((len(B), K))
    P[:, m.classes_] = m.predict_proba(B)
    return P.argmax(1), P


# ---------------------------------------------------------------- metrics
def metrics(cm):
    cm = cm.astype(float)
    n = cm.sum()
    tp, row, col = np.diag(cm), cm.sum(1), cm.sum(0)
    present = row > 0
    rec = np.divide(tp, row, out=np.zeros(K), where=row > 0)
    pre = np.divide(tp, col, out=np.zeros(K), where=col > 0)
    f1 = np.divide(2 * pre * rec, pre + rec, out=np.zeros(K), where=(pre + rec) > 0)
    cov = tp.sum() * n - row @ col
    den = np.sqrt((n * n - col @ col) * (n * n - row @ row))
    tn, fp = cm[0, 0], cm[0, 1:].sum()
    fn, atp = cm[1:, 0].sum(), cm[1:, 1:].sum()
    return {"accuracy": tp.sum() / n,
            "balanced_accuracy": rec[present].mean(),
            "macro_f1": f1[present].mean(),
            "mcc": cov / den if den > 0 else 0.0,
            "detection_rate": atp / (atp + fn),
            "false_alarm_rate": fp / (fp + tn)}


def calibration(y, pred, P, bins=15):
    conf, ok = P.max(1), (pred == y).astype(float)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    ece = sum(abs(ok[idx == b].mean() - conf[idx == b].mean()) * (idx == b).mean()
              for b in range(bins) if (idx == b).any())
    brier = ((P - np.eye(K)[y]) ** 2).sum(1).mean()
    return {"mean_confidence": conf.mean(), "ece": ece, "brier": brier}


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


def bootstrap_ci(cm, rng):
    """Percentile bootstrap: resampling test rows = multinomial draw of the cells."""
    n = int(cm.sum())
    draws = rng.multinomial(n, cm.ravel() / n, size=N_BOOT)
    vals = [metrics(d.reshape(K, K)) for d in draws]
    return {m: np.percentile([v[m] for v in vals], [2.5, 97.5]).tolist()
            for m in ("accuracy", "balanced_accuracy", "macro_f1", "mcc")}


def mcnemar(y, a, b):
    n01 = int(((a == y) & (b != y)).sum())   # only A correct
    n10 = int(((a != y) & (b == y)).sum())   # only B correct
    chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10) if n01 + n10 else 0.0
    return {"only_a": n01, "only_b": n10, "chi2": chi2,
            "p": float(stats.chi2.sf(chi2, 1)),
            "odds_ratio": n01 / n10 if n10 else None}


def nadeau_bengio(diff, test_frac_ratio):
    """Corrected resampled t-test: inflates the variance for overlapping training sets."""
    k = len(diff)
    var = diff.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = diff.mean() / np.sqrt((1 / k + test_frac_ratio) * var)
    return float(t), float(2 * stats.t.sf(abs(t), k - 1))


def holm(pvals):
    order = np.argsort(pvals)
    adj, running = np.empty(len(pvals)), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj.tolist()


# ---------------------------------------------------------------- experiments
def reproduce_paper(d, y):
    """Original setup: duplicates kept, 70/30 split, |Pearson r| > 0.5 with the label code."""
    X = d.to_numpy(float)
    X, _ = impute(X, X)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.array([np.corrcoef(X[:, j], y)[0, 1] for j in range(X.shape[1])])
    sel = np.where(np.abs(np.nan_to_num(r)) > 0.5)[0]
    Xtr, Xte, ytr, yte = train_test_split(X[:, sel], y, test_size=0.3, random_state=SEED)
    out = {"selected": {d.columns[j]: float(abs(r[j])) for j in sel},
           "n_test": len(yte), "models": {}}
    for name in ["Majority", "GNB", "BNB-zero", "MNB-raw"]:
        pred, _ = fit_predict(name, Xtr, ytr, Xte)
        ptr, _ = fit_predict(name, Xtr, ytr, Xtr)
        cm = confusion_matrix(yte, pred, labels=range(K))
        out["models"][name] = {**metrics(cm), "train_accuracy": float((ptr == ytr).mean()),
                               "cm": cm.tolist()}
    return out


def assumption_checks(X, y, names):
    """How far are the data from the Gaussian and independence assumptions?"""
    res = {}
    rng = np.random.default_rng(SEED)
    for c in [0, 3]:
        A = X[y == c]
        A = A[rng.choice(len(A), min(5000, len(A)), replace=False)]
        out = {}
        for tag, Z in (("raw", A), ("log", signed_log(A))):
            keep = Z.std(0) > 0
            Zk = Z[:, keep]
            sk = np.abs(stats.skew(Zk, axis=0))
            ks = [stats.kstest((Zk[:, j] - Zk[:, j].mean()) / Zk[:, j].std(), "norm").statistic
                  for j in range(Zk.shape[1])]
            out[tag] = {"n_features": int(keep.sum()), "median_abs_skew": float(np.median(sk)),
                        "median_ks": float(np.median(ks)), "min_ks": float(np.min(ks))}
        keep = A.std(0) > 0
        rho = np.abs(stats.spearmanr(A[:, keep]).statistic)
        pairs = rho[np.triu_indices_from(rho, 1)]
        out["dependence"] = {"pairs": int(len(pairs)),
                             "frac_over_0.5": float((pairs > 0.5).mean()),
                             "frac_over_0.8": float((pairs > 0.8).mean())}
        res[CLASSES[c]] = out
    return res


def chi_square_ranking(X, y):
    """Chi-square test of independence between each decile-binned feature and the class."""
    B, _, _ = decile_bins(X, X[:1])
    rows = []
    for j in range(B.shape[1]):
        t = np.zeros((B[:, j].max() + 1, K))
        np.add.at(t, (B[:, j], y), 1)
        t = t[t.sum(1) > 0][:, t.sum(0) > 0]
        if t.shape[0] < 2:
            rows.append((0.0, 1.0, 0, 0.0))
            continue
        chi2, p, dof, _ = stats.chi2_contingency(t)
        v = np.sqrt(chi2 / (t.sum() * (min(t.shape) - 1)))
        rows.append((float(chi2), float(p), int(dof), float(v)))
    return rows


def main(path, outdir):
    out = Path(outdir)
    out.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    d, y = load(path)
    res = {"n_raw": len(d), "class_counts_raw": np.bincount(y, minlength=K).tolist()}

    print("reproduction", flush=True)
    res["reproduction"] = reproduce_paper(d, y)

    # ---- cleaned data: drop exact duplicate rows, port, constant and repeated columns
    dup = pd.concat([d, pd.Series(y, name="y")], axis=1).duplicated().to_numpy()
    dc, yc = d[~dup], y[~dup]
    drop = ["Destination Port", "Fwd Header Length.1"]
    drop += [c for c in dc.columns if dc[c].nunique(dropna=True) <= 1]
    dc = dc.drop(columns=drop)
    names = list(dc.columns)
    X = dc.to_numpy(float)
    res.update(n_clean=len(yc), n_duplicates=int(dup.sum()), n_features=X.shape[1],
               dropped=drop, class_counts_clean=np.bincount(yc, minlength=K).tolist())

    Xi, _ = impute(X, X)
    print("assumption checks", flush=True)
    res["assumptions"] = assumption_checks(Xi, yc, names)

    # ---- hold-out: 70/30 stratified
    print("hold-out", flush=True)
    Xtr, Xte, ytr, yte = train_test_split(X, yc, test_size=0.3, stratify=yc, random_state=SEED)
    Xtr, Xte = impute(Xtr, Xte)
    res["n_train"], res["n_test"] = len(ytr), len(yte)
    preds, hold = {}, {}
    for name in MODELS:
        pred, P = fit_predict(name, Xtr, ytr, Xte)
        ptr, _ = fit_predict(name, Xtr, ytr, Xtr)
        cm = confusion_matrix(yte, pred, labels=range(K))
        preds[name] = pred
        hold[name] = {**metrics(cm), **calibration(yte, pred, P),
                      "train_accuracy": float((ptr == ytr).mean()),
                      "ci": bootstrap_ci(cm, rng), "cm": cm.tolist(),
                      "recall": {CLASSES[i]: [int(cm[i, i]), int(cm[i].sum()),
                                              *wilson(cm[i, i], cm[i].sum())] for i in range(K)}}
        print(" ", name, {k: round(float(hold[name][k]), 4) for k in
                          ("accuracy", "balanced_accuracy", "macro_f1", "mcc")}, flush=True)
    res["holdout"] = hold

    pairs = list(combinations([m for m in MODELS], 2))
    mc = {f"{a} vs {b}": mcnemar(yte, preds[a], preds[b]) for a, b in pairs}
    for key, p in zip(mc, holm([v["p"] for v in mc.values()])):
        mc[key]["p_holm"] = p
    res["mcnemar"] = mc

    # ---- 10-fold stratified cross-validation
    print("cross-validation", flush=True)
    folds = {m: [] for m in MODELS}
    skf = StratifiedKFold(10, shuffle=True, random_state=SEED)
    for i, (tr, te) in enumerate(skf.split(X, yc)):
        A, B = impute(X[tr], X[te])
        for name in MODELS:
            pred, _ = fit_predict(name, A, yc[tr], B)
            folds[name].append(metrics(confusion_matrix(yc[te], pred, labels=range(K))))
        print("  fold", i + 1, flush=True)
    res["cv"] = {m: {k: [float(f[k]) for f in v] for k in v[0]} for m, v in folds.items()}

    nb = [m for m in MODELS if m != "Majority"]
    res["friedman"] = {}
    for metric in ("accuracy", "macro_f1", "mcc"):
        M = np.array([res["cv"][m][metric] for m in nb])
        chi2, p = stats.friedmanchisquare(*M)
        ranks = stats.rankdata(-M, axis=0).mean(1)
        res["friedman"][metric] = {"chi2": float(chi2), "p": float(p),
                                   "kendall_w": float(chi2 / (M.shape[1] * (len(nb) - 1))),
                                   "mean_rank": dict(zip(nb, ranks.tolist()))}
        tests = {}
        for a, b in combinations(MODELS, 2):
            diff = np.array(res["cv"][a][metric]) - np.array(res["cv"][b][metric])
            t, pv = nadeau_bengio(diff, 1 / 9)
            tests[f"{a} vs {b}"] = {"mean_diff": float(diff.mean()), "t": t, "p": pv}
        for key, p in zip(tests, holm([v["p"] for v in tests.values()])):
            tests[key]["p_holm"] = p
        res["friedman"][metric]["pairwise"] = tests

    # ---- chi-square feature ranking (training part only) and feature-count study
    print("feature study", flush=True)
    chi = chi_square_ranking(Xtr, ytr)
    order = np.argsort([-r[3] for r in chi])
    res["chi_square"] = [{"feature": names[j], "chi2": chi[j][0], "p": chi[j][1],
                          "dof": chi[j][2], "cramers_v": chi[j][3]} for j in order]
    ks = [5, 10, 15, 20, 30, 45, X.shape[1]]
    study = {}
    for name in ["GNB", "GNB-log", "BNB-median", "MNB-scaled", "CatNB-decile"]:
        study[name] = []
        for k in ks:
            sel = order[:k]
            pred, _ = fit_predict(name, Xtr[:, sel], ytr, Xte[:, sel])
            study[name].append(float(metrics(confusion_matrix(yte, pred, labels=range(K)))["macro_f1"]))
    res["feature_study"] = {"k": ks, "macro_f1": study}

    # ---- sensitivity: does keeping duplicates or the port change the picture?
    print("sensitivity", flush=True)
    sens = {}
    for tag, frame, lab in (
            ("cleaned", dc, yc),
            ("with duplicates", d.drop(columns=drop), y),
            ("with destination port", d[~dup].drop(columns=[c for c in drop if c != "Destination Port"]), yc)):
        Z = frame.to_numpy(float)
        a, b, u, v = train_test_split(Z, lab, test_size=0.3, stratify=lab, random_state=SEED)
        a, b = impute(a, b)
        sens[tag] = {}
        for name in MODELS[1:]:
            pred, _ = fit_predict(name, a, u, b)
            mm = metrics(confusion_matrix(v, pred, labels=range(K)))
            sens[tag][name] = {"accuracy": float(mm["accuracy"]), "macro_f1": float(mm["macro_f1"])}
    res["sensitivity"] = sens

    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    print("done")


if __name__ == "__main__":
    main(*sys.argv[1:3])
