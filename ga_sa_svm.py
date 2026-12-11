"""Inti eksperimen: seleksi fitur wrapper dengan GA dan SA pada SVM-RBF.

Kode ini sama dengan notebook `seleksi_fitur_GA_SA_SVM.ipynb`, dibuat menjadi fungsi
yang menerima objek data (bukan variabel global) agar bisa dipakai oleh dashboard.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ---------------------------------------------------------------- pengaturan
LOGC_RANGE = (np.log10(0.01), np.log10(128))   # C dalam [0,01; 128]
LOGG_RANGE = (np.log10(0.001), np.log10(5))    # gamma dalam [0,001; 5]
NBITS = 12                                     # bit per parameter pada kromosom GA
TIE = 0.001                                    # selisih F < 0,001 -> pilih fitur lebih sedikit
BUDGET = 200                                   # evaluasi fitness per run
SPLIT_SEED = 42

HCC_BIN = ["Gender", "Symptoms", "Alcohol", "HBsAg", "HBeAg", "HBcAb", "HCVAb", "Cirrhosis", "Endemic",
           "Smoking", "Diabetes", "Obesity", "Hemochro", "AHT", "CRI", "HIV", "NASH", "Varices", "Spleno",
           "PHT", "PVT", "Metastasis", "Hallmark"]
HCC_REST = ["Age", "Grams_day", "Packs_year", "PS", "Encephalopathy", "Ascites", "INR", "AFP", "Hemoglobin",
            "MCV", "Leucocytes", "Platelets", "Albumin", "Total_Bil", "ALT", "AST", "GGT", "ALP", "TP",
            "Creatinine", "Nodules", "Major_Dim", "Dir_Bil", "Iron", "Sat", "Ferritin"]


# ---------------------------------------------------------------- data
def load_dataset(name: str, data_dir: Path) -> dict:
    """Baca Sonar atau HCC, lalu bagi stratified 80:20 dan siapkan 5 lipatan CV."""
    data_dir = Path(data_dir)
    if name == "Sonar":
        df = pd.read_csv(data_dir / "sonar.all-data", header=None)
        X = df.iloc[:, :60].to_numpy(float)
        y = (df.iloc[:, 60] == "M").astype(int).to_numpy()
        d = dict(X=X, y=y, names=[f"band_{i + 1:02d}" for i in range(60)], mode_cols=set(), pos="Mine",
                 neg="Rock")
    elif name == "HCC":
        df = pd.read_csv(data_dir / "hcc-data.txt", header=None, na_values="?")
        names = HCC_BIN + HCC_REST
        X = df.iloc[:, :49].to_numpy(float)
        y = (df.iloc[:, 49] == 0).astype(int).to_numpy()          # positif = meninggal (Class 0)
        mode_cols = set(range(23)) | {names.index(c) for c in ["PS", "Encephalopathy", "Ascites"]}
        d = dict(X=X, y=y, names=names, mode_cols=mode_cols, pos="Meninggal", neg="Hidup")
    else:
        raise ValueError(name)
    Xtr, Xte, ytr, yte = train_test_split(d["X"], d["y"], test_size=0.20, stratify=d["y"],
                                          random_state=SPLIT_SEED)
    d.update(name=name, Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, n_feat=d["X"].shape[1],
             folds=list(StratifiedKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED).split(Xtr, ytr)))
    return d


def make_model(d: dict, mask, C: float, gamma: float):
    """Pipeline: imputasi (modus/median) -> standardisasi -> SVC RBF, hanya kolom terpilih."""
    idx = np.flatnonzero(mask)
    mode_pos = [j for j, c in enumerate(idx) if c in d["mode_cols"]]
    med_pos = [j for j, c in enumerate(idx) if c not in d["mode_cols"]]
    trans = []
    if mode_pos:
        trans.append(("modus", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                         ("sc", StandardScaler())]), mode_pos))
    if med_pos:
        trans.append(("median", Pipeline([("imp", SimpleImputer(strategy="median")),
                                          ("sc", StandardScaler())]), med_pos))
    model = Pipeline([("prep", ColumnTransformer(trans)),
                      ("svm", SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced"))])
    return model, idx


def cv_folds(d: dict, mask, logC: float, logG: float) -> list:
    """Akurasi tiap lipatan dari 5-fold CV stratified pada data latih."""
    model, idx = make_model(d, mask, 10 ** logC, 10 ** logG)
    X, y = d["Xtr"][:, idx], d["ytr"]
    accs = []
    for tr, va in d["folds"]:
        model.fit(X[tr], y[tr])
        accs.append(float(accuracy_score(y[va], model.predict(X[va]))))
    return accs


def cv_accuracy(d: dict, mask, logC: float, logG: float) -> float:
    """Fitness F = rata-rata akurasi 5-fold CV stratified pada data latih."""
    return float(np.mean(cv_folds(d, mask, logC, logG)))


def better(a: dict, b: dict) -> bool:
    """a lebih baik dari b: F lebih tinggi; bila selisih < 0,001, fitur lebih sedikit."""
    if abs(a["F"] - b["F"]) < TIE:
        return a["k"] < b["k"]
    return a["F"] > b["F"]


def _sol(mask, logC, logG, F):
    return dict(mask=np.asarray(mask, bool).copy(), logC=float(logC), logG=float(logG), F=float(F),
                k=int(np.sum(mask)))


class _Tracker:
    def __init__(self, budget, callback):
        self.best, self.hist, self.budget, self.callback = None, [], budget, callback

    def add(self, cand):
        if self.best is None or better(cand, self.best):
            self.best = cand
        self.hist.append(self.best["F"])
        if self.callback is not None:
            self.callback(len(self.hist), self.budget, self.best["F"])


# ---------------------------------------------------------------- M1: random search
def run_rs(d: dict, seed: int, budget: int = BUDGET, callback=None) -> dict:
    rng = np.random.default_rng(seed)
    full = np.ones(d["n_feat"], bool)
    tr, t0 = _Tracker(budget, callback), time.time()
    for _ in range(budget):
        lc, lg = rng.uniform(*LOGC_RANGE), rng.uniform(*LOGG_RANGE)
        tr.add(_sol(full, lc, lg, cv_accuracy(d, full, lc, lg)))
    return dict(best=tr.best, hist=tr.hist, time=time.time() - t0)


# ---------------------------------------------------------------- M2: GA
def _bits_to_val(bits, lo, hi):
    v = int("".join(map(str, bits.astype(int))), 2)
    return lo + (hi - lo) * v / (2 ** NBITS - 1)


def _decode(chrom, n):
    return (chrom[:n].astype(bool), _bits_to_val(chrom[n:n + NBITS], *LOGC_RANGE),
            _bits_to_val(chrom[n + NBITS:], *LOGG_RANGE))


def _repair(chrom, n, rng):
    if not chrom[:n].any():
        chrom[rng.integers(n)] = 1
    return chrom


def run_ga(d: dict, seed: int, Pc: float = 0.7, Pm: float = 0.01, pop_size: int = 20,
           budget: int = BUDGET, callback=None) -> dict:
    """Roulette, crossover dua titik, mutasi bit, elitism 1 individu."""
    rng = np.random.default_rng(seed)
    n = d["n_feat"]
    L = n + 2 * NBITS
    tr, t0 = _Tracker(budget, callback), time.time()

    def evaluate(ch):
        m, lc, lg = _decode(ch, n)
        s = _sol(m, lc, lg, cv_accuracy(d, m, lc, lg))
        s["chrom"] = ch.copy()
        tr.add(s)
        return s

    pop = [evaluate(_repair(rng.integers(0, 2, L), n, rng)) for _ in range(min(pop_size, budget))]
    while len(tr.hist) < budget:
        elite = pop[0]
        for s in pop[1:]:
            if better(s, elite):
                elite = s
        F = np.array([s["F"] for s in pop])
        p = F / F.sum()
        new = [elite]
        while len(new) < pop_size and len(tr.hist) < budget:
            a, b = rng.choice(len(pop), 2, p=p)
            c1, c2 = pop[a]["chrom"].copy(), pop[b]["chrom"].copy()
            if rng.random() < Pc:
                i, j = np.sort(rng.choice(np.arange(1, L), 2, replace=False))
                c1[i:j], c2[i:j] = pop[b]["chrom"][i:j], pop[a]["chrom"][i:j]
            for c in (c1, c2):
                if len(new) >= pop_size or len(tr.hist) >= budget:
                    break
                flip = rng.random(L) < Pm
                c[flip] = 1 - c[flip]
                new.append(evaluate(_repair(c, n, rng)))
        pop = new if len(new) == len(pop) else new + pop[len(new):]
    best = dict(tr.best)
    best.pop("chrom", None)
    return dict(best=best, hist=tr.hist[:budget], time=time.time() - t0)


# ---------------------------------------------------------------- M3: SA (multi-start + restart)
def run_sa(d: dict, seed: int, T0: float = 0.05, alpha: float = 0.90, step: float = 0.25,
           per_level: int = 5, budget: int = BUDGET, n_init: int = 10, patience: int = 8,
           callback=None) -> dict:
    """Multi-start n_init titik; tetangga 50% bit fitur, 25% geser C, 25% geser gamma;
    Metropolis; pendinginan geometrik; restart ke solusi terbaik bila tidak membaik
    selama `patience` tingkat suhu."""
    rng = np.random.default_rng(seed)
    n = d["n_feat"]
    tr, t0 = _Tracker(budget, callback), time.time()
    for _ in range(min(n_init, budget)):
        m = rng.random(n) < 0.5
        if not m.any():
            m[rng.integers(n)] = True
        lc, lg = rng.uniform(*LOGC_RANGE), rng.uniform(*LOGG_RANGE)
        tr.add(_sol(m, lc, lg, cv_accuracy(d, m, lc, lg)))
    cur, T, stall, restarts = tr.best, T0, 0, 0
    while len(tr.hist) < budget:
        F_before, k_before = tr.best["F"], tr.best["k"]
        for _ in range(per_level):
            if len(tr.hist) >= budget:
                break
            m, lc, lg = cur["mask"].copy(), cur["logC"], cur["logG"]
            u = rng.random()
            if u < 0.5:
                j = rng.integers(n)
                m[j] = ~m[j]
                if not m.any():
                    m[rng.integers(n)] = True
            elif u < 0.75:
                lc = float(np.clip(lc + rng.choice([-1, 1]) * step, *LOGC_RANGE))
            else:
                lg = float(np.clip(lg + rng.choice([-1, 1]) * step, *LOGG_RANGE))
            cand = _sol(m, lc, lg, cv_accuracy(d, m, lc, lg))
            tr.add(cand)
            dF = cand["F"] - cur["F"]
            if dF >= 0 or rng.random() < np.exp(dF / T):
                cur = cand
        T *= alpha
        stall = 0 if (tr.best["F"] != F_before or tr.best["k"] != k_before) else stall + 1
        if stall >= patience:
            cur, T, stall, restarts = tr.best, T0, 0, restarts + 1
    return dict(best=tr.best, hist=tr.hist, time=time.time() - t0, restarts=restarts)


# ---------------------------------------------------------------- evaluasi data uji
def evaluate_test(d: dict, best: dict) -> dict:
    """Latih ulang (S, C, gamma) di seluruh data latih, uji sekali di data uji."""
    model, idx = make_model(d, best["mask"], 10 ** best["logC"], 10 ** best["logG"])
    model.fit(d["Xtr"][:, idx], d["ytr"])
    pred = model.predict(d["Xte"][:, idx])
    tn, fp, fn, tp = confusion_matrix(d["yte"], pred, labels=[0, 1]).ravel()
    return dict(akurasi=accuracy_score(d["yte"], pred),
                precision=precision_score(d["yte"], pred, zero_division=0),
                recall=recall_score(d["yte"], pred),
                F1=f1_score(d["yte"], pred, zero_division=0),
                balanced_acc=balanced_accuracy_score(d["yte"], pred),
                TP=int(tp), FP=int(fp), FN=int(fn), TN=int(tn))


# ---------------------------------------------------------------- ilustrasi perhitungan (untuk dashboard)
def ilustrasi_rs(d: dict, seed: int = 0, n_show: int = 4) -> list:
    """Beberapa sampel random search: u ~ U(0,1) -> log10 C dan log10 gamma -> fitness."""
    rng = np.random.default_rng(seed)
    full = np.ones(d["n_feat"], bool)
    rows = []
    for i in range(n_show):
        lc, lg = rng.uniform(*LOGC_RANGE), rng.uniform(*LOGG_RANGE)
        rows.append(dict(sampel=i + 1, log10C=lc, C=10 ** lc, log10g=lg, gamma=10 ** lg,
                         F=cv_accuracy(d, full, lc, lg)))
    return rows


def ilustrasi_ga(d: dict, seed: int = 0, Pc: float = 0.7, Pm: float = 0.02, n_pop: int = 6) -> dict:
    """Satu langkah GA dengan angka sungguhan: dekode, fitness, roulette, crossover, mutasi, elitism.
    Populasi diperkecil menjadi n_pop agar mudah ditampilkan (run sebenarnya memakai 20)."""
    rng = np.random.default_rng(seed)
    n = d["n_feat"]
    L = n + 2 * NBITS
    pop = []
    for _ in range(n_pop):
        ch = _repair(rng.integers(0, 2, L), n, rng)
        m, lc, lg = _decode(ch, n)
        folds = cv_folds(d, m, lc, lg)
        pop.append(dict(chrom=ch, mask=m, logC=lc, logG=lg, F=float(np.mean(folds)), folds=folds, k=int(m.sum())))
    F = np.array([p["F"] for p in pop])
    prob = F / F.sum()
    cum = np.cumsum(prob)
    r = rng.random(2)
    a, b = int(np.searchsorted(cum, r[0])), int(np.searchsorted(cum, r[1]))
    u_c = float(rng.random())
    i, j = (int(x) for x in np.sort(rng.choice(np.arange(1, L), 2, replace=False)))
    c1, c2 = pop[a]["chrom"].copy(), pop[b]["chrom"].copy()
    crossed = u_c < Pc
    if crossed:
        c1[i:j], c2[i:j] = pop[b]["chrom"][i:j], pop[a]["chrom"][i:j]
    before_mut = [c1.copy(), c2.copy()]
    flips = []
    for c in (c1, c2):
        f = np.flatnonzero(rng.random(L) < Pm)
        c[f] = 1 - c[f]
        _repair(c, n, rng)
        flips.append(f.tolist())
    kids = []
    for c in (c1, c2):
        m, lc, lg = _decode(c, n)
        kids.append(dict(chrom=c, mask=m, logC=lc, logG=lg, F=cv_accuracy(d, m, lc, lg), k=int(m.sum())))
    elite = 0
    for q in range(1, n_pop):
        if better(pop[q], pop[elite]):
            elite = q
    vC = int("".join(map(str, pop[0]["chrom"][n:n + NBITS])), 2)
    vG = int("".join(map(str, pop[0]["chrom"][n + NBITS:])), 2)
    return dict(n=n, L=L, pop=pop, prob=prob, cum=cum, r=r, a=a, b=b, u_c=u_c, Pc=Pc, Pm=Pm, crossed=crossed,
                cut=(i, j), before_mut=before_mut, flips=flips, kids=kids, elite=elite, vC=vC, vG=vG)


def ilustrasi_sa(d: dict, seed: int = 0, T0: float = 0.01, alpha: float = 0.9, step: float = 0.25,
                 n_init: int = 10, n_steps: int = 10, per_level: int = 5) -> dict:
    """Awal SA dengan angka sungguhan: multi-start, langkah tetangga, kriteria Metropolis, pendinginan."""
    rng = np.random.default_rng(seed)
    n = d["n_feat"]
    names = d["names"]
    starts = []
    for _ in range(n_init):
        m = rng.random(n) < 0.5
        if not m.any():
            m[rng.integers(n)] = True
        lc, lg = rng.uniform(*LOGC_RANGE), rng.uniform(*LOGG_RANGE)
        starts.append(_sol(m, lc, lg, cv_accuracy(d, m, lc, lg)))
    b = 0
    for q in range(1, n_init):
        if better(starts[q], starts[b]):
            b = q
    cur = starts[b]
    T, steps = T0, []
    for t in range(n_steps):
        m, lc, lg = cur["mask"].copy(), cur["logC"], cur["logG"]
        u = rng.random()
        if u < 0.5:
            jj = int(rng.integers(n))
            m[jj] = ~m[jj]
            if not m.any():
                m[rng.integers(n)] = True
            gerak = f"balik bit fitur {names[jj]}: {int(not m[jj])} → {int(m[jj])}"
        elif u < 0.75:
            new = float(np.clip(lc + rng.choice([-1, 1]) * step, *LOGC_RANGE))
            gerak = f"geser C: {10 ** lc:.3g} → {10 ** new:.3g}"
            lc = new
        else:
            new = float(np.clip(lg + rng.choice([-1, 1]) * step, *LOGG_RANGE))
            gerak = f"geser γ: {10 ** lg:.3g} → {10 ** new:.3g}"
            lg = new
        cand = _sol(m, lc, lg, cv_accuracy(d, m, lc, lg))
        dF = cand["F"] - cur["F"]
        if dF >= 0:
            P, uu, ok = 1.0, None, True
        else:
            P = float(np.exp(dF / T))
            uu = float(rng.random())
            ok = uu < P
        steps.append(dict(langkah=t + 1, T=T, gerak=gerak, F_lama=cur["F"], F_baru=cand["F"], dF=dF, P=P, u=uu,
                          diterima=ok, k=cand["k"]))
        if ok:
            cur = cand
        if (t + 1) % per_level == 0:
            T *= alpha
    return dict(starts=starts, best_start=b, steps=steps, T0=T0, alpha=alpha, step=step)
