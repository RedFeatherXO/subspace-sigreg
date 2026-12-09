"""Night analysis for Lauf 22 (lesion test, P4) and Lauf 23 (does order help? + frequency tagging).
Reads embeddings from .cache/emb22 (written by the embedding job). Resumable: skips runs already in the CSVs."""
import os, time, itertools, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge, RidgeCV, RidgeClassifier
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA, FastICA
from sklearn.metrics import r2_score
warnings.filterwarnings('ignore')

WD = os.environ['CS_WORKDIR']
EMB = os.path.join(WD, '.cache', 'emb22')
RES = os.path.join(WD, 'results')
os.makedirs(f'{RES}/lauf22', exist_ok=True); os.makedirs(f'{RES}/lauf23', exist_ok=True)
FN = ['scale', 'pos_x', 'pos_y', 'hue', 'bg']
RUNS = [f'{c}_s{s}' for s in range(5) for c in ['baseline', 'split_free', 'split_uniform', 'split_laplace', 'split_uniform_all']]
meta = np.load(f'{EMB}/meta.npz')
fS = meta['fS']; FREQ = [int(x) for x in meta['freq']]
fl = lambda x: max(x, 1e-3)


def stdz(a, tr):
    mu = a[tr].mean(0); sd = a[tr].std(0) + 1e-6
    return (a - mu) / sd, mu, sd


def r2m(y, p): return float(np.mean([r2_score(y[:, k], p[:, k]) for k in range(y.shape[1])]))
def per_f(y, p): return [float(r2_score(y[:, k], p[:, k])) for k in range(y.shape[1])]


# ------------------------------------------------------------------ Lauf 22: lesion test
TR = slice(0, 6000); TE = slice(10000, 12000)


def lesion_run(run):
    d = np.load(f'{EMB}/{run}.npz')
    zS, _, _ = stdz(d['zS'].astype(np.float32), TR)
    fs = (fS - fS[TR].mean(0)) / fS[TR].std(0)
    zC = np.concatenate([d['zCtr'], d['zCte']]).astype(np.float32); ntr = len(d['zCtr'])
    zC, _, _ = stdz(zC, slice(0, ntr)); ytr, yte = meta['ytr'], meta['yte']
    SUB = list(range(240, 256)); rng = np.random.default_rng(0)
    RAND = [sorted(rng.choice(240, 16, replace=False).tolist()) for _ in range(20)]
    out = dict(run=run)
    # A (preregistered): readers trained on intact z, dims set to train mean (=0 after standardising) at test time
    ridge = Ridge(alpha=1.0).fit(zS[TR], fs[TR])
    mlp = MLPRegressor(hidden_layer_sizes=(128,), max_iter=300, early_stopping=True, random_state=0).fit(zS[TR], fs[TR])
    clf = RidgeClassifier(alpha=1.0).fit(zC[:ntr], ytr)

    def sc(dims):
        a = zS[TE].copy(); b = zC[ntr:].copy()
        if dims is not None: a[:, dims] = 0; b[:, dims] = 0
        return r2m(fs[TE], ridge.predict(a)), r2m(fs[TE], mlp.predict(a)), float((clf.predict(b) == yte).mean())
    base = sc(None); sub = sc(SUB); rs = np.array([sc(r) for r in RAND])
    out.update(A_r2_lin=base[0], A_r2_mlp=base[1], A_cifar=base[2],
               A_dS_sub=base[0] - sub[0], A_dS_rand=base[0] - rs[:, 0].mean(),
               A_dSmlp_sub=base[1] - sub[1], A_dSmlp_rand=base[1] - rs[:, 1].mean(),
               A_dC_sub=base[2] - sub[2], A_dC_rand=base[2] - rs[:, 2].mean())
    out['A_SI_S'] = out['A_dS_sub'] / fl(out['A_dS_rand']); out['A_SI_C'] = out['A_dC_sub'] / fl(out['A_dC_rand'])
    out['A_SI'] = out['A_SI_S'] / fl(out['A_SI_C'])
    out['A_SImlp_S'] = out['A_dSmlp_sub'] / fl(out['A_dSmlp_rand'])
    # B (post hoc robustness): readers retrained without the dims = information found ONLY in those dims
    def scB(dims):
        k = [i for i in range(256) if dims is None or i not in set(dims)]
        r = Ridge(alpha=1.0).fit(zS[TR][:, k], fs[TR]); c = RidgeClassifier(alpha=1.0).fit(zC[:ntr][:, k], ytr)
        return r2m(fs[TE], r.predict(zS[TE][:, k])), float((c.predict(zC[ntr:][:, k]) == yte).mean())
    bB = scB(None); sB = scB(SUB); rB = np.array([scB(r) for r in RAND])
    out.update(B_dS_sub=bB[0] - sB[0], B_dS_rand=bB[0] - rB[:, 0].mean(), B_dC_sub=bB[1] - sB[1], B_dC_rand=bB[1] - rB[:, 1].mean())
    out['B_SI_S'] = out['B_dS_sub'] / fl(out['B_dS_rand']); out['B_SI_C'] = out['B_dC_sub'] / fl(out['B_dC_rand'])
    # factors from subspace vs rest
    for name, cols in [('sub', SUB), ('rest', list(range(240)))]:
        r = Ridge(alpha=1.0).fit(zS[TR][:, cols], fs[TR]); p = r.predict(zS[TE][:, cols])
        out[f'r2_{name}_lin'] = r2m(fs[TE], p)
        for fn, v in zip(FN, per_f(fs[TE], p)): out[f'r2_{name}_lin_{fn}'] = v
        m = MLPRegressor(hidden_layer_sizes=(128,), max_iter=300, early_stopping=True, random_state=0).fit(zS[TR][:, cols], fs[TR])
        p = m.predict(zS[TE][:, cols]); out[f'r2_{name}_mlp'] = r2m(fs[TE], p)
        for fn, v in zip(FN, per_f(fs[TE], p)): out[f'r2_{name}_mlp_{fn}'] = v
    return out


# ------------------------------------------------------------------ Lauf 23 tasks A-C
AL = slice(0, 4000); POOL = np.arange(4000, 10000); TE3 = np.arange(10000, 12000)
fs3 = (fS - fS[POOL].mean(0)) / fS[POOL].std(0)
ALPHAS = np.logspace(-2, 4, 13); NS = [20, 50, 200]


def r2c(y, p): return max(0.0, float(r2_score(y, p)))
def fit_pred(Xtr, ytr, Xte): return RidgeCV(alphas=ALPHAS).fit(Xtr, ytr).predict(Xte)


def reps(run):
    d = np.load(f'{EMB}/{run}.npz')
    z = d['zS'].astype(np.float32); h = d['hS'].astype(np.float32)
    zF = d['zF'].astype(np.float32); hF = d['hF'].astype(np.float32)
    zn, mu, sd = stdz(z, AL); zFn = (zF - mu) / sd
    hn, hmu, hsd = stdz(h, AL); hFn = (hF - hmu) / hsd
    pca = PCA(32, whiten=True, random_state=0).fit(zn[AL])
    ica = FastICA(32, whiten=False, random_state=0, max_iter=1000).fit(pca.transform(zn[AL]))
    zw, zwF = pca.transform(zn), pca.transform(zFn)
    zi, ziF = ica.transform(zw), ica.transform(zwF)
    gt = Ridge(alpha=1.0).fit(zn[AL], fs3[AL]); zg, zgF = gt.predict(zn), gt.predict(zFn)
    return (dict(z_raw=zn, z_ica=zi, z_gt=zg, h=hn),
            dict(z_raw=zFn, z_ica=ziF, z_gt=zgF, h=hFn, sub=zFn[:, 240:], z_white=zwF))


def best_comp(Z, y, idx):
    c = [abs(np.corrcoef(Z[idx, j], y[idx])[0, 1]) if Z[idx, j].std() > 0 else 0 for j in range(Z.shape[1])]
    return int(np.nanargmax(c))


def task_rows(run, R):
    rows = []; rng = np.random.default_rng(0); al_idx = np.arange(4000)
    draws = {n: [rng.choice(POOL, n, replace=False) for _ in range(20)] for n in NS}
    add = lambda **k: rows.append(dict(run=run, **k))
    for k, f in enumerate(FN):  # A: single factors
        y = fs3[:, k]; ca = best_comp(R['z_ica'], y, al_idx)
        for n in NS:
            for di, idx in enumerate(draws[n]):
                for rep in ['z_raw', 'z_ica', 'z_gt', 'h']:
                    add(task='A', target=f, n=n, draw=di, reader=rep, r2=r2c(y[TE3], fit_pred(R[rep][idx], y[idx], R[rep][TE3])))
                Z = R['z_ica']
                add(task='A', target=f, n=n, draw=di, reader='z_ica_1axis_alignpick',
                    r2=r2c(y[TE3], fit_pred(Z[idx][:, [ca]], y[idx], Z[TE3][:, [ca]])))
                cn = best_comp(Z, y, idx)
                add(task='A', target=f, n=n, draw=di, reader='z_ica_1axis_npick',
                    r2=r2c(y[TE3], fit_pred(Z[idx][:, [cn]], y[idx], Z[TE3][:, [cn]])))
    for a, b in itertools.combinations(range(5), 2):  # B: unseen combinations
        ca, cb = best_comp(R['z_ica'], fs3[:, a], al_idx), best_comp(R['z_ica'], fs3[:, b], al_idx)
        for op in ['sum', 'prod']:
            y = fs3[:, a] + fs3[:, b] if op == 'sum' else fs3[:, a] * fs3[:, b]
            for n in NS:
                for di, idx in enumerate(draws[n][:5]):
                    for rep in ['z_raw', 'z_ica', 'z_gt', 'h']:
                        add(task='B_' + op, target=f'{FN[a]}|{FN[b]}', n=n, draw=di, reader=rep,
                            r2=r2c(y[TE3], fit_pred(R[rep][idx], y[idx], R[rep][TE3])))
                    Z = R['z_ica'][:, [ca, cb]]
                    add(task='B_' + op, target=f'{FN[a]}|{FN[b]}', n=n, draw=di, reader='z_ica_1axis_alignpick',
                        r2=r2c(y[TE3], fit_pred(Z[idx], y[idx], Z[TE3])))
    for k, f in enumerate(FN):  # C: extrapolation (train lower half, test upper half)
        y = fs3[:, k]; med = np.median(fS[POOL, k])
        low = POOL[fS[POOL, k] < med]; hi_te = TE3[fS[TE3, k] >= med]
        ca = best_comp(R['z_ica'], y, al_idx)
        for n in [50, 200]:
            for di in range(10):
                idx = rng.choice(low, n, replace=False)
                for rep in ['z_raw', 'z_ica', 'z_gt', 'h']:
                    add(task='C', target=f, n=n, draw=di, reader=rep,
                        r2=float(r2_score(y[hi_te], fit_pred(R[rep][idx], y[idx], R[rep][hi_te]))))
                Z = R['z_ica'][:, [ca]]
                add(task='C', target=f, n=n, draw=di, reader='z_ica_1axis_alignpick',
                    r2=float(r2_score(y[hi_te], fit_pred(Z[idx], y[idx], Z[hi_te]))))
    return rows


# ------------------------------------------------------------------ Lauf 23 task D: frequency tagging
NSW = 1024; NREP = 8; WIN = np.hanning(NSW)
TB = {k: [FREQ[k] * m for m in (1, 2, 3)] for k in range(5)}
ALLT = set(b for v in TB.values() for b in v)
assert len(ALLT) == 15, 'harmonic collision'


def power(X):
    X = X.reshape(NREP, NSW, -1); X = X - X.mean(1, keepdims=True)
    return np.abs(np.fft.rfft(X * WIN[None, :, None], axis=1)) ** 2


def snr(P):  # -> [NREP, 5, 3, d]
    out = np.zeros((P.shape[0], 5, 3, P.shape[2]))
    for k in range(5):
        for m, b in enumerate(TB[k]):
            nb = [j for j in range(b - 5, b + 6) if j != b and j not in ALLT and 0 < j < P.shape[1]]
            out[:, k, m] = P[:, b] / (np.median(P[:, nb], axis=1) + 1e-12)
    return out


def shuffled(X, seed=0):
    rng = np.random.default_rng(seed); X = X.reshape(NREP, NSW, -1).copy()
    for r in range(NREP): X[r] = X[r][rng.permutation(NSW)]
    return X.reshape(NREP * NSW, -1)


def spec_power(P):  # target power per factor (sum of 3 harmonics) -> [NREP, 5, d]
    return np.stack([P[:, TB[k]].sum(1) for k in range(5)], 1)


def fft_rows(run, F, thr):
    rows = []
    for rep_name, X in F.items():
        S = snr(power(X))                      # [8,5,3,d]
        react = (S > thr).sum(0) >= 6          # [5,3,d]
        SP = spec_power(power(X)).mean(0)      # [5,d]
        specif = SP.max(0) / (SP.sum(0) + 1e-12); top = SP.argmax(0)
        d = X.shape[1]
        for k, f in enumerate(FN):
            fund = react[k, 0]; harm = react[k, 1] | react[k, 2]
            rows.append(dict(run=run, rep=rep_name, factor=f, dims=d,
                             frac_react_fund=float(fund.mean()), frac_react_any=float((fund | harm).mean()),
                             n_harm_only=int((harm & ~fund).sum()),
                             n_specific70=int(((top == k) & (specif >= 0.7) & (fund | harm)).sum())))
    return rows


def random_rotation_specific(Fw, thr, n_rot=100, seed=0):
    """Null for H3: random rotations in the same whitened 32-dim space. Returns per rotation the number of
    factors that have >=1 specific (>=70 %) reacting component."""
    rng = np.random.default_rng(seed); P0 = power(Fw); out = []
    for _ in range(n_rot):
        Q, _ = np.linalg.qr(rng.standard_normal((32, 32)))
        X = Fw @ Q; S = snr(power(X)); react = ((S > thr).sum(0) >= 6).any(1)  # [5,d]
        SP = spec_power(power(X)).mean(0); specif = SP.max(0) / (SP.sum(0) + 1e-12); top = SP.argmax(0)
        out.append(int(sum(((top == k) & (specif >= 0.7) & react[k]).any() for k in range(5))))
    return out


def main():
    while not all(os.path.exists(f'{EMB}/{r}.npz') for r in RUNS + ['untrained']):
        missing = [r for r in RUNS + ['untrained'] if not os.path.exists(f'{EMB}/{r}.npz')]
        print('waiting for', len(missing), 'embeddings', flush=True); time.sleep(60)
    # --- Lauf 22 lesion
    fn = f'{RES}/lauf22/lesion_raw.csv'
    done = set(pd.read_csv(fn).run) if os.path.exists(fn) else set()
    for r in RUNS:
        if r in done: continue
        t = time.time(); o = lesion_run(r)
        pd.DataFrame([o]).to_csv(fn, mode='a', header=not os.path.exists(fn), index=False)
        print('lesion', r, round(time.time() - t), 's', flush=True)
    # --- Lauf 23 null threshold (99th percentile over two null models)
    du = np.load(f'{EMB}/untrained.npz'); nulls = []
    for X in [du['zF'].astype(np.float32), du['hF'].astype(np.float32)]:
        nulls.append(snr(power((X - X.mean(0)) / (X.std(0) + 1e-6))).ravel())
    d0 = np.load(f'{EMB}/baseline_s0.npz')
    for X in [d0['zF'].astype(np.float32), d0['hF'].astype(np.float32)]:
        nulls.append(snr(power(shuffled((X - X.mean(0)) / (X.std(0) + 1e-6)))).ravel())
    thr = float(max(np.percentile(nulls[0], 99), np.percentile(nulls[1], 99),
                    np.percentile(nulls[2], 99), np.percentile(nulls[3], 99)))
    print('null threshold SNR', round(thr, 2), flush=True)
    fa, ff, fr = f'{RES}/lauf23/tasks_raw.csv', f'{RES}/lauf23/fft_raw.csv', f'{RES}/lauf23/fft_null_rot.csv'
    done = set(pd.read_csv(fr).run) if os.path.exists(fr) else set()
    for r in RUNS:
        if r in done: continue
        t = time.time(); R, F = reps(r)
        pd.DataFrame(task_rows(r, R)).to_csv(fa, mode='a', header=not os.path.exists(fa), index=False)
        rows = fft_rows(r, {k: v for k, v in F.items() if k != 'z_white'}, thr)
        pd.DataFrame(rows).to_csv(ff, mode='a', header=not os.path.exists(ff), index=False)
        nr = random_rotation_specific(F['z_white'], thr)
        pd.DataFrame([dict(run=r, thr=thr, rot_counts=' '.join(map(str, nr)))]).to_csv(fr, mode='a', header=not os.path.exists(fr), index=False)
        print('lauf23', r, round(time.time() - t), 's', flush=True)
    print('ALL DONE', flush=True)


if __name__ == '__main__':
    main()
