
"""Frequency-tagging library: frequency plan, IM bins, SNR, null, BH."""
import itertools
import numpy as np

def target_bins(f):
    """dict (k, h) -> bin, h in 1..3"""
    return {(k, h): h * fk for k, fk in enumerate(f) for h in (1, 2, 3)}

def im_bins(f):
    """All intermodulation products of total order <= 3 that involve >= 2 factors.
    Returns list of (bin, label, order)."""
    out = []
    K = len(f)
    for i, j in itertools.combinations(range(K), 2):
        for a, b in [(1, 1), (2, 1), (1, 2)]:
            for s in (+1, -1):
                v = abs(a * f[i] + s * b * f[j])
                lab = f"{a}f{i}{'+' if s > 0 else '-'}{b}f{j}"
                out.append((v, lab, a + b, (i, j)))
    for i, j, k in itertools.combinations(range(K), 3):
        for s1 in (+1, -1):
            for s2 in (+1, -1):
                v = abs(f[i] + s1 * f[j] + s2 * f[k])
                lab = f"f{i}{'+' if s1 > 0 else '-'}f{j}{'+' if s2 > 0 else '-'}f{k}"
                out.append((v, lab, 3, (i, j, k)))
    return out

def check_plan(f, N, min_sep=3, verbose=False):
    """Hard check: every target bin >= min_sep from every other target bin and every IM bin
    (order <= 3); order-2 IM bins (fi +- fj) also >= min_sep from every other target/IM bin.
    All bins < N/2 and >= min_sep from DC."""
    f = list(f)
    if max(f) >= N / 6:
        return False, "f >= N/6"
    T = target_bins(f)
    tb = list(T.values())
    IM = im_bins(f)
    for a, b in itertools.combinations(tb, 2):
        if abs(a - b) < min_sep:
            return False, f"target-target {a},{b}"
    for t in tb:
        if t < min_sep:
            return False, "target near DC"
        for v, lab, o, _ in IM:
            if abs(t - v) < min_sep:
                return False, f"target {t} vs IM {lab}={v}"
    o2 = [(v, lab) for v, lab, o, _ in IM if o == 2]
    allim = [(v, lab) for v, lab, o, _ in IM]
    for v, lab in o2:
        if v < min_sep:
            return False, f"order-2 IM near DC {lab}"
        for w, lab2 in allim:
            if lab2 != lab and abs(v - w) < min_sep:
                return False, f"order-2 IM {lab}={v} vs {lab2}={w}"
    return True, "ok"

def excluded_bins(f, N):
    """Bins excluded from the noise estimate: DC, targets, all IM (order <= 3)."""
    ex = {0}
    ex |= set(target_bins(f).values())
    ex |= {v for v, _, _, _ in im_bins(f)}
    return ex

def neighbour_index(f, N, half=16):
    """For every bin b in 1..N/2-1, the list of nearby non-excluded bins (|d|<=half, d!=0)."""
    ex = excluded_bins(f, N)
    nb = N // 2
    idx = []
    for b in range(nb + 1):
        cand = [c for c in range(max(1, b - half), min(nb, b + half) + 1)
                if c != b and c not in ex]
        idx.append(cand)
    # pad to equal length with -1 for vectorised median (use nanmedian)
    L = max(len(c) for c in idx)
    arr = -np.ones((nb + 1, L), dtype=int)
    for b, c in enumerate(idx):
        arr[b, :len(c)] = c
    return arr

def power_spectrum(X):
    """X [..., N] real -> one-sided power [..., N//2+1], rectangular window, mean removed."""
    X = X - X.mean(-1, keepdims=True)
    F = np.fft.rfft(X, axis=-1)
    return (np.abs(F) ** 2) / X.shape[-1] ** 2  # amplitude^2/4 for a sinusoid

def snr_at(P, bins, nbr):
    """P [..., nb+1]; bins list of int -> SNR [..., len(bins)] = P[b]/median(P[neighbours])."""
    out = []
    for b in bins:
        c = nbr[b]; c = c[c >= 0]
        med = np.median(P[..., c], axis=-1)
        out.append(P[..., b] / np.maximum(med, 1e-30))
    return np.stack(out, -1)

def snr_all(P, nbr, lo=1):
    """SNR at every bin lo..nb (for the null distribution)."""
    nb = P.shape[-1] - 1
    return snr_at(P, list(range(lo, nb)), nbr)

def bh(p, q):
    """Benjamini-Hochberg on flat array p -> boolean mask."""
    p = np.asarray(p).ravel()
    n = p.size
    o = np.argsort(p)
    thr = q * np.arange(1, n + 1) / n
    ok = p[o] <= thr
    k = np.max(np.nonzero(ok)[0]) + 1 if ok.any() else 0
    m = np.zeros(n, bool)
    m[o[:k]] = True
    return m

def sweep_values(f, phases, N):
    """u_k(t) in [0,1]: 0.5 + 0.5 sin(2 pi f_k t / N + phi_k). returns [N, K]"""
    t = np.arange(N)[:, None]
    return 0.5 + 0.5 * np.sin(2 * np.pi * np.asarray(f)[None] * t / N + np.asarray(phases)[None])


# ----------------------------------------------------------------------------- analysis
PLAN = (17, 71, 136, 164, 167)
N_SEQ = 1024

def unique_im(f):
    """unique IM bins with labels; keep the first label for a bin (order-2 bins are unique by plan)."""
    seen = {}
    for v, lab, o, fac in im_bins(f):
        if v not in seen:
            seen[v] = (lab, o, fac)
        else:  # keep the lowest order label
            if o < seen[v][1]:
                seen[v] = (lab, o, fac)
    items = sorted(seen.items())
    return [b for b, _ in items], [x for _, x in items]

def analyse(Y, f, n_shuffle=10, q=0.01, min_consistent=6, seed=0, half=16):
    """Y: array [R, N, D] responses (R sequences). Returns dict with per-sequence p-values,
    tagged masks and mean powers for targets (D,K,3) and IM bins (D,M)."""
    Y = np.asarray(Y, dtype=np.float64)
    R, N, D = Y.shape
    K = len(f)
    nbr = neighbour_index(list(f), N, half)
    tb = [h * f[k] for k in range(K) for h in (1, 2, 3)]
    imb, iml = unique_im(f)
    rng = np.random.default_rng(seed)
    live = Y.std(1).min(0) > 1e-9  # units that vary in every sequence
    sig_t = np.zeros((R, D, K, 3), bool)
    sig_i = np.zeros((R, D, len(imb)), bool)
    P_t = np.zeros((R, D, K, 3)); P_i = np.zeros((R, D, len(imb)))
    snr_t_all = np.zeros((R, D, K, 3))
    null_max = []
    for r in range(R):
        X = Y[r].T  # [D, N]
        P = power_spectrum(X)
        st = snr_at(P, tb, nbr).reshape(D, K, 3)
        si = snr_at(P, imb, nbr)
        P_t[r] = P[:, tb].reshape(D, K, 3); P_i[r] = P[:, imb]
        snr_t_all[r] = st
        # null: same units, time order shuffled
        nulls = []
        for s in range(n_shuffle):
            perm = rng.permutation(N)
            Ps = power_spectrum(X[live][:, perm])
            nulls.append(snr_all(Ps, nbr).ravel())
        null = np.sort(np.concatenate(nulls))
        null_max.append(null[-1])
        def pval(x):
            return (null.size - np.searchsorted(null, x, side='left') + 1) / (null.size + 1)
        pt = pval(st[live].ravel()); pi = pval(si[live].ravel())
        mt = np.zeros((D, K, 3), bool); mt[live] = bh(pt, q).reshape(-1, K, 3)
        mi = np.zeros((D, len(imb)), bool); mi[live] = bh(pi, q).reshape(-1, len(imb))
        sig_t[r] = mt; sig_i[r] = mi
    tag_t = sig_t.sum(0) >= min_consistent
    tag_i = sig_i.sum(0) >= min_consistent
    return dict(tag_t=tag_t, tag_i=tag_i, cnt_t=sig_t.sum(0), cnt_i=sig_i.sum(0),
                P_t=P_t.mean(0), P_i=P_i.mean(0), snr_t=np.median(snr_t_all, 0),
                im_bins=imb, im_labels=iml, live=live, null_max=np.array(null_max))

def specificity(res):
    """Per unit: share of tagged harmonic power (f,2f,3f) on the strongest factor; mean over responding
    units weighted by their tagged power. IM power is not attributable to one factor and is excluded."""
    Pk = (res['P_t'] * res['tag_t']).sum(-1)  # [D, K]
    tot = Pk.sum(1)
    resp = tot > 0
    if not resp.any():
        return np.nan, 0
    share = Pk[resp].max(1) / tot[resp]
    return float((share * tot[resp]).sum() / tot[resp].sum()), int(resp.sum())
