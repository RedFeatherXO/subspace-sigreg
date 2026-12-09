
import os, sys, math, json, numpy as np, pandas as pd, torch
W = os.environ.get('CS_WORKDIR', '.')
sys.path.insert(0, f'{W}/scripts/fft_valid')
import fftlib, embed_job as ej
C = f'{W}/.cache/fft_valid'
FACT = {'geo': ["scale", "pos_x", "pos_y", "rotation", "aspect"],
        'photo': ["brightness", "contrast", "blur", "rotation", "zoom"],
        'orig': ["scale", "pos_x", "pos_y", "hue", "bg"], 'origraw': ["scale", "pos_x", "pos_y", "hue", "bg"]}
HN = ['f', '2f', '3f']

def pixels(setname):
    sims, singles = [], []
    for tag, x in ej.sequences(setname, singles=(setname != 'origraw')):
        a = x.reshape(len(x), -1).numpy().astype(np.float32)
        (sims if tag[0] == 'sim' else singles).append(a)
    return np.stack(sims), (np.stack(singles) if singles else None)

def n_shuffle_for(D):
    return int(min(10, max(2, math.ceil(1.2e6 / (510 * D)))))

def summarise(setname, model, rep, Ysim, Ysingle, seed=0):
    f = ej.FREQ[setname]; names = FACT[setname]; K = 5
    res = fftlib.analyse(Ysim, f, n_shuffle=n_shuffle_for(Ysim.shape[2]), seed=seed)
    tt, ti = res['tag_t'], res['tag_i']; D = tt.shape[0]; live = res['live']
    spec, nresp = fftlib.specificity(res)
    row = dict(set=setname, model=model, rep=rep, D=D, live=int(live.sum()), responding=nresp,
               any_tag=int((tt.any((1, 2)) | ti.any(1)).sum()), specificity=spec)
    long = []
    for k in range(K):
        for h in range(3):
            row[f'n_{names[k]}_{HN[h]}'] = int(tt[:, k, h].sum())
            long.append(dict(set=setname, model=model, rep=rep, factor=names[k], harmonic=HN[h],
                             n_tagged=int(tt[:, k, h].sum()), frac_tagged=float(tt[:, k, h].sum() / max(1, live.sum())),
                             tagged_power=float((res['P_t'][:, k, h] * tt[:, k, h]).sum())))
    # IM: by order and pair
    lab = res['im_labels']
    o2 = np.array([o == 2 for (_, o, _) in lab]); o3 = ~o2
    two_fac = np.array([len(fac) == 2 for (_, o, fac) in lab])
    row['n_units_IM_order2'] = int(ti[:, o2].any(1).sum())
    row['n_units_IM_order3'] = int(ti[:, o3].any(1).sum())
    row['n_IM_tags_order2'] = int(ti[:, o2].sum()); row['n_IM_tags_order3'] = int(ti[:, o3].sum())
    row['n_tags_f'] = int(tt[:, :, 0].sum()); row['n_tags_2f'] = int(tt[:, :, 1].sum()); row['n_tags_3f'] = int(tt[:, :, 2].sum())
    P_tag_h = [(res['P_t'][:, :, h] * tt[:, :, h]).sum() for h in range(3)]
    P_tag_im = (res['P_i'] * ti).sum()
    tot = sum(P_tag_h) + P_tag_im
    for h in range(3):
        row[f'powshare_{HN[h]}'] = float(P_tag_h[h] / tot) if tot > 0 else np.nan
    row['powshare_IM'] = float(P_tag_im / tot) if tot > 0 else np.nan
    pairs = []
    for i in range(K):
        for j in range(i + 1, K):
            sel = np.array([o == 2 and fac == (i, j) for (_, o, fac) in lab])
            pairs.append(dict(set=setname, model=model, rep=rep, pair=f'{names[i]} x {names[j]}',
                              n_units_any_order2_IM=int(ti[:, sel].any(1).sum())))
    # single-factor agreement (amplitude at f_k, 2f_k across live units)
    agree = []
    if Ysingle is not None:
        Ps = fftlib.power_spectrum(np.transpose(Ysingle, (0, 2, 1)))  # [K, D, nb]
        P0 = fftlib.power_spectrum(Ysim[0].T)
        for k in range(K):
            for h in range(2):
                b = (h + 1) * f[k]
                a_single = np.sqrt(Ps[k][live, b]); a_sim = np.sqrt(res['P_t'][live, k, h]); a_sim0 = np.sqrt(P0[live, b])
                r_all = float(np.corrcoef(a_single, a_sim)[0, 1]) if a_single.std() > 0 and a_sim.std() > 0 else np.nan
                r_0 = float(np.corrcoef(a_single, a_sim0)[0, 1]) if a_single.std() > 0 and a_sim0.std() > 0 else np.nan
                ratio = float(a_sim0.sum() / a_single.sum()) if a_single.sum() > 0 else np.nan
                agree.append(dict(set=setname, model=model, rep=rep, factor=names[k], harmonic=HN[h],
                                  r_single_vs_sim_mean8=r_all, r_single_vs_sim_seq0=r_0, amp_ratio_sim0_over_single=ratio))
            if h == 0:
                pass
        # scale-free version: per unit, share of f-amplitude^2 on each factor (sim mean vs the 5 single sweeps)
        Ssim = res['P_t'][live, :, 0]; Ssim = Ssim / np.maximum(Ssim.sum(1, keepdims=True), 1e-30)
        Ssg = np.stack([Ps[k][live, f[k]] for k in range(K)], 1); Ssg = Ssg / np.maximum(Ssg.sum(1, keepdims=True), 1e-30)
        for k in range(K):
            a, b_ = Ssg[:, k], Ssim[:, k]
            agree.append(dict(set=setname, model=model, rep=rep, factor=names[k], harmonic='f_share',
                              r_single_vs_sim_mean8=float(np.corrcoef(a, b_)[0, 1]) if a.std() > 0 and b_.std() > 0 else np.nan,
                              r_single_vs_sim_seq0=np.nan, amp_ratio_sim0_over_single=np.nan))
        # tagged-set agreement: single sweep of factor k analysed alone (1 sequence, BH q=0.01, no consistency rule)
        for k in range(K):
            rs = fftlib.analyse(Ysingle[k:k + 1], f, n_shuffle=n_shuffle_for(Ysingle.shape[2]), min_consistent=1, seed=seed + 1 + k)
            for h in range(3):
                a = rs['tag_t'][:, k, h]; b_ = tt[:, k, h]
                agree.append(dict(set=setname, model=model, rep=rep, factor=names[k], harmonic=HN[h] + '_tagset',
                                  n_both=int((a & b_).sum()), n_sim_only=int((b_ & ~a).sum()), n_single_only=int((a & ~b_).sum()),
                                  r_single_vs_sim_mean8=np.nan, r_single_vs_sim_seq0=np.nan, amp_ratio_sim0_over_single=np.nan))
        ag = pd.DataFrame(agree)
        ts = ag[ag.harmonic == 'f_tagset']
        row['tagset_f_both'] = int(ts.n_both.sum()); row['tagset_f_sim_only'] = int(ts.n_sim_only.sum()); row['tagset_f_single_only'] = int(ts.n_single_only.sum())
        rr = ag[ag.harmonic == 'f'].amp_ratio_sim0_over_single
        row['median_amp_ratio_sim0_over_single_f'] = float(np.nanmedian(rr))
        row['mean_r_share_single_vs_sim8'] = float(ag[ag.harmonic == 'f_share'].r_single_vs_sim_mean8.mean())
        row['mean_r_single_vs_sim0_f'] = float(ag[ag.harmonic == 'f'].r_single_vs_sim_seq0.mean())
        row['mean_r_single_vs_sim8_f'] = float(ag[ag.harmonic == 'f'].r_single_vs_sim_mean8.mean())
    row['null_max_snr'] = float(res['null_max'].max())
    return row, long, pairs, agree, res
