
import os, sys, time, pickle, numpy as np, pandas as pd
W = os.environ.get('CS_WORKDIR', '.')
sys.path.insert(0, f'{W}/scripts/fft_valid')
import analysis as A
C = f'{W}/.cache/fft_valid'
MODELS = ['untrained', 'baseline_s0', 'baseline_s1', 'split_uniform_s0', 'split_uniform_s1']
def run(setname, model):
    out = f'{C}/res_{setname}_{model}.pkl'
    if os.path.exists(out):
        return pickle.load(open(out, 'rb'))
    t0 = time.time(); results = []
    if model == 'pixels':
        Ys, Y1 = A.pixels(setname)
        results.append(A.summarise(setname, 'pixels', 'pix', Ys, Y1))
    else:
        d = np.load(f'{C}/emb_{setname}_{model}.npz')
        for rep in ['h', 'z']:
            results.append(A.summarise(setname, model, rep, d[f'sim_{rep}'], d[f'single_{rep}'] if f'single_{rep}' in d else None))
    slim = [(row, long, pairs, agree, {k: v for k, v in res.items() if k in ('tag_t', 'tag_i', 'P_t', 'P_i', 'snr_t', 'cnt_t', 'cnt_i', 'im_labels', 'im_bins', 'live')}) for row, long, pairs, agree, res in results]
    pickle.dump(slim, open(out + '.tmp', 'wb')); os.replace(out + '.tmp', out)
    print(setname, model, 'analysed', round(time.time() - t0, 1), flush=True)
    return slim
if __name__ == '__main__':
    for s in sys.argv[2].split(','):
        for m in sys.argv[1].split(','):
            run(s, m)
