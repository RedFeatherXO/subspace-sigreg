
import os, sys, time, math, numpy as np, torch
W = os.environ.get('CS_WORKDIR', '.')
sys.path.insert(0, f'{W}/scripts/fft_valid'); sys.path.insert(0, '..')
import fsets, fftlib
from jepa_subspace.model import Encoder
from jepa_subspace.data import normalize
torch.set_num_threads(2)
C = f'{W}/.cache/fft_valid'
N, R, K = 1024, 8, 5
PLAN = list(fftlib.PLAN)
FREQ = {'geo': PLAN, 'photo': [136, 17, 167, 71, 164], 'orig': [71, 164, 17, 167, 136], 'origraw': [71, 164, 17, 167, 136]}
GR = dict(fsets.GEO_RANGES); GR['scale'] = (0.25, 0.55); GR['aspect_log'] = (math.log(0.5), math.log(2.0))
PR = {"brightness": (-0.05, 0.05), "contrast": (0.6, 1.4), "blur": (0.3, 2.5), "rotation": (-12.0, 12.0), "zoom": (0.7, 1.0)}
OR = {"scale": (0.18, 0.38), "pos_x": (-0.30, 0.30), "pos_y": (-0.30, 0.30), "hue": (0.15, 0.65), "bg": (0.195, 0.255)}
cif = torch.load('../data/cifar10_uint8.pt')
base_idx = np.load(f'{C}/base_idx.npy')
BASES = list(cif[2][base_idx].float() / 255.0)

def renderer(setname, r):
    """renderer for nuisance setting r"""
    if setname == 'geo':
        return lambda u: fsets.render_geo(u, r % 2, r % 8, ranges=GR)
    if setname == 'photo':
        return lambda u: fsets.render_photo(u, BASES[r % 8], PR)
    if setname == 'orig':
        return lambda u: fsets.render_orig(u, r % 3, OR)
    if setname == 'origraw':
        return lambda u: fsets.render_orig(u, r % 3, None)

def spec(setname):
    """phases for R simultaneous sequences and K single sweeps (deterministic per set)."""
    g = np.random.default_rng({'geo': 11, 'photo': 22, 'orig': 33, 'origraw': 33}[setname])
    ph = g.uniform(0, 2 * np.pi, (R, K)); ph1 = g.uniform(0, 2 * np.pi, K)
    return ph, ph1

def sequences(setname, singles=True):
    """yield (tag, images [N,3,32,32]) for all sequences of a set"""
    f = FREQ[setname]; ph, ph1 = spec(setname)
    for r in range(R):
        u = torch.tensor(fftlib.sweep_values(f, ph[r], N), dtype=torch.float32)
        yield ('sim', r), renderer(setname, r)(u)
    if singles:
        for k in range(K):
            u = np.full((N, K), 0.5)
            u[:, k] = fftlib.sweep_values([f[k]], [ph1[k]], N)[:, 0]
            yield ('single', k), renderer(setname, 0)(torch.tensor(u, dtype=torch.float32))

def load_model(name):
    torch.manual_seed(0)
    m = Encoder(dict(img_size=32, patch=4, dim=192, depth=6, heads=3), 512, 256, 0)
    if name != 'untrained':
        ck = torch.load(f'../experiments_lauf22/results_v22/{name}/ckpt_5600.pt', map_location='cpu', weights_only=False)
        m.load_state_dict(ck['model'] if 'model' in ck else ck)
    return m.eval()

@torch.no_grad()
def embed(m, x, bs=256):
    hs, zs = [], []
    for i in range(0, len(x), bs):
        h, z = m(normalize(x[i:i + bs]))
        hs.append(h); zs.append(z)
    return torch.cat(hs).numpy().astype(np.float32), torch.cat(zs).numpy().astype(np.float32)

if __name__ == '__main__':
    MODELS = sys.argv[1].split(',')
    SETS = sys.argv[2].split(',')
    for setname in SETS:
        for mname in MODELS:
            out = f'{C}/emb_{setname}_{mname}.npz'
            if os.path.exists(out):
                print('skip', out, flush=True); continue
            t0 = time.time(); m = load_model(mname)
            H = {}; Z = {}
            for tag, x in sequences(setname, singles=(setname != 'origraw')):
                H[tag], Z[tag] = embed(m, x)
            sim_h = np.stack([H[('sim', r)] for r in range(R)]); sim_z = np.stack([Z[('sim', r)] for r in range(R)])
            d = dict(sim_h=sim_h, sim_z=sim_z)
            if setname != 'origraw':
                d['single_h'] = np.stack([H[('single', k)] for k in range(K)]); d['single_z'] = np.stack([Z[('single', k)] for k in range(K)])
            np.savez(out + '.tmp.npz', **d); os.replace(out + '.tmp.npz', out)
            print(setname, mname, 'done', round(time.time() - t0, 1), 's', flush=True)
