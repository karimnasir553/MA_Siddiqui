"""Three-method XAI comparison on the robo_fleet dataset (4 robots, 4 injected faults).

Unlike the pilot, ground truth here is DECLARED by the experimenter in
metadata.json -> fault_localization_domains, not inferred from the data.
"""
import sys, json, pathlib, warnings, time
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
warnings.filterwarnings('ignore')

import numpy as np
import torch
from collections import Counter
from math import comb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, average_precision_score
from src.models.lstm_classifier import LSTMTrainer

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'FLMemGraph-main' / 'data' / 'robo_fleet'
OUT  = ROOT / 'results' / 'robo_fleet'
OUT.mkdir(parents=True, exist_ok=True)

meta  = json.loads((DATA / 'metadata.json').read_text())
feats = meta['feature_columns']
X_all = np.load(DATA / 'data.npy').astype(np.float32)
y_all = np.load(DATA / 'targets.npy').astype(np.int64)
NAMES = [meta['class_names'][str(i)] for i in range(meta['num_classes'])]
N_CLASSES, WINDOW, N_FEAT = meta['num_classes'], X_all.shape[1], X_all.shape[2]

# Declared ground truth, mapped from label index -> domain key
DOMAIN_KEY = {1: 'caster_wheel_jam', 2: 'right_side_added_load_2.5kg',
              3: 'right_drive_wheel_cable', 4: 'thumbtack_fault'}
domains = meta['fault_localization_domains']['domains']
GT = {c: [f for f in domains[k] if f in feats] for c, k in DOMAIN_KEY.items()}

print(f'Data {X_all.shape} | {N_CLASSES} classes | {N_FEAT} features')
for c in range(N_CLASSES):
    extra = f'  GT: {len(GT[c])} sensors' if c in GT else ''
    print(f'  {c} {NAMES[c]:<22s} n={int((y_all==c).sum()):>5d}{extra}')

# ── Train ────────────────────────────────────────────────────────────────────
Xtr, Xte, ytr, yte = train_test_split(X_all, y_all, test_size=0.2,
                                      random_state=42, stratify=y_all)
cnt = Counter(ytr.tolist()); tot = sum(cnt.values())
w = torch.tensor([tot/(N_CLASSES*cnt[c]) for c in range(N_CLASSES)], dtype=torch.float32)
print(f'\nTrain {Xtr.shape}  Test {Xte.shape}')

torch.manual_seed(42)
lstm = LSTMTrainer(input_size=N_FEAT, hidden_size=128, num_layers=2,
                   num_classes=N_CLASSES, dropout=0.3, lr=1e-3,
                   epochs=40, batch_size=128, class_weights=w)
t0 = time.time(); lstm.fit(Xtr, ytr); print(f'trained in {time.time()-t0:.0f}s')

proba = lstm.predict_proba(Xte); ypred = proba.argmax(1)
print('\n=== TABLE I — DETECTION ===')
print(classification_report(yte, ypred, target_names=NAMES, zero_division=0, digits=3))
print(f'{"Class":<22s}{"AUROC":>8s}{"AUPRC":>8s}')
det = []
for c in range(N_CLASSES):
    b = (yte == c).astype(int)
    au, ap = roc_auc_score(b, proba[:, c]), average_precision_score(b, proba[:, c])
    det.append((NAMES[c], au, ap)); print(f'{NAMES[c]:<22s}{au:>8.3f}{ap:>8.3f}')
print(f'{"MACRO":<22s}{np.mean([d[1] for d in det]):>8.3f}{np.mean([d[2] for d in det]):>8.3f}')
print(f'accuracy {(ypred==yte).mean():.3f}')

torch.save(lstm.model.state_dict(), OUT / 'lstm_weights.pth')
np.save(OUT / 'X_test.npy', Xte); np.save(OUT / 'y_test.npy', yte)
np.save(OUT / 'feature_cols.npy', np.array(feats))

# ── Explain set ──────────────────────────────────────────────────────────────
N_EX = 10
rng = np.random.default_rng(0)
ex_idx = {c: rng.choice(np.where(yte == c)[0], N_EX, replace=False) for c in range(N_CLASSES)}
baseline_row = np.tile(Xtr.mean(axis=(0, 1)), (WINDOW, 1)).astype(np.float32)

# ── WinIT ────────────────────────────────────────────────────────────────────
def winit_feat(x, cls, timesteps):
    """Leave-one-feature-in at the given timesteps -> (F,) importance."""
    acc = np.zeros(N_FEAT)
    for t in timesteps:
        ref = x.copy(); ref[t:] = baseline_row[t:]
        p_ref = lstm.predict_proba(ref[None])[0, cls]
        batch = np.repeat(ref[None], N_FEAT, axis=0)
        for f in range(N_FEAT):
            batch[f, t, f] = x[t, f]
        acc += np.abs(lstm.predict_proba(batch)[:, cls] - p_ref)
    return acc / len(timesteps)

print('\nWinIT ...', end='', flush=True); t0 = time.time()
winit_f, winit_t = {}, {}
for c in range(N_CLASSES):
    temporal = np.zeros(WINDOW); per_sample_top = []
    for i in ex_idx[c]:
        x = Xte[i]
        p0 = lstm.predict_proba(x[None])[0, c]
        masked = np.stack([np.concatenate([x[:t], baseline_row[t:]]) for t in range(WINDOW)])
        raw = p0 - lstm.predict_proba(masked)[:, c]
        imp = raw - np.append(raw[1:], 0.0)          # finite difference
        temporal += np.abs(imp)
        per_sample_top.append(np.argsort(np.abs(imp))[-3:])
    winit_t[c] = temporal / N_EX
    top_t = np.argsort(winit_t[c])[-3:]
    winit_f[c] = np.mean([winit_feat(Xte[i], c, top_t) for i in ex_idx[c]], axis=0)
print(f' {time.time()-t0:.0f}s')

# ── TimeSHAP ─────────────────────────────────────────────────────────────────
import timeshap.explainer as tsx
print('TimeSHAP ...', end='', flush=True); t0 = time.time()
bl = Xtr.mean(axis=0, keepdims=True).astype(np.float32)

def mk(cls):
    def f(a):
        a = np.asarray(a, dtype=np.float32)
        if a.ndim == 2: a = a[None]
        return lstm.predict_proba(a)[:, cls].reshape(-1, 1)
    return f

ts_f = {}
for c in range(N_CLASSES):
    acc, ok = np.zeros(N_FEAT), 0
    fm = mk(c)
    for i in ex_idx[c]:
        try:
            _, pr = tsx.local_pruning(fm, Xte[i:i+1], {'tol': 0.025}, bl, 0, 'entity')
            fe = tsx.local_feat(fm, Xte[i:i+1], {'rs': 42, 'nsamples': 100}, 0, 'entity', bl, int(pr))
            sc = [x for x in fe.columns if 'shap' in x.lower()][0]
            nc = [x for x in fe.columns if 'feat' in x.lower()][0]
            for _, r in fe.iterrows():
                lab = str(r[nc])
                if 'pruned' in lab.lower(): continue
                j = feats.index(lab) if lab in feats else (
                    int(''.join(ch for ch in lab if ch.isdigit()) or -1))
                if 0 <= j < N_FEAT: acc[j] += abs(float(r[sc]))
            ok += 1
        except Exception:
            pass
    ts_f[c] = acc / max(ok, 1)
print(f' {time.time()-t0:.0f}s')

# ── KernelSHAP ───────────────────────────────────────────────────────────────
import shap
print('KernelSHAP ...', end='', flush=True); t0 = time.time()
bg = np.concatenate([Xtr[np.where(ytr == c)[0][:8]] for c in range(N_CLASSES)]).reshape(-1, WINDOW*N_FEAT)
xe = np.concatenate([Xte[ex_idx[c][:6]] for c in range(N_CLASSES)]).reshape(-1, WINDOW*N_FEAT)
ke = shap.KernelExplainer(lambda a: lstm.predict_flat(a, WINDOW, N_FEAT), bg, link='identity')
sv = np.array(ke.shap_values(xe, nsamples=60, l1_reg=0, silent=True))
if sv.shape[-1] == N_CLASSES: sv = sv.transpose(2, 0, 1)
sv4 = sv.reshape(N_CLASSES, len(xe), WINDOW, N_FEAT)
ks_f = {c: np.abs(sv4[c]).mean(axis=(0, 1)) for c in range(N_CLASSES)}
print(f' {time.time()-t0:.0f}s')

# ── Score ────────────────────────────────────────────────────────────────────
METHODS = {'KernelSHAP': ks_f, 'TimeSHAP': ts_f, 'WinIT': winit_f}
for name, D in METHODS.items():
    for c in range(N_CLASSES):
        np.save(OUT / f'{name.lower()}_feat_cls{c}.npy', D[c])
for c in range(N_CLASSES):
    np.save(OUT / f'winit_temporal_cls{c}.npy', winit_t[c])

topk = lambda v, k: [feats[i] for i in np.argsort(v)[-k:][::-1]]
def rnd(n, g, k): return 0.0 if g == 0 or k > n else 1 - (comb(n-g, k)/comb(n, k) if n-g >= k else 0.0)

KS_ = [1, 3, 5]
print('\n=== TABLE II — LOCALIZATION (declared ground truth) ===')
print(f'{"Fault":<22s}{"Method":<12s}' + ''.join(f'{"T"+str(k):>6s}' for k in KS_)
      + f'{"P@5":>7s}   top-1')
summary = {m: {'hit': [], 'p5': []} for m in METHODS}
for c in [1, 2, 3, 4]:
    gt = set(GT[c])
    for m, D in METHODS.items():
        hits = [int(len(set(topk(D[c], k)) & gt) > 0) for k in KS_]
        p5 = len(set(topk(D[c], 5)) & gt) / 5
        summary[m]['hit'].append(hits[0]); summary[m]['p5'].append(p5)
        print(f'{NAMES[c]:<22s}{m:<12s}' + ''.join(f'{h:>6d}' for h in hits)
              + f'{p5:>7.2f}   {topk(D[c],1)[0]}')
    r = [rnd(N_FEAT, len(gt), k) for k in KS_]
    print(f'{NAMES[c]:<22s}{"Random":<12s}' + ''.join(f'{v:>6.2f}' for v in r)
          + f'{len(gt)/N_FEAT:>7.2f}   —')
    print()

print('=== SUMMARY (mean over 4 faults) ===')
print(f'{"Method":<14s}{"Top-1":>8s}{"P@5":>8s}')
for m in METHODS:
    print(f'{m:<14s}{np.mean(summary[m]["hit"]):>8.2f}{np.mean(summary[m]["p5"]):>8.2f}')
print(f'{"Random":<14s}{np.mean([rnd(N_FEAT,len(GT[c]),1) for c in [1,2,3,4]]):>8.2f}'
      f'{np.mean([len(GT[c])/N_FEAT for c in [1,2,3,4]]):>8.2f}')
print(f'\nSaved to {OUT}')
