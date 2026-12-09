# -*- coding: utf-8 -*-
"""
HS 编码层级分类 —— 单一数据源、统一评测的完整实验
====================================================
所有方案共用同一份数据划分、同一 backbone、同一测试集，
差别只在"训练目标 / 解码方式 / 路由策略"，确保比较可辩护。

数据：/home/aistudio/data/datasets/407189/hs-code-60690/customs_goods_library.xlsx
      60690 条真实报关记录，2659 个十位编码，81 章
"""
import os, sys, json, time, random, math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
import warnings
warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

XLSX = '/home/aistudio/data/datasets/407189/hs-code-60690/customs_goods_library.xlsx'
OUT = '/home/aistudio/work/out'
os.makedirs(OUT, exist_ok=True)
MAXLEN = 80
BATCH = 128
EPOCHS = int(os.environ.get('EPOCHS', 3))
LR = 3e-5
LAM = float(os.environ.get('LAM', 0.2))
T0 = time.time()


def log(*a):
    print('[%6.1fs]' % (time.time() - T0), *a, flush=True)


log('reading', XLSX)
df = pd.read_excel(XLSX, dtype=str)
log('raw shape', df.shape, 'cols', list(df.columns)[:4])

df = df.iloc[:, [1, 2, 3]]
df.columns = ['code', 'name', 'model']
df['code'] = df['code'].fillna('').str.strip()
df = df[df['code'].str.len() == 10]
df = df[df['code'].str.isdigit()]
df['name'] = df['name'].fillna('').str.strip()
df['model'] = df['model'].fillna('').str.strip()
log('valid', len(df))

codes = df['code'].tolist()
texts = [(n + ' ' + m).replace('|', ' ')[:200] for n, m in zip(df['name'], df['model'])]
log('unique codes', len(set(codes)), 'chapters', len(set(c[:2] for c in codes)))

LV = [[c[:2] for c in codes], [c[:4] for c in codes], [c[:6] for c in codes], codes]
maps, invs = [], []
for lv in LV:
    u = sorted(set(lv))
    maps.append({v: i for i, v in enumerate(u)})
    invs.append(u)
NC = [len(u) for u in invs]
log('classes', NC)

Y = np.array([[maps[k][LV[k][i]] for k in range(4)] for i in range(len(codes))], dtype='int64')

ch = np.array(LV[0])
rng = np.random.RandomState(SEED)
tr_idx, te_idx = [], []
for c in sorted(set(ch.tolist())):
    ids = np.where(ch == c)[0]
    rng.shuffle(ids)
    k = max(1, int(len(ids) * 0.2)) if len(ids) >= 2 else 0
    te_idx += ids[:k].tolist(); tr_idx += ids[k:].tolist()
tr_idx, te_idx = np.array(sorted(tr_idx)), np.array(sorted(te_idx))
log('train %d test %d' % (len(tr_idx), len(te_idx)))

CHILD = {}
for k in range(1, 4):
    m = np.zeros((NC[k - 1], NC[k]), dtype='float32')
    for i in range(len(codes)):
        m[maps[k - 1][LV[k - 1][i]], maps[k][LV[k][i]]] = 1.0
    CHILD[k] = m
FREQ = [np.bincount(Y[tr_idx][:, k], minlength=NC[k]).astype('float32') for k in range(4)]


class DS(Dataset):
    def __init__(self, idx): self.idx = idx
    def __len__(self): return len(self.idx)
    def __getitem__(self, i):
        j = self.idx[i]
        return texts[j], Y[j]


tok = AutoTokenizer.from_pretrained('bert-base-chinese')


def collate(b):
    ts = [x[0] for x in b]
    ys = np.stack([x[1] for x in b])
    e = tok(ts, padding=True, truncation=True, max_length=MAXLEN, return_tensors='pt')
    return e['input_ids'], e['attention_mask'], e['token_type_ids'], torch.from_numpy(ys)


g = torch.Generator(); g.manual_seed(SEED)
tr_dl = DataLoader(DS(tr_idx), batch_size=BATCH, shuffle=True, num_workers=2,
                   collate_fn=collate, drop_last=True, generator=g)
te_dl = DataLoader(DS(te_idx), batch_size=256, shuffle=False, num_workers=2, collate_fn=collate)
log('dataloaders', len(tr_dl), len(te_dl))


class HierBERT(nn.Module):
    def __init__(self, drop=0.1):
        super().__init__()
        self.enc = AutoModel.from_pretrained('bert-base-chinese')
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(drop)
        self.heads = nn.ModuleList([nn.Linear(h, NC[k]) for k in range(4)])

    def forward(self, ids, am, tt):
        o = self.enc(input_ids=ids, attention_mask=am, token_type_ids=tt)
        x = self.drop(o.pooler_output)
        return [h(x) for h in self.heads]


def softmax(x):
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


def topn(L, y, n):
    o = np.argsort(-L, axis=1)[:, :n]
    return float(np.mean([y[i] in o[i] for i in range(len(y))]))


@torch.no_grad()
def infer(model):
    model.eval()
    outs = [[] for _ in range(4)]; ys = []
    for ids, am, tt, y in te_dl:
        lg = model(ids.cuda(), am.cuda(), tt.cuda())
        for k in range(4):
            outs[k].append(lg[k].float().cpu().numpy())
        ys.append(y.numpy())
    model.train()
    return [np.concatenate(o) for o in outs], np.concatenate(ys)


def constrained(L, beam=2):
    P = [softmax(l.astype(np.float64)) for l in L]
    n = L[0].shape[0]
    pred = np.zeros(n, dtype='int64')
    for b in range(n):
        cands = [(1.0, ())]
        for k in range(4):
            nxt = []
            for sc, path in cands:
                legal = np.arange(NC[0]) if k == 0 else np.where(CHILD[k][path[-1]] > 0)[0]
                if len(legal) == 0: continue
                p = P[k][b][legal]
                for t in legal[np.argsort(-p)[:beam]]:
                    nxt.append((sc * float(P[k][b][t]), path + (int(t),)))
            nxt.sort(key=lambda z: -z[0]); cands = nxt[:beam]
            if not cands: break
        pred[b] = cands[0][1][-1] if cands and len(cands[0][1]) == 4 else int(np.argmax(L[3][b]))
    return pred


def run(tag, use_cons, epochs=EPOCHS, lr=LR, drop=0.1):
    log('=' * 55); log('RUN', tag, 'cons=%s ep=%d lr=%g' % (use_cons, epochs, lr))
    model = HierBERT(drop).cuda()
    params = list(model.parameters())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    steps = epochs * len(tr_dl)
    warm = max(1, int(steps * 0.1))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) *
        (0.5 * (1 + math.cos(math.pi * max(0.0, s - warm) / max(1, steps - warm)))))
    scaler = torch.amp.GradScaler('cuda')
    lam = LAM if use_cons else 0.0
    best = -1.0; hist = []
    for ep in range(1, epochs + 1):
        t0 = time.time(); tot = 0.0; nb = 0
        for bi, (ids, am, tt, y) in enumerate(tr_dl):
            ids, am, tt, y = ids.cuda(), am.cuda(), tt.cuda(), y.cuda()
            with torch.amp.autocast('cuda', dtype=torch.float16):
                lg = model(ids, am, tt)
                loss = sum(F.cross_entropy(lg[k].float(), y[:, k]) for k in range(4))
                if lam > 0:
                    c = 0.0
                    for k in range(1, 4):
                        pp = F.softmax(lg[k - 1].float(), -1)
                        pc = F.softmax(lg[k].float(), -1)
                        par = pp.gather(1, y[:, k - 1:k]).squeeze(1)
                        chd = pc.gather(1, y[:, k:k + 1]).squeeze(1)
                        c = c + F.relu(chd - par).mean()
                    loss = loss + lam * c
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(); sched.step()
            tot += float(loss); nb += 1
            if bi % 60 == 0:
                log('  ep%d %d/%d loss %.4f' % (ep, bi, len(tr_dl), float(loss)))
        L, yy = infer(model)
        acc = float((L[3].argmax(1) == yy[:, 3]).mean())
        hist.append({'ep': ep, 'loss': round(tot / max(nb, 1), 4), 'acc10': round(acc, 4),
                     'sec': round(time.time() - t0, 1)})
        log('ep%d loss %.4f %.0fs 10wei Top1 %.4f' % (ep, tot / nb, time.time() - t0, acc))
        if acc > best:
            best = acc
            np.savez(os.path.join(OUT, tag + '_logits.npz'), y=yy, **{('l%d' % k): L[k] for k in range(4)})
            torch.save(model.state_dict(), os.path.join(OUT, tag + '.pt'))
    L, yy = infer(model)
    res = {'tag': tag, 'cons': use_cons, 'epochs': epochs, 'lr': lr,
           'level_top1': [round(float((L[k].argmax(1) == yy[:, k]).mean()), 4) for k in range(4)],
           'level_top3': [round(topn(L[k], yy[:, k], 3), 4) for k in range(4)],
           'level_top5': [round(topn(L[k], yy[:, k], 5), 4) for k in range(4)],
           'e2e_argmax': round(float((L[3].argmax(1) == yy[:, 3]).mean()), 4),
           'hist': hist}
    log('RESULT', json.dumps({k: v for k, v in res.items() if k != 'hist'}, ensure_ascii=False))
    return res, L, yy


if __name__ == '__main__':
    MODE = os.environ.get('MODE', 'all')
    R = {'meta': {'n': len(df), 'n_train': int(len(tr_idx)), 'n_test': int(len(te_idx)),
                  'classes': NC, 'maxlen': MAXLEN, 'batch': BATCH,
                  'gpu': torch.cuda.get_device_name(0), 'epochs': EPOCHS}}
    if MODE in ('all', 'base'):
        r1, L1, y1 = run('base', use_cons=False)
        R['base'] = r1
        log('tree decode on base ...')
        r1['e2e_tree'] = round(float((constrained(L1, 2) == y1[:, 3]).mean()), 4)
        log('base e2e_tree %.4f' % r1['e2e_tree'])

    if MODE in ('all', 'cons'):
        r2, L2, y2 = run('cons', use_cons=True)
        R['cons'] = r2
        r2['e2e_tree'] = round(float((constrained(L2, 2) == y2[:, 3]).mean()), 4)
        log('cons e2e_tree %.4f' % r2['e2e_tree'])

        P4 = softmax(L2[3].astype(np.float64))
        s = np.sort(P4, 1); margin = s[:, -1] - s[:, -2]
        ok = (L2[3].argmax(1) == y2[:, 3])
        pred6 = L2[2].argmax(1)
        pf = np.array([FREQ[2][p] if p < len(FREQ[2]) else 0 for p in pred6], dtype='float64')

        def curve(sig):
            o = np.argsort(-sig); cum = np.cumsum(ok[o]); rows = []
            for cov in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                k = max(1, int(len(ok) * cov))
                rows.append({'cov': cov, 'prec': round(float(cum[k - 1] / k), 4)})
            return rows
        R['routing'] = {'margin': curve(margin), 'prefix_freq': curve(pf)}
        R['long_tail'] = []
        for lo, hi in [(0, 1), (2, 5), (6, 20), (21, 100), (101, 10**9)]:
            sel = (pf >= lo) & (pf <= hi)
            if sel.sum():
                R['long_tail'].append({'range': '%d-%d' % (lo, hi), 'n': int(sel.sum()),
                                       'acc': round(float(ok[sel].mean()), 4)})
        log('routing', json.dumps(R['routing'], ensure_ascii=False))
        log('longtail', json.dumps(R['long_tail'], ensure_ascii=False))

    R['meta']['elapsed_sec'] = round(time.time() - T0, 1)
    json.dump(R, open(os.path.join(OUT, 'result.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)

    # 可选：若设置了 GITHUB_TOKEN 且为 git 仓库，自动把结果推回远端
    token = os.environ.get('GITHUB_TOKEN')
    if token:
        try:
            import subprocess
            here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            subprocess.run(['git', '-C', here, 'add', '-A'], check=False)
            subprocess.run(['git', '-C', here, '-c', 'user.name=runner',
                            '-c', 'user.email=runner@local',
                            'commit', '-m', 'results: auto upload'], check=False)
            subprocess.run(['git', '-C', here, 'push',
                            'https://%s@github.com/cfengli007/hs-code-hier.git' % token,
                            'HEAD:main'], check=False)
            log('pushed results to github')
        except Exception as e:
            log('push failed:', e)

    # 便于粘贴的精简输出：只保留关键指标
    slim = {
        'meta': R['meta'],
        'base': {k: v for k, v in R.get('base', {}).items() if k in
                 ('level_top1', 'level_top3', 'level_top5', 'e2e_argmax', 'e2e_tree')},
        'cons': {k: v for k, v in R.get('cons', {}).items() if k in
                 ('level_top1', 'level_top3', 'level_top5', 'e2e_argmax', 'e2e_tree')},
        'routing': R.get('routing'),
        'long_tail': R.get('long_tail'),
    }
    print('\n===== RESULT_BEGIN =====', flush=True)
    print(json.dumps(slim, ensure_ascii=False), flush=True)
    print('===== RESULT_END =====', flush=True)
    log('ALL_DONE')
