# -*- coding: utf-8 -*-
"""
HS 编码层级分类 —— PaddlePaddle 版本
====================================================
环境限制：飞桨 AI Studio 仅允许 PaddlePaddle，不能使用 PyTorch。

所有方案共用同一数据划分、同一 backbone（ERNIE/BERT 中文预训练）、同一测试集，
差异只来自训练目标与解码方式，确保比较可辩护。

数据：/home/aistudio/data/datasets/407189/hs-code-60690/customs_goods_library.xlsx
用法：
    MODE=base EPOCHS=1 python src/train_paddle.py     # 单轮冒烟
    python src/train_paddle.py                        # 完整实验
"""
import os, sys, json, time, random, math
import numpy as np
import paddle
import paddle.nn as nn
import paddle.nn.functional as F
from paddle.io import Dataset, DataLoader

import warnings
warnings.filterwarnings('ignore')

SEED = 42
random.seed(SEED); np.random.seed(SEED); paddle.seed(SEED)

XLSX = '/home/aistudio/data/datasets/407189/hs-code-60690/customs_goods_library.xlsx'
OUT = '/home/aistudio/work/out'
os.makedirs(OUT, exist_ok=True)

MAXLEN = 80
BATCH = 128
EPOCHS = int(os.environ.get('EPOCHS', 3))
LR = float(os.environ.get('LR', 3e-5))
LAM = float(os.environ.get('LAM', 0.2))
MODEL = os.environ.get('BACKBONE', 'ernie-1.0')
T0 = time.time()


def log(*a):
    print('[%6.1fs]' % (time.time() - T0), *a, flush=True)


log('paddle', paddle.__version__)
log('compiled_with_cuda', paddle.device.is_compiled_with_cuda())
if paddle.device.is_compiled_with_cuda():
    log('device', paddle.device.get_device(),
        'count', paddle.device.cuda.device_count(),
        'name', paddle.device.cuda.get_device_name(0))

# ---------------- 数据 ----------------
log('reading xlsx')
import pandas as pd                                    # noqa: E402
df = pd.read_excel(XLSX, dtype=str)
df = df.iloc[:, [1, 2, 3]]
df.columns = ['code', 'name', 'model']
for c in df.columns:
    df[c] = df[c].fillna('').astype(str).str.strip()
df = df[df['code'].str.len() == 10]
df = df[df['code'].str.isdigit()]
log('valid rows', len(df))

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
log('classes per level', NC)

Y = np.array([[maps[k][LV[k][i]] for k in range(4)] for i in range(len(codes))], dtype='int64')

# 按章分层划分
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

# 税则树掩码
CHILD = {}
for k in range(1, 4):
    m = np.zeros((NC[k - 1], NC[k]), dtype='float32')
    for i in range(len(codes)):
        m[maps[k - 1][LV[k - 1][i]], maps[k][LV[k][i]]] = 1.0
    CHILD[k] = m
# 训练集类别频次（尾部路由信号）
FREQ = [np.bincount(Y[tr_idx][:, k], minlength=NC[k]).astype('float32') for k in range(4)]


class HSData(Dataset):
    def __init__(self, idx):
        self.idx = np.asarray(idx)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        j = int(self.idx[i])
        return texts[j], Y[j]


# ---------------- 分词器 ----------------
from paddlenlp.transformers import AutoTokenizer, AutoModel   # noqa: E402

log('loading tokenizer', MODEL)
tok = AutoTokenizer.from_pretrained(MODEL)
log('tokenizer ok')


def make_collate(tokenizer):
    def _f(batch):
        ts = [b[0] for b in batch]
        ys = np.stack([b[1] for b in batch]).astype('int64')
        enc = tokenizer(ts, max_seq_len=MAXLEN, padding='max_length', truncation=True)
        ids = paddle.to_tensor(np.array(enc['input_ids'], dtype='int64'))
        tids = paddle.to_tensor(np.array(enc['token_type_ids'], dtype='int64'))
        return ids, tids, paddle.to_tensor(ys)
    return _f


collate = make_collate(tok)
tr_dl = DataLoader(HSData(tr_idx), batch_size=BATCH, shuffle=True,
                   num_workers=2, collate_fn=collate, drop_last=True)
te_dl = DataLoader(HSData(te_idx), batch_size=256, shuffle=False,
                   num_workers=2, collate_fn=collate)
log('dataloaders', len(tr_dl), len(te_dl))


class HierNet(nn.Layer):
    def __init__(self):
        super().__init__()
        self.enc = AutoModel.from_pretrained(MODEL)
        h = self.enc.config['hidden_size']
        self.drop = nn.Dropout(0.1)
        self.heads = nn.LayerList([nn.Linear(h, NC[k]) for k in range(4)])

    def forward(self, ids, tids):
        out = self.enc(ids, token_type_ids=tids)
        pooled = out[1] if isinstance(out, (tuple, list)) else out
        x = self.drop(pooled)
        return [h(x) for h in self.heads]


def softmax_np(x):
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


def topn_acc(L, y, n):
    o = np.argsort(-L, axis=1)[:, :n]
    return float(np.mean([y[i] in o[i] for i in range(len(y))]))


@paddle.no_grad()
def infer(model):
    model.eval()
    outs = [[] for _ in range(4)]
    ys = []
    for ids, tids, y in te_dl:
        lg = model(ids, tids)
        for k in range(4):
            outs[k].append(lg[k].numpy())
        ys.append(y.numpy())
    model.train()
    return [np.concatenate(o) for o in outs], np.concatenate(ys)


def constrained_decode(L, beam=2):
    """税则树约束解码：第 k 层只在该前缀的合法子空间内归一化"""
    P = [softmax_np(l.astype(np.float64)) for l in L]
    n = L[0].shape[0]
    pred = np.zeros(n, dtype='int64')
    for b in range(n):
        cands = [(1.0, ())]
        for k in range(4):
            nxt = []
            for sc, path in cands:
                legal = np.arange(NC[0]) if k == 0 else np.where(CHILD[k][path[-1]] > 0)[0]
                if len(legal) == 0:
                    continue
                p = P[k][b][legal]
                for t in legal[np.argsort(-p)[:beam]]:
                    nxt.append((sc * float(P[k][b][t]), path + (int(t),)))
            nxt.sort(key=lambda z: -z[0])
            cands = nxt[:beam]
            if not cands:
                break
        pred[b] = cands[0][1][-1] if (cands and len(cands[0][1]) == 4) else int(np.argmax(L[3][b]))
    return pred


def train_one(tag, use_cons, epochs=EPOCHS, lr=LR):
    log('=' * 55)
    log('TRAIN %s cons=%s epochs=%d lr=%g' % (tag, use_cons, epochs, lr))
    model = HierNet()
    if paddle.device.is_compiled_with_cuda():
        model = paddle.to_device(model)

    decay = paddle.optimizer.lr.CosineAnnealingDecay(learning_rate=lr, T_max=epochs * len(tr_dl))
    opt = paddle.optimizer.AdamW(learning_rate=decay, parameters=model.parameters(),
                                 weight_decay=0.01)
    lam = LAM if use_cons else 0.0
    best = -1.0
    hist = []

    for ep in range(1, epochs + 1):
        t0 = time.time()
        tot, nb = 0.0, 0
        for bi, (ids, tids, y) in enumerate(tr_dl):
            lg = model(ids, tids)
            loss = sum(F.cross_entropy(lg[k], y[:, k]) for k in range(4))
            if lam > 0:
                c = 0.0
                for k in range(1, 4):
                    pp = F.softmax(lg[k - 1], axis=-1)
                    pc = F.softmax(lg[k], axis=-1)
                    par = paddle.gather(pp, y[:, k - 1], axis=1).reshape([-1])
                    chd = paddle.gather(pc, y[:, k], axis=1).reshape([-1])
                    c = c + F.relu(chd - par).mean()
                loss = loss + lam * c
            loss.backward()
            opt.step()
            opt.clear_grad()
            tot += float(loss)
            nb += 1
            if bi % 60 == 0:
                log('  ep%d %d/%d loss %.4f' % (ep, bi, len(tr_dl), float(loss)))
        L, yy = infer(model)
        acc = float((L[3].argmax(1) == yy[:, 3]).mean())
        hist.append({'ep': ep, 'loss': round(tot / max(nb, 1), 4),
                     'acc10': round(acc, 4), 'sec': round(time.time() - t0, 1)})
        log('ep%d loss %.4f %.0fs 10wei Top1 %.4f' % (ep, tot / nb, time.time() - t0, acc))
        if acc > best:
            best = acc
            np.savez(os.path.join(OUT, tag + '_logits.npz'), y=yy,
                     **{('l%d' % k): L[k] for k in range(4)})
            paddle.save(model.state_dict(), os.path.join(OUT, tag + '.pdparams'))
    L, yy = infer(model)
    res = {
        'tag': tag, 'cons': use_cons, 'epochs': epochs, 'lr': lr,
        'level_top1': [round(float((L[k].argmax(1) == yy[:, k]).mean()), 4) for k in range(4)],
        'level_top3': [round(topn_acc(L[k], yy[:, k], 3), 4) for k in range(4)],
        'level_top5': [round(topn_acc(L[k], yy[:, k], 5), 4) for k in range(4)],
        'e2e_argmax': round(float((L[3].argmax(1) == yy[:, 3]).mean()), 4),
        'hist': hist,
    }
    log('RESULT', json.dumps({k: v for k, v in res.items() if k != 'hist'}, ensure_ascii=False))
    return res, L, yy


def main():
    MODE = os.environ.get('MODE', 'all')
    R = {'meta': {
        'n': int(len(df)), 'n_train': int(len(tr_idx)), 'n_test': int(len(te_idx)),
        'classes': NC, 'maxlen': MAXLEN, 'batch': BATCH, 'epochs': EPOCHS,
        'backbone': MODEL, 'paddle': paddle.__version__,
        'gpu': paddle.device.cuda.get_device_name(0) if paddle.device.is_compiled_with_cuda() else 'cpu',
    }}

    if MODE in ('all', 'base'):
        r1, L1, y1 = train_one('base', use_cons=False)
        R['base'] = r1
        log('tree decode on base ...')
        t0 = time.time()
        r1['e2e_tree'] = round(float((constrained_decode(L1, 2) == y1[:, 3]).mean()), 4)
        r1['tree_sec'] = round(time.time() - t0, 1)
        log('base e2e_tree %.4f (%.0fs)' % (r1['e2e_tree'], r1['tree_sec']))

    if MODE in ('all', 'cons'):
        r2, L2, y2 = train_one('cons', use_cons=True)
        R['cons'] = r2
        log('tree decode on cons ...')
        r2['e2e_tree'] = round(float((constrained_decode(L2, 2) == y2[:, 3]).mean()), 4)
        log('cons e2e_tree %.4f' % r2['e2e_tree'])

        # 尾部路由分析
        P4 = softmax_np(L2[3].astype(np.float64))
        s = np.sort(P4, 1)
        margin = s[:, -1] - s[:, -2]
        ok = (L2[3].argmax(1) == y2[:, 3])
        pred6 = L2[2].argmax(1)
        pf = np.array([FREQ[2][p] if p < len(FREQ[2]) else 0 for p in pred6], dtype='float64')

        def curve(sig):
            o = np.argsort(-sig)
            cum = np.cumsum(ok[o])
            rows = []
            for cov in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
                k = max(1, int(len(ok) * cov))
                rows.append({'cov': cov, 'prec': round(float(cum[k - 1] / k), 4)})
            return rows

        R['routing'] = {'margin': curve(margin), 'prefix_freq': curve(pf),
                        'fused': curve((margin - margin.mean()) / (margin.std() + 1e-9) +
                                       (pf - pf.mean()) / (pf.std() + 1e-9))}
        R['long_tail'] = []
        for lo, hi in [(0, 1), (2, 5), (6, 20), (21, 100), (101, 10 ** 9)]:
            sel = (pf >= lo) & (pf <= hi)
            if sel.sum():
                R['long_tail'].append({'range': '%d-%d' % (lo, hi),
                                       'n': int(sel.sum()),
                                       'acc': round(float(ok[sel].mean()), 4)})
        log('routing', json.dumps(R['routing'], ensure_ascii=False))
        log('longtail', json.dumps(R['long_tail'], ensure_ascii=False))

    R['meta']['elapsed_sec'] = round(time.time() - T0, 1)
    with open(os.path.join(OUT, 'result.json'), 'w', encoding='utf-8') as f:
        json.dump(R, f, ensure_ascii=False, indent=2)

    slim = {
        'meta': R['meta'],
        'base': {k: v for k, v in R.get('base', {}).items()
                 if k in ('level_top1', 'level_top3', 'level_top5', 'e2e_argmax', 'e2e_tree')},
        'cons': {k: v for k, v in R.get('cons', {}).items()
                 if k in ('level_top1', 'level_top3', 'level_top5', 'e2e_argmax', 'e2e_tree')},
        'routing': R.get('routing'),
        'long_tail': R.get('long_tail'),
    }
    print('\n===== RESULT_BEGIN =====', flush=True)
    print(json.dumps(slim, ensure_ascii=False), flush=True)
    print('===== RESULT_END =====', flush=True)
    log('ALL_DONE')


if __name__ == '__main__':
    main()
