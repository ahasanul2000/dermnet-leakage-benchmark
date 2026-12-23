"""DermHiera experiment runner (single file, so it can be pushed as one Kaggle script).

Stages
  prepare : clean the Kaggle DermNet files, build grouped folds, cache 256x256 uint8 images
            -> /kaggle/working/{folds.csv, cache.npy, audit.json}        (CPU kernel)
  jobs    : run a list of training jobs, one worker per GPU, dynamically load-balanced
            each job -> result_<tag>.json, oof_<tag>.csv [, weights_<tag>.pt]

The launcher (tools/launch.py) replaces the CONFIG line below with a JSON config.
"""
import glob, json, math, os, queue, subprocess, sys, threading, time

import numpy as np
import pandas as pd

CONFIG = None  # @@CONFIG@@

SEED = 42
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
IS_KAGGLE = os.path.isdir('/kaggle/working')


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def workdir():
    d = '/kaggle/working' if IS_KAGGLE else os.path.abspath('out_local')
    os.makedirs(d, exist_ok=True)
    return d


def find_one(pattern, what):
    hits = sorted(glob.glob(pattern, recursive=True))
    if not hits:
        os.system('find /kaggle/input -maxdepth 4 | head -60')
        raise SystemExit(f'not found: {what} ({pattern})')
    return hits[0]


# =============================================================================== prepare
def prepare(cfg):
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    from sklearn.model_selection import StratifiedGroupKFold

    out = workdir()
    inp = cfg.get('input_root', '/kaggle/input')
    csv = find_one(f'{inp}/**/dermnet_images.csv', 'companion csv')
    root = os.path.dirname(os.path.dirname(find_one(f'{inp}/**/train/Acne and Rosacea Photos', 'dermnet root')))
    log('dermnet root:', root, '| companion csv:', csv)
    m = pd.read_csv(csv)
    audit = {'files_listed': len(m), 'pictures_listed': int(m.picture_id.nunique())}
    if cfg.get('limit_per_class'):  # local smoke test only
        m = m[m.picture_folders == 1].groupby('cls', group_keys=False).apply(lambda g: g.head(cfg['limit_per_class']))

    leaky = cfg.get('leaky', False)  # keep every file, as most published DermNet work does (leakage study)
    audit['leaky_protocol'] = leaky
    if not leaky:
        multi = m.picture_folders > 1                       # one picture filed under several labels
        audit['dropped_multi_folder_files'] = int(multi.sum())
        m = m[~multi].sort_values(['md5', 'split', 'file'], ascending=[True, False, True])
        dup = m.duplicated('md5', keep='first')             # byte-identical copies: keep one
        audit['dropped_exact_duplicates'] = int(dup.sum())
        m = m[~dup].copy()
    else:
        m = m.copy()
    m['path'] = [os.path.join(root, f) for f in m.file]
    ok = m.path.map(os.path.exists)
    audit['missing_on_disk'] = int((~ok).sum())
    m = m[ok].sort_values('file').reset_index(drop=True)  # deterministic order

    S = cfg.get('cache', 256)
    cache = np.zeros((len(m), S, S, 3), dtype=np.uint8)
    bad = []

    def load(i):
        try:
            with Image.open(m.path[i]) as im:
                cache[i] = np.asarray(im.convert('RGB').resize((S, S), Image.BICUBIC))
        except Exception as e:
            bad.append((m.file[i], repr(e)))

    t = time.time()
    with ThreadPoolExecutor(max(4, os.cpu_count() or 4)) as ex:
        list(ex.map(load, range(len(m))))
    log(f'decoded {len(m)} images in {time.time() - t:.0f}s, corrupt: {len(bad)}')
    audit['corrupt_files'] = bad
    if bad:
        keep = ~m.file.isin([b[0] for b in bad]).values
        cache, m = cache[keep], m[keep].reset_index(drop=True)

    classes = sorted(m.cls.unique())
    m['label'] = m.cls.map({c: i for i, c in enumerate(classes)})
    m['row'] = np.arange(len(m))  # row in cache.npy

    # groups = companion picture_id, merged with the verified links of our own duplicate search
    parent = {p: p for p in m.picture_id.unique()}

    def find(p):
        while parent[p] != p:
            parent[p] = parent[parent[p]]; p = parent[p]
        return p
    links = glob.glob(f'{inp}/**/dedup_pairs.csv', recursive=True)
    audit['extra_links_file'] = links[0] if links else None
    n_new = 0
    if links:
        L = pd.read_csv(links[0])
        L = L[L.linked & ~L.same_picture_id]
        pid_of = dict(zip(m.file, m.picture_id))
        for fa, fb in zip(L.file_a, L.file_b):
            if fa in pid_of and fb in pid_of:
                ra, rb = find(pid_of[fa]), find(pid_of[fb])
                if ra != rb:
                    parent[ra] = rb; n_new += 1
    m['group_id'] = [find(p) for p in m.picture_id]
    audit['extra_links_merged'] = n_new
    audit['groups'] = int(m.group_id.nunique())
    log(f'groups: {m.picture_id.nunique()} pictures -> {m.group_id.nunique()} groups after {n_new} extra links')

    if leaky:
        return prepare_leaky_splits(m, cache, audit, out)
    # Folds: the original assignment by picture_id (used for LR tuning) is kept, and only groups that the
    # extra links joined across folds are moved, whole, to the fold holding most of their files.
    # This keeps the tuning split intact (tuning never saw the fold-0 test files) and removes the leak.
    sgk = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    m['fold'] = -1
    for k, (_, te) in enumerate(sgk.split(m, m.label, m.picture_id)):
        m.loc[te, 'fold'] = k
    moved = 0
    for g, idx in m.groupby('group_id').groups.items():
        f = m.fold[idx]
        if f.nunique() > 1:
            target = int(f.value_counts().sort_index().idxmax())
            moved += int((f != target).sum()); m.loc[idx, 'fold'] = target
    audit['files_moved_to_join_groups'] = moved
    log(f'{moved} files moved so that every group sits in one fold')
    for k in range(5):
        tr = m.index[m.fold != k]
        inner = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED + k)
        _, va = next(inner.split(tr, m.label[tr], m.group_id[tr]))
        m[f'inner_val_{k}'] = False
        m.loc[tr[va], f'inner_val_{k}'] = True
        assert not (set(m.group_id[m.fold == k]) & set(m.group_id[m.fold != k])), f'leak fold {k}'
        assert not (set(m.group_id[tr[va]]) & set(m.group_id[tr.difference(tr[va])])), f'inner leak {k}'

    audit.update({
        'files_used': len(m), 'pictures_used': int(m.picture_id.nunique()), 'classes': classes,
        'per_class': m.cls.value_counts().sort_index().to_dict(),
        'imbalance_ratio_max_min': float(m.cls.value_counts().max() / m.cls.value_counts().min()),
        'fold_sizes': m.fold.value_counts().sort_index().to_dict(), 'cache_size': S,
    })
    cols = ['row', 'file', 'split', 'cls', 'label', 'name_stem', 'picture_id', 'group_id', 'fold'] + [f'inner_val_{k}' for k in range(5)]
    m[cols].to_csv(os.path.join(out, 'folds.csv'), index=False)
    np.save(os.path.join(out, 'cache.npy'), cache)
    with open(os.path.join(out, 'audit.json'), 'w') as f:
        json.dump(audit, f, indent=1, default=str)
    log('audit:', json.dumps({k: v for k, v in audit.items() if k not in ('per_class', 'classes', 'corrupt_files')}, default=str))


def prepare_leaky_splits(m, cache, audit, out):
    """Splits used in most published DermNet work, for the leakage study (never for model selection):
      split 'official': Kaggle train/ vs test/ folders (fold 0 = test); inner-val = random 10% of train files
      split 'random'  : file-level StratifiedKFold(5) ignoring duplicates; inner-val = random 10% of train files
    'test_leaked' marks official-test files whose group (same picture / verified near-duplicate) is also in train."""
    from sklearn.model_selection import StratifiedKFold, train_test_split as _tts

    def train_test_split(idx, test_size, stratify, random_state):  # stratified; plain on tiny smoke data
        try:
            return _tts(idx, test_size=test_size, stratify=stratify, random_state=random_state)
        except ValueError:
            return _tts(idx, test_size=test_size, random_state=random_state)
    m['fold_official'] = (m.split != 'test').astype(int)          # 0 = test, 1 = train
    tr = m.index[m.fold_official == 1]
    _, va = train_test_split(tr, test_size=0.1, stratify=m.label[tr], random_state=SEED)
    m['inner_val_official_0'] = m.index.isin(va)
    m['fold_random'] = -1
    for k, (_, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=SEED).split(m, m.label)):
        m.loc[te, 'fold_random'] = k
    for k in range(5):
        tr = m.index[m.fold_random != k]
        _, va = train_test_split(tr, test_size=0.1, stratify=m.label[tr], random_state=SEED + k)
        m[f'inner_val_random_{k}'] = m.index.isin(va)
    train_groups = set(m.group_id[m.fold_official == 1])
    m['test_leaked'] = (m.fold_official == 0) & m.group_id.isin(train_groups)
    rg = {k: set(m.group_id[m.fold_random != k]) for k in range(5)}
    m['random_leaked'] = [g in rg[f] for g, f in zip(m.group_id, m.fold_random)]
    audit.update({
        'files_used': len(m), 'pictures_used': int(m.picture_id.nunique()),
        'classes': sorted(m.cls.unique()), 'official_test_files': int((m.fold_official == 0).sum()),
        'official_test_leaked_files': int(m.test_leaked.sum()),
        'random_test_leaked_files': int(m.random_leaked.sum()), 'cache_size': int(cache.shape[1]),
    })
    log(f"leaky splits: {len(m)} files; official test {audit['official_test_files']}, "
        f"of which {audit['official_test_leaked_files']} have their picture/near-duplicate in train; "
        f"random split: {audit['random_test_leaked_files']} leaked test files over 5 folds")
    cols = ['row', 'file', 'split', 'cls', 'label', 'picture_id', 'group_id', 'fold_official', 'inner_val_official_0',
            'fold_random'] + [f'inner_val_random_{k}' for k in range(5)] + ['test_leaked', 'random_leaked']
    m[cols].to_csv(os.path.join(out, 'folds.csv'), index=False)
    np.save(os.path.join(out, 'cache.npy'), cache)
    with open(os.path.join(out, 'audit.json'), 'w') as f:
        json.dump(audit, f, indent=1, default=str)


# =============================================================================== independent duplicate check
def dedup(cfg):
    """Second, independent near-duplicate search on the cleaned set.
    DINOv2-S features, k nearest neighbours (k=20, companion used 6 with ResNet-18), each candidate pair
    verified with ORB + RANSAC affine + correlation of the aligned grey images (same rule as the companion:
    >= 25 inliers and correlation >= 0.9). Reports recall of the companion's links and new links,
    in particular new links that cross our folds (residual leakage)."""
    import cv2, torch, timm, torch.nn.functional as F
    out = workdir()
    data = cfg.get('data_dir') or os.path.dirname(find_one('/kaggle/input/**/cache.npy', 'prepared cache'))
    m = pd.read_csv(os.path.join(data, 'folds.csv'))
    cache = np.load(os.path.join(data, 'cache.npy'), mmap_mode='r')
    os.system(f'cat "{os.path.join(data, "cache.npy")}" > /dev/null')
    N = len(m) if not cfg.get('smoke') else min(len(m), 300)
    rows = m.row.values[:N]
    torch.set_num_threads(os.cpu_count() or 4)
    t0 = time.time()
    model = timm.create_model(cfg.get('feat_model', 'vit_small_patch14_dinov2.lvd142m'), pretrained=not cfg.get('smoke'),
                              num_classes=0, img_size=224).eval()
    mean = torch.tensor(MEAN).view(1, 3, 1, 1) * 255; std = torch.tensor(STD).view(1, 3, 1, 1) * 255
    feats = []
    with torch.no_grad():
        for i in range(0, N, 64):
            x = torch.from_numpy(np.ascontiguousarray(cache[rows[i:i + 64]])).permute(0, 3, 1, 2).float()
            x = F.interpolate(x, size=(224, 224), mode='bilinear', antialias=True, align_corners=False)
            feats.append(F.normalize(model((x - mean) / std), dim=1))
            if i % 3200 == 0:
                log(f'features {i}/{N}')
    X = torch.cat(feats).numpy().astype(np.float32)
    log(f'features done in {(time.time() - t0) / 60:.1f} min')

    k = cfg.get('k', 20)
    cand = {}
    for i in range(0, N, 2048):
        S = X[i:i + 2048] @ X.T
        for r in range(S.shape[0]):
            S[r, i + r] = -1
        nn_idx = np.argpartition(-S, k, axis=1)[:, :k]
        for r in range(S.shape[0]):
            for j in nn_idx[r]:
                a, b = sorted((i + r, int(j)))
                cand[(a, b)] = float(S[r, j])
    sims = np.array(list(cand.values()))
    thr = cfg.get('sim_min', 0.6)
    pairs = [p for p, s in cand.items() if s >= thr]
    log(f'{len(cand)} candidate pairs, {len(pairs)} with cosine >= {thr} (median sim {np.median(sims):.3f})')

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    orb = cv2.ORB_create(1500)
    grey, kp, des = {}, {}, {}
    need = sorted({i for p in pairs for i in p})
    for i in need:
        g = clahe.apply(cv2.cvtColor(np.ascontiguousarray(cache[rows[i]]), cv2.COLOR_RGB2GRAY))
        grey[i] = g
        kp[i], des[i] = orb.detectAndCompute(g, None)
    log(f'ORB on {len(need)} images done')
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    def verify(a, b):
        if des[a] is None or des[b] is None or len(des[a]) < 10 or len(des[b]) < 10:
            return 0, 0.0
        good = [p[0] for p in bf.knnMatch(des[a], des[b], k=2) if len(p) == 2 and p[0].distance < 0.8 * p[1].distance]
        if len(good) < 10:
            return len(good), 0.0
        src = np.float32([kp[a][g.queryIdx].pt for g in good]); dst = np.float32([kp[b][g.trainIdx].pt for g in good])
        M, inl = cv2.estimateAffinePartial2D(dst, src, method=cv2.RANSAC, ransacReprojThreshold=5.0)
        if M is None:
            return 0, 0.0
        n_in = int(inl.sum())
        warped = cv2.warpAffine(grey[b], M, grey[a].shape[::-1], flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpAffine(np.ones_like(grey[b]), M, grey[a].shape[::-1], flags=cv2.INTER_NEAREST, borderValue=0) > 0
        if mask.sum() < 0.2 * mask.size:
            return n_in, 0.0
        u, v = grey[a][mask].astype(np.float32), warped[mask].astype(np.float32)
        corr = float(np.corrcoef(u, v)[0, 1]) if u.std() > 0 and v.std() > 0 else 0.0
        return n_in, corr

    res = []
    for n_done, (a, b) in enumerate(pairs):
        n_in, corr = verify(a, b)
        res.append((a, b, cand[(a, b)], n_in, corr))
        if n_done % 20000 == 0:
            log(f'verified {n_done}/{len(pairs)}')
    R = pd.DataFrame(res, columns=['a', 'b', 'cos', 'inliers', 'corr'])
    R['linked'] = (R.inliers >= 25) & (R['corr'] >= 0.9)
    pid, fold, cls = m.picture_id.values, m.fold.values, m.cls.values
    R['same_picture_id'] = pid[R.a] == pid[R.b]
    R['cross_fold'] = fold[R.a] != fold[R.b]
    R['cross_class'] = cls[R.a] != cls[R.b]
    R['file_a'] = m.file.values[R.a]; R['file_b'] = m.file.values[R.b]

    # recall of the companion's links among our cleaned files
    comp_pairs = 0
    for _, g in m.iloc[:N].groupby('picture_id'):
        comp_pairs += len(g) * (len(g) - 1) // 2
    found = int((R.linked & R.same_picture_id).sum())
    new = R[R.linked & ~R.same_picture_id]
    summary = {
        'files_checked': N, 'k': k, 'candidates': len(cand), 'verified_pairs': len(R),
        'companion_pairs_in_clean_set': comp_pairs, 'companion_pairs_reconfirmed': found,
        'new_links': len(new), 'new_links_cross_fold': int(new.cross_fold.sum()),
        'new_links_cross_class': int(new.cross_class.sum()),
        'files_in_new_cross_fold_links': int(len(set(new[new.cross_fold].a) | set(new[new.cross_fold].b))),
        'minutes': (time.time() - t0) / 60,
    }
    R[R.linked | (R.inliers >= 15)].sort_values('cos', ascending=False).to_csv(os.path.join(out, 'dedup_pairs.csv'), index=False)
    with open(os.path.join(out, 'dedup_summary.json'), 'w') as f:
        json.dump(summary, f, indent=1)
    # small montage of new links for a visual check (private output, not for redistribution)
    try:
        from PIL import Image
        show = new.sort_values('corr').head(40)
        if len(show):
            tiles = [np.concatenate([cache[rows[a]], cache[rows[b]]], 1)[::2, ::2] for a, b in zip(show.a, show.b)]
            cols = 4; h, w = tiles[0].shape[:2]
            canvas = np.full(((len(tiles) + cols - 1) // cols * h, cols * w, 3), 255, np.uint8)
            for i, t in enumerate(tiles):
                canvas[(i // cols) * h:(i // cols + 1) * h, (i % cols) * w:(i % cols + 1) * w] = t
            Image.fromarray(canvas).save(os.path.join(out, 'dedup_new_links_weakest40.jpg'), quality=85)
    except Exception as e:
        log('montage failed', e)
    log('dedup summary:', json.dumps(summary))


# =============================================================================== GPU augmentation
def gpu_augment(x, out, train, cfg):
    """x: uint8 [B,3,S,S] on device -> float [B,3,out,out] in 0..255.
    Train: random resized crop (scale, ratio), h/v flip, rotation, brightness/contrast/saturation,
    all in one affine grid_sample per batch."""
    import torch, torch.nn.functional as F
    x = x.float()
    if not train:
        return F.interpolate(x, size=(out, out), mode='bilinear', antialias=True, align_corners=False)
    B, dev = x.shape[0], x.device
    U = lambda a, b: torch.empty(B, device=dev).uniform_(a, b)
    area = U(*cfg.get('crop_scale', (0.6, 1.0)))
    r = torch.exp(U(math.log(3 / 4), math.log(4 / 3)))
    w = torch.sqrt(area * r).clamp(max=1.0)
    h = torch.sqrt(area / r).clamp(max=1.0)
    cx = (torch.rand(B, device=dev) * 2 - 1) * (1 - w)
    cy = (torch.rand(B, device=dev) * 2 - 1) * (1 - h)
    a = U(-cfg.get('rotate', 20), cfg.get('rotate', 20)) * math.pi / 180
    fx = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    fy = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0)
    c, s = torch.cos(a), torch.sin(a)
    theta = torch.stack([torch.stack([w * fx * c, -h * fy * s, cx], 1),
                         torch.stack([w * fx * s, h * fy * c, cy], 1)], 1)
    grid = F.affine_grid(theta, (B, 3, out, out), align_corners=False)
    x = F.grid_sample(x, grid, mode='bilinear', padding_mode='reflection', align_corners=False)
    j = cfg.get('jitter', (0.1, 0.1, 0.05))
    x = x * U(1 - j[0], 1 + j[0]).view(B, 1, 1, 1)
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    mu = gray.mean((2, 3), keepdim=True)
    x = (x - mu) * U(1 - j[1], 1 + j[1]).view(B, 1, 1, 1) + mu
    gray = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]).unsqueeze(1)
    x = (x - gray) * U(1 - j[2], 1 + j[2]).view(B, 1, 1, 1) + gray
    return x.clamp(0, 255)


# =============================================================================== models
# Provisional clinical grouping of the 23 DermNet folders for the hierarchical head.
# Matched by substring of the folder name. To be reviewed by a dermatologist and then frozen.
TAXONOMY = {
    'eczematous / dermatitis': ['Atopic Dermatitis', 'Eczema', 'Poison Ivy', 'Urticaria', 'Exanthems'],
    'other inflammatory': ['Psoriasis', 'Acne and Rosacea', 'Bullous', 'Lupus', 'Vasculitis', 'Systemic Disease'],
    'infections / infestations': ['Cellulitis', 'Herpes HPV', 'Tinea Ringworm', 'Warts Molluscum', 'Scabies'],
    'neoplasms': ['Seborrheic Keratoses', 'Vascular Tumors', 'Melanoma', 'Actinic Keratosis'],
    'pigmentation / light': ['Light Diseases'],
    'hair and nail': ['Hair Loss', 'Nail Fungus'],
}


def class_to_group(classes):
    g = []
    for c in classes:
        hit = [i for i, keys in enumerate(TAXONOMY.values()) if any(k in c for k in keys)]
        assert len(hit) == 1, f'taxonomy must map {c!r} to exactly one group, got {hit}'
        g.append(hit[0])
    return g


def build_dermhiera(K, groups, arch, pretrained):
    """DermHiera on a ConvNeXt-Tiny backbone.
    arch flags (all on = full model):
      amff   : adaptive multi-scale fusion of stages 2-4 (off -> last stage only)
      hla    : 'topdown' | 'independent' | 'none'  spatial+channel lesion attention
      supcon : 'ca' | 'plain' | 'none'             confusion-aware / standard SupCon
      thh    : taxonomy-aware hierarchical head with consistency (off -> flat head)
      native : also keep the backbone's own path (final norm + global pool, pretrained norm
               weights) and concatenate it with the multi-scale feature before the heads
      attnpool : pool each scale with its lesion-attention map instead of a plain mean
      zoom   : attention-guided zoom: crop the lesion box found by HLA, run a second (shared-weight)
               pass on the crop, average the two views' logits (+ zoom_aux * per-view CE)
    """
    import timm, torch, torch.nn as nn, torch.nn.functional as F

    d = arch.get('dim', 256)

    class DWMulti(nn.Module):  # parallel dilated depthwise convs (fine texture -> wider context)
        def __init__(s, c):
            super().__init__()
            s.br = nn.ModuleList([nn.Conv2d(c, c, 3, padding=r, dilation=r, groups=c, bias=False) for r in (1, 2, 3)])
            s.pw = nn.Sequential(nn.BatchNorm2d(c), nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.GELU())
        def forward(s, x):
            return x + s.pw(sum(b(x) for b in s.br))

    class SE(nn.Module):
        def __init__(s, c, r=8):
            super().__init__()
            s.f = nn.Sequential(nn.Linear(c, c // r), nn.GELU(), nn.Linear(c // r, c))
        def forward(s, x):
            return x * torch.sigmoid(s.f(x.mean((2, 3))))[:, :, None, None]

    class SpatialLogit(nn.Module):  # CBAM-style: [mean, max] over channels -> 7x7 conv -> 1 logit map
        def __init__(s):
            super().__init__()
            s.c = nn.Conv2d(2, 1, 7, padding=3)
        def forward(s, x):
            return s.c(torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1))

    class ContentLogit(nn.Module):  # per-location MLP on the features: no padding / position artefacts
        def __init__(s, c):
            super().__init__()
            s.f = nn.Sequential(nn.Conv2d(c, c // 4, 1), nn.GELU(), nn.Conv2d(c // 4, 1, 1))
        def forward(s, x):
            return s.f(x)

    class Net(nn.Module):
        def __init__(s):
            super().__init__()
            s.arch, s.K, s.G = arch, K, max(groups) + 1
            s.register_buffer('grp', torch.tensor(groups))
            bname = arch.get('backbone', 'convnext_tiny.fb_in1k')
            s.backbone = timm.create_model(bname, pretrained=pretrained, features_only=True, out_indices=(1, 2, 3))
            chs = s.backbone.feature_info.channels()
            s.nhwc = str(getattr(s.backbone, 'output_fmt', 'NCHW')).endswith('NHWC')
            s.native = None
            if arch.get('native', False):
                s.native = nn.LayerNorm(chs[-1], eps=1e-6 if 'convnext' in bname else 1e-5)
                full = timm.create_model(bname, pretrained=pretrained, num_classes=0)
                src = full.head.norm if hasattr(full, 'head') and hasattr(full.head, 'norm') and \
                    isinstance(full.head.norm, nn.LayerNorm) else getattr(full, 'norm', None)
                if isinstance(src, nn.LayerNorm) and src.weight.shape == s.native.weight.shape:
                    s.native.load_state_dict(src.state_dict())
                    s.native.eps = src.eps
                del full
            cn = chs[-1] if s.native is not None else 0
            s.cn = cn
            s.n = 3 if arch.get('amff', True) else 1
            chs = chs[-s.n:]
            s.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(c, d, 1, bias=False), nn.BatchNorm2d(d), nn.GELU()) for c in chs])
            s.ms = nn.ModuleList([DWMulti(d) if arch.get('amff', True) else nn.Identity() for _ in chs])
            hla = arch.get('hla', 'topdown')
            s.se = nn.ModuleList([SE(d) if hla != 'none' else nn.Identity() for _ in chs])
            mk = (lambda: ContentLogit(d)) if arch.get('hla_logit', 'cbam7') == 'content' else SpatialLogit
            s.sp = nn.ModuleList([mk() for _ in chs]) if hla != 'none' else None
            s.scale_w = nn.Sequential(nn.Linear(d * s.n, d), nn.GELU(), nn.Linear(d, s.n)) if s.n > 1 else None
            s.neck = nn.Sequential(nn.Linear(d, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(arch.get('dropout', 0.3)))
            s.fine = nn.Linear(512 + cn, K)
            s.coarse = nn.Linear(512 + cn, s.G) if arch.get('thh', True) else None
            s.projz = nn.Sequential(nn.Linear(512 + cn, 512), nn.GELU(), nn.Linear(512, 128)) if arch.get('supcon', 'ca') != 'none' else None
            s.register_buffer('conf', torch.full((K, K), 1.0 / K))  # running (soft) confusion matrix
            s.attn_maps = None

        def zoom_box(s, A):
            """Lesion box from an attention map (B,1,h,w): min-max normalise, keep cells >= theta, take
            their bounding box, add a margin and enforce a minimum side. Returns (B,4) x1,y1,x2,y2 in [0,1]."""
            a = A.detach().float().flatten(1)
            a = (a - a.min(1, keepdim=True)[0]) / (a.max(1, keepdim=True)[0] - a.min(1, keepdim=True)[0]).clamp_min(1e-6)
            Bn, _, h, w = A.shape
            th = s.arch.get('zoom_theta', 0.5)
            if s.training and s.arch.get('zoom_jitter', 0.1) > 0:  # random threshold = crop augmentation
                th = th + (torch.rand(Bn, 1, device=A.device) * 2 - 1) * s.arch.get('zoom_jitter', 0.1)
            m = (a >= th).view(Bn, h, w)
            cols, rows = m.any(1).float(), m.any(2).float()
            ar_w, ar_h = torch.arange(w, device=A.device).float(), torch.arange(h, device=A.device).float()
            big = 1e4
            x1 = (ar_w + big * (1 - cols)).min(1)[0] / w
            x2 = ((ar_w + 1) * cols).max(1)[0] / w
            y1 = (ar_h + big * (1 - rows)).min(1)[0] / h
            y2 = ((ar_h + 1) * rows).max(1)[0] / h
            mg, mn = s.arch.get('zoom_margin', 0.1), s.arch.get('zoom_min', 0.35)
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            sw = ((x2 - x1) + 2 * mg).clamp(mn, 1.0)
            sh = ((y2 - y1) + 2 * mg).clamp(mn, 1.0)
            cx = cx.clamp(sw / 2, 1 - sw / 2); cy = cy.clamp(sh / 2, 1 - sh / 2)  # keep the box inside the image
            box = torch.stack([cx - sw / 2, cy - sh / 2, cx + sw / 2, cy + sh / 2], 1)
            empty = ~m.flatten(1).any(1)  # flat map (no peak) -> whole image
            return torch.where(empty[:, None], torch.tensor([0., 0., 1., 1.], device=A.device), box)

        def crop(s, x, box):
            sw, sh = box[:, 2] - box[:, 0], box[:, 3] - box[:, 1]
            cx, cy = box[:, 0] + box[:, 2] - 1, box[:, 1] + box[:, 3] - 1  # centre in [-1, 1]
            z = torch.zeros_like(sw)
            theta = torch.stack([torch.stack([sw, z, cx], 1), torch.stack([z, sh, cy], 1)], 1).to(x.dtype)
            grid = F.affine_grid(theta, list(x.shape), align_corners=False)
            return F.grid_sample(x, grid, mode='bilinear', padding_mode='border', align_corners=False)

        def forward(s, x, return_all=False):
            h, maps = s.embed(x)
            out = {'fine': s.fine(h)}
            s.zoom_boxes = None
            if s.arch.get('zoom', False) and maps:
                if s.arch.get('zoom_src', 'hla') == 'cam' and s.native is not None:
                    # exact CAM of the native linear path: w_c . LN(f)(i, j), predicted class
                    W = s.fine.weight[:, :s.cn].detach()
                    c = out['fine'].detach().argmax(1)
                    zmap = F.relu(torch.einsum('bchw,bc->bhw', s._nmap.detach().float(), W[c].float())).unsqueeze(1)
                else:
                    zmap = maps[0]
                s.zoom_map = zmap
                box = s.zoom_box(zmap)
                s.zoom_boxes = box
                h2, _ = s.embed(s.crop(x, box))
                s.attn_maps = maps  # keep the global-view maps for XAI
                l1, l2 = out['fine'], s.fine(h2)
                out = {'fine': (l1 + l2) / 2, 'views': [l1, l2]}
            if return_all:
                if s.coarse is not None:
                    out['coarse'] = s.coarse(h)
                if s.projz is not None:
                    out['z'] = F.normalize(s.projz(h).float(), dim=1)
                return out
            return out['fine']

        def embed(s, x):
            feats = s.backbone(x)[-s.n:]
            g = None
            if s.native is not None:  # same as the backbone's own head: Swin norm->pool, ConvNeXt pool->norm
                f = feats[-1]
                if s.nhwc:
                    nf = s.native(f); g = nf.mean((1, 2)); s._nmap = nf.permute(0, 3, 1, 2)
                else:
                    g = s.native(f.mean((2, 3)))
                    s._nmap = s.native(f.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
            if s.nhwc:  # Swin etc.
                feats = [f.permute(0, 3, 1, 2).contiguous() for f in feats]
            P = [s.se[i](s.ms[i](s.proj[i](f))) for i, f in enumerate(feats)]
            maps = []
            if s.sp is not None:
                L = [None] * s.n
                for i in reversed(range(s.n)):  # coarse -> fine
                    L[i] = s.sp[i](P[i])
                    if s.arch.get('hla', 'topdown') == 'topdown' and i < s.n - 1:
                        L[i] = L[i] + F.interpolate(L[i + 1], size=L[i].shape[-2:], mode='bilinear', align_corners=False)
                A = [torch.sigmoid(l) for l in L]
                P = [p + p * a for p, a in zip(P, A)]  # residual attention
                maps = A
            s.attn_maps = maps
            if maps and s.arch.get('attnpool', False):  # attention-weighted pooling
                v = torch.stack([(p * a).sum((2, 3)) / a.sum((2, 3)).clamp_min(1e-6) for p, a in zip(P, maps)], 1)
            else:
                v = torch.stack([p.mean((2, 3)) for p in P], 1)  # B, n, d
            if s.scale_w is not None:
                w = torch.softmax(s.scale_w(v.flatten(1)), 1)  # input-dependent scale weights
                h = (v * w.unsqueeze(-1)).sum(1)
            else:
                h = v[:, 0]
            h = s.neck(h)
            if g is not None:
                h = torch.cat([g, h], 1)
            return h, maps

        def compute_loss(s, out, t, crit):
            a = s.arch
            fine = out['fine'].float()
            loss = crit(fine, t)
            parts = {'ce': loss.detach()}
            if 'views' in out and a.get('zoom_aux', 0.5) > 0:  # each view must also classify on its own
                l_v = sum(crit(v.float(), t) for v in out['views']) / len(out['views'])
                loss = loss + a.get('zoom_aux', 0.5) * l_v
                parts['views'] = l_v.detach()
            with torch.no_grad():  # update running confusion from current predictions
                p = fine.softmax(1)
                M = torch.zeros_like(s.conf).index_add_(0, t, p)
                cnt = torch.bincount(t, minlength=s.K).float().clamp(min=1).unsqueeze(1)
                has = (torch.bincount(t, minlength=s.K) > 0).unsqueeze(1)
                s.conf.copy_(torch.where(has, 0.98 * s.conf + 0.02 * M / cnt, s.conf))
            if s.coarse is not None and 'coarse' in out:
                tg = s.grp[t]
                lc = out['coarse'].float()
                l_coarse = F.cross_entropy(lc, tg)
                pf = fine.softmax(1)
                pg_from_fine = torch.zeros(len(t), s.G, device=t.device).index_add_(1, s.grp, pf)
                l_cons = F.kl_div(lc.log_softmax(1), pg_from_fine.clamp_min(1e-8), reduction='batchmean')
                loss = loss + a.get('alpha', 0.5) * l_coarse + a.get('gamma', 0.5) * l_cons
                parts.update(coarse=l_coarse.detach(), cons=l_cons.detach())
            if s.projz is not None and 'z' in out:
                z, tau = out['z'], a.get('tau', 0.1)
                with torch.autocast(device_type=z.device.type, enabled=False):  # fp32: -1e9 mask overflows fp16
                    sim = (z.float() @ z.float().t()) / tau
                B = len(t)
                eye = torch.eye(B, dtype=torch.bool, device=t.device)
                same = (t[:, None] == t[None, :]) & ~eye
                if a.get('supcon', 'ca') == 'ca':
                    C = s.conf.clone(); C.fill_diagonal_(0)
                    C = C / C.sum(1, keepdim=True).clamp_min(1e-8)           # where does class i leak to
                    w = 1 + a.get('beta', 5.0) * C[t][:, t]                   # weight of negative (i, j)
                    w = torch.where(same, torch.ones_like(w), w)
                    sim = sim + torch.log(w)
                sim = sim.masked_fill(eye, -1e9)
                logp = sim - torch.logsumexp(sim, 1, keepdim=True)
                npos = same.sum(1)
                ok = npos > 0
                l_sc = -(logp * same).sum(1)[ok] / npos[ok]
                l_sc = l_sc.mean() if ok.any() else fine.sum() * 0
                loss = loss + a.get('lambda', 0.2) * l_sc
                parts['supcon'] = l_sc.detach()
            return loss, parts

    return Net()


def build_model(name, K, pretrained, classes=None, arch=None):
    import timm
    if name == 'dermhiera':
        return build_dermhiera(K, class_to_group(classes), arch or {}, pretrained)
    return timm.create_model(name, pretrained=pretrained, num_classes=K)


# =============================================================================== one job
def run_job(job, cfg):
    import torch, torch.nn as nn
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, matthews_corrcoef,
                                 confusion_matrix, roc_auc_score)
    out = workdir()
    data = cfg['data_dir']
    m = pd.read_csv(os.path.join(data, 'folds.csv'))
    cache = np.load(os.path.join(data, 'cache.npy'), mmap_mode='r')
    k, tag = job['fold'], job['tag']
    seed = SEED + 1000 * job.get('repeat', 0) + k
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    K = int(m.label.max()) + 1
    y = m.label.values
    sc = job.get('split_col')  # leakage study: 'official' | 'random' (columns fold_<sc>, inner_val_<sc>_<k>)
    fcol, icol = (f'fold_{sc}', f'inner_val_{sc}_{k}') if sc else ('fold', f'inner_val_{k}')
    te = np.where(m[fcol] == k)[0]
    va = np.where((m[fcol] != k) & m[icol])[0]
    tr = np.where((m[fcol] != k) & ~m[icol])[0]
    rows = m.row.values
    if cfg.get('smoke'):
        tr, va, te = tr[:64], va[:32], te[:32]
    log(f'[{tag}] train {len(tr)} inner-val {len(va)} test {len(te)}  lr {job["lr"]}')

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = dev.type == 'cuda'
    img, bs, epochs = job.get('img', 224), job.get('bs', 64), job['epochs']

    def class_balanced_order(idx):
        """bs/4 random classes x 4 images per batch (with replacement inside a class)."""
        by = {c: idx[y[idx] == c] for c in np.unique(y[idx])}
        cls = np.array(list(by)); per = 4; nc = bs // per
        out = []
        for _ in range(len(idx) // bs):
            for c in rng.choice(cls, nc, replace=False):
                out.append(rng.choice(by[c], per, replace=len(by[c]) < per))
        return np.concatenate(out)

    def batches(idx, shuffle, drop_last):
        if shuffle and job.get('sampler') == 'class_balanced':
            order = class_balanced_order(idx)
        else:
            order = rng.permutation(idx) if shuffle else idx
        n = len(order) // bs * bs if drop_last else len(order)
        q = queue.Queue(maxsize=6)

        def producer():
            for i in range(0, n, bs):
                b = order[i:i + bs]
                srt = np.argsort(rows[b])                 # sequential reads from the memmap
                b = b[srt]
                xb = torch.from_numpy(np.ascontiguousarray(cache[rows[b]])).permute(0, 3, 1, 2)
                q.put((xb.pin_memory() if amp else xb, torch.from_numpy(y[b]), b))
            q.put(None)
        threading.Thread(target=producer, daemon=True).start()
        while (item := q.get()) is not None:
            yield item

    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1) * 255

    border = job.get('border_only')  # shortcut audit: keep only the outer frame of each image

    def prep(xb, train):
        xb = xb.to(dev, non_blocking=True)
        if border:
            S = xb.shape[-1]; b = int(round(border * S))
            xb = xb.clone(); xb[:, :, b:S - b, b:S - b] = 0
        x = gpu_augment(xb, img, train and not border, cfg)
        return ((x - mean) / std).contiguous(memory_format=torch.channels_last)

    classes = m.drop_duplicates('label').sort_values('label').cls.tolist()
    model = build_model(job['model'], K, pretrained=not cfg.get('smoke'), classes=classes,
                        arch=job.get('arch')).to(dev).to(memory_format=torch.channels_last)
    composite = hasattr(model, 'compute_loss')
    opt = torch.optim.AdamW(model.parameters(), lr=job['lr'], weight_decay=job.get('wd', 0.05))
    spe = len(tr) // bs
    steps, warm = epochs * spe, job.get('warmup', 2) * spe
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, steps - warm)))))
    scaler = torch.amp.GradScaler(enabled=amp)
    cw = None
    if job.get('class_weight') == 'inv_sqrt':
        n_c = np.bincount(y[tr], minlength=K).astype(np.float64)
        w = 1 / np.sqrt(np.maximum(n_c, 1)); w = w / w.mean()
        cw = torch.tensor(w, dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=job.get('label_smoothing', 0.0))

    @torch.no_grad()
    def predict(idx):
        model.eval(); P = np.zeros((len(idx), K), np.float32); pos = {v: i for i, v in enumerate(idx)}
        for xb, _, b in batches(idx, False, False):
            with torch.autocast(dev.type, enabled=amp):
                p = model(prep(xb, False)).float().softmax(1).cpu().numpy()
            P[[pos[v] for v in b]] = p
        return P

    best, best_state, bad, hist, t0 = -1.0, None, 0, [], time.time()
    for ep in range(epochs):
        model.train(); e0 = time.time(); tot = 0.0; nb = 0
        for xb, t, _ in batches(tr, True, True):
            t = t.to(dev)
            with torch.autocast(dev.type, enabled=amp):
                if composite:
                    loss, _ = model.compute_loss(model(prep(xb, True), return_all=True), t, crit)
                else:
                    loss = crit(model(prep(xb, True)), t)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); nb += 1
        tr_s = time.time() - e0
        f1 = f1_score(y[va], predict(va).argmax(1), average='macro')
        hist.append({'epoch': ep, 'loss': tot / max(1, nb), 'val_macro_f1': f1, 'img_per_s': len(tr) / tr_s,
                     'epoch_s': time.time() - e0})
        log(f'[{tag}] ep {ep:02d} loss {hist[-1]["loss"]:.3f} val-mF1 {f1:.4f} {hist[-1]["img_per_s"]:.0f} img/s {hist[-1]["epoch_s"]:.0f}s')
        if not math.isfinite(hist[-1]['loss']):
            log(f'[{tag}] non-finite loss, stopping'); break
        if f1 > best:
            best, bad = f1, 0
            best_state = {n: v.detach().cpu().clone() for n, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= job.get('patience', 6):
                log(f'[{tag}] early stop at epoch {ep}'); break

    res = {'job': job, 'best_val_macro_f1': best, 'epochs_run': len(hist), 'history': hist,
           'train_minutes': (time.time() - t0) / 60, 'gpu': torch.cuda.get_device_name(0) if amp else 'cpu',
           'params_m': sum(p.numel() for p in model.parameters()) / 1e6}
    if best_state is not None:
        model.load_state_dict(best_state)
    if job.get('eval_test', True) and best_state is not None:
        P = predict(te); pred = P.argmax(1); yt = y[te]
        try:
            auc = roc_auc_score(yt, P, multi_class='ovr', average='macro', labels=list(range(K)))
        except ValueError:
            auc = float('nan')
        cm = confusion_matrix(yt, pred, labels=list(range(K)))
        spec = [(cm.sum() - cm[i].sum() - cm[:, i].sum() + cm[i, i]) / max(1, cm.sum() - cm[i].sum()) for i in range(K)]
        res.update({
            'accuracy': accuracy_score(yt, pred), 'balanced_accuracy': balanced_accuracy_score(yt, pred),
            'macro_f1': f1_score(yt, pred, average='macro'), 'weighted_f1': f1_score(yt, pred, average='weighted'),
            'mcc': matthews_corrcoef(yt, pred), 'macro_auc_ovr': auc, 'macro_specificity': float(np.mean(spec)),
            'per_class_f1': f1_score(yt, pred, average=None, labels=list(range(K))).tolist(),
            'confusion_matrix': cm.tolist()})
        oof = pd.DataFrame(P, columns=[f'p{i}' for i in range(K)])
        oof.insert(0, 'file', m.file.values[te]); oof.insert(1, 'label', yt); oof.insert(2, 'pred', pred)
        oof.to_csv(os.path.join(out, f'oof_{tag}.csv'), index=False)
        log(f'[{tag}] TEST acc {res["accuracy"]:.4f} bal-acc {res["balanced_accuracy"]:.4f} '
            f'macro-F1 {res["macro_f1"]:.4f} AUC {auc:.4f} ({res["train_minutes"]:.1f} min)')
    else:
        log(f'[{tag}] best inner-val macro-F1 {best:.4f} ({res["train_minutes"]:.1f} min)')
    if job.get('save_weights'):
        torch.save(model.state_dict(), os.path.join(out, f'weights_{tag}.pt'))
    with open(os.path.join(out, f'result_{tag}.json'), 'w') as f:
        json.dump(res, f, indent=1, default=float)


# =============================================================================== explainability
def xai(cfg):
    """XAI on held-out fold-0 test images for trained fold-0 models.
    cfg: models [{tag, model, arch?, weights}], n_images, ig_steps, del_steps, n_sanity, n_montage.
    Methods: Grad-CAM, Grad-CAM++ (last backbone stage), Integrated Gradients (black baseline),
    HLA attention (DermHiera only), random map (reference).
    Faithfulness: deletion / insertion AUC of the predicted-class probability (16x16 cells, blurred reference).
    Sanity (Adebayo et al. 2018): Spearman rank correlation of maps before / after randomising the model
    weights (top stage + head, then full); low correlation = the map depends on the learned weights."""
    import re, torch, torch.nn.functional as F
    from scipy.stats import spearmanr
    out = workdir()
    if not cfg.get('data_dir'):
        cfg['data_dir'] = os.path.dirname(find_one('/kaggle/input/**/cache.npy', 'prepared cache (data kernel output)'))
    m = pd.read_csv(os.path.join(cfg['data_dir'], 'folds.csv'))
    cache = np.load(os.path.join(cfg['data_dir'], 'cache.npy'), mmap_mode='r')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    K = int(m.label.max()) + 1
    classes = m.drop_duplicates('label').sort_values('label').cls.tolist()
    te = m[m.fold == 0]
    n_img = cfg.get('n_images', 460)  # class-stratified sample of the fold-0 test set
    per = max(1, n_img // K)
    sel = pd.concat([d.sample(min(len(d), per), random_state=SEED) for _, d in te.groupby('label')])
    sel = sel.sort_values('row').reset_index(drop=True)
    log(f'xai: {len(sel)} test images, {len(cfg["models"])} models, device {dev}')
    mean = torch.tensor(MEAN, device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor(STD, device=dev).view(1, 3, 1, 1) * 255

    def load_x(rows):
        xb = torch.from_numpy(np.ascontiguousarray(cache[rows])).permute(0, 3, 1, 2).to(dev)
        return ((gpu_augment(xb, 224, False, cfg) - mean) / std).float()

    def find_weights(fn):
        if os.path.exists(fn):
            return fn
        return find_one(f'/kaggle/input/**/{fn}', fn)

    def target_layer(model):
        cand = [(n, mod) for n, mod in model.named_modules() if re.search(r'(layers|stages)[._]\d+$', n)]
        return max(cand, key=lambda c: int(re.findall(r'\d+$', c[0])[0]))

    def to_nchw(a):
        return a.permute(0, 3, 1, 2) if a.shape[1] == a.shape[2] and a.shape[3] != a.shape[1] else a

    def norm01(s):
        s = s.flatten(1); s = s - s.min(1, keepdim=True)[0]
        return (s / s.max(1, keepdim=True)[0].clamp_min(1e-12)).view(-1, 1, 224, 224)

    def cam(model, layer, x, cls, plus=False):
        store = {}
        h1 = layer.register_forward_hook(lambda mod, i, o: store.__setitem__('a', o))
        x = x.clone().requires_grad_(False)
        with torch.enable_grad():
            logit = model(x)
            a = store['a']
            g = torch.autograd.grad(logit.gather(1, cls[:, None]).sum(), a)[0]
        h1.remove()
        A, G = to_nchw(a.detach().float()), to_nchw(g.float())
        if plus:  # Chattopadhyay et al. 2018 closed form with exp(score) -> powers of the gradient
            g2, g3 = G ** 2, G ** 3
            den = 2 * g2 + A.sum((2, 3), keepdim=True) * g3
            alpha = g2 / torch.where(den != 0, den, torch.ones_like(den))
            w = (alpha * F.relu(G)).sum((2, 3), keepdim=True)
        else:
            w = G.mean((2, 3), keepdim=True)
        mp = F.relu((w * A).sum(1, keepdim=True))
        return norm01(F.interpolate(mp, size=(224, 224), mode='bilinear', align_corners=False))

    def integrated_gradients(model, x, cls, steps):
        base = ((torch.zeros(1, 3, 1, 1, device=dev) - mean) / std).float()  # black image
        maps = []
        for i in range(len(x)):
            al = torch.linspace(1 / steps, 1, steps, device=dev).view(-1, 1, 1, 1)
            xi = (base + al * (x[i:i + 1] - base)).requires_grad_(True)
            with torch.enable_grad():
                lo = model(xi)[:, cls[i]].sum()
                g = torch.autograd.grad(lo, xi)[0]
            maps.append(((x[i:i + 1] - base) * g.mean(0, keepdim=True)).abs().sum(1, keepdim=True))
        mp = torch.cat(maps)
        mp = F.avg_pool2d(mp, 9, 1, 4)  # light smoothing so cell ranking is not pixel noise
        return norm01(mp)

    def hla_map(model, x):
        with torch.no_grad():
            model(x)
        a = model.attn_maps[0].float()
        return norm01(F.interpolate(a, size=(224, 224), mode='bilinear', align_corners=False))

    blur_k = cfg.get('blur', 31)

    def blurred(x):
        k = torch.ones(3, 1, blur_k, blur_k, device=dev) / blur_k ** 2
        return F.conv2d(F.pad(x, [blur_k // 2] * 4, mode='reflect'), k, groups=3)

    @torch.no_grad()
    def del_ins(model, x, cls, sal, steps):
        """sal (B,1,224,224) -> rank 16x16 cells; deletion: replace top cells by blur; insertion: reveal them."""
        cells = 16; cs = 224 // cells
        sc = F.adaptive_avg_pool2d(sal, cells).flatten(1)
        order = sc.argsort(1, descending=True)
        xb = blurred(x)
        dels, inss = [], []
        for st in range(steps + 1):
            n = round(st * cells * cells / steps)
            mask = torch.zeros(len(x), cells * cells, device=dev)
            if n:
                mask.scatter_(1, order[:, :n], 1.0)
            mk = F.interpolate(mask.view(-1, 1, cells, cells), scale_factor=cs, mode='nearest')
            pd_ = model(x * (1 - mk) + xb * mk).float().softmax(1).gather(1, cls[:, None])[:, 0]
            pi_ = model(xb * (1 - mk) + x * mk).float().softmax(1).gather(1, cls[:, None])[:, 0]
            dels.append(pd_); inss.append(pi_)
        D, I = torch.stack(dels, 1), torch.stack(inss, 1)
        auc = lambda c: ((c[:, 1:] + c[:, :-1]) / 2).mean(1)  # trapezoid on [0, 1]
        return auc(D).cpu().numpy(), auc(I).cpu().numpy()

    def randomise(model, which):
        import copy
        r = copy.deepcopy(model)
        torch.manual_seed(SEED)
        names = None
        if which == 'top':  # last backbone stage + everything after the backbone
            ln, _ = target_layer(r)
            if hasattr(r, 'backbone'):  # DermHiera: last backbone stage + all DermHiera modules
                names = [n for n, _ in r.named_parameters() if n.startswith(ln) or not n.startswith('backbone.')]
            else:  # timm model: last stage + final norm + classifier
                names = [n for n, _ in r.named_parameters() if n.startswith(ln) or n.startswith(('norm', 'head', 'fc', 'classifier'))]
        for n, p in r.named_parameters():
            if names is None or n in names:
                with torch.no_grad():
                    p.copy_(torch.randn_like(p) * (p.std() if p.numel() > 1 else 0.02) + (0 if p.dim() > 1 else p.mean()))
        return r.eval()

    res, per_img, montage = {}, [], {}
    bs = cfg.get('bs', 16)
    for spec in cfg['models']:
        tag = spec['tag']
        model = build_model(spec['model'], K, pretrained=False, classes=classes, arch=spec.get('arch')).to(dev)
        sd = torch.load(find_weights(spec['weights']), map_location=dev)
        model.load_state_dict(sd); model.eval()
        lname, layer = target_layer(model)
        is_dh = spec['model'] == 'dermhiera'
        methods = ['gradcam', 'gradcampp', 'ig', 'random'] + (['hla'] if is_dh else [])
        log(f'[{tag}] target layer {lname}; methods {methods}')
        acc = {k: {'del': [], 'ins': []} for k in methods}
        preds = []
        t0 = time.time()
        for i in range(0, len(sel), bs):
            b = sel.iloc[i:i + bs]
            x = load_x(b.row.values)
            with torch.no_grad():
                pr = model(x).float().softmax(1)
            cls = pr.argmax(1); preds.append(cls.cpu().numpy())
            maps = {'gradcam': cam(model, layer, x, cls), 'gradcampp': cam(model, layer, x, cls, plus=True),
                    'ig': integrated_gradients(model, x, cls, cfg.get('ig_steps', 32)),
                    'random': norm01(torch.rand(len(x), 1, 224, 224, device=dev))}
            if is_dh:
                maps['hla'] = hla_map(model, x)
            for k, mp in maps.items():
                d, ins = del_ins(model, x, cls, mp, cfg.get('del_steps', 16))
                acc[k]['del'] += d.tolist(); acc[k]['ins'] += ins.tolist()
            if i == 0:
                montage[tag] = {k: v[:cfg.get('n_montage', 12)].cpu().numpy() for k, v in maps.items()}
                montage['_img'] = (x[:cfg.get('n_montage', 12)] * std / 255 + mean / 255).clamp(0, 1).cpu().numpy()
                montage['_files'] = b.file.values[:cfg.get('n_montage', 12)].tolist()
            if i % (bs * 8) == 0:
                log(f'[{tag}] {i + len(b)}/{len(sel)} images, {time.time() - t0:.0f}s')
        preds = np.concatenate(preds)
        r = {k: {'deletion_auc': float(np.mean(v['del'])), 'insertion_auc': float(np.mean(v['ins'])),
                 'deletion_sd': float(np.std(v['del'])), 'insertion_sd': float(np.std(v['ins']))} for k, v in acc.items()}
        r['_accuracy_on_sample'] = float((preds == sel.label.values).mean())
        for k, v in acc.items():
            for j in range(len(sel)):
                per_img.append({'model': tag, 'method': k, 'file': sel.file.iloc[j], 'label': int(sel.label.iloc[j]),
                                'pred': int(preds[j]), 'deletion': v['del'][j], 'insertion': v['ins'][j]})
        # sanity check: model-parameter randomisation
        ns = cfg.get('n_sanity', 64)
        x = load_x(sel.row.values[:ns]); 
        with torch.no_grad():
            cls = model(x).argmax(1)
        base = {'gradcam': cam(model, layer, x, cls), 'ig': integrated_gradients(model, x, cls, cfg.get('ig_steps', 32))}
        if is_dh:
            base['hla'] = hla_map(model, x)
        san = {}
        for which in ('top', 'full'):
            rm = randomise(model, which); _, rl = target_layer(rm)
            rmap = {'gradcam': cam(rm, rl, x, cls), 'ig': integrated_gradients(rm, x, cls, cfg.get('ig_steps', 32))}
            if is_dh:
                rmap['hla'] = hla_map(rm, x)
            for k in base:
                a_ = F.adaptive_avg_pool2d(base[k], 28).flatten(1).cpu().numpy()
                b_ = F.adaptive_avg_pool2d(rmap[k], 28).flatten(1).cpu().numpy()
                rho = [spearmanr(a_[j], b_[j]).correlation for j in range(len(a_))]
                san[f'{k}_{which}'] = float(np.nanmean(rho))
            del rm
        r['_sanity_spearman'] = san
        res[tag] = r
        log(f'[{tag}] ' + ' | '.join(f'{k}: del {v["deletion_auc"]:.3f} ins {v["insertion_auc"]:.3f}'
                                     for k, v in r.items() if not k.startswith('_')) + f' | sanity {san}')
        del model; torch.cuda.empty_cache()
    json.dump(res, open(os.path.join(out, 'xai_metrics.json'), 'w'), indent=1)
    pd.DataFrame(per_img).to_csv(os.path.join(out, 'xai_per_image.csv'), index=False)
    np.savez_compressed(os.path.join(out, 'xai_montage.npz'), **{k.replace('/', '_') + ('' if k.startswith('_') else ''): (
        np.stack(list(v.values())) if isinstance(v, dict) else np.asarray(v)) for k, v in montage.items()},
        methods=json.dumps({k: list(v) for k, v in montage.items() if isinstance(v, dict)}))
    try:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        tags = [t for t in montage if not t.startswith('_')]
        cols = [(t, k) for t in tags for k in montage[t] if k != 'random']
        n = len(montage['_img'])
        fig, ax = plt.subplots(n, 1 + len(cols), figsize=(2 * (1 + len(cols)), 2 * n))
        for i in range(n):
            ax[i, 0].imshow(montage['_img'][i].transpose(1, 2, 0)); ax[i, 0].set_title(classes[int(sel.label.iloc[i])][:22], fontsize=6)
            for j, (t, k) in enumerate(cols):
                ax[i, j + 1].imshow(montage['_img'][i].transpose(1, 2, 0)); ax[i, j + 1].imshow(montage[t][k][i, 0], cmap='jet', alpha=0.45)
                if i == 0:
                    ax[i, j + 1].set_title(f'{t}\n{k}', fontsize=7)
        [a.axis('off') for a in ax.flat]
        plt.tight_layout(); plt.savefig(os.path.join(out, 'xai_montage.png'), dpi=110); plt.close()
    except Exception as e:
        log('montage failed:', e)
    log('xai done')


# =============================================================================== scheduler
def run_jobs(cfg):
    out = workdir()
    if not cfg.get('data_dir'):
        cfg['data_dir'] = os.path.dirname(find_one('/kaggle/input/**/cache.npy', 'prepared cache (data kernel output)'))
    log('data dir:', cfg['data_dir'])
    import shutil
    for f in ('audit.json', 'folds.csv'):  # provenance: which data/folds these results used
        if os.path.abspath(cfg['data_dir']) != os.path.abspath(out):
            shutil.copy(os.path.join(cfg['data_dir'], f), os.path.join(out, f))
    fm = pd.read_csv(os.path.join(cfg['data_dir'], 'folds.csv'))
    if cfg.get('leakage_study'):
        log('LEAKAGE STUDY: splits deliberately ignore duplicates; results are not used for model selection')
        fm['fold'] = fm['fold_official']
    elif 'group_id' not in fm.columns or (fm.groupby('group_id').fold.nunique() > 1).any():
        raise SystemExit('folds.csv is stale or leaks groups across folds; refusing to train')
    log(f'folds OK: {len(fm)} files, {fm.group_id.nunique()} groups, fold sizes {fm.fold.value_counts().sort_index().tolist()}')
    t = time.time()  # one sequential read puts cache.npy in the page cache, shared by all workers
    os.system(f'cat "{os.path.join(cfg["data_dir"], "cache.npy")}" > /dev/null')
    log(f'cache pre-read in {time.time() - t:.0f}s')
    jobs = [j for j in cfg['jobs'] if not os.path.exists(os.path.join(out, f'result_{j["tag"]}.json'))]
    try:
        import torch
        n_gpu = torch.cuda.device_count()
    except Exception:
        n_gpu = 0
    os.system('nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null')
    log(f'{len(jobs)} jobs on {max(1, n_gpu)} worker(s)')
    q, lock, fails = list(jobs), threading.Lock(), []
    t0 = time.time()

    def worker(g):
        while True:
            with lock:
                if not q:
                    return
                job = q.pop(0)
            env = dict(os.environ)
            if n_gpu:
                env['CUDA_VISIBLE_DEVICES'] = str(g)
            payload = json.dumps({'cfg': {k: v for k, v in cfg.items() if k != 'jobs'}, 'job': job})
            rc = subprocess.call([sys.executable, os.path.abspath(__file__), '--job', payload], env=env)
            if rc:
                fails.append(job['tag']); log(f'[{job["tag"]}] FAILED rc={rc}')
            if time.time() - t0 > cfg.get('max_hours', 11.3) * 3600:
                with lock:
                    q.clear()
                log('time budget reached; remaining jobs left for a later run')

    th = [threading.Thread(target=worker, args=(g,)) for g in range(max(1, n_gpu))]
    [t.start() for t in th]; [t.join() for t in th]
    log(f'all done in {(time.time() - t0) / 60:.1f} min; failed: {fails}')


def main():
    if len(sys.argv) > 2 and sys.argv[1] == '--job':
        p = json.loads(sys.argv[2])
        return run_job(p['job'], p['cfg'])
    cfg = CONFIG if CONFIG is not None else json.loads(open(sys.argv[1]).read())
    if cfg['stage'] == 'prepare':
        prepare(cfg)
    elif cfg['stage'] == 'dedup':
        dedup(cfg)
    elif cfg['stage'] == 'xai':
        xai(cfg)
    else:
        run_jobs(cfg)


if __name__ == '__main__':
    main()
