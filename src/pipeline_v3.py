"""Colab-ready training & evaluation pipeline for Hackathon IA PUCP 2026."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


# 1. Configuracion y reproducibilidad
BASE = dict(
    name='base',
    epochs=25,
    width=64,
    seeds=[0, 1, 2],
    decoder='base',
    train_from=None,
    clim_days=None,
    dem_feats=False,
    offsets=None,
    derived=False,
    harm12=False,
    arch='base',
    loss='mse',
)

EXPERIMENTS = [
    dict(BASE),
    dict(BASE, name='from_apr', train_from='20240401'),
    dict(BASE, name='clim30', clim_days=30),
    dict(BASE, name='dem5', dem_feats=True),
    dict(BASE, name='deep', decoder='deep'),
]
FINAL = dict(BASE, name='final', seeds=list(range(7)))
BLEND = [
    dict(BASE),
    dict(BASE, name='deep', decoder='deep'),
]

V3 = dict(
    BASE,
    name='v3',
    arch='unet',
    offsets=(-6, -3, -2, -1, 0),
    derived=True,
    harm12=True,
    loss='skill',
    dem_feats='full7',
    epochs=30,
)
EXPERIMENTS_V3 = [
    dict(BASE),
    V3,
    dict(V3, name='v3_mse', loss='mse'),
]

for config in EXPERIMENTS + [FINAL] + BLEND:
    if config['decoder'] not in {'base', 'deep'}:
        raise ValueError(f"Decoder invalido en {config['name']}")
    if config['clim_days'] is not None and config['clim_days'] < 1:
        raise ValueError(f"clim_days invalido en {config['name']}")
for config in EXPERIMENTS_V3 + BLEND:
    if config['arch'] not in {'base', 'unet'}:
        raise ValueError(f"Arquitectura invalida en {config['name']}")
    if config['loss'] not in {'mse', 'skill'}:
        raise ValueError(f"Loss invalida en {config['name']}")
    if (
        config['arch'] == 'unet'
        and config.get('offsets') is not None
        and 0 not in config['offsets']
    ):
        raise ValueError(
            f"{config['name']} requiere offsets con 0 para el skip GFS en t"
        )

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
BATCH_SIZE = 32
VARS = ['RH', 'T', 'U', 'V']
OFFICIAL = {'RH': 25.360, 'T': 2.0652, 'U': 2.6776, 'V': 2.0876}
OFFICIAL_T = torch.tensor([OFFICIAL[name] for name in VARS], dtype=torch.float32, device=DEV)

RESULT_COLUMNS = [
    'exp', 'tag', 'seed', 'device', 'best_ep', 'epochs', 'score',
    'rmse_RH', 'rmse_T', 'rmse_U', 'rmse_V', 'width', 'seeds',
    'decoder', 'train_from', 'clim_days', 'dem_feats', 'arch', 'loss',
    'offsets', 'derived', 'harm12', 'seconds_per_epoch',
]


def parse_args():
    parser = argparse.ArgumentParser(description='Hackathon IA PUCP 2026 v3 pipeline')
    parser.add_argument('--data-dir', default='/content/drive/MyDrive/hackathon-ia-pucp-2026')
    parser.add_argument('--output-dir', default='/content/drive/MyDrive/hackathon-ia-pucp-2026/outputs')
    parser.add_argument(
        '--mode',
        default='v3_explore',
        choices=['explore', 'final', 'blend', 'v3_explore', 'v3_final'],
    )
    parser.add_argument('--quick', action='store_true', help='Run 2 epochs per experiment')
    return parser.parse_args()


# Globals initialized in main()
DATA_DIR = Path('.')
OUTPUT_DIR = Path('.')
OUT_DIR = Path('./checkpoints')
RESULTS_PATH = OUT_DIR / 'results.csv'
SUMMARY_PATH = OUTPUT_DIR / 'explore_summary.csv'
V3_SUMMARY_PATH = OUTPUT_DIR / 'v3_summary.csv'
QUICK = False
MODE = 'v3_explore'

Xtr = Ytr = ttr = Xte = tte = dem = None
val = trn = None
clim_rmse_val = None
Wtr = Wte = ACTIVE_WTR = ACTIVE_WTE = None
ACTIVE_INPUT_KEY = None
LAT = LON = GRID_T = None


def find(name: str) -> str:
    candidate = DATA_DIR / name
    if candidate.is_file():
        return str(candidate)
    hits = list(DATA_DIR.rglob(name))
    if hits:
        return str(hits[0])
    raise FileNotFoundError(f"No encuentro '{name}' en {DATA_DIR}")


hour = lambda t: np.array([int(k[-2:]) for k in t])


def climatology(Y, t):
    h = hour(t)
    return np.stack([Y[h == k].mean(0) for k in range(24)])


def local_score(pred, true):
    rmse = np.sqrt(((pred - true) ** 2).mean(axis=(0, 1, 2)))
    per_var = {name: float(value) for name, value in zip(VARS, rmse)}
    return float(1 - (rmse / clim_rmse_val).mean()), per_var


def official_score(rmse):
    return float(1 - sum(rmse[key] / OFFICIAL[key] for key in OFFICIAL) / 4)


def windows(X, t):
    ts = pd.to_datetime(t, format='%Y%m%d%H')
    pos = {k: i for i, k in enumerate(ts)}
    out = np.empty((len(X), 3) + X.shape[1:], np.float32)
    for i, k in enumerate(ts):
        for j, lag in enumerate([2, 1, 0]):
            idx = pos.get(k - pd.Timedelta(hours=lag), None)
            out[i, j] = X[idx] if idx is not None else X[i]
    return out


def nearest_offset_indices(t, offsets):
    timestamps = pd.to_datetime(t, format='%Y%m%d%H')
    positions = {timestamp: i for i, timestamp in enumerate(timestamps)}
    out = np.empty((len(timestamps), len(offsets)), dtype=np.int64)
    for i, timestamp in enumerate(timestamps):
        for j, offset in enumerate(offsets):
            step = 1 if offset > 0 else -1
            found = None
            for distance in range(abs(int(offset)), -1, -1):
                candidate = timestamp + pd.Timedelta(hours=step * distance)
                if candidate in positions:
                    found = positions[candidate]
                    break
            out[i, j] = i if found is None else found
    return out


def build_model_inputs(X, t, config):
    offsets = config.get('offsets')
    derived = config.get('derived', False)
    if offsets is None and not derived:
        return windows(X, t)

    if offsets is None:
        frames = windows(X, t)
    else:
        indices = nearest_offset_indices(t, offsets)
        frames = X[indices]
    n, n_frames, height, width, channels = frames.shape
    features = frames.transpose(0, 2, 3, 1, 4).reshape(
        n, height, width, n_frames * channels
    )
    if derived:
        previous_idx = nearest_offset_indices(t, [-1])[:, 0]
        previous = X[previous_idx]
        wind_speed = np.sqrt(X[..., 2] ** 2 + X[..., 3] ** 2)[..., None]
        delta_rh = (X[..., 0] - previous[..., 0])[..., None]
        delta_t = (X[..., 1] - previous[..., 1])[..., None]
        features = np.concatenate([features, wind_speed, delta_rh, delta_t], axis=-1)
    return features.astype(np.float32, copy=False)


def set_active_inputs(config):
    global ACTIVE_WTR, ACTIVE_WTE, ACTIVE_INPUT_KEY
    if config.get('offsets') is None and not config.get('derived', False):
        ACTIVE_WTR, ACTIVE_WTE = Wtr, Wte
    else:
        ACTIVE_WTR = build_model_inputs(Xtr, ttr, config)
        ACTIVE_WTE = build_model_inputs(Xte, tte, config)
    ACTIVE_INPUT_KEY = (
        tuple(config.get('offsets')) if config.get('offsets') is not None else None,
        bool(config.get('derived', False)),
    )


def make_dem_tensor(use_features):
    dem_float = dem.astype(np.float32)
    if use_features == 'full7':
        grad_rows, grad_cols = np.gradient(dem_float)
        laplacian = np.gradient(grad_rows, axis=0) + np.gradient(grad_cols, axis=1)
        dem_features = np.stack(
            [dem_float, grad_rows, grad_cols,
             np.sqrt(grad_rows ** 2 + grad_cols ** 2), laplacian, LAT, LON],
            axis=0,
        )
        feature_means = dem_features.mean(axis=(1, 2), keepdims=True)
        feature_stds = np.maximum(dem_features.std(axis=(1, 2), keepdims=True), 1e-8)
        return torch.tensor(((dem_features - feature_means) / feature_stds)[None], dtype=torch.float32)
    if use_features:
        from scipy.ndimage import uniform_filter

        grad_rows = np.gradient(dem_float, axis=0)
        grad_cols = np.gradient(dem_float, axis=1)
        slope = np.sqrt(grad_rows ** 2 + grad_cols ** 2)
        local_relief = dem_float - uniform_filter(dem_float, size=5, mode='nearest')
        dem_features = np.stack([dem_float, grad_rows, grad_cols, slope, local_relief], axis=0)
        feature_means = dem_features.mean(axis=(1, 2), keepdims=True)
        feature_stds = np.maximum(dem_features.std(axis=(1, 2), keepdims=True), 1e-8)
        return torch.tensor(((dem_features - feature_means) / feature_stds)[None], dtype=torch.float32)

    return torch.tensor((dem - dem.mean()) / dem.std(), dtype=torch.float32)[None, None]


class ResBlock(nn.Module):
    def __init__(self, c, d):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=d, dilation=d)
        self.conv2 = nn.Conv2d(c, c, 3, padding=d, dilation=d)

    def forward(self, x):
        residual = F.gelu(self.conv1(x))
        residual = self.conv2(residual)
        return F.gelu(x + residual)


class SE(nn.Module):
    def __init__(self, ch, r=8):
        super().__init__()
        hidden = max(ch // r, 8)
        self.f = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(ch, hidden),
            nn.GELU(),
            nn.Linear(hidden, ch),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.f(x)[:, :, None, None]


class ResSE(nn.Module):
    def __init__(self, cin, cout, p=0.0):
        super().__init__()
        self.sc = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.dp = nn.Dropout2d(p) if p > 0 else nn.Identity()
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.se = SE(cout)

    def forward(self, x):
        y = self.dp(F.gelu(self.b1(self.c1(x))))
        y = self.se(self.b2(self.c2(y)))
        return F.gelu(self.sc(x) + y)


class Net(nn.Module):
    def __init__(self, grid, dem_norm, decoder, w=64, config=None):
        super().__init__()
        config = config or {}
        self.arch = config.get('arch', 'base')
        self.harm12 = config.get('harm12', False)
        self.offsets = config.get('offsets')
        self.derived = config.get('derived', False)
        if self.arch == 'unet' and self.offsets is not None and 0 not in self.offsets:
            raise ValueError("La U-Net requiere offsets con 0 para el skip GFS en t")
        frame_count = len(self.offsets) if self.offsets is not None else 3
        input_channels = frame_count * 4 + (3 if self.derived else 0)
        time_channels = 4 if self.harm12 else 2
        self.register_buffer('grid', grid)
        self.register_buffer('dem', dem_norm)
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))
        if self.arch == 'unet':
            self.enc = nn.Sequential(
                nn.Conv2d(input_channels + time_channels, w, 3, padding=1, bias=False),
                nn.BatchNorm2d(w),
                nn.GELU(),
                ResSE(w, w),
                ResSE(w, w),
            )
            fusion_channels = w + 4 + time_channels + self.dem.shape[1] + self.static.shape[1]
            self.e1 = ResSE(fusion_channels, w, p=0.10)
            self.e2 = ResSE(w, 2 * w, p=0.10)
            self.bottleneck = ResSE(2 * w, 2 * w, p=0.10)
            self.d2 = ResSE(4 * w, w, p=0.10)
            self.d1 = ResSE(2 * w, w, p=0.05)
            self.out = nn.Conv2d(w, 4, 1)
        else:
            self.enc = nn.Sequential(
                nn.Conv2d(input_channels + time_channels, w, 3, padding=1),
                nn.GELU(),
                nn.Conv2d(w, w, 3, padding=1),
                nn.GELU(),
            )
            n_static = self.dem.shape[1] + self.static.shape[1]
            if decoder == 'deep':
                decoder_layers = [
                    nn.Conv2d(w + n_static, w, 3, padding=1),
                    nn.GELU(),
                    *(ResBlock(w, dilation) for dilation in [1, 2, 4, 8]),
                    nn.Conv2d(w, 4, 1),
                ]
            else:
                decoder_layers = [
                    nn.Conv2d(w + n_static, w, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(w, w, 3, padding=1),
                    nn.GELU(),
                    nn.Conv2d(w, 4, 1),
                ]
            self.dec = nn.Sequential(*decoder_layers)

    def _time_maps(self, h, height, width):
        angles = [2 * np.pi * h / 24]
        if self.harm12:
            angles.append(2 * np.pi * h / 12)
        maps = []
        for angle in angles:
            maps.extend([torch.sin(angle), torch.cos(angle)])
        return torch.stack(maps, 1)[..., None, None].expand(h.shape[0], len(maps), height, width)

    def _gfs_current(self, x):
        frame_index = 2 if self.offsets is None else self.offsets.index(0)
        if x.ndim == 5:
            return x[:, frame_index].permute(0, 3, 1, 2)
        start = frame_index * 4
        return x[..., start:start + 4].permute(0, 3, 1, 2)

    def forward(self, x, h):
        B = x.shape[0]
        original_x = x
        if x.ndim == 5:
            x = x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13)
        else:
            x = x.permute(0, 3, 1, 2)
        hh = self._time_maps(h, 17, 13)
        f = self.enc(torch.cat([x, hh], 1))
        f = F.grid_sample(f, self.grid.expand(B, -1, -1, -1), align_corners=True)
        if self.arch == 'unet':
            high_time = self._time_maps(h, 70, 35)
            gfs_current = F.grid_sample(
                self._gfs_current(original_x),
                self.grid.expand(B, -1, -1, -1),
                align_corners=True,
            )
            f = torch.cat([
                f,
                gfs_current,
                high_time,
                self.dem.expand(B, -1, -1, -1),
                self.static.expand(B, -1, -1, -1),
            ], 1)
            e1_in = F.pad(f, (0, 1, 1, 1))
            e1 = self.e1(e1_in)
            e2 = self.e2(F.avg_pool2d(e1, 2))
            bottleneck = self.bottleneck(F.avg_pool2d(e2, 2))
            d2 = self.d2(torch.cat([
                F.interpolate(bottleneck, scale_factor=2, mode='bilinear', align_corners=False),
                e2,
            ], 1))
            d1 = self.d1(torch.cat([
                F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False),
                e1,
            ], 1))
            return self.out(d1)[:, :, 1:71, 0:35].permute(0, 2, 3, 1)
        f = torch.cat([f, self.dem.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)], 1)
        return self.dec(f).permute(0, 2, 3, 1)


def save_checkpoint(path, model, opt, sched, epoch, score, stats, config):
    ckpt = {
        'epoch': epoch,
        'score': None if score is None else float(score),
        'model_state': model.state_dict(),
        'opt_state': opt.state_dict(),
        'sched_state': sched.state_dict(),
        'config': {k: v.copy() if isinstance(v, list) else v for k, v in config.items()},
        'stats': {k: v for k, v in stats.items() if isinstance(v, np.ndarray)},
    }
    torch.save(ckpt, path)


def load_checkpoint(path, model, opt=None, sched=None, device=DEV):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    if opt is not None and 'opt_state' in ckpt:
        opt.load_state_dict(ckpt['opt_state'])
    if sched is not None and 'sched_state' in ckpt:
        sched.load_state_dict(ckpt['sched_state'])
    return ckpt


def to_t(a):
    return torch.tensor(a, dtype=torch.float32, device=DEV)


def make_stats(idx, config):
    idx = np.asarray(idx, dtype=int)
    if idx.size == 0:
        raise ValueError("No hay indices para calcular las estadisticas")

    x_train, y_train, t_train = Xtr[idx], Ytr[idx], ttr[idx]
    mu_x = x_train.mean((0, 1, 2))
    sd_x = x_train.std((0, 1, 2))
    climate_idx = np.arange(len(y_train))
    if config['clim_days'] is not None:
        dates = pd.to_datetime(t_train, format='%Y%m%d%H').normalize()
        cutoff = dates.max() - pd.Timedelta(days=config['clim_days'] - 1)
        climate_idx = np.flatnonzero(dates >= cutoff)
        if climate_idx.size == 0:
            raise ValueError(f"No hay datos recientes para {config['name']}")

    clim = climatology(y_train[climate_idx], t_train[climate_idx])
    assert np.isfinite(clim).all(), f"Climatologia no finita en {config['name']}"
    anom_sd = (y_train - clim[hour(t_train)]).std((0, 1, 2))
    return {
        'mu_x': mu_x,
        'sd_x': sd_x,
        'clim': clim,
        'anom_sd': anom_sd,
        'CLIM_t': to_t(clim),
        'ASD_t': to_t(anom_sd),
    }


def make_run_stats(idx, config):
    stats = make_stats(idx, config)
    if config.get('offsets') is not None or config.get('derived', False):
        key = (
            tuple(config.get('offsets')) if config.get('offsets') is not None else None,
            bool(config.get('derived', False)),
        )
        if ACTIVE_INPUT_KEY != key:
            set_active_inputs(config)
        x_features = ACTIVE_WTR[np.asarray(idx, dtype=int)]
        if x_features.ndim != 4:
            raise ValueError(f"Se esperaban features 4D para {config['name']}")
        stats['mu_features'] = x_features.mean(axis=(0, 1, 2))
        stats['sd_features'] = np.maximum(x_features.std(axis=(0, 1, 2)), 1e-8)
    return stats


def training_indices(idx, config):
    idx = np.asarray(idx, dtype=int)
    if config['train_from'] is not None:
        idx = idx[ttr[idx] >= config['train_from']]
    if idx.size == 0:
        raise ValueError(f"No hay muestras de entrenamiento para {config['name']}")
    return idx


def prep(W, t, stats):
    if 'mu_features' in stats:
        x = to_t((W - stats['mu_features']) / stats['sd_features'])
    else:
        x = to_t((W - stats['mu_x']) / stats['sd_x'])
    return x, torch.tensor(hour(t), dtype=torch.long, device=DEV)


def predict(model, W, t, stats, bs=128):
    model.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(W), bs):
            x, h = prep(W[s:s + bs], t[s:s + bs], stats)
            out.append((stats['CLIM_t'][h] + model(x, h.float()) * stats['ASD_t']).cpu().numpy())
    return np.concatenate(out)


def append_result(result, config):
    row = {key: result.get(key) for key in RESULT_COLUMNS}
    row.update({
        key: json.dumps(value) if isinstance(value, list) else value
        for key, value in config.items()
        if key in RESULT_COLUMNS and key != 'epochs'
    })
    pd.DataFrame([row], columns=RESULT_COLUMNS).to_csv(
        RESULTS_PATH,
        mode='a',
        header=not RESULTS_PATH.exists(),
        index=False,
    )


def run(seed, train_idx, stats, use_val, tag, config, dem_t):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = Net(GRID_T, dem_t, decoder=config['decoder'], w=config['width'], config=config).to(DEV)
    if config.get('arch', 'base') == 'unet':
        print(f"{config['name']} · parametros {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    train_idx = np.asarray(train_idx, dtype=int)
    epochs = 2 if QUICK else config['epochs']
    total_steps = epochs * int(np.ceil(len(train_idx) / BATCH_SIZE))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=total_steps)
    ckpt_path = OUT_DIR / f"{config['name']}_{tag}_seed{seed}.pt"

    itr = train_idx.copy()
    best = -9e9
    best_ep = 0
    best_rmse = None
    elapsed_epochs = 0.0

    for ep in range(epochs):
        model.train()
        np.random.shuffle(itr)
        t0 = time.time()
        loss_total = 0.0
        samples_seen = 0
        for s in range(0, len(itr), BATCH_SIZE):
            batch = itr[s:s + BATCH_SIZE]
            x, h = prep(ACTIVE_WTR[batch], ttr[batch], stats)
            y = (to_t(Ytr[batch]) - stats['CLIM_t'][h]) / stats['ASD_t']
            output = model(x, h.float())
            if config.get('loss', 'mse') == 'skill':
                error = (output - y) * stats['ASD_t'] / OFFICIAL_T
                mse = (error ** 2).mean(dim=(0, 1, 2))
                loss = 0.7 * torch.sqrt(mse + 1e-6).mean() + 0.3 * mse.mean()
            else:
                loss = F.mse_loss(output, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_total += float(loss.item()) * len(batch)
            samples_seen += len(batch)

        train_loss = loss_total / samples_seen
        marker = ''
        if use_val:
            score, per_var = local_score(predict(model, ACTIVE_WTR[val], ttr[val], stats), Ytr[val])
            if score > best:
                best = score
                best_ep = ep + 1
                best_rmse = per_var
                save_checkpoint(ckpt_path, model, opt, sched, best_ep, best, stats, config)
                marker = ' *saved*'
            rmse_log = {name: round(value, 3) for name, value in per_var.items()}
            val_log = f" · val {score:.4f} · RMSE {rmse_log}"
        else:
            val_log = ''
        epoch_seconds = time.time() - t0
        elapsed_epochs += epoch_seconds
        if ep + 1 in {1, 5, 10, 15, 20, 25, 30} or marker:
            print(
                f"{config['name']} · fase {tag} · seed {seed} · epoca {ep + 1:02d} "
                f"· train_loss {train_loss:.4f}{val_log} · {epoch_seconds:.1f}s{marker}"
            )

    if not use_val:
        best_ep = epochs
        save_checkpoint(ckpt_path, model, opt, sched, best_ep, None, stats, config)

    result = {
        'exp': config['name'],
        'tag': tag,
        'seed': int(seed),
        'device': DEV,
        'best_ep': int(best_ep),
        'epochs': int(epochs),
        'seconds_per_epoch': float(elapsed_epochs / epochs),
        'score': None if not use_val else float(best),
        **{f'rmse_{name}': None if best_rmse is None else float(best_rmse[name]) for name in VARS},
        'checkpoint': str(ckpt_path),
        'config': config,
    }
    append_result(result, config)
    return result


def load_model(result, dem_t):
    config = result['config']
    model = Net(GRID_T, dem_t, decoder=config['decoder'], w=config['width'], config=config).to(DEV)
    loaded = load_checkpoint(result['checkpoint'], model)
    return model, loaded


def write_submission(P_test, path):
    if P_test.shape != (792, 70, 35, 4):
        raise ValueError(f"Forma inesperada para P_test: {P_test.shape}")

    template = pd.read_csv(find('sample_submission.csv'))
    submission = template.copy()
    id_parts = submission['id'].str.split('_', n=2, expand=True)
    submission_time = id_parts[0].astype(str)
    row_idx = id_parts[1].astype(int).to_numpy()
    col_idx = id_parts[2].astype(int).to_numpy()

    time_to_index = {timestamp: i for i, timestamp in enumerate(tte)}
    time_idx = submission_time.map(time_to_index)
    if time_idx.isna().any():
        missing_times = submission_time[time_idx.isna()].unique().tolist()
        raise ValueError(f"Faltan timestamps de test en la plantilla: {missing_times[:10]}")
    time_idx = time_idx.to_numpy(dtype=int)
    if (
        (row_idx < 0).any() or (row_idx >= P_test.shape[1]).any()
        or (col_idx < 0).any() or (col_idx >= P_test.shape[2]).any()
    ):
        raise ValueError("La plantilla contiene indices de grilla fuera de rango")

    submission[VARS] = P_test[time_idx, row_idx, col_idx]
    submission['RH'] = submission['RH'].clip(0, 100)
    submission[VARS] = submission[VARS].round(3)

    if len(submission) != 646800:
        raise ValueError(f"Se esperaban 646800 filas en la submission, hay {len(submission)}")
    if list(submission.columns) != ['id', 'RH', 'T', 'U', 'V']:
        raise ValueError(f"Columnas inesperadas: {list(submission.columns)}")
    if not submission['id'].equals(template['id']):
        raise ValueError("Los IDs cambiaron respecto de la plantilla")
    if not np.isfinite(submission[VARS].to_numpy()).all():
        raise ValueError("La submission contiene NaN o infinitos")
    if not submission['RH'].between(0, 100).all():
        raise ValueError("RH fuera de 0-100")
    if not submission['T'].between(250, 320).all():
        raise ValueError("T fuera de 250-320 K")

    submission.to_csv(path, index=False)
    print(f"Submission guardada -> {path}")


def run_phase_a(config):
    idx_trn = training_indices(np.where(trn)[0], config)
    set_active_inputs(config)
    stats = make_run_stats(idx_trn, config)
    dem_t = make_dem_tensor(config['dem_feats'])
    results = [run(seed, idx_trn, stats, True, 'A', config, dem_t) for seed in config['seeds']]
    scores = [result['score'] for result in results]
    predictions = []
    for result in results:
        model, checkpoint = load_model(result, dem_t)
        pred_val = predict(model, ACTIVE_WTR[val], ttr[val], stats)
        score, _ = local_score(pred_val, Ytr[val])
        if not np.isclose(score, checkpoint['score'], atol=1e-6):
            raise RuntimeError(f"Score recargado no coincide ({score:.8f} vs {checkpoint['score']:.8f})")
        predictions.append(pred_val)

    mean_score = float(np.mean(scores))
    val_prediction = np.mean(predictions, axis=0)
    val_prediction[..., 0] = np.clip(val_prediction[..., 0], 0, 100)
    ensemble_score, ensemble_rmse = local_score(val_prediction, Ytr[val])
    official_ensemble_score = official_score(ensemble_rmse)
    np.save(OUT_DIR / f"valpred_{config['name']}.npy", val_prediction)
    append_result({
        'exp': config['name'],
        'tag': 'A_ENS',
        'seed': None,
        'device': DEV,
        'best_ep': None,
        'epochs': 2 if QUICK else config['epochs'],
        'score': ensemble_score,
        **{f'rmse_{name}': ensemble_rmse[name] for name in VARS},
    }, config)
    print(
        f"Resumen {config['name']} · media_ind={mean_score:.4f} "
        f"± {np.std(scores):.4f} · ensamble={ensemble_score:.4f} "
        f"· val_oficial={official_ensemble_score:.4f} · RMSE={ensemble_rmse}"
    )
    return {
        'exp': config['name'],
        'n_seeds': len(scores),
        'mean_score': mean_score,
        'std_score': float(np.std(scores)),
        'ens_score': ensemble_score,
        'val_local': ensemble_score,
        'val_oficial': official_ensemble_score,
        'seconds_per_epoch': float(np.mean([r['seconds_per_epoch'] for r in results])),
        **{f'rmse_{name}': ensemble_rmse[name] for name in VARS},
        **{k: v for k, v in config.items() if k != 'name'},
    }


def run_explore():
    rows = [run_phase_a(config) for config in EXPERIMENTS]
    base_row = next(row for row in rows if row['exp'] == 'base')
    for row in rows:
        row['d_mean'] = row['mean_score'] - base_row['mean_score']
        row['d_ens'] = row['ens_score'] - base_row['ens_score']
        row['d_oficial'] = row['val_oficial'] - base_row['val_oficial']
        row['passes_rule'] = bool(
            row['d_ens'] >= 0.005
            and row['rmse_U'] <= base_row['rmse_U']
            and row['rmse_V'] <= base_row['rmse_V']
        )
    print(pd.DataFrame(rows)[[
        'exp', 'mean_score', 'ens_score', 'val_oficial', 'd_oficial',
        'd_ens', 'rmse_U', 'rmse_V', 'passes_rule',
    ]].round(4).to_string(index=False))
    pd.DataFrame(rows).to_csv(SUMMARY_PATH, index=False)
    print(f"Tabla de exploracion guardada -> {SUMMARY_PATH}")


def find_artifact(name):
    local_path = OUT_DIR / name
    if local_path.is_file():
        return local_path
    return None


def load_prediction_cache(name, expected_shape):
    path = find_artifact(name)
    if path is None:
        return None
    prediction = np.load(path)
    if prediction.shape != expected_shape or not np.isfinite(prediction).all():
        return None
    prediction[..., 0] = np.clip(prediction[..., 0], 0, 100)
    print(f"Prediccion reutilizada -> {path}")
    return prediction


def val_predictions(config):
    cached = load_prediction_cache(f"valpred_{config['name']}.npy", (int(val.sum()), 70, 35, 4))
    if cached is not None:
        return cached

    set_active_inputs(config)
    idx = training_indices(np.where(trn)[0], config)
    stats = make_run_stats(idx, config)
    dem_t = make_dem_tensor(config['dem_feats'])
    predictions = []

    for seed in config['seeds']:
        checkpoint_path = find_artifact(f"{config['name']}_A_seed{seed}.pt")
        reused = False
        if checkpoint_path is not None:
            model = Net(GRID_T, dem_t, decoder=config['decoder'], w=config['width'], config=config).to(DEV)
            checkpoint = load_checkpoint(checkpoint_path, model)
            prediction = predict(model, ACTIVE_WTR[val], ttr[val], stats)
            score, _ = local_score(prediction, Ytr[val])
            expected_score = checkpoint.get('score')
            reused = expected_score is not None and np.isclose(score, expected_score, atol=1e-4)

        if checkpoint_path is None or not reused:
            result = run(seed, idx, stats, True, 'A', config, dem_t)
            model, _ = load_model(result, dem_t)
            prediction = predict(model, ACTIVE_WTR[val], ttr[val], stats)
            print(f"BLEND · {config['name']} seed {seed}: entrenado")
        else:
            print(f"BLEND · {config['name']} seed {seed}: reutilizado")
        predictions.append(prediction)

    ensemble_prediction = np.mean(predictions, axis=0)
    ensemble_prediction[..., 0] = np.clip(ensemble_prediction[..., 0], 0, 100)
    ensemble_score, ensemble_rmse = local_score(ensemble_prediction, Ytr[val])
    print(f"BLEND · val {config['name']} local={ensemble_score:.4f} oficial={official_score(ensemble_rmse):.4f}")
    np.save(OUT_DIR / f"valpred_{config['name']}.npy", ensemble_prediction)
    return ensemble_prediction


def simplex_grid(model_count, step=0.25):
    units = round(1 / step)

    def compositions(total, parts):
        if parts == 1:
            yield (total,)
            return
        for value in range(total + 1):
            for remainder in compositions(total - value, parts - 1):
                yield (value,) + remainder

    return [np.asarray(values, dtype=float) / units for values in reversed(list(compositions(units, model_count)))]


def blend_predictions(configs, blend_label, blend_output):
    names = [config['name'] for config in configs]
    validation_predictions = [val_predictions(config) for config in configs]
    member_metrics = [local_score(p, Ytr[val]) for p in validation_predictions]
    candidates = simplex_grid(len(configs))
    weights = {}
    P_blend = np.empty_like(validation_predictions[0])

    for variable_idx, variable in enumerate(VARS):
        rmse_by_weight = [
            float(np.sqrt(np.mean((
                sum(w * p[..., variable_idx] for w, p in zip(c, validation_predictions))
                - Ytr[val][..., variable_idx]
            ) ** 2)))
            for c in candidates
        ]
        chosen = candidates[int(np.argmin(rmse_by_weight))]
        weights[variable] = {name: float(w) for name, w in zip(names, chosen)}
        P_blend[..., variable_idx] = sum(w * p[..., variable_idx] for w, p in zip(chosen, validation_predictions))

    blend_score, blend_rmse = local_score(P_blend, Ytr[val])
    blend_official = official_score(blend_rmse)
    print(pd.DataFrame({
        'variable': VARS,
        **{f'w_{name}': [weights[var][name] for var in VARS] for name in names},
        'rmse': [blend_rmse[v] for v in VARS],
    }).round(4).to_string(index=False))
    print(f"{blend_label} · mezcla local {blend_score:.4f} | val_oficial {blend_official:.4f} | RMSE {blend_rmse}")
    with open(OUTPUT_DIR / 'blend_weights.json', 'w', encoding='utf-8') as f:
        json.dump(weights, f, indent=2)

    test_predictions = {}
    for config in configs:
        name = config['name']
        print(f"{time.strftime('%H:%M:%S')} · Fase B · {name}")
        cached = load_prediction_cache(f"testpred_{name}.npy", (len(Xte), 70, 35, 4))
        if cached is None:
            set_active_inputs(config)
            idx_all = training_indices(np.arange(len(Xtr)), config)
            stats = make_run_stats(idx_all, config)
            dem_t = make_dem_tensor(config['dem_feats'])
            results = [run(seed, idx_all, stats, False, 'B', config, dem_t) for seed in config['seeds']]
            preds = [predict(load_model(r, dem_t)[0], ACTIVE_WTE, tte, stats) for r in results]
            cached = np.mean(preds, axis=0)
            cached[..., 0] = np.clip(cached[..., 0], 0, 100)
            np.save(OUT_DIR / f"testpred_{name}.npy", cached)
        test_predictions[name] = cached
        member_path = OUTPUT_DIR / (f"submission_B_{name}.csv" if blend_label == 'BLEND' else f"submission_{name}_B.csv")
        write_submission(cached, member_path)

    P_test_blend = np.empty_like(test_predictions[names[0]])
    for variable_idx, variable in enumerate(VARS):
        P_test_blend[..., variable_idx] = sum(weights[variable][name] * test_predictions[name][..., variable_idx] for name in names)
    P_test_blend[..., 0] = np.clip(P_test_blend[..., 0], 0, 100)
    write_submission(P_test_blend, OUTPUT_DIR / blend_output)


def recorded_epoch_seconds(name):
    if not RESULTS_PATH.exists():
        return np.nan
    results = pd.read_csv(RESULTS_PATH)
    if not {'exp', 'tag', 'seconds_per_epoch'}.issubset(results.columns):
        return np.nan
    rows = results[(results['exp'] == name) & (results['tag'] == 'A')]
    return np.nan if rows.empty else float(rows['seconds_per_epoch'].dropna().mean())


def run_v3_explore():
    rows = []
    for config in EXPERIMENTS_V3:
        prediction = val_predictions(config)
        val_local, rmse = local_score(prediction, Ytr[val])
        rows.append({
            'name': config['name'],
            'val_local': val_local,
            'val_oficial': official_score(rmse),
            **{f'rmse_{name}': rmse[name] for name in VARS},
            'seg_epoca': recorded_epoch_seconds(config['name']),
        })

    base_row = next(row for row in rows if row['name'] == 'base')
    for row in rows:
        row['d_oficial'] = row['val_oficial'] - base_row['val_oficial']
        row['passes'] = bool(
            row['d_oficial'] >= 0.004
            and all(row[f'rmse_{v}'] <= 1.02 * base_row[f'rmse_{v}'] for v in VARS)
        )

    summary = pd.DataFrame(rows)[[
        'name', 'val_local', 'val_oficial', 'd_oficial',
        *[f'rmse_{name}' for name in VARS], 'seg_epoca', 'passes',
    ]]
    summary.to_csv(V3_SUMMARY_PATH, index=False)
    print(summary.round(4).to_string(index=False))
    print(f"Resumen V3 guardado -> {V3_SUMMARY_PATH}")


def best_v3_config():
    if V3_SUMMARY_PATH.is_file():
        summary = pd.read_csv(V3_SUMMARY_PATH)
        candidates = summary[summary['name'].astype(str).str.startswith('v3')]
        if not candidates.empty:
            if 'passes' in candidates.columns and candidates['passes'].any():
                candidates = candidates[candidates['passes']]
            selected_name = candidates.sort_values('val_oficial', ascending=False).iloc[0]['name']
            return next(config for config in EXPERIMENTS_V3 if config['name'] == selected_name)
    return dict(V3)


def run_v3_final():
    selected = best_v3_config()
    configs = [selected, dict(BASE), dict(BASE, name='deep', decoder='deep')]
    print(f"V3 final · mejor modelo seleccionado: {selected['name']}")
    blend_predictions(configs, 'V3_BLEND', 'submission_v3_blend.csv')


def run_final():
    run_phase_a(FINAL)
    idx_all = training_indices(np.arange(len(Xtr)), FINAL)
    stats = make_stats(idx_all, FINAL)
    dem_t = make_dem_tensor(FINAL['dem_feats'])
    cached = load_prediction_cache(f"testpred_{FINAL['name']}.npy", (len(Xte), 70, 35, 4))
    if cached is None:
        results = [run(seed, idx_all, stats, False, 'B', FINAL, dem_t) for seed in FINAL['seeds']]
        preds = [predict(load_model(r, dem_t)[0], Wte, tte, stats) for r in results]
        cached = np.mean(preds, axis=0)
        cached[..., 0] = np.clip(cached[..., 0], 0, 100)
        np.save(OUT_DIR / f"testpred_{FINAL['name']}.npy", cached)
    write_submission(cached, OUTPUT_DIR / f"submission_{FINAL['name']}.csv")


def main():
    global DATA_DIR, OUTPUT_DIR, OUT_DIR, RESULTS_PATH, SUMMARY_PATH, V3_SUMMARY_PATH
    global QUICK, MODE
    global Xtr, Ytr, ttr, Xte, tte, dem, val, trn, clim_rmse_val
    global Wtr, Wte, ACTIVE_WTR, ACTIVE_WTE, LAT, LON, GRID_T

    args = parse_args()
    DATA_DIR = Path(args.data_dir)
    OUTPUT_DIR = Path(args.output_dir)
    OUT_DIR = OUTPUT_DIR / 'checkpoints'
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH = OUT_DIR / 'results.csv'
    SUMMARY_PATH = OUTPUT_DIR / 'explore_summary.csv'
    V3_SUMMARY_PATH = OUTPUT_DIR / 'v3_summary.csv'
    QUICK = args.quick or (os.environ.get('QUICK') == '1')
    MODE = args.mode

    reported_epochs = (
        2 if QUICK else
        max(c['epochs'] for c in EXPERIMENTS_V3)
        if MODE in {'v3_explore', 'v3_final'}
        else BASE['epochs']
    )
    print(f"Data: {DATA_DIR} | Output: {OUTPUT_DIR} | Device: {DEV} | Mode: {MODE} | Epochs: {reported_epochs}")

    tr = np.load(find('train.npz'))
    te = np.load(find('test.npz'))
    st = np.load(find('static.npz'))

    Xtr, Ytr, ttr = tr['X'], tr['Y'], tr['times'].astype(str)
    Xte, tte = te['X'], te['times'].astype(str)
    dem = st['dem']

    val = ttr >= '2024061600'
    trn = ~val
    clim_trn = climatology(Ytr[trn], ttr[trn])
    clim_rmse_val = np.sqrt(((clim_trn[hour(ttr[val])] - Ytr[val]) ** 2).mean(axis=(0, 1, 2)))
    print('Baseline 1 · climatologia:', local_score(clim_trn[hour(ttr[val])], Ytr[val]))

    Wtr, Wte = windows(Xtr, ttr), windows(Xte, tte)
    ACTIVE_WTR, ACTIVE_WTE = Wtr, Wte

    glat, glon = st['gfs_lats'], st['gfs_lons']
    wlat, wlon = st['wrf_lats'], st['wrf_lons']
    LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    GRID_T = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)

    if MODE == 'explore':
        run_explore()
    elif MODE == 'final':
        run_final()
    elif MODE == 'blend':
        blend_predictions(BLEND, 'BLEND', 'submission_blend.csv')
    elif MODE == 'v3_explore':
        run_v3_explore()
    else:
        run_v3_final()


if __name__ == '__main__':
    main()
