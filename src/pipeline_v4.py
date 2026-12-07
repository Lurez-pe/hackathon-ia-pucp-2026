"""V4 pipeline: symmetric GFS context, orographic wind-terrain features, CBAM & Dilated ResNet."""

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
from scipy.ndimage import uniform_filter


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
    spatial_attn=False,
    oro_feats=False,
    weight_decay=1e-4,
)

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

V4_UNET = dict(
    BASE,
    name='v4_unet',
    arch='unet',
    offsets=(-6, -3, -1, 0, 1, 3, 6),
    derived='v4',
    harm12=True,
    loss='skill',
    dem_feats='full9',
    spatial_attn=True,
    oro_feats=True,
    weight_decay=3e-4,
    epochs=30,
)

V4_HR = dict(
    V4_UNET,
    name='v4_hr',
    arch='hr_resnet',
    width=64,
    epochs=30,
)

EXPERIMENTS_V4 = [V3, V4_UNET, V4_HR]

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
    'offsets', 'derived', 'harm12', 'spatial_attn', 'oro_feats', 'seconds_per_epoch',
]


def parse_args():
    parser = argparse.ArgumentParser(description='Hackathon IA PUCP 2026 V4 pipeline')
    parser.add_argument('--data-dir', default='/content/drive/MyDrive/hackathon-ia-pucp-2026')
    parser.add_argument('--output-dir', default='/content/drive/MyDrive/hackathon-ia-pucp-2026/outputs')
    parser.add_argument('--mode', default='v4_explore', choices=['v4_explore', 'v4_final'])
    parser.add_argument('--quick', action='store_true', help='Run 2 epochs per experiment')
    return parser.parse_args()


DATA_DIR = Path('.')
OUTPUT_DIR = Path('.')
OUT_DIR = Path('./checkpoints')
RESULTS_PATH = OUT_DIR / 'results_v4.csv'
V4_SUMMARY_PATH = OUTPUT_DIR / 'v4_summary.csv'
QUICK = False
MODE = 'v4_explore'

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

    frames = windows(X, t) if offsets is None else X[nearest_offset_indices(t, offsets)]
    n, n_frames, height, width, channels = frames.shape
    features = frames.transpose(0, 2, 3, 1, 4).reshape(n, height, width, n_frames * channels)

    if derived == 'v4':
        prev_idx = nearest_offset_indices(t, [-1])[:, 0]
        next_idx = nearest_offset_indices(t, [1])[:, 0]
        previous = X[prev_idx]
        nxt = X[next_idx]
        wind_speed = np.sqrt(X[..., 2] ** 2 + X[..., 3] ** 2)[..., None]
        delta_rh_prev = (X[..., 0] - previous[..., 0])[..., None]
        delta_t_prev = (X[..., 1] - previous[..., 1])[..., None]
        delta_rh_sym = (nxt[..., 0] - previous[..., 0])[..., None]
        delta_t_sym = (nxt[..., 1] - previous[..., 1])[..., None]
        delta_u_sym = (nxt[..., 2] - previous[..., 2])[..., None]
        delta_v_sym = (nxt[..., 3] - previous[..., 3])[..., None]
        features = np.concatenate(
            [features, wind_speed, delta_rh_prev, delta_t_prev, delta_rh_sym, delta_t_sym, delta_u_sym, delta_v_sym],
            axis=-1,
        )
    elif derived:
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
        config.get('derived', False),
    )


def make_dem_tensor(use_features):
    dem_float = dem.astype(np.float32)
    if use_features in {'full7', 'full9'}:
        grad_rows, grad_cols = np.gradient(dem_float)
        laplacian = np.gradient(grad_rows, axis=0) + np.gradient(grad_cols, axis=1)
        channels = [
            dem_float,
            grad_rows,
            grad_cols,
            np.sqrt(grad_rows ** 2 + grad_cols ** 2),
            laplacian,
            LAT,
            LON,
        ]
        if use_features == 'full9':
            channels.append(dem_float - uniform_filter(dem_float, size=5, mode='nearest'))
            channels.append(dem_float - uniform_filter(dem_float, size=11, mode='nearest'))
        dem_features = np.stack(channels, axis=0)
        means = dem_features.mean(axis=(1, 2), keepdims=True)
        stds = np.maximum(dem_features.std(axis=(1, 2), keepdims=True), 1e-8)
        return torch.tensor(((dem_features - means) / stds)[None], dtype=torch.float32)

    return torch.tensor((dem - dem.mean()) / dem.std(), dtype=torch.float32)[None, None]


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


class SpatialAttn(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        avg_out = x.mean(dim=1, keepdim=True)
        max_out = x.amax(dim=1, keepdim=True)
        scale = torch.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * scale


class ResSE(nn.Module):
    def __init__(self, cin, cout, p=0.0, dilation=1, spatial_attn=False):
        super().__init__()
        self.sc = nn.Identity() if cin == cout else nn.Conv2d(cin, cout, 1, bias=False)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False)
        self.b1 = nn.BatchNorm2d(cout)
        self.dp = nn.Dropout2d(p) if p > 0 else nn.Identity()
        self.c2 = nn.Conv2d(cout, cout, 3, padding=dilation, dilation=dilation, bias=False)
        self.b2 = nn.BatchNorm2d(cout)
        self.se = SE(cout)
        self.sa = SpatialAttn() if spatial_attn else nn.Identity()

    def forward(self, x):
        y = self.dp(F.gelu(self.b1(self.c1(x))))
        y = self.sa(self.se(self.b2(self.c2(y))))
        return F.gelu(self.sc(x) + y)


class Net(nn.Module):
    def __init__(self, grid, dem_norm, decoder, w=64, config=None):
        super().__init__()
        config = config or {}
        self.arch = config.get('arch', 'base')
        self.harm12 = config.get('harm12', False)
        self.offsets = config.get('offsets')
        self.derived = config.get('derived', False)
        self.spatial_attn = config.get('spatial_attn', False)
        self.oro_feats = config.get('oro_feats', False)

        frame_count = len(self.offsets) if self.offsets is not None else 3
        derived_ch = 7 if self.derived == 'v4' else (3 if self.derived else 0)
        input_channels = frame_count * 4 + derived_ch
        time_channels = 4 if self.harm12 else 2

        self.register_buffer('grid', grid)
        self.register_buffer('dem', dem_norm)
        self.static = nn.Parameter(torch.zeros(1, 8, 70, 35))

        oro_ch = 3 if self.oro_feats else 0
        self.enc = nn.Sequential(
            nn.Conv2d(input_channels + time_channels, w, 3, padding=1, bias=False),
            nn.BatchNorm2d(w),
            nn.GELU(),
            ResSE(w, w, spatial_attn=self.spatial_attn),
            ResSE(w, w, spatial_attn=self.spatial_attn),
        )
        fusion_channels = w + 4 + oro_ch + time_channels + self.dem.shape[1] + self.static.shape[1]

        if self.arch == 'unet':
            self.e1 = ResSE(fusion_channels, w, p=0.10, spatial_attn=self.spatial_attn)
            self.e2 = ResSE(w, 2 * w, p=0.10, spatial_attn=self.spatial_attn)
            self.bottleneck = ResSE(2 * w, 2 * w, p=0.10, spatial_attn=self.spatial_attn)
            self.d2 = ResSE(4 * w, w, p=0.10, spatial_attn=self.spatial_attn)
            self.d1 = ResSE(2 * w, w, p=0.05, spatial_attn=self.spatial_attn)
            self.out = nn.Conv2d(w, 4, 1)
        elif self.arch == 'hr_resnet':
            self.stem = ResSE(fusion_channels, w, p=0.05, spatial_attn=self.spatial_attn)
            self.blocks = nn.Sequential(
                ResSE(w, w, p=0.08, dilation=1, spatial_attn=self.spatial_attn),
                ResSE(w, w, p=0.08, dilation=2, spatial_attn=self.spatial_attn),
                ResSE(w, w, p=0.08, dilation=4, spatial_attn=self.spatial_attn),
                ResSE(w, w, p=0.08, dilation=8, spatial_attn=self.spatial_attn),
                ResSE(w, w, p=0.05, dilation=1, spatial_attn=self.spatial_attn),
            )
            self.out = nn.Conv2d(w, 4, 1)
        else:
            raise ValueError(f"Arquitectura no soportada en V4: {self.arch}")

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

    def _orographic_maps(self, gfs_current):
        u = gfs_current[:, 2:3]
        v = gfs_current[:, 3:4]
        grad_r = self.dem[:, 1:2]
        grad_c = self.dem[:, 2:3]
        upslope = u * grad_c + v * grad_r
        cross = u * grad_r - v * grad_c
        wmag = torch.sqrt(u ** 2 + v ** 2 + 1e-6)
        return torch.cat([upslope, cross, wmag], dim=1)

    def forward(self, x, h):
        B = x.shape[0]
        original_x = x
        x_in = x.permute(0, 1, 4, 2, 3).reshape(B, -1, 17, 13) if x.ndim == 5 else x.permute(0, 3, 1, 2)
        hh = self._time_maps(h, 17, 13)
        f = self.enc(torch.cat([x_in, hh], 1))
        f = F.grid_sample(f, self.grid.expand(B, -1, -1, -1), align_corners=True)

        high_time = self._time_maps(h, 70, 35)
        gfs_current = F.grid_sample(
            self._gfs_current(original_x),
            self.grid.expand(B, -1, -1, -1),
            align_corners=True,
        )
        parts = [f, gfs_current]
        if self.oro_feats:
            parts.append(self._orographic_maps(gfs_current))
        parts.extend([high_time, self.dem.expand(B, -1, -1, -1), self.static.expand(B, -1, -1, -1)])
        fused = torch.cat(parts, 1)

        if self.arch == 'unet':
            e1_in = F.pad(fused, (0, 1, 1, 1))
            e1 = self.e1(e1_in)
            e2 = self.e2(F.avg_pool2d(e1, 2))
            bottleneck = self.bottleneck(F.avg_pool2d(e2, 2))
            d2 = self.d2(torch.cat([F.interpolate(bottleneck, scale_factor=2, mode='bilinear', align_corners=False), e2], 1))
            d1 = self.d1(torch.cat([F.interpolate(d2, scale_factor=2, mode='bilinear', align_corners=False), e1], 1))
            return self.out(d1)[:, :, 1:71, 0:35].permute(0, 2, 3, 1)

        h_feat = self.blocks(self.stem(fused))
        return self.out(h_feat).permute(0, 2, 3, 1)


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


def load_checkpoint(path, model, device=DEV):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state'])
    return ckpt


def to_t(a):
    return torch.tensor(a, dtype=torch.float32, device=DEV)


def make_stats(idx, config):
    idx = np.asarray(idx, dtype=int)
    x_train, y_train, t_train = Xtr[idx], Ytr[idx], ttr[idx]
    mu_x = x_train.mean((0, 1, 2))
    sd_x = x_train.std((0, 1, 2))
    clim = climatology(y_train, t_train)
    anom_sd = (y_train - clim[hour(t_train)]).std((0, 1, 2))
    return {'mu_x': mu_x, 'sd_x': sd_x, 'clim': clim, 'anom_sd': anom_sd, 'CLIM_t': to_t(clim), 'ASD_t': to_t(anom_sd)}


def make_run_stats(idx, config):
    stats = make_stats(idx, config)
    if config.get('offsets') is not None or config.get('derived', False):
        key = (tuple(config.get('offsets')) if config.get('offsets') is not None else None, config.get('derived', False))
        if ACTIVE_INPUT_KEY != key:
            set_active_inputs(config)
        x_features = ACTIVE_WTR[np.asarray(idx, dtype=int)]
        stats['mu_features'] = x_features.mean(axis=(0, 1, 2))
        stats['sd_features'] = np.maximum(x_features.std(axis=(0, 1, 2)), 1e-8)
    return stats


def prep(W, t, stats):
    x = to_t((W - stats['mu_features']) / stats['sd_features']) if 'mu_features' in stats else to_t((W - stats['mu_x']) / stats['sd_x'])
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
        key: json.dumps(value) if isinstance(value, (list, tuple)) else value
        for key, value in config.items()
        if key in RESULT_COLUMNS and key != 'epochs'
    })
    pd.DataFrame([row], columns=RESULT_COLUMNS).to_csv(
        RESULTS_PATH, mode='a', header=not RESULTS_PATH.exists(), index=False
    )


def run(seed, train_idx, stats, use_val, tag, config, dem_t):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = Net(GRID_T, dem_t, decoder=config['decoder'], w=config['width'], config=config).to(DEV)
    print(f"{config['name']} · parametros {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=config.get('weight_decay', 1e-4))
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


def load_prediction_cache(name, expected_shape):
    path = OUT_DIR / name
    if not path.is_file():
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
    idx = np.where(trn)[0]
    stats = make_run_stats(idx, config)
    dem_t = make_dem_tensor(config['dem_feats'])
    predictions = []

    for seed in config['seeds']:
        ckpt_path = OUT_DIR / f"{config['name']}_A_seed{seed}.pt"
        reused = False
        if ckpt_path.is_file():
            model = Net(GRID_T, dem_t, decoder=config['decoder'], w=config['width'], config=config).to(DEV)
            checkpoint = load_checkpoint(ckpt_path, model)
            prediction = predict(model, ACTIVE_WTR[val], ttr[val], stats)
            score, _ = local_score(prediction, Ytr[val])
            expected_score = checkpoint.get('score')
            reused = expected_score is not None and np.isclose(score, expected_score, atol=1e-4)

        if not ckpt_path.is_file() or not reused:
            result = run(seed, idx, stats, True, 'A', config, dem_t)
            model, _ = load_model(result, dem_t)
            prediction = predict(model, ACTIVE_WTR[val], ttr[val], stats)
        else:
            print(f"Reutilizado {config['name']} seed {seed}")
        predictions.append(prediction)

    ensemble_prediction = np.mean(predictions, axis=0)
    ensemble_prediction[..., 0] = np.clip(ensemble_prediction[..., 0], 0, 100)
    np.save(OUT_DIR / f"valpred_{config['name']}.npy", ensemble_prediction)
    return ensemble_prediction


def recorded_epoch_seconds(name):
    if not RESULTS_PATH.exists():
        return np.nan
    results = pd.read_csv(RESULTS_PATH)
    rows = results[(results['exp'] == name) & (results['tag'] == 'A')]
    return np.nan if rows.empty else float(rows['seconds_per_epoch'].dropna().mean())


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
    time_idx = submission_time.map(time_to_index).to_numpy(dtype=int)
    submission[VARS] = P_test[time_idx, row_idx, col_idx]
    submission['RH'] = submission['RH'].clip(0, 100)
    submission[VARS] = submission[VARS].round(3)

    assert len(submission) == 646800
    assert np.isfinite(submission[VARS].to_numpy()).all()
    submission.to_csv(path, index=False)
    print(f"Submission guardada -> {path}")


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


def run_v4_explore():
    rows = []
    for config in EXPERIMENTS_V4:
        prediction = val_predictions(config)
        val_local, rmse = local_score(prediction, Ytr[val])
        rows.append({
            'name': config['name'],
            'val_local': val_local,
            'val_oficial': official_score(rmse),
            **{f'rmse_{name}': rmse[name] for name in VARS},
            'seg_epoca': recorded_epoch_seconds(config['name']),
        })

    ref = next(row for row in rows if row['name'] == 'v3')
    for row in rows:
        row['d_vs_v3'] = row['val_oficial'] - ref['val_oficial']

    summary = pd.DataFrame(rows)[[
        'name', 'val_local', 'val_oficial', 'd_vs_v3',
        *[f'rmse_{name}' for name in VARS], 'seg_epoca',
    ]]
    summary.to_csv(V4_SUMMARY_PATH, index=False)
    print(summary.round(4).to_string(index=False))
    print(f"Resumen V4 guardado -> {V4_SUMMARY_PATH}")


def run_v4_final():
    configs = [V4_UNET, V4_HR, V3]
    names = [c['name'] for c in configs]
    validation_predictions = [val_predictions(c) for c in configs]
    candidates = simplex_grid(len(configs), step=0.1)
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
    print(f"V4_BLEND · val_local={blend_score:.4f} | val_oficial={official_score(blend_rmse):.4f} | RMSE={blend_rmse}")
    print(f"Pesos = {weights}")
    with open(OUTPUT_DIR / 'blend_weights_v4.json', 'w', encoding='utf-8') as f:
        json.dump(weights, f, indent=2)

    test_predictions = {}
    for config in configs:
        name = config['name']
        cached = load_prediction_cache(f"testpred_{name}.npy", (len(Xte), 70, 35, 4))
        if cached is None:
            set_active_inputs(config)
            idx_all = np.arange(len(Xtr))
            stats = make_run_stats(idx_all, config)
            dem_t = make_dem_tensor(config['dem_feats'])
            results = [run(seed, idx_all, stats, False, 'B', config, dem_t) for seed in config['seeds']]
            preds = [predict(load_model(r, dem_t)[0], ACTIVE_WTE, tte, stats) for r in results]
            cached = np.mean(preds, axis=0)
            cached[..., 0] = np.clip(cached[..., 0], 0, 100)
            np.save(OUT_DIR / f"testpred_{name}.npy", cached)
        test_predictions[name] = cached

    P_test_blend = np.empty_like(test_predictions[names[0]])
    for variable_idx, variable in enumerate(VARS):
        P_test_blend[..., variable_idx] = sum(weights[variable][name] * test_predictions[name][..., variable_idx] for name in names)
    P_test_blend[..., 0] = np.clip(P_test_blend[..., 0], 0, 100)
    write_submission(P_test_blend, OUTPUT_DIR / 'submission_v4_blend.csv')


def main():
    global DATA_DIR, OUTPUT_DIR, OUT_DIR, RESULTS_PATH, V4_SUMMARY_PATH, QUICK, MODE
    global Xtr, Ytr, ttr, Xte, tte, dem, val, trn, clim_rmse_val
    global Wtr, Wte, ACTIVE_WTR, ACTIVE_WTE, LAT, LON, GRID_T

    args = parse_args()
    DATA_DIR = Path(args.data_dir)
    OUTPUT_DIR = Path(args.output_dir)
    OUT_DIR = OUTPUT_DIR / 'checkpoints'
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH = OUT_DIR / 'results_v4.csv'
    V4_SUMMARY_PATH = OUTPUT_DIR / 'v4_summary.csv'
    QUICK = args.quick or (os.environ.get('QUICK') == '1')
    MODE = args.mode

    print(f"Data: {DATA_DIR} | Output: {OUTPUT_DIR} | Device: {DEV} | Mode: {MODE}")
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

    Wtr, Wte = windows(Xtr, ttr), windows(Xte, tte)
    ACTIVE_WTR, ACTIVE_WTE = Wtr, Wte

    glat, glon = st['gfs_lats'], st['gfs_lons']
    wlat, wlon = st['wrf_lats'], st['wrf_lons']
    LAT, LON = np.meshgrid(wlat, wlon, indexing='ij')
    gy = (LAT - glat[0]) / (glat[-1] - glat[0]) * 2 - 1
    gx = (LON - glon[0]) / (glon[-1] - glon[0]) * 2 - 1
    GRID_T = torch.tensor(np.stack([gx, gy], -1)[None], dtype=torch.float32)

    if MODE == 'v4_explore':
        run_v4_explore()
    else:
        run_v4_final()


if __name__ == '__main__':
    main()
