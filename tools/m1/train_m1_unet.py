#!/usr/bin/env python3
"""Train the compact 3D U-Net that finds the motor cortex (M1, precentral gyrus) on head CT/CTA,
and export it as BatchNorm-folded FP16 weights for the pure-Rust / WASM runtime
(tools/mma/src/m1.rs).

Input : the 2-channel "master" grid of the canonical skull box, [B, 2, 128, 160, 96] (~1.15 mm),
        written by prepare_m1_dataset.py.
Output: logits [B, 5, 128, 160, 96] for background, M1 left, M1 right, S1 left, S1 right.
        (S1 = postcentral gyrus, an auxiliary class that forces the net to tell the two gyri
        apart; the runtime only uses the two M1 channels.)

The network is described by a flat list of ops (`build_ops`). PyTorch runs that list in
`M1Net.forward`, the exporter writes the same list with its folded weights, and the Rust
runtime interprets it, so the three cannot drift apart:

  s2d                       space-to-depth x2: 2 -> 16 channels @ 64x80x48 (lossless)
  pw / coord                1x1x1 mix, then append 3 coordinate channels (-1..1)
  conv | dw + pw            3x3x3 full conv, or depthwise + pointwise ("DS") block
  save / add                residual connection around a DS block
  pool / upcat              2x max-pool; 2x nearest upsample + concat with a saved skip
  pw (no ReLU) + d2s        head: 5*8 channels -> depth-to-space x2 -> 5 classes @ master grid

All augmentation runs on the GPU (the whole dataset lives there as uint8).
"""
import argparse
import glob
import json
import math
import os
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MASTER = (128, 160, 96)
MARGIN_LO = (16, 16, 40)  # must match prepare_m1_dataset.py
MARGIN_HI = (16, 16, 16)
STORED = tuple(n + a + b for n, a, b in zip(MASTER, MARGIN_LO, MARGIN_HI))
N_CLS = 5  # bg, M1 L, M1 R, S1 L, S1 R
ALWAYS_VAL = {"sub-stroke0188", "sub-stroke0189"}  # the two demo subjects are never trained on
RES_SLOT = 7

OPCODES = {"conv": 1, "dw": 2, "pw": 3, "pool": 4, "save": 5, "upcat": 6, "add": 7, "coord": 8, "s2d": 9, "d2s": 10}


# --------------------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------------------
def build_ops(widths=(16, 32, 64, 96), blocks=(2, 2, 2, 2), residual=True, stem_pw=16,
              stem_full=False, bot_full=True, n_cls=N_CLS):
    """Flat op list. Each op is (kind, a, b, relu)."""
    c0, c1, c2, c3 = widths
    ops = []

    def ds(cin, cout):
        r = residual and cin == cout
        if r:
            ops.append(("save", RES_SLOT, 0, 0))
        ops.append(("dw", cin, cin, 1))
        ops.append(("pw", cin, cout, 1))
        if r:
            ops.append(("add", RES_SLOT, 0, 0))

    def level(cin, cout, n, full=False):
        for i in range(n):
            a = cin if i == 0 else cout
            if full:
                ops.append(("conv", a, cout, 1))
            else:
                ds(a, cout)

    ops.append(("s2d", 0, 0, 0))
    ops.append(("pw", 16, stem_pw, 1))
    ops.append(("coord", 0, 0, 0))
    if stem_full:
        ops.append(("conv", stem_pw + 3, c0, 1))
        level(c0, c0, blocks[0] - 1)
    else:
        level(stem_pw + 3, c0, blocks[0])
    ops.append(("save", 0, 0, 0))
    ops.append(("pool", 0, 0, 0))
    level(c0, c1, blocks[1])
    ops.append(("save", 1, 0, 0))
    ops.append(("pool", 0, 0, 0))
    level(c1, c2, blocks[2])
    ops.append(("save", 2, 0, 0))
    ops.append(("pool", 0, 0, 0))
    level(c2, c3, blocks[3], full=bot_full)
    ops.append(("upcat", 2, 0, 0))
    level(c3 + c2, c2, 2)
    ops.append(("upcat", 1, 0, 0))
    level(c2 + c1, c1, 2)
    ops.append(("upcat", 0, 0, 0))
    level(c1 + c0, c0, 2)
    ops.append(("pw", c0, n_cls * 8, 0))
    ops.append(("d2s", 0, 0, 0))
    return ops


def space_to_depth(x):
    b, c, nx, ny, nz = x.shape
    x = x.view(b, c, nx // 2, 2, ny // 2, 2, nz // 2, 2).permute(0, 1, 3, 5, 7, 2, 4, 6)
    return x.reshape(b, c * 8, nx // 2, ny // 2, nz // 2)


def depth_to_space(x):
    b, c8, nx, ny, nz = x.shape
    x = x.view(b, c8 // 8, 2, 2, 2, nx, ny, nz).permute(0, 1, 5, 2, 6, 3, 7, 4)
    return x.reshape(b, c8 // 8, nx * 2, ny * 2, nz * 2)


def coord_channels(x):
    _, _, nx, ny, nz = x.shape
    axes = [((torch.arange(n, device=x.device, dtype=torch.float32) + 0.5) / n * 2.0 - 1.0) for n in (nx, ny, nz)]
    g = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=0)
    return g.unsqueeze(0).expand(x.shape[0], -1, -1, -1, -1).to(x.dtype)


class M1Net(nn.Module):
    def __init__(self, ops):
        super().__init__()
        self.ops = list(ops)
        layers = []
        for i, (kind, a, b, relu) in enumerate(self.ops):
            last = i == len(self.ops) - 2  # the head: plain conv with bias, no BN
            if kind == "conv":
                layers.append(nn.Sequential(nn.Conv3d(a, b, 3, padding=1, bias=False), nn.BatchNorm3d(b), nn.ReLU(inplace=True)))
            elif kind == "dw":
                layers.append(nn.Sequential(nn.Conv3d(a, a, 3, padding=1, groups=a, bias=False), nn.BatchNorm3d(a), nn.ReLU(inplace=True)))
            elif kind == "pw" and last:
                layers.append(nn.Conv3d(a, b, 1, bias=True))
            elif kind == "pw":
                layers.append(nn.Sequential(nn.Conv3d(a, b, 1, bias=False), nn.BatchNorm3d(b), nn.ReLU(inplace=True) if relu else nn.Identity()))
            else:
                layers.append(nn.Identity())
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        slots = {}
        for (kind, a, _b, _r), layer in zip(self.ops, self.layers):
            if kind in ("conv", "dw", "pw"):
                x = layer(x)
            elif kind == "s2d":
                x = space_to_depth(x)
            elif kind == "d2s":
                x = depth_to_space(x)
            elif kind == "coord":
                x = torch.cat([x, coord_channels(x)], dim=1)
            elif kind == "pool":
                x = F.max_pool3d(x, 2)
            elif kind == "save":
                slots[a] = x
            elif kind == "add":
                x = x + slots.pop(a)
            elif kind == "upcat":
                x = torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), slots.pop(a)], dim=1)
        return x


def fold(layer):
    """(weight, bias) of a conv op with its BatchNorm folded in."""
    if isinstance(layer, nn.Conv3d):
        return layer.weight.detach().float().cpu().numpy(), layer.bias.detach().float().cpu().numpy()
    conv, bn = layer[0], layer[1]
    w = conv.weight.detach().float()
    scale = bn.weight.detach().float() / torch.sqrt(bn.running_var.detach().float() + bn.eps)
    b = bn.bias.detach().float() - bn.running_mean.detach().float() * scale
    return (w * scale.view(-1, 1, 1, 1, 1)).cpu().numpy(), b.cpu().numpy()


def export_m1bin(model: M1Net, out_path: str):
    """Write the op list + folded FP16 weights (`M1U3` version 2)."""
    model.eval()
    n_params = 0
    with open(out_path, "wb") as fp:
        fp.write(b"M1U3")
        fp.write(struct.pack("<6I", 2, MASTER[0], MASTER[1], MASTER[2], N_CLS, len(model.ops)))
        for (kind, a, b, relu), layer in zip(model.ops, model.layers):
            fp.write(struct.pack("<4I", OPCODES[kind], a, b, relu))
            if kind in ("conv", "dw", "pw"):
                for t in fold(layer):
                    flat = np.ascontiguousarray(t, dtype=np.float16).ravel()
                    n_params += flat.size
                    fp.write(struct.pack("<I", flat.size))
                    fp.write(flat.tobytes())
    return n_params, os.path.getsize(out_path)


def count_macs(ops):
    """Multiply-accumulates of one forward pass (for the runtime budget)."""
    vox = MASTER[0] * MASTER[1] * MASTER[2]
    macs = 0
    for kind, a, b, _ in ops:
        if kind == "s2d":
            vox //= 8
        elif kind == "d2s":
            vox *= 8
        elif kind == "pool":
            vox //= 8
        elif kind == "upcat":
            vox *= 8
        elif kind == "conv":
            macs += vox * a * b * 27
        elif kind == "dw":
            macs += vox * a * 27
        elif kind == "pw":
            macs += vox * a * b
    return macs


# --------------------------------------------------------------------------------------
# Data + GPU augmentation
# --------------------------------------------------------------------------------------
MIN_M1_IN_BOX = 0.5  # scans whose field of view misses most of the motor strip are not used


def usable_paths(data_dir):
    paths = sorted(glob.glob(os.path.join(data_dir, "sub-stroke*.npz")))
    man = os.path.join(data_dir, "manifest.json")
    if not os.path.exists(man):
        return paths
    frac = {}
    for r in json.load(open(man)):
        for mod, info in r.get("scans", {}).items():
            if "m1_in_box" in info:
                frac[f"{r['sub']}_{mod}"] = min(info["m1_in_box"])
    return [p for p in paths if frac.get(os.path.basename(p)[:-4], 1.0) >= MIN_M1_IN_BOX]


def load_split(data_dir, seed, n_val_other=18, fold=None, n_folds=5, exclude_fold=None):
    """Subject-level split. Default: the two demo subjects plus `n_val_other` random ones.
    With `fold`, subject i of the shuffled list is held out when i % n_folds == fold, so the
    folds together cover every subject exactly once (cross-validation). `exclude_fold` leaves
    another fold out of the training set as well (nested cross-validation)."""
    paths = usable_paths(data_dir)
    subs = sorted({os.path.basename(p).split("_")[0] for p in paths})
    rng = np.random.RandomState(seed)
    if fold is not None:
        order = list(subs)
        rng.shuffle(order)
        val_subs = set(order[fold::n_folds])
        if exclude_fold is not None:
            drop = set(order[exclude_fold::n_folds])
            paths = [p for p in paths if os.path.basename(p).split("_")[0] not in drop]
    else:
        others = [s for s in subs if s not in ALWAYS_VAL]
        rng.shuffle(others)
        val_subs = set(ALWAYS_VAL) | set(others[:n_val_other])
    tr = [p for p in paths if os.path.basename(p).split("_")[0] not in val_subs]
    va = [p for p in paths if os.path.basename(p).split("_")[0] in val_subs]
    return tr, va, sorted(val_subs)


def load_to_device(paths, device, soft_dir=None, soft_w=0.5):
    """All volumes on the device as uint8. With `soft_dir`, the target inside the box is blended
    with the held-out predictions saved there by --save-val-probs (self-distillation: the
    cross-validated ensemble averages out the teacher's scan-to-scan noise)."""
    m = torch.empty((len(paths), 2) + STORED, dtype=torch.uint8, device=device)
    y = torch.empty((len(paths), 4) + STORED, dtype=torch.uint8, device=device)
    span = torch.empty((len(paths), 3), dtype=torch.float32, device=device)
    n_soft = 0
    for i, p in enumerate(paths):
        d = np.load(p)
        yi = d["y"]
        if soft_dir:
            sp_ = os.path.join(soft_dir, os.path.basename(p))
            if os.path.exists(sp_):
                (x0, y0, z0), (nx, ny, nz) = MARGIN_LO, MASTER
                box = yi[:, x0:x0 + nx, y0:y0 + ny, z0:z0 + nz].astype(np.float32)
                box = (1.0 - soft_w) * box + soft_w * np.load(sp_)["p"].astype(np.float32)
                yi = yi.copy()
                yi[:, x0:x0 + nx, y0:y0 + ny, z0:z0 + nz] = np.round(box).astype(np.uint8)
                n_soft += 1
        m[i] = torch.from_numpy(d["m"]).to(device)
        y[i] = torch.from_numpy(yi).to(device)
        span[i] = torch.from_numpy(d["hi_w"] - d["lo_w"]).to(device)
    if soft_dir:
        print(f"soft targets blended for {n_soft} of {len(paths)} volumes (weight {soft_w})", flush=True)
    return m, y, span


def center_crop(t):
    """The box itself, without the storage margin."""
    (x0, y0, z0), (nx, ny, nz) = MARGIN_LO, MASTER
    return t[..., x0:x0 + nx, y0:y0 + ny, z0:z0 + nz]


def gauss1d(sigma, device):
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), r


def blur_axis(x, sigma, axis):
    """Gaussian blur of [B, C, X, Y, Z] along one spatial axis (0, 1 or 2), replicate padding."""
    k, r = gauss1d(sigma, x.device)
    b, c = x.shape[:2]
    shape = [1, 1, 1, 1, 1]
    shape[2 + axis] = k.numel()
    pad = [0, 0, 0, 0, 0, 0]
    pad[2 * (2 - axis)] = r
    pad[2 * (2 - axis) + 1] = r
    xx = F.pad(x.reshape(b * c, 1, *x.shape[2:]), pad, mode="replicate")
    return F.conv3d(xx, k.view(shape)).reshape(x.shape)


def rot_mats(rx, ry, rz):
    """Rotation matrices [B, 3, 3] from pitch (about x), roll (about y) and yaw (about z), radians."""
    zeros, ones = torch.zeros_like(rx), torch.ones_like(rx)

    def mat(rows):
        return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)

    Rx = mat([[ones, zeros, zeros], [zeros, rx.cos(), -rx.sin()], [zeros, rx.sin(), rx.cos()]])
    Ry = mat([[ry.cos(), zeros, ry.sin()], [zeros, ones, zeros], [-ry.sin(), zeros, ry.cos()]])
    Rz = mat([[rz.cos(), -rz.sin(), zeros], [rz.sin(), rz.cos(), zeros], [zeros, zeros, ones]])
    return Rz @ Ry @ Rx


ELASTIC_GRID = (6, 7, 5)  # control points of the elastic field over the box (about one every 30 mm)


def elastic_field(sp, sigma_mm):
    """Smooth random displacement for `resample_affine`: [B, *MASTER, 3]. Every control point
    moves by N(0, sigma_mm) mm per axis (cut at 2.5 sigma), linearly interpolated in between."""
    dev, bsz = sp.device, sp.shape[0]
    cp = torch.randn(bsz, 3, *ELASTIC_GRID, device=dev).clamp(-2.5, 2.5) * sigma_mm.view(-1, 1, 1, 1, 1)
    d = F.interpolate(cp, size=MASTER, mode="trilinear", align_corners=True)  # mm, axes (x, y, z)
    f = torch.tensor([MASTER[a] / STORED[a] for a in range(3)], device=dev)
    d = d * (f[None, :] / (sp / 2.0)).view(bsz, 3, 1, 1, 1)  # -> the stored volume's -1..1 coordinates
    return d.permute(0, 2, 3, 4, 1).flip(-1)  # torch grids are ordered (last dim, ..., first dim)


def resample_affine(m, y, sp, A, t_mm, disp=None):
    """Resample stored (margin-padded) volumes [B, C, *STORED] onto the box grid [B, C, *MASTER]
    after the mm-space map p -> A p + t about the box centre. `sp` is the box size in mm.
    `disp` (from `elastic_field`) is added to the sampling positions."""
    dev, bsz = m.device, m.shape[0]
    h = sp / 2.0  # box half extents (mm)
    # the box inside the stored volume, in that volume's normalised (-1..1) coordinates
    f = torch.tensor([MASTER[a] / STORED[a] for a in range(3)], device=dev)
    c = torch.tensor([(2.0 * MARGIN_LO[a] + MASTER[a]) / STORED[a] - 1.0 for a in range(3)], device=dev)
    A3 = (f[None, :, None] / h[:, :, None]) * A * h[:, None, :]
    t3 = c[None, :] + f[None, :] * t_mm / h
    theta = torch.zeros(bsz, 3, 4, device=dev)
    theta[:, :, :3] = A3.flip(1).flip(2)  # torch grids are ordered (last dim, ..., first dim)
    theta[:, :, 3] = t3.flip(1)
    grid = F.affine_grid(theta, (bsz, 1) + MASTER, align_corners=False)
    if disp is not None:
        grid = grid + disp
    x = F.grid_sample(m, grid, mode="bilinear", padding_mode="border", align_corners=False)
    y = F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return x, y


def augment(m_u8, y_u8, span, idx, aug=1.0, rot_deg=(20.0, 20.0, 25.0), elastic_mm=3.5):
    """Random flip + affine (+ elastic) + CT intensity model for a batch. Returns x [B,2,...], y [B,4,...]
    floats. `rot_deg`: largest pitch, roll and yaw; `elastic_mm`: largest sigma of the elastic field."""
    dev = m_u8.device
    bsz = idx.numel()
    m = m_u8[idx].float() / 255.0
    y = y_u8[idx].float() / 255.0
    sp = span[idx]

    # left-right mirror (swaps the hemisphere labels)
    flip = torch.rand(bsz, device=dev) < 0.5
    if flip.any():
        m[flip] = m[flip].flip(2)
        y[flip] = y[flip].flip(2)[:, [1, 0, 3, 2]]

    # affine in mm about the box centre; ~12% of samples keep the exact canonical frame
    def U(lo, hi, n=bsz):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    keep = (torch.rand(bsz, device=dev) < 0.12).float()
    amp = (1.0 - keep) * aug
    rx = torch.deg2rad(U(-rot_deg[0], rot_deg[0])) * amp  # pitch (chin up / down), about the left-right axis
    ry = torch.deg2rad(U(-rot_deg[1], rot_deg[1])) * amp  # roll, about the front-back axis
    rz = torch.deg2rad(U(-rot_deg[2], rot_deg[2])) * amp  # yaw
    iso = torch.exp(U(-0.10, 0.10) * amp)
    sc = torch.exp(torch.stack([U(-0.04, 0.04), U(-0.04, 0.04), U(-0.04, 0.04)], dim=-1) * amp[:, None]) * iso[:, None]
    A = rot_mats(rx, ry, rz) @ torch.diag_embed(sc)
    t_mm = torch.stack([U(-6, 6), U(-8, 8), U(-8, 8)], dim=-1) * amp[:, None]
    # scans that stop below the vertex: the box then hangs from the top of the scan instead,
    # so everything sits higher in it and the pad strip above the last slice is empty
    cut = (torch.rand(bsz, device=dev) < 0.12) & (amp > 0)
    t_mm[:, 2] -= cut.float() * U(8, 45)

    h = sp / 2.0  # box half extents (mm)
    disp = None
    if elastic_mm > 0 and aug > 0:  # 70% of the moved samples are also deformed: other brains, not other poses
        disp = elastic_field(sp, U(0, elastic_mm) * amp * (torch.rand(bsz, device=dev) < 0.7).float())
    x, y = resample_affine(m, y, sp, A, t_mm, disp)
    if aug <= 0:
        return x, y

    # scanner model: slice thickness / kernel blur, then HU shift, scale and noise
    if torch.rand(()) < 0.30:
        x = blur_axis(x, float(U(0.5, 2.0, 1)), 2)
    if torch.rand(()) < 0.30:
        s = float(U(0.4, 1.0, 1))
        x = blur_axis(blur_axis(x, s, 0), s, 1)

    hu0 = x[:, 0] * 80.0
    sat = hu0 >= 79.5  # bone / dense contrast stays saturated
    shift = U(-5, 5).view(-1, 1, 1, 1)
    scale = U(0.92, 1.08).view(-1, 1, 1, 1)
    sigma = (22.0 * torch.rand(bsz, device=dev) ** 2).view(-1, 1, 1, 1)  # HU; median 6, some very noisy
    noise = torch.randn_like(hu0) * sigma
    if torch.rand(()) < 0.5:  # spatially correlated noise, as left by reconstruction kernels
        noise = blur_axis(blur_axis(noise.unsqueeze(1), 0.7, 0), 0.7, 1).squeeze(1) * 2.0

    # focal low-density lesions (acute infarct: a few HU darker; chronic cavity: CSF-like)
    les = torch.zeros_like(hu0)
    chronic = torch.zeros_like(hu0)
    axes = [((torch.arange(n, device=dev, dtype=torch.float32) + 0.5) / n * 2.0 - 1.0) for n in MASTER]
    for i in range(bsz):
        if torch.rand(()) < 0.30:
            c = U(-0.75, 0.75, 3)
            rad = U(8, 34, 3) / h[i]
            d2 = ((axes[0][:, None, None] - c[0]) / rad[0]) ** 2 + ((axes[1][None, :, None] - c[1]) / rad[1]) ** 2 \
                + ((axes[2][None, None, :] - c[2]) / rad[2]) ** 2
            w = torch.sigmoid((1.0 - d2.sqrt()) * 6.0)
            if torch.rand(()) < 0.3:
                chronic[i] = w
            else:
                les[i] = w * float(U(4, 14, 1))
    tissue = ((hu0 > 15.0) & (hu0 < 65.0)).float()
    hu0n = (hu0 - 35.0) * scale + 35.0 + shift - les * tissue
    hu0n = hu0n * (1.0 - chronic * tissue) + (8.0 + shift) * chronic * tissue
    hu0n = torch.where(sat, hu0, hu0n + noise).clamp(0.0, 80.0)
    d_hu = (shift - les * tissue - chronic * tissue * 25.0 + noise) / 300.0
    x1 = (x[:, 1] + d_hu).clamp(0.0, 1.0)
    x = torch.stack([hu0n / 80.0, x1], dim=1)
    for i in torch.nonzero(cut).flatten().tolist():  # nothing above the last slice
        n_pad = int(round(6.0 / (float(sp[i, 2]) / MASTER[2])))
        x[i, :, :, :, MASTER[2] - n_pad:] = 0.0
        y[i, :, :, :, MASTER[2] - n_pad:] = 0.0
    return x, y


# --------------------------------------------------------------------------------------
# Loss + metrics
# --------------------------------------------------------------------------------------
def targets_5(y4):
    bg = (1.0 - y4.sum(dim=1, keepdim=True)).clamp(0.0, 1.0)
    return torch.cat([bg, y4], dim=1)


CLASS_W = (1.0, 1.0, 0.5, 0.5)  # Dice weights: M1 L, M1 R, S1 L, S1 R


def loss_fn(logits, y4):
    t = targets_5(y4)
    logp = F.log_softmax(logits.float(), dim=1)
    ce = -(t * logp).sum(dim=1).mean()
    p = logp.exp()
    inter = (p[:, 1:] * t[:, 1:]).sum(dim=(2, 3, 4))
    den = p[:, 1:].sum(dim=(2, 3, 4)) + t[:, 1:].sum(dim=(2, 3, 4)) + 1.0
    dice = 1.0 - (2.0 * inter + 1.0) / den  # [B, 4]
    w = torch.tensor(CLASS_W, device=logits.device)
    return ce + (dice * w).sum(dim=1).mean() / w.sum()


@torch.no_grad()
def predict(model, x, tta=False):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        p = F.softmax(model(x).float(), dim=1)
        if tta:
            pf = F.softmax(model(x.flip(2)).float(), dim=1).flip(2)[:, [0, 2, 1, 4, 3]]
            p = 0.5 * (p + pf)
    return p


@torch.no_grad()
def evaluate(model, m_u8, y_u8, span, names, tta=False):
    """Per-scan metrics on the un-augmented canonical frame, against the teacher consensus."""
    model.eval()
    rows = []
    for i in range(m_u8.shape[0]):
        x = center_crop(m_u8[i:i + 1]).float() / 255.0
        y = center_crop(y_u8[i:i + 1]).float() / 255.0
        lab = predict(model, x, tta)[0].argmax(dim=0)
        gt = y[0] >= 0.5
        vox_mm = (span[i] / torch.tensor(MASTER, device=span.device)).cpu().numpy()
        row = {"name": names[i]}
        for c, key in enumerate(("L", "R")):
            pm, gm = lab == (c + 1), gt[c]
            s1 = gt[c + 2]
            n_p = int(pm.sum())
            row[f"dice_{key}"] = float(2.0 * (pm & gm).sum() / max(1, n_p + int(gm.sum())))
            row[f"in_s1_{key}"] = float((pm & s1).sum() / max(1, n_p))  # predicted M1 lying in teacher S1
            row[f"vol_ratio_{key}"] = float(n_p / max(1, int(gm.sum())))
            if n_p > 0 and gm.any():
                cp = torch.nonzero(pm).float().mean(0).cpu().numpy()
                cg = torch.nonzero(gm).float().mean(0).cpu().numpy()
                row[f"centroid_mm_{key}"] = float(np.linalg.norm((cp - cg) * vox_mm))
            else:
                row[f"centroid_mm_{key}"] = float("nan")
            row[f"dice_s1_{key}"] = float(2.0 * ((lab == (c + 3)) & s1).sum() / max(1, int((lab == (c + 3)).sum()) + int(s1.sum())))
        rows.append(row)
    return rows


STRESS = {  # name: (pitch, roll, yaw in degrees, shift-down of the head in mm = vertex cut, noise HU, HU offset)
    "clean": (0, 0, 0, 0, 0, 0),
    "pitch+15": (15, 0, 0, 0, 0, 0),
    "pitch-15": (-15, 0, 0, 0, 0, 0),
    "roll+10": (0, 10, 0, 0, 0, 0),
    "roll+20": (0, 20, 0, 0, 0, 0),
    "yaw+12": (0, 0, 12, 0, 0, 0),
    "yaw+25": (0, 0, 25, 0, 0, 0),
    "noise12": (0, 0, 0, 0, 12, 0),
    "noise20": (0, 0, 0, 0, 20, 0),
    "hu+4": (0, 0, 0, 0, 0, 4),
    "hu-4": (0, 0, 0, 0, 0, -4),
    "cut20": (0, 0, 0, 20, 0, 0),
    "cut40": (0, 0, 0, 40, 0, 0),
    "all": (10, 6, 8, 0, 10, 2),
}


@torch.no_grad()
def stress_test(model, m_u8, y_u8, span, tta=False):
    """Mean left / right Dice on the held-out scans under fixed, named perturbations (the same
    geometry and intensity model as the training augmentation, but deterministic)."""
    model.eval()
    dev = m_u8.device
    gen = torch.Generator(device=dev).manual_seed(1234)
    out = {}
    for name, (px, py, pz, cut, noise, off) in STRESS.items():
        ds = []
        for i in range(m_u8.shape[0]):
            m = m_u8[i:i + 1].float() / 255.0
            y = y_u8[i:i + 1].float() / 255.0
            ang = [torch.deg2rad(torch.tensor([float(a)], device=dev)) for a in (px, py, pz)]
            t_mm = torch.tensor([[0.0, 0.0, -float(cut)]], device=dev)
            x, y = resample_affine(m, y, span[i:i + 1], rot_mats(*ang), t_mm)
            hu0 = x[:, 0] * 80.0
            sat = hu0 >= 79.5
            nz = torch.randn(hu0.shape, device=dev, generator=gen) * float(noise)
            x0 = torch.where(sat, hu0, hu0 + off + nz).clamp(0.0, 80.0) / 80.0
            x1 = (x[:, 1] + (off + nz) / 300.0).clamp(0.0, 1.0)
            x = torch.stack([x0, x1], dim=1)
            if cut > 0:
                n_pad = int(round(6.0 / (float(span[i, 2]) / MASTER[2])))
                x[..., MASTER[2] - n_pad:] = 0.0
                y[..., MASTER[2] - n_pad:] = 0.0
            lab = predict(model, x, tta)[0].argmax(dim=0)
            gt = y[0] >= 0.5
            for c in range(2):
                if int(gt[c].sum()) >= 500:  # enough of the strip is still in view
                    pm = lab == (c + 1)
                    ds.append(float(2.0 * (pm & gt[c]).sum() / max(1, int(pm.sum()) + int(gt[c].sum()))))
        out[name] = float(np.mean(ds)) if ds else float("nan")
    return out


def summarize(rows):
    d = np.array([[r["dice_L"], r["dice_R"]] for r in rows])
    out = {
        "dice_mean": float(d.mean()),
        "dice_median": float(np.median(d)),
        "dice_p10": float(np.percentile(d, 10)),
        "dice_min": float(d.min()),
        "dice_L": float(d[:, 0].mean()),
        "dice_R": float(d[:, 1].mean()),
        "in_s1": float(np.mean([[r["in_s1_L"], r["in_s1_R"]] for r in rows])),
        "centroid_mm": float(np.nanmean([[r["centroid_mm_L"], r["centroid_mm_R"]] for r in rows])),
        "dice_s1": float(np.mean([[r["dice_s1_L"], r["dice_s1_R"]] for r in rows])),
    }
    for mod in ("ncct", "cta"):
        sel = [r for r in rows if f"_{mod}" in r["name"]]
        if sel:
            out[f"dice_{mod}"] = float(np.mean([[r["dice_L"], r["dice_R"]] for r in sel]))
    return out


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/m1_dataset")
    ap.add_argument("--out-dir", default="data/m1_model")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--widths", default="32,64,128,256", help="channels per level (a 16x smaller net: 16,48,96,160 --blocks 2,2,3,3 --no-stem-full --bot-ds)")
    ap.add_argument("--blocks", default="2,2,2,2")
    ap.add_argument("--no-residual", action="store_true")
    ap.add_argument("--stem-pw", type=int, default=16)
    ap.add_argument("--stem-full", action=argparse.BooleanOptionalAction, default=True, help="full 3x3x3 convs at the first level")
    ap.add_argument("--bot-ds", action="store_true", help="depthwise-separable bottleneck instead of full convs")
    ap.add_argument("--aug", type=float, default=1.0, help="0 disables augmentation")
    ap.add_argument("--rot-deg", default="20,20,25", help="largest random pitch, roll and yaw (degrees)")
    ap.add_argument("--elastic-mm", type=float, default=3.5, help="largest sigma of the random elastic deformation (0 = none)")
    ap.add_argument("--train-all", action="store_true", help="train on every subject except the two demo subjects")
    ap.add_argument("--val-seed", type=int, default=42, help="seed of the train / val subject split")
    ap.add_argument("--fold", type=int, help="cross-validation: hold out fold K of --n-folds instead of the default split")
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--exclude-fold", type=int, help="with --fold: do not train on this fold either (nested cross-validation)")
    ap.add_argument("--save-val-probs", help="directory for the held-out scans' probabilities (flip-averaged, uint8)")
    ap.add_argument("--soft-dir", help="blend training targets with held-out probabilities saved by --save-val-probs")
    ap.add_argument("--soft-w", type=float, default=0.5)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    ops = build_ops(
        widths=tuple(int(v) for v in args.widths.split(",")),
        blocks=tuple(int(v) for v in args.blocks.split(",")),
        residual=not args.no_residual, stem_pw=args.stem_pw, stem_full=args.stem_full, bot_full=not args.bot_ds,
    )
    model = M1Net(ops).to(dev).to(memory_format=torch.channels_last_3d)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}) ops={len(ops)} "
          f"params={n_params:,} MACs={count_macs(ops)/1e9:.2f}G args={vars(args)}", flush=True)

    tr_paths, va_paths, val_subs = load_split(args.data_dir, args.val_seed, fold=args.fold, n_folds=args.n_folds, exclude_fold=args.exclude_fold)
    if args.train_all:  # everything except the two demo subjects, which stay a true held-out example
        demo = lambda p_: os.path.basename(p_).split("_")[0] in ALWAYS_VAL  # noqa: E731
        both = tr_paths + va_paths
        tr_paths, va_paths = [p_ for p_ in both if not demo(p_)], [p_ for p_ in both if demo(p_)]
        val_subs = sorted(ALWAYS_VAL)
    t0 = time.time()
    m_tr, y_tr, s_tr = load_to_device(tr_paths, dev, args.soft_dir, args.soft_w)
    m_va, y_va, s_va = load_to_device(va_paths, dev)
    va_names = [os.path.basename(p)[:-4] for p in va_paths]
    print(f"train {len(tr_paths)} vols, val {len(va_paths)} vols ({len(val_subs)} subjects), loaded in {time.time()-t0:.0f}s", flush=True)

    rot_deg = tuple(float(v) for v in args.rot_deg.split(","))
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998), use_buffers=True)
    decay, no_decay = [], []
    for n_, p_ in model.named_parameters():
        (decay if p_.ndim > 1 else no_decay).append(p_)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    it_per_ep = max(1, len(tr_paths) // args.batch_size)
    total = args.epochs * it_per_ep
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: (it + 1) / warm if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm))) * 0.99 + 0.01)

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    it = 0
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(tr_paths), device=dev)
        tot = 0.0
        for bi in range(it_per_ep):
            idx = perm[bi * args.batch_size:(bi + 1) * args.batch_size]
            with torch.no_grad():
                x, y = augment(m_tr, y_tr, s_tr, idx, args.aug, rot_deg, args.elastic_mm)
            x = x.contiguous(memory_format=torch.channels_last_3d)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            ema.update_parameters(model)
            tot += float(loss.detach())
            it += 1
        if ep == 1 or ep % 20 == 0 or ep == args.epochs:
            s = summarize(evaluate(ema.module, m_va, y_va, s_va, va_names))
            print(f"ep {ep:4d}/{args.epochs} {time.time()-t0:6.0f}s loss={tot/it_per_ep:.4f} | val dice={s['dice_mean']:.4f} "
                  f"(med {s['dice_median']:.3f} p10 {s['dice_p10']:.3f} min {s['dice_min']:.3f}) ncct={s.get('dice_ncct', 0):.3f} "
                  f"cta={s.get('dice_cta', 0):.3f} in_s1={s['in_s1']:.3f} cen={s['centroid_mm']:.1f}mm s1={s['dice_s1']:.3f}", flush=True)

    # The exported model is the final EMA: no checkpoint is picked on the validation set.
    final = ema.module
    torch.save({"ops": ops, "state": final.state_dict(), "args": vars(args)}, os.path.join(args.out_dir, "m1_net.pt"))
    n_w, n_bytes = export_m1bin(final, os.path.join(args.out_dir, "m1_unet3d_f16.bin"))
    rows = evaluate(final, m_va, y_va, s_va, va_names)
    rows_tta = evaluate(final, m_va, y_va, s_va, va_names, tta=True)
    if args.save_val_probs:
        os.makedirs(args.save_val_probs, exist_ok=True)
        final.eval()
        for i, name in enumerate(va_names):
            x = center_crop(m_va[i:i + 1]).float() / 255.0
            pr = predict(final, x.contiguous(memory_format=torch.channels_last_3d), tta=True)[0, 1:]
            np.savez_compressed(os.path.join(args.save_val_probs, name + ".npz"),
                                p=(pr * 255.0).round().clamp(0, 255).byte().cpu().numpy())
    stress = stress_test(final, m_va, y_va, s_va)
    out = {
        "args": vars(args), "params": n_w, "bytes": n_bytes, "macs_G": count_macs(ops) / 1e9,
        "train_seconds": time.time() - t0, "val_subs": val_subs,
        "val": summarize(rows), "val_tta": summarize(rows_tta), "stress": stress, "rows": rows, "rows_tta": rows_tta,
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as fp:
        json.dump(out, fp, indent=1)
    print("STRESS " + " ".join(f"{k}={v:.3f}" for k, v in stress.items()), flush=True)
    print(f"DONE {time.time()-t0:.0f}s | weights {n_bytes/1024:.0f} KB ({n_w:,} params) | val {json.dumps(out['val'])} | tta {json.dumps(out['val_tta'])}", flush=True)
    for r in rows:
        if any(k in r["name"] for k in ("0188", "0189")):
            print("  demo", r["name"], f"L={r['dice_L']:.3f} R={r['dice_R']:.3f} in_s1={r['in_s1_L']:.2f}/{r['in_s1_R']:.2f}", flush=True)


if __name__ == "__main__":
    main()
