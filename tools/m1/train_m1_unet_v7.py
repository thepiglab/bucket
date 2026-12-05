#!/usr/bin/env python3
"""Train enhanced v7 3D motor-cortex (M1) segmentation networks and export M1U3 v2/v3 weights.

Key upgrades over `train_m1_unet.py`:
  1. Architecture (`--arch v7` ~11.6 GMACs browser-fast, or `--arch teacher_xl` ~45 GMACs):
     - Optional 3-channel physics input (`--in-ch 3`): brain [0,80], wide [-50,250], bone/vessel [100,1200]
     - 4th encoder level (4x5x3 = whole-brain receptive field to prevent anterior/posterior gyral shifts)
     - Dilated 3x3x3 depthwise blocks (`dw2`, dilation=2 -> 5x5x5 RF at 0 extra FLOPs)
     - Left-right equivariant Bilateral Mirror Fusion (`mirror_cat` + residual `pw`) at 16x20x12, 8x10x6, 4x5x3
     - Squeeze-and-Excitation (`se`) global channel attention at every stage (NCCT/CTA/atrophy/tilt conditioning)
     - Smooth 2x trilinear upsampling (`upcat_tri`, align_corners=False) + LeakyReLU(0.1) (SIMD-free)
     - Training-only SpatialDropout3d in deeper stages (0 inference cost)
  2. Training-only Multi-Task Supervision (discarded on export -> 0 bytes / 0 FLOPs in WASM):
     - Deep supervision heads at 32x40x24 and 16x20x12
     - 8-channel multi-gyrus anatomical context head at 64x80x48 (SFG+cMFG L/R = precentral sulcus,
       SPL+SMG L/R = postcentral sulcus, Paracentral L/R = pars bracket, Ventricles+CSF, Cerebral WM)
  3. Paired NCCT <-> CTA World-Space Consistency + Modality MixUp:
     - Samples paired (NCCT, CTA) of the same subject in one batch, warps both onto the EXACT SAME
       augmented patient-world grid using each scan's own (lo_w, hi_w), applies independent intensity /
       synthetic CTA bright-vessel / stroke-lesion augmentations, and enforces symmetric KL + Dice
       consistency between their predicted probabilities.
  4. Sharper Loss + Better Optimization:
     - Boundary-weighted CE (3x weight near M1/S1 surface and central/precentral sulcal interface)
     - Combined Sample-Dice + Batch-Dice (stabilizes vertex-cut batches)
     - Warmup EMA decay + exact post-training `update_bn` pass so folded BN stats match EMA weights!

Exports clean `M1U3` v3 (or v2 when `--arch v5 --in-ch 2 --act relu`) op-list files for Rust/WASM.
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
MASTER_HALF = (64, 80, 48)
MARGIN_LO = (16, 16, 40)
MARGIN_HI = (16, 16, 16)
STORED = tuple(n + a + b for n, a, b in zip(MASTER, MARGIN_LO, MARGIN_HI))
STORED_HALF = tuple(n // 2 for n in STORED)
N_CLS = 5  # bg, M1 L, M1 R, S1 L, S1 R
N_AUX = 8  # ANT_L, ANT_R, POST_L, POST_R, PARA_L, PARA_R, CSF/Vent, WM
AUX_FLIP_PERM = [1, 0, 3, 2, 5, 4, 6, 7]
ALWAYS_VAL = {"sub-stroke0188", "sub-stroke0189"}
RES_SLOT = 10
MIR_SLOT = 11

# Backward-compatible superset of v2 opcodes (1..10 identical to train_m1_unet.py & m1.rs)
OPCODES = {
    "conv": 1,
    "dw": 2,
    "pw": 3,
    "pool": 4,
    "save": 5,
    "upcat": 6,
    "add": 7,
    "coord": 8,
    "s2d": 9,
    "d2s": 10,
    "dw2": 11,        # dilated 3x3x3 depthwise conv (dilation=2, padding=2)
    "mirror_cat": 12, # concat [x, flip_x(x)] along channel dim
    "se": 13,         # Squeeze-and-Excitation: GAP -> fc1(c->mid) -> act -> fc2(mid->c) -> sigmoid * x
    "upcat_tri": 14,  # 2x trilinear upsample (align_corners=False) + concat skip slot
}

ACT_NONE = 0
ACT_RELU = 1
ACT_LRELU = 2  # LeakyReLU(negative_slope=0.1)


def make_act(act_code):
    if act_code == ACT_RELU:
        return nn.ReLU(inplace=True)
    if act_code == ACT_LRELU:
        return nn.LeakyReLU(0.1, inplace=True)
    return nn.Identity()


def apply_act_fn(x, act_code):
    if act_code == ACT_RELU:
        return F.relu(x)
    if act_code == ACT_LRELU:
        return F.leaky_relu(x, negative_slope=0.1)
    return x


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


# --------------------------------------------------------------------------------------
# Architectures (flat op list + tap indices for training-only DS & aux heads)
# --------------------------------------------------------------------------------------
def build_ops(arch="v7", in_ch=3, act_code=ACT_LRELU, use_mirror=True, use_se=True, use_tri=True, n_cls=N_CLS):
    """Return (ops, taps) where `taps` maps resolution tag -> (op_index, channels) for DS/aux heads."""
    ops = []
    taps = {}
    up_op = "upcat_tri" if use_tri else "upcat"

    def ds(cin, cout, dilated=False):
        r = (cin == cout)
        if r:
            ops.append(("save", RES_SLOT, 0, 0))
        ops.append(("dw2" if dilated else "dw", cin, cin, act_code))
        ops.append(("pw", cin, cout, act_code))
        if r:
            ops.append(("add", RES_SLOT, 0, 0))

    def full_blk(cin, cout):
        r = (cin == cout)
        if r:
            ops.append(("save", RES_SLOT, 0, 0))
        ops.append(("conv", cin, cout, act_code))
        if r:
            ops.append(("add", RES_SLOT, 0, 0))

    def add_se(c):
        if use_se:
            mid = max(8, c // 4)
            ops.append(("se", c, mid, act_code))

    def add_mirror(c):
        if use_mirror:
            ops.append(("save", MIR_SLOT, 0, 0))
            ops.append(("mirror_cat", 0, 0, 0))
            ops.append(("pw", c * 2, c, act_code))
            ops.append(("add", MIR_SLOT, 0, 0))

    if arch == "v5":
        # Exact baseline architecture (32,64,128,256), with taps for DS & aux ablation!
        c0, c1, c2, c3 = 32, 64, 128, 256
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, 16, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", 19, c0, act_code))
        ds(c0, c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))
        ds(c0, c1); ds(c1, c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))
        ds(c1, c2); ds(c2, c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))
        ops.append(("conv", c2, c3, act_code))
        ops.append(("conv", c3, c3, act_code))
        ops.append((up_op, 2, 0, 0))
        ds(c3 + c2, c2); ds(c2, c2)
        taps["ds16"] = (len(ops) - 1, c2)
        ops.append((up_op, 1, 0, 0))
        ds(c2 + c1, c1); ds(c1, c1)
        taps["ds32"] = (len(ops) - 1, c1)
        ops.append((up_op, 0, 0, 0))
        ds(c1 + c0, c0); ds(c0, c0)
        taps["aux64"] = (len(ops) - 1, c0)
        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "v7":
        # Fast browser-budget (~11.5 GMACs) 4-level Multi-Scale Bilateral SE-UNet
        c0, c1, c2, c3, c4 = 32, 64, 128, 224, 256
        # Level 0: 64x80x48 (~2.3 mm)
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, 16, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", 19, c0, act_code))
        ds(c0, c0, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        # Level 1: 32x40x24 (~4.6 mm)
        ds(c0, c1, dilated=False)
        ds(c1, c1, dilated=False)
        ds(c1, c1, dilated=True)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        # Level 2: 16x20x12 (~9.2 mm)
        ds(c1, c2, dilated=False)
        ds(c2, c2, dilated=False)
        ds(c2, c2, dilated=True)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        # Level 3: 8x10x6 (~18.4 mm)
        ops.append(("conv", c2, c3, act_code))
        add_mirror(c3)
        full_blk(c3, c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        # Level 4 (Bottleneck): 4x5x3 (60 voxels = whole-brain global context!)
        ops.append(("conv", c3, c4, act_code))
        add_mirror(c4)
        full_blk(c4, c4)
        add_se(c4)

        # Decoder 3: 8x10x6
        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        ds(c3, c3, dilated=False)
        ds(c3, c3, dilated=True)
        add_mirror(c3)
        add_se(c3)

        # Decoder 2: 16x20x12
        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        ds(c2, c2, dilated=False)
        ds(c2, c2, dilated=True)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        # Decoder 1: 32x40x24
        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        ds(c1, c1, dilated=False)
        ds(c1, c1, dilated=True)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        # Decoder 0: 64x80x48
        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        ds(c0, c0, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "v7_res":
        # Browser-fast (~13.5 GMACs, high SGEMM efficiency -> ~3s in WASM!) FULL 3x3x3 ResUNet!
        # Zero depthwise bottlenecks: joint spatial-channel 3x3x3 convs at every level + 4th global level
        # + Bilateral Mirror Fusion + SE attention + Trilinear upsampling + LeakyReLU(0.1).
        c0, c1, c2, c3, c4 = 20, 44, 104, 208, 256
        # Level 0: 64x80x48
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, 16, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", 19, c0, act_code))
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        # Level 1: 32x40x24
        ops.append(("conv", c0, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        # Level 2: 16x20x12
        ops.append(("conv", c1, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        # Level 3: 8x10x6
        ops.append(("conv", c2, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        # Level 4: 4x5x3 (whole-brain receptive field!)
        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mirror(c4)
        add_se(c4)

        # Decoder 3: 8x10x6
        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)

        # Decoder 2: 16x20x12
        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        # Decoder 1: 32x40x24
        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        # Decoder 0: 64x80x48
        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        full_blk(c0, c0)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "v7_hybrid":
        # Optimal browser-fast Pareto arch (~15.5 GMACs, ~1.0s 1-thread Rust / ~3.2s WASM!):
        # Wide 32-ch high-res L0 (64x80x48) with conv3 + DS + dilated dw2,
        # FULL 3x3x3 ResConvs at EVERY lower level L1..L4 (48, 128, 224, 256) — zero DS bottleneck!
        # + 4th global level (4x5x3) + Bilateral Mirror Fusion + SE + Trilinear upsampling + LeakyReLU(0.1).
        c0, c1, c2, c3, c4 = 32, 48, 128, 224, 256
        # Level 0: 64x80x48
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, 16, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", 19, c0, act_code))
        ds(c0, c0, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        # Level 1: 32x40x24 (FULL 3x3x3 ResConv!)
        ops.append(("conv", c0, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        # Level 2: 16x20x12 (FULL 3x3x3 ResConv + Mirror!)
        ops.append(("conv", c1, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        # Level 3: 8x10x6 (FULL 3x3x3 ResConv + Mirror!)
        ops.append(("conv", c2, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        # Level 4: 4x5x3 (whole-brain receptive field!)
        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mirror(c4)
        add_se(c4)

        # Decoder 3: 8x10x6
        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)

        # Decoder 2: 16x20x12
        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        # Decoder 1: 32x40x24
        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        # Decoder 0: 64x80x48
        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        ds(c0, c0, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "v7_fast":
        # Ultra-snappy browser-fast Pareto arch (~14.0 GMACs, ~1.12s 1-thread -> ~3.3s WASM!):
        # 28-ch high-res L0 (conv3 + DS + dilated dw2) + FULL 3x3x3 ResConvs at L1..L4 (44, 112, 208, 256)
        # + 4th global level (4x5x3) + Bilateral Mirror Fusion + SE + Trilinear + LeakyReLU(0.1).
        c0, c1, c2, c3, c4 = 28, 44, 112, 208, 256
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, 16, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", 19, c0, act_code))
        ds(c0, c0, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mirror(c4)
        add_se(c4)

        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)

        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        ds(c0, c0, dilated=False)
        ds(c0, c0, dilated=True)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "teacher_xxl":
        # Maximum-capacity B200 Super-Teacher (~105 GMACs): 48,96,192,320,384 with 2 ResBlocks per level!
        c0, c1, c2, c3, c4 = 48, 96, 192, 320, 384
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, 24, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", 27, c0, act_code))
        full_blk(c0, c0)
        full_blk(c0, c0)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        full_blk(c1, c1)
        full_blk(c1, c1)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        full_blk(c2, c2)
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mirror(c4)
        add_se(c4)

        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)

        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        full_blk(c0, c0)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    if arch == "teacher_xl":
        # High-capacity Full-Conv 3D ResUNet (~45 GMACs) for multi-architecture distillation!
        c0, c1, c2, c3, c4 = 40, 80, 160, 288, 320
        ops.append(("s2d", 0, 0, 0))
        ops.append(("pw", in_ch * 8, 24, act_code))
        ops.append(("coord", 0, 0, 0))
        ops.append(("conv", 27, c0, act_code))
        full_blk(c0, c0)
        add_se(c0)
        ops.append(("save", 0, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c0, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        ops.append(("save", 1, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c1, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        ops.append(("save", 2, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c2, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)
        ops.append(("save", 3, 0, 0))
        ops.append(("pool", 0, 0, 0))

        ops.append(("conv", c3, c4, act_code))
        full_blk(c4, c4)
        add_mirror(c4)
        add_se(c4)

        ops.append((up_op, 3, 0, 0))
        ops.append(("pw", c4 + c3, c3, act_code))
        full_blk(c3, c3)
        add_mirror(c3)
        add_se(c3)

        ops.append((up_op, 2, 0, 0))
        ops.append(("pw", c3 + c2, c2, act_code))
        full_blk(c2, c2)
        add_mirror(c2)
        add_se(c2)
        taps["ds16"] = (len(ops) - 1, c2)

        ops.append((up_op, 1, 0, 0))
        ops.append(("pw", c2 + c1, c1, act_code))
        full_blk(c1, c1)
        add_se(c1)
        taps["ds32"] = (len(ops) - 1, c1)

        ops.append((up_op, 0, 0, 0))
        ops.append(("pw", c1 + c0, c0, act_code))
        full_blk(c0, c0)
        add_se(c0)
        taps["aux64"] = (len(ops) - 1, c0)

        ops.append(("pw", c0, n_cls * 8, ACT_NONE))
        ops.append(("d2s", 0, 0, 0))
        return ops, taps

    raise ValueError(f"Unknown arch: {arch}")


class SEBlock3d(nn.Module):
    def __init__(self, c, mid, act_code):
        super().__init__()
        self.fc1 = nn.Linear(c, mid, bias=True)
        self.act = make_act(act_code)
        self.fc2 = nn.Linear(mid, c, bias=True)

    def forward(self, x):
        g = x.mean(dim=(2, 3, 4))
        g = torch.sigmoid(self.fc2(self.act(self.fc1(g))))
        return x * g[:, :, None, None, None]


class M1NetV7(nn.Module):
    def __init__(self, ops, taps=None, drop_p=0.0, use_ds=True, use_aux=True):
        super().__init__()
        self.ops = list(ops)
        self.taps = dict(taps or {})
        self.drop_p = float(drop_p)
        layers = []
        # Identify pool depth at each op to place SpatialDropout3d only in deep levels (>= 2 pools)
        depth = 0
        self.op_depth = []
        for i, (kind, a, b, act_code) in enumerate(self.ops):
            if kind == "pool":
                depth += 1
            elif kind in ("upcat", "upcat_tri"):
                depth = max(0, depth - 1)
            self.op_depth.append(depth)
            last = (i == len(self.ops) - 2)
            if kind == "conv":
                layers.append(nn.Sequential(nn.Conv3d(a, b, 3, padding=1, bias=False), nn.BatchNorm3d(b), make_act(act_code)))
            elif kind == "dw":
                layers.append(nn.Sequential(nn.Conv3d(a, a, 3, padding=1, groups=a, bias=False), nn.BatchNorm3d(a), make_act(act_code)))
            elif kind == "dw2":
                layers.append(nn.Sequential(nn.Conv3d(a, a, 3, padding=2, dilation=2, groups=a, bias=False), nn.BatchNorm3d(a), make_act(act_code)))
            elif kind == "pw" and last:
                layers.append(nn.Conv3d(a, b, 1, bias=True))
            elif kind == "pw":
                layers.append(nn.Sequential(nn.Conv3d(a, b, 1, bias=False), nn.BatchNorm3d(b), make_act(act_code)))
            elif kind == "se":
                layers.append(SEBlock3d(a, b, act_code))
            else:
                layers.append(nn.Identity())
        self.layers = nn.ModuleList(layers)
        self.drop3d = nn.Dropout3d(p=self.drop_p) if self.drop_p > 0 else None

        # Training-only heads (NEVER exported to M1U3!)
        self.ds16_head = nn.Conv3d(self.taps["ds16"][1], N_CLS, 1) if (use_ds and "ds16" in self.taps) else None
        self.ds32_head = nn.Conv3d(self.taps["ds32"][1], N_CLS, 1) if (use_ds and "ds32" in self.taps) else None
        self.aux64_head = nn.Conv3d(self.taps["aux64"][1], N_AUX, 1) if (use_aux and "aux64" in self.taps) else None

    def forward(self, x, return_aux=False):
        slots = {}
        extra = {}
        tap_idx = {v[0]: k for k, v in self.taps.items()}
        for i, ((kind, a, _b, act_code), layer) in enumerate(zip(self.ops, self.layers)):
            if kind in ("conv", "dw", "dw2", "pw", "se"):
                x = layer(x)
                if self.training and self.drop3d is not None and kind in ("conv", "pw") and self.op_depth[i] >= 3 and i < len(self.ops) - 2:
                    x = self.drop3d(x)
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
                if act_code > 0:
                    x = apply_act_fn(x, act_code)
            elif kind == "upcat":
                x = torch.cat([F.interpolate(x, scale_factor=2, mode="nearest"), slots.pop(a)], dim=1)
            elif kind == "upcat_tri":
                x = torch.cat([F.interpolate(x, scale_factor=2, mode="trilinear", align_corners=False), slots.pop(a)], dim=1)
            elif kind == "mirror_cat":
                x = torch.cat([x, x.flip(2)], dim=1)

            if return_aux and i in tap_idx:
                tag = tap_idx[i]
                if tag == "ds16" and self.ds16_head is not None:
                    extra["ds16"] = self.ds16_head(x)
                elif tag == "ds32" and self.ds32_head is not None:
                    extra["ds32"] = self.ds32_head(x)
                elif tag == "aux64" and self.aux64_head is not None:
                    extra["aux64"] = self.aux64_head(x)

        if return_aux:
            return x, extra
        return x


def fold(layer):
    if isinstance(layer, nn.Conv3d):
        return layer.weight.detach().float().cpu().numpy(), layer.bias.detach().float().cpu().numpy()
    conv, bn = layer[0], layer[1]
    w = conv.weight.detach().float()
    scale = bn.weight.detach().float() / torch.sqrt(bn.running_var.detach().float() + bn.eps)
    b = bn.bias.detach().float() - bn.running_mean.detach().float() * scale
    return (w * scale.view(-1, 1, 1, 1, 1)).cpu().numpy(), b.cpu().numpy()


def is_v2_compatible(ops, in_ch):
    if in_ch != 2:
        return False
    for kind, _a, _b, act_code in ops:
        if kind not in ("conv", "dw", "pw", "pool", "save", "upcat", "add", "coord", "s2d", "d2s"):
            return False
        if act_code not in (0, 1):
            return False
    return True


def export_m1bin(model: M1NetV7, out_path: str, in_ch: int):
    """Write M1U3 v2 (if strictly v2-compatible) or v3 (with `in_ch` + new ops) FP16 weights."""
    model.eval()
    v2 = is_v2_compatible(model.ops, in_ch)
    n_params = 0
    with open(out_path, "wb") as fp:
        fp.write(b"M1U3")
        if v2:
            fp.write(struct.pack("<6I", 2, MASTER[0], MASTER[1], MASTER[2], N_CLS, len(model.ops)))
        else:
            fp.write(struct.pack("<7I", 3, MASTER[0], MASTER[1], MASTER[2], N_CLS, len(model.ops), in_ch))
        for (kind, a, b, act_code), layer in zip(model.ops, model.layers):
            fp.write(struct.pack("<4I", OPCODES[kind], a, b, act_code))
            if kind in ("conv", "dw", "dw2", "pw"):
                for t in fold(layer):
                    flat = np.ascontiguousarray(t, dtype=np.float16).ravel()
                    n_params += flat.size
                    fp.write(struct.pack("<I", flat.size))
                    fp.write(flat.tobytes())
            elif kind == "se":
                for t in (
                    layer.fc1.weight.detach().float().cpu().numpy(),
                    layer.fc1.bias.detach().float().cpu().numpy(),
                    layer.fc2.weight.detach().float().cpu().numpy(),
                    layer.fc2.bias.detach().float().cpu().numpy(),
                ):
                    flat = np.ascontiguousarray(t, dtype=np.float16).ravel()
                    n_params += flat.size
                    fp.write(struct.pack("<I", flat.size))
                    fp.write(flat.tobytes())
    return n_params, os.path.getsize(out_path), (2 if v2 else 3)


def count_macs(ops):
    vox = MASTER[0] * MASTER[1] * MASTER[2]
    macs = 0
    for kind, a, b, _ in ops:
        if kind == "s2d":
            vox //= 8
        elif kind == "d2s":
            vox *= 8
        elif kind == "pool":
            vox //= 8
        elif kind in ("upcat", "upcat_tri"):
            vox *= 8
        elif kind == "conv":
            macs += vox * a * b * 27
        elif kind in ("dw", "dw2"):
            macs += vox * a * 27
        elif kind == "pw":
            macs += vox * a * b
        elif kind == "se":
            macs += 2 * a * b + vox * a
    return macs


# --------------------------------------------------------------------------------------
# Dataset + Paired World-Space Augmentation
# --------------------------------------------------------------------------------------
MIN_M1_IN_BOX = 0.5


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


def load_to_device(paths, device, in_ch=3, load_aux=True, soft_dir=None, soft_w=0.5):
    """Load volumes onto GPU as uint8, plus exact world boxes (lo_w, hi_w) for paired alignment."""
    n = len(paths)
    m = torch.empty((n, in_ch) + STORED, dtype=torch.uint8, device=device)
    y = torch.empty((n, 4) + STORED, dtype=torch.uint8, device=device)
    lo_w = torch.empty((n, 3), dtype=torch.float32, device=device)
    hi_w = torch.empty((n, 3), dtype=torch.float32, device=device)
    aux = None
    n_soft = 0
    for i, p in enumerate(paths):
        d = np.load(p)
        mi = d["m"][:in_ch]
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
        m[i] = torch.from_numpy(mi).to(device)
        y[i] = torch.from_numpy(yi).to(device)
        lo_w[i] = torch.from_numpy(d["lo_w"].astype(np.float32)).to(device)
        hi_w[i] = torch.from_numpy(d["hi_w"].astype(np.float32)).to(device)
        if load_aux and "aux" in d:
            if aux is None:
                aux = torch.empty((n, N_AUX) + STORED_HALF, dtype=torch.uint8, device=device)
            aux[i] = torch.from_numpy(d["aux"]).to(device)
    if soft_dir:
        print(f"soft targets blended for {n_soft} of {n} volumes (weight {soft_w})", flush=True)
    return m, y, aux, lo_w, hi_w


def build_subject_pairs(paths):
    """Map each subject -> list of indices [ncct_idx, cta_idx] (or singletons if only 1 modality)."""
    by_sub = {}
    for i, p in enumerate(paths):
        name = os.path.basename(p)[:-4]
        sub, mod = name.split("_", 1)
        by_sub.setdefault(sub, {})[mod] = i
    pairs = []
    for sub in sorted(by_sub):
        d = by_sub[sub]
        if "ncct" in d and "cta" in d:
            pairs.append((d["ncct"], d["cta"]))
        else:
            idx = next(iter(d.values()))
            pairs.append((idx, idx))
    return pairs


def center_crop(t):
    (x0, y0, z0), (nx, ny, nz) = MARGIN_LO, MASTER
    return t[..., x0:x0 + nx, y0:y0 + ny, z0:z0 + nz]


def gauss1d(sigma, device):
    r = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), r


def blur_axis(x, sigma, axis):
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
    zeros, ones = torch.zeros_like(rx), torch.ones_like(rx)

    def mat(rows):
        return torch.stack([torch.stack(r, dim=-1) for r in rows], dim=-2)

    Rx = mat([[ones, zeros, zeros], [zeros, rx.cos(), -rx.sin()], [zeros, rx.sin(), rx.cos()]])
    Ry = mat([[ry.cos(), zeros, ry.sin()], [zeros, ones, zeros], [-ry.sin(), zeros, ry.cos()]])
    Rz = mat([[rz.cos(), -rz.sin(), zeros], [rz.sin(), rz.cos(), zeros], [zeros, zeros, ones]])
    return Rz @ Ry @ Rx


ELASTIC_GRID = (6, 7, 5)


def make_grid(h_src, h_ref, mid_delta, A, t_mm, cp_mm, out_shape):
    """Build sampling grid on `src` stored volume that samples the exact same world coordinates
    as `ref` box warped by (A, t_mm, cp_mm). Works identically for full-res MASTER and half-res MASTER_HALF."""
    dev, bsz = h_src.device, h_src.shape[0]
    f = torch.tensor([MASTER[a] / STORED[a] for a in range(3)], device=dev)
    c = torch.tensor([(2.0 * MARGIN_LO[a] + MASTER[a]) / STORED[a] - 1.0 for a in range(3)], device=dev)
    # p_w(u) - mid_src = (mid_ref - mid_src) + A @ (u * h_ref) + t_mm + d_mm(u)
    A3 = (f[None, :, None] / h_src[:, :, None]) * A * h_ref[:, None, :]
    t3 = c[None, :] + f[None, :] * (t_mm + mid_delta) / h_src
    theta = torch.zeros(bsz, 3, 4, device=dev)
    theta[:, :, :3] = A3.flip(1).flip(2)
    theta[:, :, 3] = t3.flip(1)
    grid = F.affine_grid(theta, (bsz, 1) + out_shape, align_corners=False)
    if cp_mm is not None:
        d = F.interpolate(cp_mm, size=out_shape, mode="trilinear", align_corners=True)
        d = d * (f[None, :] / h_src).view(bsz, 3, 1, 1, 1)
        grid = grid + d.permute(0, 2, 3, 4, 1).flip(-1)
    return grid


def intensity_augment(x, h_ref, cut, cta_vessel_aug=True):
    """CT/CTA scanner, noise, hypodense stroke lesion, and bright CTA vessel / hyperdense clot aug."""
    dev = x.device
    bsz, in_ch = x.shape[0], x.shape[1]

    def U(lo, hi, n=bsz):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    if torch.rand(()) < 0.30:
        x = blur_axis(x, float(U(0.5, 2.0, 1)), 2)
    if torch.rand(()) < 0.30:
        s = float(U(0.4, 1.0, 1))
        x = blur_axis(blur_axis(x, s, 0), s, 1)

    hu0 = x[:, 0] * 80.0
    sat = hu0 >= 79.5
    shift = U(-5.5, 5.5).view(-1, 1, 1, 1)
    scale = U(0.90, 1.10).view(-1, 1, 1, 1)
    sigma = (22.0 * torch.rand(bsz, device=dev) ** 2).view(-1, 1, 1, 1)
    noise = torch.randn_like(hu0) * sigma
    if torch.rand(()) < 0.5:
        noise = blur_axis(blur_axis(noise.unsqueeze(1), 0.7, 0), 0.7, 1).squeeze(1) * 2.0

    axes = [((torch.arange(n, device=dev, dtype=torch.float32) + 0.5) / n * 2.0 - 1.0) for n in MASTER]
    les = torch.zeros_like(hu0)
    chronic = torch.zeros_like(hu0)
    bright = torch.zeros_like(hu0)  # synthetic bright CTA cortical vessels / focal hyperdense clot
    for i in range(bsz):
        if torch.rand(()) < 0.32:
            c = U(-0.75, 0.75, 3)
            rad = U(8, 34, 3) / h_ref[i]
            d2 = ((axes[0][:, None, None] - c[0]) / rad[0]) ** 2 + ((axes[1][None, :, None] - c[1]) / rad[1]) ** 2 \
                + ((axes[2][None, None, :] - c[2]) / rad[2]) ** 2
            w = torch.sigmoid((1.0 - d2.sqrt()) * 6.0)
            if torch.rand(()) < 0.30:
                chronic[i] = w
            else:
                les[i] = w * float(U(4, 15, 1))
        if cta_vessel_aug and torch.rand(()) < 0.25:
            # 1-3 thin elongated high-HU cortical vessels / hyperdense spots (simulate CTA cortical arteries)
            for _ in range(int(torch.randint(1, 4, (1,)).item())):
                c = U(-0.75, 0.75, 3)
                # Elongated ellipsoid (tubular vessel segment ~2mm radius x 12-30mm length)
                radii = torch.tensor([float(U(1.5, 4.0, 1)), float(U(1.5, 4.0, 1)), float(U(10.0, 28.0, 1))], device=dev)
                radii = radii[torch.randperm(3, device=dev)] / h_ref[i]
                d2 = ((axes[0][:, None, None] - c[0]) / radii[0]) ** 2 + ((axes[1][None, :, None] - c[1]) / radii[1]) ** 2 \
                    + ((axes[2][None, None, :] - c[2]) / radii[2]) ** 2
                w = torch.sigmoid((1.0 - d2.sqrt()) * 5.0)
                bright[i] = bright[i] + w * float(U(40.0, 180.0, 1))

    tissue = ((hu0 > 15.0) & (hu0 < 65.0)).float()
    intracranial = (x[:, 1] < 0.92).float()  # avoid modifying skull bone
    bright_eff = bright * intracranial
    hu0n = (hu0 - 35.0) * scale + 35.0 + shift - les * tissue + bright_eff
    hu0n = hu0n * (1.0 - chronic * tissue) + (8.0 + shift) * chronic * tissue
    hu0n = torch.where(sat, hu0, hu0n + noise).clamp(0.0, 80.0)
    d_hu = shift - les * tissue - chronic * tissue * 25.0 + bright_eff + noise
    x1 = (x[:, 1] + d_hu / 300.0).clamp(0.0, 1.0)
    chans = [hu0n / 80.0, x1]
    if in_ch >= 3:
        # Bone/vessel channel [100, 1200] HU: bright CTA vessels + small noise/scale
        bone_scale = U(0.95, 1.05).view(-1, 1, 1, 1)
        x2 = (x[:, 2] * bone_scale + (bright_eff + 0.5 * noise) / 1100.0).clamp(0.0, 1.0)
        chans.append(x2)
    x = torch.stack(chans, dim=1)
    for i in torch.nonzero(cut).flatten().tolist():
        n_pad = int(round(6.0 / (float(2.0 * h_ref[i, 2]) / MASTER[2])))
        x[i, :, :, :, MASTER[2] - n_pad:] = 0.0
    return x


def augment_paired(m_u8, y_u8, aux_u8, lo_w, hi_w, idx_a, idx_b, aug=1.0,
                   rot_deg=(22.0, 22.0, 32.0), elastic_mm=3.5, mix_prob=0.25, cta_vessel_aug=True):
    """World-space co-registered paired augmentation for `P` subjects (`idx_a` = NCCT, `idx_b` = CTA).

    Returns:
      x_a, x_b: [P, C, *MASTER] co-registered in exact same augmented world frame
      y:        [P, 4, *MASTER] shared ground truth
      aux:      [P, 8, *MASTER_HALF] shared half-res multi-gyrus ground truth (or None)
    """
    dev = m_u8.device
    P = idx_a.numel()

    # Randomly choose which modality's canonical box is the reference frame (50/50)
    swap = torch.rand(P, device=dev) < 0.5
    ref_idx = torch.where(swap, idx_b, idx_a)
    oth_idx = torch.where(swap, idx_a, idx_b)

    ma = m_u8[ref_idx].float() / 255.0
    mb = m_u8[oth_idx].float() / 255.0
    y = y_u8[ref_idx].float() / 255.0
    aux = aux_u8[ref_idx].float() / 255.0 if aux_u8 is not None else None

    lo_a, hi_a = lo_w[ref_idx], hi_w[ref_idx]
    lo_b, hi_b = lo_w[oth_idx], hi_w[oth_idx]
    h_a = 0.5 * (hi_a - lo_a)
    h_b = 0.5 * (hi_b - lo_b)
    mid_a = 0.5 * (lo_a + hi_a)
    mid_b = 0.5 * (lo_b + hi_b)
    mid_delta = mid_a - mid_b  # vector from B's center to A's center in world mm

    # Shared left-right flip (must flip mid_delta x-component too!)
    flip = torch.rand(P, device=dev) < 0.5
    if flip.any():
        ma[flip] = ma[flip].flip(2)
        mb[flip] = mb[flip].flip(2)
        y[flip] = y[flip].flip(2)[:, [1, 0, 3, 2]]
        if aux is not None:
            aux[flip] = aux[flip].flip(2)[:, AUX_FLIP_PERM]
        mid_delta = mid_delta.clone()
        mid_delta[flip, 0] = -mid_delta[flip, 0]

    def U(lo, hi, n=P):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    keep = (torch.rand(P, device=dev) < 0.12).float()
    amp = (1.0 - keep) * aug
    rx = torch.deg2rad(U(-rot_deg[0], rot_deg[0])) * amp
    ry = torch.deg2rad(U(-rot_deg[1], rot_deg[1])) * amp
    rz = torch.deg2rad(U(-rot_deg[2], rot_deg[2])) * amp
    iso = torch.exp(U(-0.10, 0.10) * amp)
    sc = torch.exp(torch.stack([U(-0.04, 0.04), U(-0.04, 0.04), U(-0.04, 0.04)], dim=-1) * amp[:, None]) * iso[:, None]
    A = rot_mats(rx, ry, rz) @ torch.diag_embed(sc)
    t_mm = torch.stack([U(-6, 6), U(-8, 8), U(-8, 8)], dim=-1) * amp[:, None]
    cut = (torch.rand(P, device=dev) < 0.12) & (amp > 0)
    t_mm[:, 2] -= cut.float() * U(8, 45)

    cp_mm = None
    if elastic_mm > 0 and aug > 0:
        sig = U(0, elastic_mm) * amp * (torch.rand(P, device=dev) < 0.7).float()
        cp_mm = torch.randn(P, 3, *ELASTIC_GRID, device=dev).clamp(-2.5, 2.5) * sig.view(-1, 1, 1, 1, 1)

    grid_a = make_grid(h_a, h_a, torch.zeros_like(mid_delta), A, t_mm, cp_mm, MASTER)
    grid_b = make_grid(h_b, h_a, mid_delta, A, t_mm, cp_mm, MASTER)

    xa = F.grid_sample(ma, grid_a, mode="bilinear", padding_mode="border", align_corners=False)
    xb = F.grid_sample(mb, grid_b, mode="bilinear", padding_mode="border", align_corners=False)
    y = F.grid_sample(y, grid_a, mode="bilinear", padding_mode="zeros", align_corners=False)
    if aux is not None:
        grid_aux = make_grid(h_a, h_a, torch.zeros_like(mid_delta), A, t_mm, cp_mm, MASTER_HALF)
        aux = F.grid_sample(aux, grid_aux, mode="bilinear", padding_mode="zeros", align_corners=False)

    # Zero targets in vertex-cut strip
    for i in torch.nonzero(cut).flatten().tolist():
        n_pad = int(round(6.0 / (float(2.0 * h_a[i, 2]) / MASTER[2])))
        y[i, :, :, :, MASTER[2] - n_pad:] = 0.0
        if aux is not None:
            aux[i, :, :, :, MASTER_HALF[2] - max(1, n_pad // 2):] = 0.0

    # Cross-modal intensity MixUp on a subset of pairs BEFORE scanner noise!
    if mix_prob > 0 and aug > 0:
        do_mix = torch.rand(P, device=dev) < mix_prob
        if do_mix.any():
            alpha = torch.rand(P, 1, 1, 1, 1, device=dev)
            xb = torch.where(do_mix.view(P, 1, 1, 1, 1), alpha * xa + (1.0 - alpha) * xb, xb)

    if aug > 0:
        xa = intensity_augment(xa, h_a, cut, cta_vessel_aug=cta_vessel_aug)
        xb = intensity_augment(xb, h_a, cut, cta_vessel_aug=cta_vessel_aug)

    return xa, xb, y, aux


def augment_single(m_u8, y_u8, aux_u8, lo_w, hi_w, idx, aug=1.0,
                   rot_deg=(22.0, 22.0, 32.0), elastic_mm=3.5, cta_vessel_aug=True):
    dev = m_u8.device
    bsz = idx.numel()
    m = m_u8[idx].float() / 255.0
    y = y_u8[idx].float() / 255.0
    aux = aux_u8[idx].float() / 255.0 if aux_u8 is not None else None
    h = 0.5 * (hi_w[idx] - lo_w[idx])

    flip = torch.rand(bsz, device=dev) < 0.5
    if flip.any():
        m[flip] = m[flip].flip(2)
        y[flip] = y[flip].flip(2)[:, [1, 0, 3, 2]]
        if aux is not None:
            aux[flip] = aux[flip].flip(2)[:, AUX_FLIP_PERM]

    def U(lo, hi, n=bsz):
        return torch.rand(n, device=dev) * (hi - lo) + lo

    keep = (torch.rand(bsz, device=dev) < 0.12).float()
    amp = (1.0 - keep) * aug
    rx = torch.deg2rad(U(-rot_deg[0], rot_deg[0])) * amp
    ry = torch.deg2rad(U(-rot_deg[1], rot_deg[1])) * amp
    rz = torch.deg2rad(U(-rot_deg[2], rot_deg[2])) * amp
    iso = torch.exp(U(-0.10, 0.10) * amp)
    sc = torch.exp(torch.stack([U(-0.04, 0.04), U(-0.04, 0.04), U(-0.04, 0.04)], dim=-1) * amp[:, None]) * iso[:, None]
    A = rot_mats(rx, ry, rz) @ torch.diag_embed(sc)
    t_mm = torch.stack([U(-6, 6), U(-8, 8), U(-8, 8)], dim=-1) * amp[:, None]
    cut = (torch.rand(bsz, device=dev) < 0.12) & (amp > 0)
    t_mm[:, 2] -= cut.float() * U(8, 45)

    cp_mm = None
    if elastic_mm > 0 and aug > 0:
        sig = U(0, elastic_mm) * amp * (torch.rand(bsz, device=dev) < 0.7).float()
        cp_mm = torch.randn(bsz, 3, *ELASTIC_GRID, device=dev).clamp(-2.5, 2.5) * sig.view(-1, 1, 1, 1, 1)

    z_delta = torch.zeros_like(h)
    grid = make_grid(h, h, z_delta, A, t_mm, cp_mm, MASTER)
    x = F.grid_sample(m, grid, mode="bilinear", padding_mode="border", align_corners=False)
    y = F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if aux is not None:
        grid_aux = make_grid(h, h, z_delta, A, t_mm, cp_mm, MASTER_HALF)
        aux = F.grid_sample(aux, grid_aux, mode="bilinear", padding_mode="zeros", align_corners=False)

    for i in torch.nonzero(cut).flatten().tolist():
        n_pad = int(round(6.0 / (float(2.0 * h[i, 2]) / MASTER[2])))
        y[i, :, :, :, MASTER[2] - n_pad:] = 0.0
        if aux is not None:
            aux[i, :, :, :, MASTER_HALF[2] - max(1, n_pad // 2):] = 0.0

    if aug > 0:
        x = intensity_augment(x, h, cut, cta_vessel_aug=cta_vessel_aug)
    return x, y, aux


# --------------------------------------------------------------------------------------
# Loss functions (Boundary CE + Sample/Batch Dice + Deep Supervision + Multi-Gyrus Aux + Consistency)
# --------------------------------------------------------------------------------------
CLASS_W = (1.0, 1.0, 0.5, 0.5)


def targets_5(y4):
    bg = (1.0 - y4.sum(dim=1, keepdim=True)).clamp(0.0, 1.0)
    return torch.cat([bg, y4], dim=1)


def seg_loss(logits, y4, bnd_w=0.0):
    t = targets_5(y4)
    logp = F.log_softmax(logits.float(), dim=1)
    ce_map = -(t * logp).sum(dim=1)  # [B, X, Y, Z]
    if bnd_w > 0.0:
        # Highlight morphological boundary around M1/S1 (~2 voxel shell) so sulcal walls sharpen!
        fg = y4.sum(dim=1, keepdim=True).clamp(0.0, 1.0)
        dil = F.max_pool3d(fg, 5, stride=1, padding=2)
        ero = -F.max_pool3d(-fg, 5, stride=1, padding=2)
        shell = (dil - ero).squeeze(1)  # ~1 on boundary shell, 0 elsewhere
        w_vox = 1.0 + bnd_w * shell
        ce = (ce_map * w_vox).mean()
    else:
        ce = ce_map.mean()
    p = logp.exp()
    w = torch.tensor(CLASS_W, device=logits.device)
    # Sample Dice
    inter = (p[:, 1:] * t[:, 1:]).sum(dim=(2, 3, 4))
    den = p[:, 1:].sum(dim=(2, 3, 4)) + t[:, 1:].sum(dim=(2, 3, 4)) + 1.0
    s_dice = 1.0 - (2.0 * inter + 1.0) / den
    loss_sd = (s_dice * w).sum(dim=1).mean() / w.sum()
    # Batch Dice (stabilizes partial/cut volumes!)
    b_inter = (p[:, 1:] * t[:, 1:]).sum(dim=(0, 2, 3, 4))
    b_den = p[:, 1:].sum(dim=(0, 2, 3, 4)) + t[:, 1:].sum(dim=(0, 2, 3, 4)) + 1.0
    b_dice = 1.0 - (2.0 * b_inter + 1.0) / b_den
    loss_bd = (b_dice * w).sum() / w.sum()
    return ce + 0.6 * loss_sd + 0.4 * loss_bd


def aux_loss(aux_logits, aux_gt):
    """Multi-label soft BCE + soft Dice on the 8 flanking anatomical structures @ 64x80x48."""
    lg = aux_logits.float()
    gt = aux_gt.float()
    bce = F.binary_cross_entropy_with_logits(lg, gt)
    p = torch.sigmoid(lg)
    inter = (p * gt).sum(dim=(0, 2, 3, 4))
    den = p.sum(dim=(0, 2, 3, 4)) + gt.sum(dim=(0, 2, 3, 4)) + 1.0
    dice = (1.0 - (2.0 * inter + 1.0) / den).mean()
    return 0.5 * bce + 0.5 * dice


def cross_modal_consistency_loss(logits_a, logits_b):
    """Symmetric KL + soft-Dice consistency between co-registered NCCT & CTA predictions."""
    la, lb = logits_a.float(), logits_b.float()
    pa = F.softmax(la, dim=1)
    pb = F.softmax(lb, dim=1)
    lpa = F.log_softmax(la, dim=1)
    lpb = F.log_softmax(lb, dim=1)
    # Stop-grad symmetric KL (stable, prevents trivial collapse!)
    kl = 0.5 * (
        (pa.detach() * (lpa.detach() - lpb)).sum(dim=1).mean()
        + (pb.detach() * (lpb.detach() - lpa)).sum(dim=1).mean()
    )
    # Foreground M1/S1 Dice consistency
    inter = (pa[:, 1:] * pb[:, 1:]).sum(dim=(2, 3, 4))
    den = pa[:, 1:].sum(dim=(2, 3, 4)) + pb[:, 1:].sum(dim=(2, 3, 4)) + 1.0
    d_cons = (1.0 - (2.0 * inter + 1.0) / den).mean()
    return kl + 0.5 * d_cons


# --------------------------------------------------------------------------------------
# Inference, Evaluation, Stress Test & BN Calibration
# --------------------------------------------------------------------------------------
@torch.no_grad()
def predict(model, x, tta=False, multi_tta=False):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        p = F.softmax(model(x).float(), dim=1)
        if tta or multi_tta:
            pf = F.softmax(model(x.flip(2)).float(), dim=1).flip(2)[:, [0, 2, 1, 4, 3]]
            p = 0.5 * (p + pf)
    return p


@torch.no_grad()
def calibrate_bn(ema_model, m_tr, y_tr, aux_tr, lo_tr, hi_tr, rot_deg, elastic_mm, batch_size, n_batches=40):
    """Recompute exact BatchNorm running mean/var of the EMA model on augmented training batches."""
    ema_model.train()
    for mod in ema_model.modules():
        if isinstance(mod, nn.BatchNorm3d):
            mod.reset_running_stats()
            mod.momentum = None  # cumulative moving average
    n = m_tr.shape[0]
    dev = m_tr.device
    for _ in range(n_batches):
        idx = torch.randint(0, n, (batch_size,), device=dev)
        x, _, _ = augment_single(m_tr, y_tr, aux_tr, lo_tr, hi_tr, idx, 1.0, rot_deg, elastic_mm, cta_vessel_aug=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            _ = ema_model(x.contiguous(memory_format=torch.channels_last_3d))
    ema_model.eval()


@torch.no_grad()
def evaluate(model, m_u8, y_u8, span, names, tta=False):
    model.eval()
    rows = []
    for i in range(m_u8.shape[0]):
        x = center_crop(m_u8[i:i + 1]).float() / 255.0
        y = center_crop(y_u8[i:i + 1]).float() / 255.0
        lab = predict(model, x.contiguous(memory_format=torch.channels_last_3d), tta)[0].argmax(dim=0)
        gt = y[0] >= 0.5
        vox_mm = (span[i] / torch.tensor(MASTER, device=span.device)).cpu().numpy()
        row = {"name": names[i]}
        for c, key in enumerate(("L", "R")):
            pm, gm = lab == (c + 1), gt[c]
            s1 = gt[c + 2]
            n_p = int(pm.sum())
            row[f"dice_{key}"] = float(2.0 * (pm & gm).sum() / max(1, n_p + int(gm.sum())))
            row[f"in_s1_{key}"] = float((pm & s1).sum() / max(1, n_p))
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


STRESS = {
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
    model.eval()
    dev = m_u8.device
    gen = torch.Generator(device=dev).manual_seed(1234)
    in_ch = m_u8.shape[1]
    out = {}
    for name, (px, py, pz, cut, noise, off) in STRESS.items():
        ds = []
        for i in range(m_u8.shape[0]):
            m = m_u8[i:i + 1].float() / 255.0
            y = y_u8[i:i + 1].float() / 255.0
            h = span[i:i + 1] / 2.0
            ang = [torch.deg2rad(torch.tensor([float(a)], device=dev)) for a in (px, py, pz)]
            t_mm = torch.tensor([[0.0, 0.0, -float(cut)]], device=dev)
            grid = make_grid(h, h, torch.zeros_like(h), rot_mats(*ang), t_mm, None, MASTER)
            x = F.grid_sample(m, grid, mode="bilinear", padding_mode="border", align_corners=False)
            y = F.grid_sample(y, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            hu0 = x[:, 0] * 80.0
            sat = hu0 >= 79.5
            nz = torch.randn(hu0.shape, device=dev, generator=gen) * float(noise)
            x0 = torch.where(sat, hu0, hu0 + off + nz).clamp(0.0, 80.0) / 80.0
            x1 = (x[:, 1] + (off + nz) / 300.0).clamp(0.0, 1.0)
            chans = [x0, x1]
            if in_ch >= 3:
                x2 = (x[:, 2] + (off + nz) / 1100.0).clamp(0.0, 1.0)
                chans.append(x2)
            x = torch.stack(chans, dim=1)
            if cut > 0:
                n_pad = int(round(6.0 / (float(span[i, 2]) / MASTER[2])))
                x[..., MASTER[2] - n_pad:] = 0.0
                y[..., MASTER[2] - n_pad:] = 0.0
            lab = predict(model, x.contiguous(memory_format=torch.channels_last_3d), tta)[0].argmax(dim=0)
            gt = y[0] >= 0.5
            for c in range(2):
                if int(gt[c].sum()) >= 500:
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
        "vol_ratio": float(np.mean([[r["vol_ratio_L"], r["vol_ratio_R"]] for r in rows])),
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
    ap.add_argument("--data-dir", default="data/m1_dataset_v7")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--arch", default="v7", choices=["v5", "v7", "v7_res", "v7_fast", "v7_hybrid", "teacher_xl", "teacher_xxl"])
    ap.add_argument("--in-ch", type=int, default=3)
    ap.add_argument("--act", default="lrelu", choices=["relu", "lrelu"])
    ap.add_argument("--mirror", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--se", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--tri-up", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--ds-w", type=float, default=0.35, help="total weight for deep supervision (0 disables)")
    ap.add_argument("--aux-w", type=float, default=0.25, help="weight for 8-ch multi-gyrus aux head (0 disables)")
    ap.add_argument("--cons-w", type=float, default=0.25, help="paired NCCT<->CTA consistency weight (0 disables paired sampling)")
    ap.add_argument("--mix-prob", type=float, default=0.25, help="probability of NCCT/CTA modality MixUp")
    ap.add_argument("--bnd-w", type=float, default=2.0, help="extra CE weight on M1/S1 boundary shell (0 disables)")
    ap.add_argument("--drop-p", type=float, default=0.08, help="SpatialDropout3d in deep levels (0 disables)")
    ap.add_argument("--cta-vessel-aug", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--epochs", type=int, default=350)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aug", type=float, default=1.0)
    ap.add_argument("--rot-deg", default="22,22,32")
    ap.add_argument("--elastic-mm", type=float, default=3.5)
    ap.add_argument("--train-all", action="store_true")
    ap.add_argument("--val-seed", type=int, default=42)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--exclude-fold", type=int)
    ap.add_argument("--save-val-probs", help="dir for OOF probabilities (flip-averaged, uint8)")
    ap.add_argument("--soft-dir", help="blend training targets with OOF teacher probs")
    ap.add_argument("--soft-w", type=float, default=0.5)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    act_code = ACT_LRELU if args.act == "lrelu" else ACT_RELU
    ops, taps = build_ops(
        arch=args.arch, in_ch=args.in_ch, act_code=act_code,
        use_mirror=args.mirror, use_se=args.se, use_tri=args.tri_up,
    )
    model = M1NetV7(
        ops, taps=taps, drop_p=args.drop_p,
        use_ds=(args.ds_w > 0), use_aux=(args.aux_w > 0),
    ).to(dev).to(memory_format=torch.channels_last_3d)
    n_params = sum(p.numel() for p in model.parameters())
    macs_g = count_macs(ops) / 1e9
    print(f"device={dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'}) arch={args.arch} "
          f"in_ch={args.in_ch} ops={len(ops)} params={n_params:,} MACs={macs_g:.2f}G args={vars(args)}", flush=True)

    tr_paths, va_paths, val_subs = load_split(
        args.data_dir, args.val_seed, fold=args.fold, n_folds=args.n_folds, exclude_fold=args.exclude_fold
    )
    if args.train_all:
        demo = lambda p_: os.path.basename(p_).split("_")[0] in ALWAYS_VAL  # noqa: E731
        both = tr_paths + va_paths
        tr_paths, va_paths = [p_ for p_ in both if not demo(p_)], [p_ for p_ in both if demo(p_)]
        val_subs = sorted(ALWAYS_VAL)

    t0 = time.time()
    m_tr, y_tr, aux_tr, lo_tr, hi_tr = load_to_device(tr_paths, dev, args.in_ch, load_aux=(args.aux_w > 0), soft_dir=args.soft_dir, soft_w=args.soft_w)
    m_va, y_va, _, lo_va, hi_va = load_to_device(va_paths, dev, args.in_ch, load_aux=False)
    s_va = hi_va - lo_va
    va_names = [os.path.basename(p)[:-4] for p in va_paths]
    pairs = build_subject_pairs(tr_paths)
    print(f"train {len(tr_paths)} vols ({len(pairs)} pairs), val {len(va_paths)} vols ({len(val_subs)} subs), "
          f"aux={'yes' if aux_tr is not None else 'no'}, loaded in {time.time()-t0:.0f}s", flush=True)

    rot_deg = tuple(float(v) for v in args.rot_deg.split(","))
    # Warmup EMA decay: ramps smoothly from 0 -> 0.998 so early epochs converge cleanly
    ema_model = M1NetV7(ops, taps=taps, drop_p=0.0, use_ds=(args.ds_w > 0), use_aux=(args.aux_w > 0)).to(dev).to(memory_format=torch.channels_last_3d)
    ema_model.load_state_dict(model.state_dict())
    ema_model.requires_grad_(False)

    decay, no_decay = [], []
    for n_, p_ in model.named_parameters():
        (decay if p_.ndim > 1 else no_decay).append(p_)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)

    use_paired = (args.cons_w > 0.0)
    pairs_per_batch = max(1, args.batch_size // 2)
    it_per_ep = max(1, len(pairs) // pairs_per_batch) if use_paired else max(1, len(tr_paths) // args.batch_size)
    total = args.epochs * it_per_ep
    warm = max(1, int(0.04 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: (it + 1) / warm if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm))) * 0.99 + 0.01
    )

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    step_cnt = 0

    def compute_total_loss(logits, extra, y, aux):
        loss = seg_loss(logits, y, bnd_w=args.bnd_w)
        if args.ds_w > 0:
            if "ds32" in extra:
                y32 = F.avg_pool3d(y, 4)
                loss = loss + (args.ds_w * 0.67) * seg_loss(extra["ds32"], y32, bnd_w=0.0)
            if "ds16" in extra:
                y16 = F.avg_pool3d(y, 8)
                loss = loss + (args.ds_w * 0.33) * seg_loss(extra["ds16"], y16, bnd_w=0.0)
        if args.aux_w > 0 and aux is not None and "aux64" in extra:
            loss = loss + args.aux_w * aux_loss(extra["aux64"], aux)
        return loss

    for ep in range(1, args.epochs + 1):
        model.train()
        tot = 0.0
        # Ramp consistency weight smoothly from 0 -> cons_w over first 15% of epochs
        cons_scale = min(1.0, ep / max(1.0, 0.15 * args.epochs)) * args.cons_w
        if use_paired:
            perm = torch.randperm(len(pairs), device=dev)
        else:
            perm = torch.randperm(len(tr_paths), device=dev)

        for bi in range(it_per_ep):
            opt.zero_grad(set_to_none=True)
            if use_paired:
                p_ids = perm[bi * pairs_per_batch:(bi + 1) * pairs_per_batch].tolist()
                idx_a = torch.tensor([pairs[k][0] for k in p_ids], device=dev, dtype=torch.long)
                idx_b = torch.tensor([pairs[k][1] for k in p_ids], device=dev, dtype=torch.long)
                with torch.no_grad():
                    xa, xb, y, aux = augment_paired(
                        m_tr, y_tr, aux_tr, lo_tr, hi_tr, idx_a, idx_b,
                        args.aug, rot_deg, args.elastic_mm, mix_prob=args.mix_prob, cta_vessel_aug=args.cta_vessel_aug
                    )
                x_cat = torch.cat([xa, xb], dim=0).contiguous(memory_format=torch.channels_last_3d)
                y_cat = torch.cat([y, y], dim=0)
                aux_cat = torch.cat([aux, aux], dim=0) if aux is not None else None
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    logits, extra = model(x_cat, return_aux=True)
                loss = compute_total_loss(logits, extra, y_cat, aux_cat)
                if cons_scale > 0:
                    P = xa.shape[0]
                    loss = loss + cons_scale * cross_modal_consistency_loss(logits[:P], logits[P:])
            else:
                idx = perm[bi * args.batch_size:(bi + 1) * args.batch_size]
                with torch.no_grad():
                    x, y, aux = augment_single(
                        m_tr, y_tr, aux_tr, lo_tr, hi_tr, idx,
                        args.aug, rot_deg, args.elastic_mm, cta_vessel_aug=args.cta_vessel_aug
                    )
                x = x.contiguous(memory_format=torch.channels_last_3d)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                    logits, extra = model(x, return_aux=True)
                loss = compute_total_loss(logits, extra, y, aux)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            step_cnt += 1
            # Warmup EMA decay: fast early tracking, smooth 0.998 tail
            d_ema = min(0.998, (1.0 + step_cnt) / (10.0 + step_cnt))
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.lerp_(pm, 1.0 - d_ema)
                for be, bm in zip(ema_model.buffers(), model.buffers()):
                    if be.is_floating_point():
                        be.lerp_(bm, 1.0 - d_ema)
                    else:
                        be.copy_(bm)
            tot += float(loss.detach())

        if ep == 1 or ep % 25 == 0 or ep == args.epochs:
            s = summarize(evaluate(ema_model, m_va, y_va, s_va, va_names))
            print(f"ep {ep:4d}/{args.epochs} {time.time()-t0:6.0f}s loss={tot/it_per_ep:.4f} | val dice={s['dice_mean']:.4f} "
                  f"(med {s['dice_median']:.3f} p10 {s['dice_p10']:.3f} min {s['dice_min']:.3f}) ncct={s.get('dice_ncct', 0):.3f} "
                  f"cta={s.get('dice_cta', 0):.3f} in_s1={s['in_s1']:.3f} volR={s['vol_ratio']:.3f} cen={s['centroid_mm']:.1f}mm s1={s['dice_s1']:.3f}", flush=True)

    # Exact post-training BN calibration on EMA weights (no val peek!)
    print("Calibrating EMA BatchNorm running stats on training batches...", flush=True)
    calibrate_bn(ema_model, m_tr, y_tr, aux_tr, lo_tr, hi_tr, rot_deg, args.elastic_mm, args.batch_size, n_batches=50)

    torch.save({"ops": ops, "taps": taps, "in_ch": args.in_ch, "state": ema_model.state_dict(), "args": vars(args)},
               os.path.join(args.out_dir, "m1_net.pt"))
    n_w, n_bytes, ver = export_m1bin(ema_model, os.path.join(args.out_dir, "m1_unet3d_f16.bin"), args.in_ch)
    rows = evaluate(ema_model, m_va, y_va, s_va, va_names)
    rows_tta = evaluate(ema_model, m_va, y_va, s_va, va_names, tta=True)

    if args.save_val_probs:
        os.makedirs(args.save_val_probs, exist_ok=True)
        ema_model.eval()
        for i, name in enumerate(va_names):
            x = center_crop(m_va[i:i + 1]).float() / 255.0
            pr = predict(ema_model, x.contiguous(memory_format=torch.channels_last_3d), tta=True)[0, 1:]
            np.savez_compressed(os.path.join(args.save_val_probs, name + ".npz"),
                                p=(pr * 255.0).round().clamp(0, 255).byte().cpu().numpy())

    stress = stress_test(ema_model, m_va, y_va, s_va)
    out = {
        "args": vars(args), "m1u3_version": ver, "params": n_w, "bytes": n_bytes, "macs_G": macs_g,
        "train_seconds": time.time() - t0, "val_subs": val_subs,
        "val": summarize(rows), "val_tta": summarize(rows_tta), "stress": stress, "rows": rows, "rows_tta": rows_tta,
    }
    with open(os.path.join(args.out_dir, "metrics.json"), "w") as fp:
        json.dump(out, fp, indent=1)
    print("STRESS " + " ".join(f"{k}={v:.3f}" for k, v in stress.items()), flush=True)
    print(f"DONE {time.time()-t0:.0f}s | M1U3 v{ver} {n_bytes/1024:.0f} KB ({n_w:,} params, {macs_g:.2f}G MACs) | "
          f"val {json.dumps(out['val'])} | tta {json.dumps(out['val_tta'])}", flush=True)
    for r in rows:
        if any(k in r["name"] for k in ("0188", "0189")):
            print("  demo", r["name"], f"L={r['dice_L']:.3f} R={r['dice_R']:.3f} in_s1={r['in_s1_L']:.2f}/{r['in_s1_R']:.2f}", flush=True)


if __name__ == "__main__":
    main()
