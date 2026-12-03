#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone HS8 / SAM2 Hiera-Large / full input adapter / FPN evaluation.

Bundled seed 42/43/44 checkpoints originate from experiment 8-2, trained
without channel reorder. They are compatible with the experiment 8-4
model and unaugmented evaluation path reproduced here.

Hiera, PatchEmbed, window helpers, DropPath and MLP are adapted from SAM2:
Copyright (c) Meta Platforms, Inc. and affiliates. All rights reserved.
This source code is licensed under the license found in the LICENSE file
in the root directory of the original source tree (Apache License 2.0).
Original project: https://github.com/facebookresearch/segment-anything-2
The custom adapter/FPN/data/metric definitions follow the author's 1012
experiment source; pretrained SAM2 weights are only used for new training.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import statistics
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import List, Tuple, Union

import cv2
import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.morphology import skeletonize
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
import segmentation_models_pytorch as smp

METRIC_NAMES = (
    "iou", "dice", "precision", "recall", "completeness", "correctness",
    "quality", "f_measure", "relax_precision", "relax_recall", "relax_f1", "relax_iou",
)
LOSS_NAMES = ("loss", "bce", "tversky")


class DropPath(nn.Module):

    def __init__(self, drop_prob=0.0, scale_by_keep=True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        if keep_prob > 0.0 and self.scale_by_keep:
            random_tensor.div_(keep_prob)
        return x * random_tensor

class MLP(nn.Module):

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int, activation: nn.Module=nn.ReLU, sigmoid_output: bool=False) -> None:
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList((nn.Linear(n, k) for (n, k) in zip([input_dim] + h, h + [output_dim])))
        self.sigmoid_output = sigmoid_output
        self.act = activation()

    def forward(self, x):
        for (i, layer) in enumerate(self.layers):
            x = self.act(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = F.sigmoid(x)
        return x

def window_partition(x, window_size):
    """
    Partition into non-overlapping windows with padding if needed.
    Args:
        x (tensor): input tokens with [B, H, W, C].
        window_size (int): window size.
    Returns:
        windows: windows after partition with [B * num_windows, window_size, window_size, C].
        (Hp, Wp): padded height and width before partition
    """
    (B, H, W, C) = x.shape
    pad_h = (window_size - H % window_size) % window_size
    pad_w = (window_size - W % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
    (Hp, Wp) = (H + pad_h, W + pad_w)
    x = x.view(B, Hp // window_size, window_size, Wp // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return (windows, (Hp, Wp))

def window_unpartition(windows, window_size, pad_hw, hw):
    """
    Window unpartition into original sequences and removing padding.
    Args:
        x (tensor): input tokens with [B * num_windows, window_size, window_size, C].
        window_size (int): window size.
        pad_hw (Tuple): padded height and width (Hp, Wp).
        hw (Tuple): original height and width (H, W) before padding.
    Returns:
        x: unpartitioned sequences with [B, H, W, C].
    """
    (Hp, Wp) = pad_hw
    (H, W) = hw
    B = windows.shape[0] // (Hp * Wp // window_size // window_size)
    x = windows.view(B, Hp // window_size, Wp // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, -1)
    if Hp > H or Wp > W:
        x = x[:, :H, :W, :].contiguous()
    return x

class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding.
    """

    def __init__(self, kernel_size: Tuple[int, ...]=(7, 7), stride: Tuple[int, ...]=(4, 4), padding: Tuple[int, ...]=(3, 3), in_chans: int=3, embed_dim: int=768):
        """
        Args:
            kernel_size (Tuple): kernel size of the projection layer.
            stride (Tuple): stride of the projection layer.
            padding (Tuple): padding size of the projection layer.
            in_chans (int): Number of input image channels.
            embed_dim (int):  embed_dim (int): Patch embedding dimension.
        """
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=kernel_size, stride=stride, padding=padding)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = x.permute(0, 2, 3, 1)
        return x

def do_pool(x: torch.Tensor, pool: nn.Module, norm: nn.Module=None) -> torch.Tensor:
    if pool is None:
        return x
    x = x.permute(0, 3, 1, 2)
    x = pool(x)
    x = x.permute(0, 2, 3, 1)
    if norm:
        x = norm(x)
    return x

class MultiScaleAttention(nn.Module):

    def __init__(self, dim: int, dim_out: int, num_heads: int, q_pool: nn.Module=None):
        super().__init__()
        self.dim = dim
        self.dim_out = dim_out
        self.num_heads = num_heads
        head_dim = dim_out // num_heads
        self.scale = head_dim ** (-0.5)
        self.q_pool = q_pool
        self.qkv = nn.Linear(dim, dim_out * 3)
        self.proj = nn.Linear(dim_out, dim_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        (B, H, W, _) = x.shape
        qkv = self.qkv(x).reshape(B, H * W, 3, self.num_heads, -1)
        (q, k, v) = torch.unbind(qkv, 2)
        if self.q_pool:
            q = do_pool(q.reshape(B, H, W, -1), self.q_pool)
            (H, W) = q.shape[1:3]
            q = q.reshape(B, H * W, self.num_heads, -1)
        x = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        x = x.transpose(1, 2)
        x = x.reshape(B, H, W, -1)
        x = self.proj(x)
        return x

class MultiScaleBlock(nn.Module):

    def __init__(self, dim: int, dim_out: int, num_heads: int, mlp_ratio: float=4.0, drop_path: float=0.0, norm_layer: Union[nn.Module, str]='LayerNorm', q_stride: Tuple[int, int]=None, act_layer: nn.Module=nn.GELU, window_size: int=0):
        super().__init__()
        if isinstance(norm_layer, str):
            norm_layer = partial(getattr(nn, norm_layer), eps=1e-06)
        self.dim = dim
        self.dim_out = dim_out
        self.norm1 = norm_layer(dim)
        self.window_size = window_size
        (self.pool, self.q_stride) = (None, q_stride)
        if self.q_stride:
            self.pool = nn.MaxPool2d(kernel_size=q_stride, stride=q_stride, ceil_mode=False)
        self.attn = MultiScaleAttention(dim, dim_out, num_heads=num_heads, q_pool=self.pool)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim_out)
        self.mlp = MLP(dim_out, int(dim_out * mlp_ratio), dim_out, num_layers=2, activation=act_layer)
        if dim != dim_out:
            self.proj = nn.Linear(dim, dim_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.norm1(x)
        if self.dim != self.dim_out:
            shortcut = do_pool(self.proj(x), self.pool)
        window_size = self.window_size
        if window_size > 0:
            (H, W) = (x.shape[1], x.shape[2])
            (x, pad_hw) = window_partition(x, window_size)
        x = self.attn(x)
        if self.q_stride:
            window_size = self.window_size // self.q_stride[0]
            (H, W) = shortcut.shape[1:3]
            pad_h = (window_size - H % window_size) % window_size
            pad_w = (window_size - W % window_size) % window_size
            pad_hw = (H + pad_h, W + pad_w)
        if self.window_size > 0:
            x = window_unpartition(x, window_size, pad_hw, (H, W))
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class Hiera(nn.Module):
    """
    Reference: https://arxiv.org/abs/2306.00989
    """

    def __init__(self, embed_dim: int=96, num_heads: int=1, drop_path_rate: float=0.0, q_pool: int=3, q_stride: Tuple[int, int]=(2, 2), stages: Tuple[int, ...]=(2, 3, 16, 3), dim_mul: float=2.0, head_mul: float=2.0, window_pos_embed_bkg_spatial_size: Tuple[int, int]=(14, 14), window_spec: Tuple[int, ...]=(8, 4, 14, 7), global_att_blocks: Tuple[int, ...]=(12, 16, 20), return_interm_layers=True):
        super().__init__()
        assert len(stages) == len(window_spec)
        self.window_spec = window_spec
        depth = sum(stages)
        self.q_stride = q_stride
        self.stage_ends = [sum(stages[:i]) - 1 for i in range(1, len(stages) + 1)]
        assert 0 <= q_pool <= len(self.stage_ends[:-1])
        self.q_pool_blocks = [x + 1 for x in self.stage_ends[:-1]][:q_pool]
        self.return_interm_layers = return_interm_layers
        self.patch_embed = PatchEmbed(embed_dim=embed_dim)
        self.global_att_blocks = global_att_blocks
        self.window_pos_embed_bkg_spatial_size = window_pos_embed_bkg_spatial_size
        self.pos_embed = nn.Parameter(torch.zeros(1, embed_dim, *self.window_pos_embed_bkg_spatial_size))
        self.pos_embed_window = nn.Parameter(torch.zeros(1, embed_dim, self.window_spec[0], self.window_spec[0]))
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        cur_stage = 1
        self.blocks = nn.ModuleList()
        for i in range(depth):
            dim_out = embed_dim
            window_size = self.window_spec[cur_stage - 1]
            if self.global_att_blocks is not None:
                window_size = 0 if i in self.global_att_blocks else window_size
            if i - 1 in self.stage_ends:
                dim_out = int(embed_dim * dim_mul)
                num_heads = int(num_heads * head_mul)
                cur_stage += 1
            block = MultiScaleBlock(dim=embed_dim, dim_out=dim_out, num_heads=num_heads, drop_path=dpr[i], q_stride=self.q_stride if i in self.q_pool_blocks else None, window_size=window_size)
            embed_dim = dim_out
            self.blocks.append(block)
        self.channel_list = [self.blocks[i].dim_out for i in self.stage_ends[::-1]] if return_interm_layers else [self.blocks[-1].dim_out]

    def _get_pos_embed(self, hw: Tuple[int, int]) -> torch.Tensor:
        (h, w) = hw
        window_embed = self.pos_embed_window
        pos_embed = F.interpolate(self.pos_embed, size=(h, w), mode='bicubic')
        pos_embed = pos_embed + window_embed.tile([x // y for (x, y) in zip(pos_embed.shape, window_embed.shape)])
        pos_embed = pos_embed.permute(0, 2, 3, 1)
        return pos_embed

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.patch_embed(x)
        x = x + self._get_pos_embed(x.shape[1:3])
        outputs = []
        for (i, blk) in enumerate(self.blocks):
            x = blk(x)
            if i == self.stage_ends[-1] or (i in self.stage_ends and self.return_interm_layers):
                feats = x.permute(0, 3, 1, 2)
                outputs.append(feats)
        return outputs

class AdapterLite(nn.Module):
    """Stable block-level MLP adapter.

    Hiera block input is channel-last: [B, H, W, C].
    Up-projection is zero-initialized so the adapter starts as an exact identity
    residual while preserving gradient flow into the up-projection from step 1.
    """

    def __init__(self, blk, bottleneck=32, scale_init=1.0):
        super().__init__()
        self.block = blk
        dim = blk.attn.qkv.in_features
        self.norm = nn.LayerNorm(dim)
        self.down = nn.Linear(dim, bottleneck)
        self.act = nn.GELU()
        self.up = nn.Linear(bottleneck, dim)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.residual_scale = nn.Parameter(torch.tensor(float(scale_init)))

    def forward(self, x):
        delta = self.up(self.act(self.down(self.norm(x))))
        return self.block(x + self.residual_scale * delta)

class ConvBNAct(nn.Sequential):

    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__(nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p, bias=False), nn.BatchNorm2d(out_ch), nn.GELU())

class AzimuthRingBlock(nn.Module):
    """在 8 个 hillshade 方位维上进行结构化信息交互。

    输入/输出: [B, K, C, H, W]，其中 K=8。

    - local term: 对 k-1 / k+1 邻近照明方向做对称聚合，编码圆周邻域关系；
    - opposite term: 显式引入 k+K/2 的对向照明响应，保留明暗互补信息；
    - residual: 保留原始单方向响应，避免过度平滑。
    """

    def __init__(self, channels, use_opposite=False):
        super().__init__()
        self.channels = channels
        self.use_opposite = use_opposite
        self.self_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        self.local_proj = nn.Conv2d(channels, channels, kernel_size=1, bias=False)
        if use_opposite:
            self.opposite_proj = nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False)
        else:
            self.opposite_proj = None
        self.norm = nn.BatchNorm2d(channels)
        self.act = nn.GELU()

    @staticmethod
    def _apply_2d(layer, z):
        (B, K, C, H, W) = z.shape
        z = z.reshape(B * K, C, H, W)
        z = layer(z)
        C2 = z.shape[1]
        return z.reshape(B, K, C2, H, W)

    def forward(self, z):
        (B, K, C, H, W) = z.shape
        if K < 3:
            raise ValueError(f'AzimuthRingBlock expects K>=3, got K={K}')
        if self.use_opposite and K % 2 != 0:
            raise ValueError(f'Opposite-direction interaction requires even K, got K={K}')
        residual = z
        near = 0.5 * (torch.roll(z, shifts=1, dims=1) + torch.roll(z, shifts=-1, dims=1))
        out = self._apply_2d(self.self_proj, z)
        out = out + self._apply_2d(self.local_proj, near)
        if self.use_opposite:
            opposite = torch.roll(z, shifts=K // 2, dims=1)
            pair = torch.cat([z, opposite], dim=2)
            out = out + self._apply_2d(self.opposite_proj, pair)
        out = out.reshape(B * K, C, H, W)
        out = self.act(self.norm(out))
        out = out.reshape(B, K, C, H, W)
        return residual + out

class AzimuthAwareInputAdapter(nn.Module):
    """将 8 个 hillshade 方位嵌入 SAM2 的 8->3 输入适配器。

    设计：
    1) baseline 路径保持原始 8->16->3，不改变原模型的初始行为；
    2) structured 路径逐方向共享编码，并显式建模 ring / opposite 关系；
    3) 对 3 个输出通道分别预测 8 个方位的空间 softmax 权重，得到三个不同的
       directional mixtures，而不是先把 8 个方向压缩成单一 feature；
    4) structured 结果上采样回输入分辨率，并以 zero-init residual 注入 baseline 3ch：

           x_3 = base_adapter(x_8) + alpha * azimuth_rgb(x_8)

       当 alpha_init=0 时，初始化阶段严格退化为原始 8->16->3 baseline。

    structured 路径沿用两次 stride=2，以控制显存和计算量；原始 baseline 路径仍保留
    全分辨率细节，因此不会因为 structured 路径降采样而丢失原始输入信息。
    """

    def __init__(self, in_channels=8, dim=32, num_blocks=1, temperature=1.0, use_opposite=False, alpha_init=0.0, use_azimuth=True):
        super().__init__()
        if in_channels != 8:
            raise ValueError(f'Current physics-consistent azimuth design expects 8 channels, got {in_channels}')
        if num_blocks < 0:
            raise ValueError('num_blocks must be >= 0')
        if temperature <= 0:
            raise ValueError('temperature must be > 0')
        self.in_channels = in_channels
        self.dim = dim
        self.temperature = float(temperature)
        self.use_azimuth = bool(use_azimuth)
        self.base_adapter = nn.Sequential(nn.Conv2d(in_channels, 16, kernel_size=1, bias=False), nn.BatchNorm2d(16), nn.GELU(), nn.Conv2d(16, 3, kernel_size=1, bias=False))
        if self.use_azimuth:
            self.shared_stem = nn.Sequential(nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(16), nn.GELU(), nn.Conv2d(16, dim, kernel_size=3, stride=2, padding=1, bias=False), nn.BatchNorm2d(dim), nn.GELU())
            self.ring_blocks = nn.ModuleList([AzimuthRingBlock(dim, use_opposite=use_opposite) for _ in range(num_blocks)])
            self.score_head = nn.Conv2d(dim, 3, kernel_size=1, bias=True)
            self.value_head = nn.Conv2d(dim, 3, kernel_size=1, bias=False)
            self.azimuth_alpha = nn.Parameter(torch.tensor(float(alpha_init)))
        else:
            self.shared_stem = None
            self.ring_blocks = nn.ModuleList()
            self.score_head = None
            self.value_head = None
            self.register_parameter('azimuth_alpha', None)
        self.last_azimuth_weights = None

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError(f'AzimuthAwareInputAdapter expects [B,K,H,W], got shape={tuple(x.shape)}')
        (B, K, H, W) = x.shape
        if K != self.in_channels:
            raise ValueError(f'Expected {self.in_channels} azimuth channels, got {K}')
        base_rgb = self.base_adapter(x)
        if not self.use_azimuth:
            self.last_azimuth_weights = None
            return base_rgb
        z = x.reshape(B * K, 1, H, W)
        z = self.shared_stem(z)
        (_, C, h, w) = z.shape
        z = z.reshape(B, K, C, h, w)
        for block in self.ring_blocks:
            z = block(z)
        z_flat = z.reshape(B * K, C, h, w)
        score = self.score_head(z_flat).reshape(B, K, 3, h, w).permute(0, 2, 1, 3, 4)
        score = score / self.temperature
        weight = torch.softmax(score, dim=2)
        value = self.value_head(z_flat).reshape(B, K, 3, h, w).permute(0, 2, 1, 3, 4)
        azimuth_rgb = (weight * value).sum(dim=2)
        azimuth_rgb = F.interpolate(azimuth_rgb, size=(H, W), mode='bilinear', align_corners=False)
        self.last_azimuth_weights = weight.detach()
        return base_rgb + self.azimuth_alpha * azimuth_rgb

class SAM2Trunk8(nn.Module):
    """Hiera-Large trunk with the historical checkpoint key layout."""
    def __init__(self, sam2_ckpt=None, in_channels=8, freeze_trunk=True,
                 use_adapter=True, use_azimuth_branch=True, azimuth_dim=32,
                 azimuth_blocks=1, azimuth_temperature=1.0,
                 azimuth_use_opposite=False, azimuth_alpha_init=0.0):
        super().__init__()
        self.trunk = Hiera(embed_dim=144, num_heads=2, stages=(2, 6, 36, 4),
                           global_att_blocks=(23, 33, 43),
                           window_pos_embed_bkg_spatial_size=(7, 7),
                           window_spec=(8, 4, 16, 8))
        if sam2_ckpt is not None:
            pretrained = torch.load(str(sam2_ckpt), map_location="cpu", weights_only=True)
            if "model" in pretrained:
                pretrained = pretrained["model"]
            prefix = "image_encoder.trunk."
            trunk_state = {k[len(prefix):]: v for k, v in pretrained.items()
                           if k.startswith(prefix)}
            if not trunk_state:
                raise ValueError("Expected official SAM2 Hiera-Large image_encoder.trunk.* weights")
            self.trunk.load_state_dict(trunk_state, strict=True)
            del pretrained, trunk_state
        self.input_adapter = AzimuthAwareInputAdapter(
            in_channels=in_channels, dim=azimuth_dim, num_blocks=azimuth_blocks,
            temperature=azimuth_temperature, use_opposite=azimuth_use_opposite,
            alpha_init=azimuth_alpha_init, use_azimuth=use_azimuth_branch)
        if freeze_trunk:
            for parameter in self.trunk.parameters():
                parameter.requires_grad = False
        if use_adapter:
            self.trunk.blocks = nn.Sequential(*[AdapterLite(block) for block in self.trunk.blocks])
        self.out_channels = [144, 288, 576, 1152]

    def forward(self, x):
        return self.trunk(self.input_adapter(x))


class SAM2FPN8(nn.Module):
    """
    输入: 8ch hillshade
      -> azimuth-aware 8->3 adapter
      -> SAM2 backbone
      -> FPN
      -> segmentation logits

    方位结构只在 8->3 输入适配阶段建模；FPN 结构保持原 baseline，不再额外注入 P1。
    """

    def __init__(self, sam2_ckpt=None, in_channels=8, freeze_trunk=True, use_adapter=True, inner_channels=256, num_classes=1, use_azimuth_branch=True, azimuth_dim=32, azimuth_blocks=1, azimuth_temperature=1.0, azimuth_use_opposite=False, azimuth_alpha_init=0.0):
        super().__init__()
        self.use_azimuth_branch = use_azimuth_branch
        self.backbone = SAM2Trunk8(sam2_ckpt=sam2_ckpt, in_channels=in_channels, freeze_trunk=freeze_trunk, use_adapter=use_adapter, use_azimuth_branch=use_azimuth_branch, azimuth_dim=azimuth_dim, azimuth_blocks=azimuth_blocks, azimuth_temperature=azimuth_temperature, azimuth_use_opposite=azimuth_use_opposite, azimuth_alpha_init=azimuth_alpha_init)
        chs = self.backbone.out_channels
        self.lat1 = nn.Conv2d(chs[0], inner_channels, kernel_size=1)
        self.lat2 = nn.Conv2d(chs[1], inner_channels, kernel_size=1)
        self.lat3 = nn.Conv2d(chs[2], inner_channels, kernel_size=1)
        self.lat4 = nn.Conv2d(chs[3], inner_channels, kernel_size=1)
        self.last_azimuth_weights = None
        self.smooth1 = ConvBNAct(inner_channels, inner_channels)
        self.smooth2 = ConvBNAct(inner_channels, inner_channels)
        self.smooth3 = ConvBNAct(inner_channels, inner_channels)
        self.smooth4 = ConvBNAct(inner_channels, inner_channels)
        self.head = nn.Sequential(ConvBNAct(inner_channels * 4, 256), ConvBNAct(256, 128), nn.Conv2d(128, num_classes, kernel_size=1))

    def forward(self, x):
        out_size = x.shape[-2:]
        (c1, c2, c3, c4) = self.backbone(x)
        self.last_azimuth_weights = self.backbone.input_adapter.last_azimuth_weights
        p4 = self.lat4(c4)
        p3 = self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode='bilinear', align_corners=False)
        p2 = self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode='bilinear', align_corners=False)
        p1 = self.lat1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode='bilinear', align_corners=False)
        p1 = self.smooth1(p1)
        p2 = self.smooth2(p2)
        p3 = self.smooth3(p3)
        p4 = self.smooth4(p4)
        fuse = torch.cat([p1, F.interpolate(p2, size=p1.shape[-2:], mode='bilinear', align_corners=False), F.interpolate(p3, size=p1.shape[-2:], mode='bilinear', align_corners=False), F.interpolate(p4, size=p1.shape[-2:], mode='bilinear', align_corners=False)], dim=1)
        logits = self.head(fuse)
        logits = F.interpolate(logits, size=out_size, mode='bilinear', align_corners=False)
        return logits

def configure_numeric_precision():
    """FP32 master weights/evaluation; BF16 autocast is scoped to training only."""
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_autocast_enabled('cuda', False)
    torch.set_autocast_enabled('cpu', False)

def training_amp_context(device):
    """Same BF16 training mode as old exp03/noopp/halfres; CPU uses FP32."""
    device = torch.device(device)
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')

def set_seed(seed=42):
    configure_numeric_precision()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def seed_worker(worker_id):
    """给每个 DataLoader worker 派生稳定随机种子，保证增强可复现。"""
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def collect_pairs(img_dir, mask_dir):
    img_dir = Path(img_dir)
    mask_dir = Path(mask_dir)
    img_files = list(img_dir.glob('*.tif')) + list(img_dir.glob('*.tiff'))
    mask_files = list(mask_dir.glob('*.tif')) + list(mask_dir.glob('*.tiff')) + list(mask_dir.glob('*.png'))
    img_map = {p.stem: p for p in img_files}
    mask_map = {p.stem: p for p in mask_files}
    missing_images = sorted(set(mask_map) - set(img_map))
    missing_masks = sorted(set(img_map) - set(mask_map))
    if missing_images or missing_masks:
        raise RuntimeError(f'Unpaired input/mask files: {img_dir} / {mask_dir}; missing images={missing_images[:5]}, missing masks={missing_masks[:5]}')
    common = sorted(set(img_map) & set(mask_map))
    if len(common) == 0:
        raise RuntimeError('No matched pairs found.')
    return [(str(img_map[s]), str(mask_map[s]), s) for s in common]

def read_tif(path):
    with rasterio.open(path) as src:
        arr = src.read().astype(np.float32)
        nodata = src.nodata
    if nodata is not None:
        arr = np.where(arr == nodata, 0, arr)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

def read_mask(path):
    with rasterio.open(path) as src:
        arr = src.read(1).astype(np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

def dilate_mask_bin(mask_bin, pixels):
    """Dilate binary mask (uint8 [H,W]) by given pixels. 0 = no-op."""
    if pixels <= 0:
        return mask_bin
    k = 2 * pixels + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask_bin, kernel, iterations=1)

class HS8Dataset(Dataset):
    """Prepared eight-band HS8 images and binary masks; no extra normalization.

    Training supplies augment_fn(image, mask); evaluation uses augment=False.
    channel_reorder records the training augmentation choice for the caller.
    """
    def __init__(self, pairs, augment=False, mask_dilate=0,
                 cache_centerline_gt=False, channel_reorder=False, augment_fn=None):
        self.pairs = pairs
        self.augment = bool(augment)
        self.mask_dilate = int(mask_dilate)
        self.cache_centerline_gt = bool(cache_centerline_gt)
        self.channel_reorder = bool(channel_reorder)
        self.augment_fn = augment_fn
        if self.augment and self.augment_fn is None:
            raise ValueError("Training augmentation requires augment_fn(image, mask)")
        if self.augment and self.cache_centerline_gt:
            raise ValueError("Centerline caching requires augment=False")
        self._centerline_cache = {}

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path, stem = self.pairs[index]
        image = read_tif(image_path)
        mask = (read_mask(mask_path) > 0).astype(np.uint8)
        if image.ndim != 3 or image.shape[0] != 8 or image.shape[1:] != mask.shape:
            raise ValueError(f"HS8/mask shape mismatch for {stem}: {image.shape}, {mask.shape}")
        mask = dilate_mask_bin(mask, self.mask_dilate)
        if self.cache_centerline_gt:
            if index not in self._centerline_cache:
                kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
                self._centerline_cache[index] = (
                    skeletonize(mask).astype(np.uint8), cv2.dilate(mask, kernel, iterations=1))
        mask = mask.astype(np.float32)
        if self.augment:
            image, mask = self.augment_fn(image, mask)
        batch = {"image": torch.from_numpy(np.ascontiguousarray(image)),
                 "mask": torch.from_numpy(np.ascontiguousarray(mask[None])), "stem": stem}
        if self.cache_centerline_gt:
            skeleton, buffer = self._centerline_cache[index]
            batch["gt_skel"] = torch.from_numpy(skeleton)
            batch["gt_buf"] = torch.from_numpy(buffer)
        return batch


DEMDataset = HS8Dataset


def build_loss_fn(tversky_alpha=0.3, tversky_beta=0.7, bce_weight=0.3, tversky_weight=0.7, dice_weight=0):
    """返回一个组合 loss 函数 loss_fn(pred_logits, target_mask)。"""
    tversky = smp.losses.TverskyLoss(mode='binary', alpha=tversky_alpha, beta=tversky_beta, from_logits=True)
    bce = nn.BCEWithLogitsLoss()
    dice_loss = smp.losses.DiceLoss(mode='binary', from_logits=True)

    def loss_fn(p, t):
        return bce_weight * bce(p, t) + tversky_weight * tversky(p, t) + dice_weight * dice_loss(p, t)
    return (loss_fn, bce, tversky, dice_loss)

@torch.no_grad()
def get_confusion_stats(logits, target, threshold=0.5):
    prob = torch.sigmoid(logits)
    pred = (prob > threshold).float()
    tp = (pred * target).sum().item()
    fp = (pred * (1 - target)).sum().item()
    fn = ((1 - pred) * target).sum().item()
    tn = ((1 - pred) * (1 - target)).sum().item()
    return (tp, fp, fn, tn)

def calc_metrics_from_stats(tp, fp, fn, tn, eps=1e-06):
    iou = tp / (tp + fp + fn + eps)
    dice = 2 * tp / (2 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return (iou, dice, precision, recall)

def calc_centerline_metrics(cl_match_ref_len, cl_match_pred_len, cl_ref_len, cl_pred_len, eps=1e-06):
    cl_comp = cl_match_ref_len / (cl_ref_len + eps)
    cl_corr = cl_match_pred_len / (cl_pred_len + eps)
    cl_qual = cl_match_pred_len / (cl_pred_len + cl_ref_len - cl_match_ref_len + eps)
    cl_fm = 2.0 * cl_comp * cl_corr / (cl_comp + cl_corr + eps)
    return (cl_comp, cl_corr, cl_qual, cl_fm)

def calc_relaxed_metrics_from_stats(tp_prec, tp_recall, pred_sum, gt_sum, eps=1e-06):
    relax_pre = (tp_prec + eps) / (pred_sum + eps)
    relax_rec = (tp_recall + eps) / (gt_sum + eps)
    relax_f1 = 2.0 * relax_pre * relax_rec / (relax_pre + relax_rec + eps)
    relax_iou = relax_pre * relax_rec / (relax_pre + relax_rec - relax_pre * relax_rec + eps)
    return (relax_pre, relax_rec, relax_f1, relax_iou)

def per_image_full_metrics(pred_bin, gt_bin, relax_radius=4):
    """12 distinct metrics, using the same counts and buffers as validate().

    Pixel F1 is intentionally omitted: it is identical to Dice. Centerline
    F-measure and relaxed F1 measure different objects and are retained.
    """
    pred = (np.asarray(pred_bin) > 0).astype(np.uint8)
    gt = (np.asarray(gt_bin) > 0).astype(np.uint8)
    if pred.shape != gt.shape:
        raise ValueError(f'Prediction/GT shapes differ: {pred.shape} != {gt.shape}')
    tp = np.logical_and(pred, gt).sum()
    fp = np.logical_and(pred, 1 - gt).sum()
    fn = np.logical_and(1 - pred, gt).sum()
    tn = np.logical_and(1 - pred, 1 - gt).sum()
    pixel = calc_metrics_from_stats(tp, fp, fn, tn)
    gt_skel = skeletonize(gt).astype(np.uint8)
    pr_skel = skeletonize(pred).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    gt_buf = cv2.dilate(gt, kernel)
    pr_buf = cv2.dilate(pred, kernel)
    centerline = calc_centerline_metrics(np.logical_and(pr_buf, gt_skel).sum(), np.logical_and(gt_buf, pr_skel).sum(), gt_skel.sum(), pr_skel.sum())
    relax_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * relax_radius + 1, 2 * relax_radius + 1))
    gt_relax = cv2.dilate(gt, relax_kernel)
    pr_relax = cv2.dilate(pred, relax_kernel)
    relaxed = calc_relaxed_metrics_from_stats(np.logical_and(pred, gt_relax).sum(), np.logical_and(gt, pr_relax).sum(), pred.sum(), gt.sum())
    return dict(zip(METRIC_NAMES, map(float, pixel + centerline + relaxed)))

@torch.no_grad()
def validate(model, loader, loss_fn, bce_fn, tversky_fn, device, epoch, epochs, threshold=0.5, relax_radius=4, compute_centerline=True):
    model.eval()
    total_loss = 0.0
    total_bce = 0.0
    total_tversky = 0.0
    tp_sum = fp_sum = fn_sum = tn_sum = 0.0
    relax_tp_prec = 0.0
    relax_tp_recall = 0.0
    relax_pred_sum = 0.0
    relax_gt_sum = 0.0
    relax_kernel = 2 * relax_radius + 1
    pbar = tqdm(loader, desc=f'Val [{epoch}/{epochs}]', leave=False)
    if compute_centerline:
        cl_match_ref_len = 0.0
        cl_match_pred_len = 0.0
        cl_ref_len = 0.0
        cl_pred_len = 0.0
        cl_buffer = 2
        cl_kernel_size = 2 * cl_buffer + 1
        cl_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (cl_kernel_size, cl_kernel_size))
    for batch in pbar:
        x = batch['image'].to(device, dtype=torch.float32)
        y = batch['mask'].to(device, dtype=torch.float32)
        logits = model(x)
        loss = loss_fn(logits, y)
        (tp, fp, fn, tn) = get_confusion_stats(logits, y, threshold)
        total_loss += loss.item()
        total_bce += bce_fn(logits, y).item()
        total_tversky += tversky_fn(logits, y).item()
        tp_sum += tp
        fp_sum += fp
        fn_sum += fn
        tn_sum += tn
        pred = (torch.sigmoid(logits) > threshold).float()
        if compute_centerline:
            dilated_gt = F.max_pool2d(y, kernel_size=relax_kernel, stride=1, padding=relax_radius)
            dilated_pred = F.max_pool2d(pred, kernel_size=relax_kernel, stride=1, padding=relax_radius)
            relax_tp_prec += (pred * dilated_gt).sum().item()
            relax_tp_recall += (y * dilated_pred).sum().item()
            relax_pred_sum += pred.sum().item()
            relax_gt_sum += y.sum().item()
            pred_np = pred.cpu().numpy()
            y_np = y.cpu().numpy()
            use_cached_gt = 'gt_skel' in batch
            for b in range(pred_np.shape[0]):
                pr_bin = pred_np[b, 0].astype(np.uint8)
                pr_skel = skeletonize(pr_bin).astype(np.uint8)
                pr_buf = cv2.dilate(pr_bin, cl_kernel, iterations=1)
                if use_cached_gt:
                    gt_skel = batch['gt_skel'][b].numpy().astype(np.uint8)
                    gt_buf = batch['gt_buf'][b].numpy().astype(np.uint8)
                else:
                    gt_bin = (y_np[b, 0] > 0).astype(np.uint8)
                    gt_skel = skeletonize(gt_bin).astype(np.uint8)
                    gt_buf = cv2.dilate(gt_bin, cl_kernel, iterations=1)
                cl_match_ref_len += np.logical_and(pr_buf, gt_skel).sum()
                cl_match_pred_len += np.logical_and(gt_buf, pr_skel).sum()
                cl_ref_len += gt_skel.sum()
                cl_pred_len += pr_skel.sum()
    n_batches = max(len(loader), 1)
    avg_loss = total_loss / n_batches
    avg_bce = total_bce / n_batches
    avg_tversky = total_tversky / n_batches
    (iou, dice, precision, recall) = calc_metrics_from_stats(tp_sum, fp_sum, fn_sum, tn_sum)
    if compute_centerline:
        (completeness, correctness, quality, f_measure) = calc_centerline_metrics(cl_match_ref_len, cl_match_pred_len, cl_ref_len, cl_pred_len)
        (relax_pre, relax_rec, relax_f1, relax_iou) = calc_relaxed_metrics_from_stats(relax_tp_prec, relax_tp_recall, relax_pred_sum, relax_gt_sum)
    else:
        completeness = correctness = quality = f_measure = 0.0
        relax_pre = relax_rec = relax_f1 = relax_iou = 0.0
    return (avg_loss, avg_bce, avg_tversky, iou, dice, precision, recall, completeness, correctness, quality, f_measure, relax_pre, relax_rec, relax_f1, relax_iou)

def resolve_split_dirs(data_root, split):
    """Resolve public ShuRoad-DEM release or original data1012 directories.

    Public layout: dataset/{train,val,test}/{HS8,Mask}/<id>.tif.
    Original layout: data1012/{train,val,test}{imgs,masks}/<id>.tif.
    """
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split}")
    root = Path(data_root).expanduser().resolve()
    candidates = [
        (root / split / "HS8", root / split / "Mask"),
        (root / "dataset" / split / "HS8", root / "dataset" / split / "Mask"),
        (root / "ShuRoad-DEM-release" / "dataset" / split / "HS8",
         root / "ShuRoad-DEM-release" / "dataset" / split / "Mask"),
        (root / f"{split}imgs", root / f"{split}masks"),
    ]
    for image_dir, mask_dir in candidates:
        if image_dir.is_dir() and mask_dir.is_dir():
            return image_dir, mask_dir
    raise FileNotFoundError(
        f"No {split} HS8/Mask pair under {root}. Extract the public archives into "
        "one common directory, preserving their paths, and set --data-root to "
        "dataset/, ShuRoad-DEM-release/, or its extraction parent. Training "
        "requires all seven training ZIPs; the documentation ZIP supplies "
        f"dataset/metadata.csv. Legacy {split}imgs/{split}masks is also accepted.")


def collect_split_pairs(data_root, split):
    """Collect sorted pairs and check the public release's split manifest."""
    image_dir, mask_dir = resolve_split_dirs(data_root, split)
    public_layout = image_dir.name == "HS8" and mask_dir.name == "Mask"
    if not public_layout:
        return collect_pairs(image_dir, mask_dir)

    extraction_hint = (
        "Extract all archives for this split into the same directory while "
        "preserving their paths (all seven training ZIPs are required for train). "
        "The documentation ZIP supplies dataset/metadata.csv."
    )
    try:
        pairs = collect_pairs(image_dir, mask_dir)
    except RuntimeError as exc:
        raise RuntimeError(f"{exc}. {extraction_hint}") from exc
    expected_count = {"train": 1745, "val": 167, "test": 276}[split]
    if len(pairs) != expected_count:
        raise RuntimeError(
            f"Public {split} split has {len(pairs)} HS8/Mask pairs; expected "
            f"{expected_count}. {extraction_hint}")

    dataset_root = image_dir.parent.parent
    metadata_path = dataset_root / "metadata.csv"
    if not metadata_path.is_file():
        return pairs
    release_root = dataset_root.parent
    required_fields = {"patch_id", "split", "hs8_path", "mask_path"}
    split_rows = {}
    seen_ids = set()
    with metadata_path.open("r", newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing_fields = required_fields - set(reader.fieldnames or [])
        if missing_fields:
            raise ValueError(
                f"Metadata {metadata_path} lacks fields {sorted(missing_fields)}. "
                f"{extraction_hint}")
        for row_number, row in enumerate(reader, start=2):
            if any(not (row.get(field) or "").strip() for field in required_fields):
                raise ValueError(
                    f"Metadata {metadata_path}, row {row_number}: required fields "
                    "patch_id/split/hs8_path/mask_path must be nonempty")
            patch_id = row["patch_id"].strip()
            row_split = row["split"].strip()
            if patch_id in seen_ids:
                raise ValueError(f"Duplicate patch_id in {metadata_path}: {patch_id}")
            seen_ids.add(patch_id)
            if row_split not in ("train", "val", "test"):
                raise ValueError(
                    f"Unknown split {row_split!r} in {metadata_path}, row {row_number}")
            if row_split == split:
                split_rows[patch_id] = row
    actual_ids = {stem for _, _, stem in pairs}
    metadata_ids = set(split_rows)
    if actual_ids != metadata_ids:
        raise RuntimeError(
            f"Public {split} split differs from {metadata_path}: missing patches="
            f"{sorted(metadata_ids - actual_ids)[:5]}, unlisted patches="
            f"{sorted(actual_ids - metadata_ids)[:5]}. {extraction_hint}")
    for image_path, mask_path, stem in pairs:
        row = split_rows[stem]
        for field, actual_path in (("hs8_path", image_path), ("mask_path", mask_path)):
            relative_path = Path(row[field].strip())
            if relative_path.is_absolute():
                raise ValueError(
                    f"Metadata {field} for {stem} must be relative to {release_root}: "
                    f"{row[field]}")
            recorded_path = (release_root / relative_path).resolve()
            if recorded_path != Path(actual_path).resolve():
                raise ValueError(
                    f"Metadata {field} mismatch for {stem}: {recorded_path}; "
                    f"actual file is {actual_path}. {extraction_hint}")
    return pairs


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.no_grad()
def save_predictions(model, loader, pairs, device, output_dir, threshold=0.5):
    """Write 0/1 uint8 GeoTIFF masks, preserving each source image grid."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    sources = {stem: image for image, _, stem in pairs}
    model.eval()
    for batch in tqdm(loader, desc="Saving binary masks"):
        images = batch["image"].to(device=device, dtype=torch.float32)
        masks = (torch.sigmoid(model(images)) > threshold).to(torch.uint8).cpu().numpy()
        for stem, mask in zip(batch["stem"], masks):
            with rasterio.open(sources[stem]) as source:
                profile = source.profile.copy()
            profile.update(driver="GTiff", dtype="uint8", count=1, compress="lzw", nodata=None)
            with rasterio.open(output_dir / f"{stem}.tif", "w", **profile) as destination:
                destination.write(mask[0], 1)


def _write_results(output_dir, rows, checkpoint_mode):
    names = LOSS_NAMES + METRIC_NAMES
    summary = {}
    for name in names:
        values = [row[name] for row in rows]
        summary[name] = {"mean": statistics.mean(values),
                         "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
                         "n": len(values)}
    report = {"evaluation": "unaugmented FP32; original 8-4 model and metrics",
              "checkpoint_mode": checkpoint_mode,
              "metric_units": "fractions; multiply by 100 for percent",
              "sd_definition": "sample standard deviation (ddof=1); null for one checkpoint",
              "runs": rows, "summary": summary}
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (output_dir / "per_seed.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "mean", "sample_sd", "n"])
        for name, values in summary.items():
            writer.writerow([name, values["mean"], values["sample_sd"], values["n"]])
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Public dataset/, ShuRoad-DEM-release/, its extraction parent, or legacy data1012/")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--weights-dir", type=Path, help="Folder containing seed42_best.pth, seed43_best.pth, seed44_best.pth")
    weights.add_argument("--checkpoint", type=Path, help="Evaluate one complete model state_dict")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0, ...")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--relax-radius", type=int, default=4)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--save-predictions", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.num_workers < 0 or args.relax_radius < 0 or not 0 <= args.threshold <= 1:
        parser.error("Require batch-size>=1, num-workers>=0, relax-radius>=0 and 0<=threshold<=1")
    set_seed(42)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable; use --device cpu or a CUDA environment")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if args.checkpoint:
        checkpoints = [(None, args.checkpoint)]
        checkpoint_mode = "explicit_checkpoint; consult its training provenance"
    else:
        weights_dir = args.weights_dir or Path(__file__).resolve().parent / "weights"
        checkpoints = [(seed, weights_dir / f"seed{seed}_best.pth") for seed in (42, 43, 44)]
        checkpoint_mode = "three-seed evaluation; training provenance comes from a checksum-matched manifest when available"
    for _, checkpoint in checkpoints:
        if not checkpoint.is_file():
            parser.error(f"Checkpoint not found: {checkpoint}")
    output_dir = (args.output_dir or Path(__file__).resolve().parent / "results" /
                  (args.split + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"Output directory is not empty; choose a new directory: {output_dir}")
    manifest_path = (args.checkpoint.parent if args.checkpoint else weights_dir) / "manifest.json"
    manifest_entries = {}
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_entries = {entry["file"]: entry for entry in manifest.get("checkpoints", [])}
    pairs = collect_split_pairs(args.data_root, args.split)
    dataset = HS8Dataset(pairs, augment=False, mask_dilate=0, cache_centerline_gt=True)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.num_workers > 0, worker_init_fn=seed_worker)
    loss_fn, bce_fn, tversky_fn, _ = build_loss_fn()
    model = SAM2FPN8(sam2_ckpt=None)
    rows = []
    for seed, checkpoint in checkpoints:
        checkpoint_sha = sha256_file(checkpoint)
        provenance = manifest_entries.get(checkpoint.name, {})
        if provenance and provenance.get("sha256") != checkpoint_sha:
            raise ValueError(f"Checkpoint does not match manifest SHA256: {checkpoint}")
        state = torch.load(str(checkpoint), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        key_count = len(state)
        del state
        model.to(device=device, dtype=torch.float32)
        with torch.no_grad():
            values = validate(model, loader, loss_fn, bce_fn, tversky_fn, device,
                              epoch=0, epochs=0, threshold=args.threshold,
                              relax_radius=args.relax_radius, compute_centerline=True)
        row = {"seed": seed if seed is not None else provenance.get("seed"),
               "checkpoint": str(checkpoint.resolve()),
               "checkpoint_sha256": checkpoint_sha, "state_dict_keys": key_count,
               "training_channel_reorder": provenance.get("training_channel_reorder"),
               "training_experiment": provenance.get("training_experiment", "unspecified"),
               "split": args.split, "sample_count": len(pairs), "threshold": args.threshold,
               "relax_radius": args.relax_radius, "device": str(device), "dtype": "float32"}
        row.update(dict(zip(LOSS_NAMES + METRIC_NAMES, map(float, values))))
        rows.append(row)
        _write_results(output_dir, rows, checkpoint_mode)
        print(f"{checkpoint.name}: IoU={row['iou'] * 100:.6f}% Dice={row['dice'] * 100:.6f}% ({len(pairs)} images)")
        if args.save_predictions:
            save_predictions(model, loader, pairs, device, output_dir / checkpoint.stem / "masks", args.threshold)
    summary = _write_results(output_dir, rows, checkpoint_mode)
    iou = summary["iou"]
    spread = f" +/- {iou['sample_sd'] * 100:.6f}" if iou["sample_sd"] is not None else ""
    print(f"IoU: {iou['mean'] * 100:.6f}{spread}% (sample SD, n={iou['n']})")
    print(f"Results: {output_dir.resolve()}")


if __name__ == "__main__":
    main()

