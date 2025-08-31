# -*- coding: utf-8 -*-
import math
from typing import Tuple, Optional, List, Sequence, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# 实用：整除倍数
# -------------------------
def _gcd(a: int, b: int) -> int:
    while b:
        a, b = b, a % b
    return a

def _lcm(a: int, b: int) -> int:
    return a // _gcd(a, b) * b


# -------------------------
# 工具函数：窗口划分与还原
# -------------------------
def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    """
    x: [B, H, W, C]
    return: [num_windows*B, window_size, window_size, C]
    """
    B, H, W, C = x.shape
    assert H % window_size == 0 and W % window_size == 0, \
        f"window_partition 需要 H/W 可被 window_size 整除，当前 (H,W)=({H},{W}), ws={window_size}"
    x = x.view(
        B,
        H // window_size, window_size,
        W // window_size, window_size,
        C,
    )
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = windows.view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    """
    windows: [num_windows*B, window_size, window_size, C]
    return:  [B, H, W, C]
    """
    B = int(windows.shape[0] // (H // window_size * W // window_size))
    x = windows.view(
        B, H // window_size, W // window_size, window_size, window_size, -1
    )
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    x = x.view(B, H, W, -1)
    return x


# -------------------------
# MLP
# -------------------------
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


# -------------------------
# DropPath（Stochastic Depth）
# -------------------------
class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


def drop_path(x, drop_prob: float = 0., training: bool = False):
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    output = x.div(keep_prob) * random_tensor
    return output


# -------------------------
# 窗口注意力（含相对位置偏置）
# -------------------------
class WindowAttention(nn.Module):
    def __init__(self, dim, window_size: Tuple[int, int], num_heads: int, qkv_bias=True,
                 attn_drop=0., proj_drop=0.):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # (Wh, Ww)
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        # 注意力相对位置偏置表
        self.relative_position_bias_table = nn.Parameter(
            torch.zeros((2 * window_size[0] - 1) * (2 * window_size[1] - 1), num_heads)
        )

        # 相对位置索引（与窗口大小相关，不依赖 H/W）
        coords_h = torch.arange(window_size[0])
        coords_w = torch.arange(window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing='ij'))  # [2, Wh, Ww]
        coords_flatten = torch.flatten(coords, 1)  # [2, Wh*Ww]
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()
        relative_coords[:, :, 0] += window_size[0] - 1
        relative_coords[:, :, 1] += window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # [N, N]
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x, mask: Optional[torch.Tensor] = None):
        """
        x: [B*nW, N, C]
        mask: [nW, N, N] or None
        """
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, C // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B_, heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))  # [B_, heads, N, N]

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)
        ].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1
        )
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            # mask: [nW, N, N]; attn: [B_*nW, heads, N, N]
            nW = mask.shape[0]
            attn = attn.view(-1, nW, self.num_heads, N, N)
            attn = attn + mask.unsqueeze(1).unsqueeze(0)  # broadcast
            attn = attn.view(-1, self.num_heads, N, N)

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# -------------------------
# Swin Block（按需重算/缓存 shift mask）
# -------------------------
class SwinTransformerBlock(nn.Module):
    def __init__(self, dim, input_resolution: Tuple[int, int], num_heads,
                 window_size=7, shift_size=0, mlp_ratio=4., qkv_bias=True,
                 drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution  # 仅作参考/日志
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        if min(self.input_resolution) <= self.window_size:
            self.shift_size = 0
            self.window_size = min(self.input_resolution)

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=(self.window_size, self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

        # 缓存不同 (H, W) 的 attn mask，避免重复构建
        self._attn_mask_cache: Dict[Tuple[int, int], Optional[torch.Tensor]] = {}

    def _get_attn_mask(self, H: int, W: int, device: torch.device):
        if self.shift_size == 0:
            return None
        key = (H, W)
        if key in self._attn_mask_cache:
            mask = self._attn_mask_cache[key]
            if mask is not None and mask.device != device:
                mask = mask.to(device)
            return mask

        img_mask = torch.zeros((1, H, W, 1), device=device)  # [1, H, W, 1]
        cnt = 0
        for h in (slice(0, -self.window_size),
                  slice(-self.window_size, -self.shift_size),
                  slice(-self.shift_size, None)):
            for w in (slice(0, -self.window_size),
                      slice(-self.window_size, -self.shift_size),
                      slice(-self.shift_size, None)):
                img_mask[:, h, w, :] = cnt
                cnt += 1
        mask_windows = window_partition(img_mask, self.window_size)  # [nW, ws, ws, 1]
        mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)  # [nW, N, N]
        attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0))
        attn_mask = attn_mask.masked_fill(attn_mask == 0, float(0.0))
        self._attn_mask_cache[key] = attn_mask
        return attn_mask

    def forward(self, x: torch.Tensor, H: int, W: int):
        B, L, C = x.shape
        assert L == H * W, f"输入token数不匹配 H*W（got L={L}, H*W={H*W}）"

        shortcut = x
        x = self.norm1(x)
        x = x.view(B, H, W, C)

        # cyclic shift
        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        # window partition
        x_windows = window_partition(shifted_x, self.window_size)  # [nW*B, ws, ws, C]
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)  # [nW*B, N, C]

        # 动态/缓存 mask
        attn_windows = self.attn(x_windows, mask=self._get_attn_mask(H, W, x.device))  # [nW*B, N, C]

        # merge
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, W)  # [B, H, W, C]

        # reverse cyclic shift
        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x

        x = x.view(B, H * W, C)

        # FFN
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


# -------------------------
# Patch Merging（分辨率/2，通道x2）
# -------------------------
class PatchMerging(nn.Module):
    def __init__(self, input_resolution: Tuple[int, int], dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        """
        x: [B, H*W, C]
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, f"输入token数不匹配 H*W（got L={L}, H*W={H*W}）"
        assert (H % 2 == 0) and (W % 2 == 0), \
            f"PatchMerging 要求 H/W 为偶数，当前 (H,W)=({H},{W})"

        x = x.view(B, H, W, C)
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)      # [B, H/2, W/2, 4C]
        x = x.view(B, -1, 4 * C)                 # [B, H/2*W/2, 4C]
        x = self.norm(x)
        x = self.reduction(x)                    # [B, H/2*W/2, 2C]
        return x


# -------------------------
# Basic Layer（一个stage）
# -------------------------
class BasicLayer(nn.Module):
    def __init__(self, dim, input_resolution: Tuple[int, int], depth, num_heads,
                 window_size=7, mlp_ratio=4., qkv_bias=True, drop=0.,
                 attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm, downsample=True):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth

        if isinstance(drop_path, (list, tuple)):
            dp_list = drop_path
        else:
            dp_list = [drop_path] * depth

        self.blocks = nn.ModuleList()
        for i in range(depth):
            self.blocks.append(
                SwinTransformerBlock(
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    window_size=window_size,
                    shift_size=0 if (i % 2 == 0) else window_size // 2,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop,
                    attn_drop=attn_drop,
                    drop_path=dp_list[i],
                    norm_layer=norm_layer,
                )
            )

        self.downsample = PatchMerging(input_resolution, dim) if downsample else None

    def forward(self, x, H, W):
        for blk in self.blocks:
            x = blk(x, H, W)
        if self.downsample is not None:
            x = self.downsample(x)
            H, W = (H // 2, W // 2)
        return x, H, W


# -------------------------
# Patch Embedding（将图像 -> token）
# -------------------------
class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = (img_size, img_size) if isinstance(img_size, int) else img_size
        patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else patch_size
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = norm_layer(embed_dim) if norm_layer else None

    def forward(self, x):
        # x: [B, C, H, W]; Conv2d 会按步长分块
        x = self.proj(x)  # [B, embed_dim, H/ps, W/ps]
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, H/ps*W/ps, C]
        if self.norm:
            x = self.norm(x)
        return x, (H, W)


# -------------------------
# 主干：Swin Transformer（稳健版）
# -------------------------
class SwinTransformer(nn.Module):
    def __init__(
        self,
        img_size=224,
        patch_size=4,
        in_chans=3,
        num_classes=1000,
        embed_dim=96,
        depths: List[int] = (2, 2, 6, 2),
        num_heads: List[int] = (3, 6, 12, 24),
        window_size=7,
        mlp_ratio=4.,
        qkv_bias=True,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.1,
        ape=False,
        patch_norm=True,
        pool_mode: str = "gap",            # "gap" or "valid_gap"
        return_intermediates: bool = False, # True时返回每个stage输出
        **kwargs,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio
        self.window_size = window_size
        self.pool_mode = pool_mode
        self.return_intermediates = return_intermediates

        norm_layer = nn.LayerNorm if patch_norm else None
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans,
            embed_dim=embed_dim, norm_layer=norm_layer
        )
        self.pos_drop = nn.Dropout(p=drop_rate)

        if ape:
            num_patches = self.patch_embed.num_patches
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            nn.init.trunc_normal_(self.absolute_pos_embed, std=0.02)
        else:
            self.absolute_pos_embed = None

        # stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

        # 构造四个stage
        self.layers = nn.ModuleList()
        H0, W0 = self.patch_embed.grid_size
        dims = [int(embed_dim * 2 ** i) for i in range(self.num_layers)]
        dp_cursor = 0
        for i_layer in range(self.num_layers):
            layer = BasicLayer(
                dim=dims[i_layer],
                input_resolution=(H0 // (2 ** i_layer), W0 // (2 ** i_layer)),
                depth=depths[i_layer],
                num_heads=num_heads[i_layer],
                window_size=window_size,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path=dpr[dp_cursor: dp_cursor + depths[i_layer]],
                norm_layer=nn.LayerNorm,
                downsample=(i_layer < self.num_layers - 1),
            )
            dp_cursor += depths[i_layer]
            self.layers.append(layer)

        self.norm = nn.LayerNorm(self.num_features)
        self.head = nn.Linear(self.num_features, num_classes)

        # 预计算必须整除的最小倍数（保证所有stage窗口与/2合并都成立）
        self.required_multiple = self._compute_required_multiple(patch_size, window_size, self.num_layers)

    @staticmethod
    def _compute_required_multiple(patch_size: int, window_size: int, num_layers: int) -> int:
        # 必须满足：H 和 W 是 patch_size * lcm(window_size, 2^(num_layers-1)) 的倍数
        return patch_size * _lcm(window_size, 2 ** (num_layers - 1))

    @staticmethod
    def _pad_to_multiple(x: torch.Tensor, multiple: int) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """
        右侧/下侧pad，使(H, W)变为 multiple 的倍数；返回pad尺寸( pad_h, pad_w )
        """
        B, C, H, W = x.shape
        pad_h = (multiple - H % multiple) % multiple
        pad_w = (multiple - W % multiple) % multiple
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))  # pad右&下
        return x, (pad_h, pad_w)

    def forward_features(self, x: torch.Tensor):
        # 动态pad，保证兼容所有stage
        x, (pad_h, pad_w) = self._pad_to_multiple(x, self.required_multiple)

        x, (H, W) = self.patch_embed(x)  # [B, L, C]; (H, W)是patch后的尺寸

        if self.absolute_pos_embed is not None:
            # 注意：absolute_pos_embed 基于构造时的cfg.img_size；动态尺寸时建议ape=False
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        intermediates = []
        for i, layer in enumerate(self.layers):
            x, H, W = layer(x, H, W)
            if self.return_intermediates:
                intermediates.append((x, H, W))

        x = self.norm(x)           # [B, L, C]

        if self.pool_mode == "valid_gap":
            # 尝试仅对有效区域做均值（以 tokens 网格裁剪）
            # 由于我们全局 pad 到 required_multiple，tokens 网格对齐2^(L-1)，可整齐地在最深stage裁掉
            # 计算最终 tokens 网格尺寸
            B, L, C = x.shape
            # 最深stage网格
            final_div = 2 ** (self.num_layers - 1)
            # 原图有效高宽（未pad）
            # 由于最开始pad在像素域，这里仅做近似裁剪（严格裁剪需逐stage映射，复杂度与收益不成正比）
            # 因此默认仍建议使用 "gap"
            Hf, Wf = H, W  # 当前即为最终网格
            x_2d = x.view(B, Hf, Wf, C)
            # 此处不做裁剪（保持与官方实现一致性），仅保留接口占位
            x = x_2d.view(B, -1, C).mean(dim=1)
        else:
            x = x.mean(dim=1)      # GAP

        if self.return_intermediates:
            return x, intermediates
        return x

    def forward(self, x):
        out = self.forward_features(x)
        if self.return_intermediates:
            x, _ = out
        else:
            x = out
        x = self.head(x)
        return x


# -------------------------
# 构建函数（从 cfg）
# -------------------------
def build_model_from_cfg(cfg) -> nn.Module:
    """
    cfg: config.swin_transformer 实例（字段见下方 Cfg）
    """
    model = SwinTransformer(
        img_size=cfg.img_size,
        patch_size=cfg.patch_size,
        in_chans=cfg.in_chans,
        num_classes=cfg.num_classes,
        embed_dim=cfg.embed_dim,
        depths=cfg.depths,
        num_heads=cfg.num_heads,
        window_size=cfg.window_size,
        mlp_ratio=cfg.mlp_ratio,
        qkv_bias=cfg.qkv_bias,
        drop_rate=cfg.drop_rate,
        attn_drop_rate=cfg.attn_drop_rate,
        drop_path_rate=cfg.drop_path_rate,
        ape=cfg.ape,
        patch_norm=cfg.patch_norm,
        pool_mode=getattr(cfg, "pool_mode", "gap"),
        return_intermediates=getattr(cfg, "return_intermediates", False),
    )
    return model


# -------------------------
# 损失函数（从 cfg）
# -------------------------
class SoftCrossEntropy(nn.Module):
    """
    支持“单标签软分布”（targets 是概率分布，shape=[B, C]，每行和=1）
    """
    def __init__(self, label_smoothing: float = 0.0):
        super().__init__()
        self.eps = label_smoothing

    def forward(self, logits, target_probs):
        if self.eps > 0:
            K = target_probs.size(-1)
            target_probs = (1 - self.eps) * target_probs + self.eps / K
        log_probs = F.log_softmax(logits, dim=-1)
        loss = -(target_probs * log_probs).sum(dim=-1).mean()
        return loss


def get_loss_from_cfg(cfg) -> nn.Module:
    t = cfg.loss_type.lower()
    if t == "bce":
        pos_w = None
        if getattr(cfg, "bce_pos_weight", None) is not None:
            if isinstance(cfg.bce_pos_weight, (int, float)):
                pos_w = torch.full((cfg.num_classes,), float(cfg.bce_pos_weight))
            else:
                pos_w = torch.as_tensor(cfg.bce_pos_weight, dtype=torch.float32)
        return nn.BCEWithLogitsLoss(pos_weight=pos_w)
    elif t == "soft_ce":
        return SoftCrossEntropy(label_smoothing=cfg.label_smoothing)
    elif t == "ce":
        return nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    else:
        raise ValueError(f"未知的 loss_type: {cfg.loss_type}")


# -------------------------
# 可选：一个简单的cfg数据类（方便自定义）
# -------------------------
class Cfg:
    def __init__(
        self,
        img_size=224,
        patch_size=4,
        in_chans=3,
        num_classes=1000,
        embed_dim=96,
        depths=(2, 2, 6, 2),
        num_heads=(3, 6, 12, 24),
        window_size=7,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        ape=False,
        patch_norm=True,
        pool_mode="gap",
        return_intermediates=False,
        loss_type="ce",
        label_smoothing=0.0,
        bce_pos_weight=None,
    ):
        self.img_size = img_size
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depths = depths
        self.num_heads = num_heads
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.drop_rate = drop_rate
        self.attn_drop_rate = attn_drop_rate
        self.drop_path_rate = drop_path_rate
        self.ape = ape
        self.patch_norm = patch_norm
        self.pool_mode = pool_mode
        self.return_intermediates = return_intermediates
        self.loss_type = loss_type
        self.label_smoothing = label_smoothing
        self.bce_pos_weight = bce_pos_weight
