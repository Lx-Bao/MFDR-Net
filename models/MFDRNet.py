from __future__ import annotations
import math
from functools import partial
from typing import Callable
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from einops import repeat
from monai.networks.blocks.convolutions import Convolution
from monai.networks.layers.utils import get_act_layer
from timm.models.layers import DropPath, to_2tuple, trunc_normal_
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
from .diu import DIU


class CBAM(nn.Module):

    def __init__(self, channel, reduction=8, spatial_kernel=7):
        super().__init__()
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(nn.Conv2d(channel, channel // reduction, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(channel // reduction, channel, 1, bias=False))
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel, padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.mlp(self.max_pool(x))
        avg_out = self.mlp(self.avg_pool(x))
        channel_out = self.sigmoid(max_out + avg_out)
        x = channel_out * x
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x = spatial_out * x
        return x

def dwt_init(x):
    x01 = x[:, :, 0::2, :] / 2
    x02 = x[:, :, 1::2, :] / 2
    x1 = x01[:, :, :, 0::2]
    x2 = x02[:, :, :, 0::2]
    x3 = x01[:, :, :, 1::2]
    x4 = x02[:, :, :, 1::2]
    x_LL = x1 + x2 + x3 + x4
    x_HL = -x1 - x2 + x3 + x4
    x_LH = -x1 + x2 - x3 + x4
    x_HH = x1 - x2 - x3 + x4
    return (x_LL, x_HL, x_LH, x_HH)

def idwt_init(x):
    r = 2
    in_batch, in_channel, in_height, in_width = x.size()
    out_batch, out_channel, out_height, out_width = (in_batch, int(in_channel / r ** 2), r * in_height, r * in_width)
    x1 = x[:, :out_channel, :, :] / 2
    x2 = x[:, out_channel:out_channel * 2, :, :] / 2
    x3 = x[:, out_channel * 2:out_channel * 3, :, :] / 2
    x4 = x[:, out_channel * 3:out_channel * 4, :, :] / 2
    h = x.new_zeros((out_batch, out_channel, out_height, out_width))
    h[:, :, 0::2, 0::2] = x1 - x2 - x3 + x4
    h[:, :, 1::2, 0::2] = x1 - x2 + x3 - x4
    h[:, :, 0::2, 1::2] = x1 + x2 - x3 - x4
    h[:, :, 1::2, 1::2] = x1 + x2 + x3 + x4
    return h

class DWT(nn.Module):

    def __init__(self):
        super(DWT, self).__init__()
        self.requires_grad = False

    def forward(self, x):
        return dwt_init(x)

class IDWT(nn.Module):

    def __init__(self):
        super().__init__()
        self.requires_grad = False

    def forward(self, x):
        return idwt_init(x)

class FDD(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=0, bias=True):
        super().__init__()
        self.dwt = DWT()
        self.dsconv1 = get_dwconv_layer(spatial_dims=2, in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size)
        self.dsconv2 = get_dwconv_layer(spatial_dims=2, in_channels=in_channels * 3, out_channels=out_channels, kernel_size=kernel_size)
        self.enhance = CBAM(channel=out_channels)

    def forward(self, x):
        x_LL, x_HL, x_LH, x_HH = self.dwt(x)
        f_low = self.dsconv1(x_LL)
        x_high = torch.cat((x_LH, x_HL, x_HH), dim=1)
        f_high = self.dsconv2(x_high)
        f_out = self.enhance(f_low + f_high)
        return (f_out, [x_HL, x_LH, x_HH])

def get_sinusoid_encoding(n_position, d_hid):
    """ Sinusoid position encoding table """

    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / d_hid) for hid_j in range(d_hid)]
    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(n_position)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
    return torch.FloatTensor(sinusoid_table).unsqueeze(0)

class PatchPartition(nn.Module):
    """ 2D Image to Patch Embedding
    """

    def __init__(self, img_size=320, patch_size=4, stride=4, in_chans=3, embed_dim=16, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = ((img_size[0] - patch_size[0]) // stride + 1, (img_size[1] - patch_size[1]) // stride + 1)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride)
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()
        self.pos_embed2 = nn.Parameter(data=get_sinusoid_encoding(n_position=self.num_patches, d_hid=embed_dim), requires_grad=False)

    def forward(self, x):
        x = self.proj(x)
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.norm(x)
        x = x + self.pos_embed2
        x = x.reshape(B, H, W, C)
        return x

class SS2D(nn.Module):

    def __init__(self, d_model, d_state=16, d_conv=3, expand=2, dt_rank='auto', dt_min=0.001, dt_max=0.1, dt_init='random', dt_scale=1.0, dt_init_floor=0.0001, dropout=0.0, conv_bias=True, bias=False, device=None, dtype=None, **kwargs):
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == 'auto' else dt_rank
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(in_channels=self.d_inner, out_channels=self.d_inner, groups=self.d_inner, bias=conv_bias, kernel_size=d_conv, padding=(d_conv - 1) // 2, **factory_kwargs)
        self.act = nn.SiLU()
        self.x_proj = (nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs), nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs), nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs), nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False, **factory_kwargs))
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj
        self.dt_projs = (self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs), self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs), self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs), self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor, **factory_kwargs))
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs
        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)
        self.selective_scan = selective_scan_fn
        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else None

    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init='random', dt_min=0.001, dt_max=0.1, dt_init_floor=0.0001, **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)
        dt_init_std = dt_rank ** (-0.5) * dt_scale
        if dt_init == 'constant':
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == 'random':
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)
        dt_proj.bias._no_reinit = True
        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(torch.arange(1, d_state + 1, dtype=torch.float32, device=device), 'n -> d n', d=d_inner).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, 'd n -> r d n', r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, 'n1 -> r n1', r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D

    def forward_core(self, x: torch.Tensor):
        B, C, H, W = x.shape
        L = H * W
        K = 4
        x_hwwh = torch.stack([x.view(B, -1, L), torch.transpose(x, dim0=2, dim1=3).contiguous().view(B, -1, L)], dim=1).view(B, 2, -1, L)
        xs = torch.cat([x_hwwh, torch.flip(x_hwwh, dims=[-1])], dim=1)
        x_dbl = torch.einsum('b k d l, k c d -> b k c l', xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum('b k r l, k d r -> b k d l', dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        dts = dts.contiguous().float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1)
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float().view(-1)
        out_y = self.selective_scan(xs, dts, As, Bs, Cs, Ds, z=None, delta_bias=dt_projs_bias, delta_softplus=True, return_last_state=False).view(B, K, -1, L)
        assert out_y.dtype == torch.float
        inv_y = torch.flip(out_y[:, 2:4], dims=[-1]).view(B, 2, -1, L)
        wh_y = torch.transpose(out_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        invwh_y = torch.transpose(inv_y[:, 1].view(B, -1, W, H), dim0=2, dim1=3).contiguous().view(B, -1, L)
        return (out_y[:, 0], inv_y[:, 0], wh_y, invwh_y)

    def forward(self, x: torch.Tensor, **kwargs):
        B, H, W, C = x.shape
        xz = self.in_proj(x)
        x, z = xz.chunk(2, dim=-1)
        x = x.permute(0, 3, 1, 2).contiguous()
        x = self.act(self.conv2d(x))
        y1, y2, y3, y4 = self.forward_core(x)
        assert y1.dtype == torch.float32
        y = y1 + y2 + y3 + y4
        y = torch.transpose(y, dim0=1, dim1=2).contiguous().view(B, H, W, -1)
        y = self.out_norm(y)
        y = y * F.silu(z)
        out = self.out_proj(y)
        if self.dropout is not None:
            out = self.dropout(out)
        return out

class FFN(nn.Module):

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.0, channels_first=False):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        if channels_first:
            raise ValueError('FFN expects channels-last features')
        Linear = nn.Linear
        self.fc1 = Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class VSSBlock(nn.Module):

    def __init__(self, hidden_dim: int=0, drop_path: float=0, norm_layer: Callable[..., torch.nn.Module]=partial(nn.LayerNorm, eps=1e-06), attn_drop_rate: float=0, d_state: int=16, **kwargs):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, **kwargs)
        self.drop_path = DropPath(drop_path)
        self.norm2 = norm_layer(hidden_dim)
        mlp_hidden_dim = int(hidden_dim * 4)
        self.mlp = FFN(in_features=hidden_dim, hidden_features=mlp_hidden_dim, act_layer=nn.GELU, drop=0.0, channels_first=False)

    def forward(self, input: torch.Tensor):
        x = input + self.drop_path(self.self_attention(self.ln_1(input)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class VSSLayer(nn.Module):
    """ A basic layer for one stage.
    Args:
        dim (int): Number of input channels.
        depth (int): Number of blocks.
        drop (float, optional): Dropout rate. Default: 0.0
        attn_drop (float, optional): Attention dropout rate. Default: 0.0
        drop_path (float | tuple[float], optional): Stochastic depth rate. Default: 0.0
        norm_layer (nn.Module, optional): Normalization layer. Default: nn.LayerNorm
        downsample (nn.Module | None, optional): Downsample layer at the end of the layer. Default: None
        use_checkpoint (bool): Whether to use checkpointing to save memory. Default: False.
    """

    def __init__(self, dim, depth, attn_drop=0.0, drop_path=0.0, norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False, d_state=16, **kwargs):
        super().__init__()
        self.dim = dim
        self.use_checkpoint = use_checkpoint
        self.blocks = nn.ModuleList([VSSBlock(hidden_dim=dim, drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path, norm_layer=norm_layer, attn_drop_rate=attn_drop, d_state=d_state) for i in range(depth)])
        if downsample is not None:
            self.downsample = downsample(dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = checkpoint.checkpoint(blk, x)
            else:
                x = blk(x)
        if self.downsample is not None:
            x = self.downsample(x)
        return x

class MFDREncoder(nn.Module):

    def __init__(self, patch_size=4, in_chans=3, depths=[2, 2, 4, 2], dims=[16, 32, 64, 128], d_state=16, drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.2, norm_layer=nn.LayerNorm, patch_norm=True, use_checkpoint=False, **kwargs):
        super().__init__()
        self.num_layers = len(depths)
        if isinstance(dims, int):
            dims = [int(dims * 2 ** i_layer) for i_layer in range(self.num_layers)]
        self.embed_dim = dims[0]
        self.num_features = dims[-1]
        self.dims = dims
        self.patch_embed2 = PatchPartition(patch_size=patch_size, in_chans=in_chans, embed_dim=self.embed_dim, norm_layer=norm_layer if patch_norm else None)
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.layers = nn.ModuleList()
        self.downsamples = nn.ModuleList()
        self.inter_layers_v, self.inter_layers_d, self.inter_layers_t = (nn.ModuleList(), nn.ModuleList(), nn.ModuleList())
        for i_layer in range(self.num_layers):
            layer = VSSLayer(dim=dims[i_layer], depth=depths[i_layer], d_state=math.ceil(dims[0] / 6) if d_state is None else d_state, drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])], norm_layer=norm_layer, downsample=None, use_checkpoint=use_checkpoint)
            self.layers.append(layer)
            if i_layer < self.num_layers - 1:
                self.downsamples.append(FDD(dims[i_layer], dims[i_layer] * 2))
            self.inter_layers_v.append(DIU(dims[i_layer]))
            self.inter_layers_d.append(DIU(dims[i_layer]))
            self.inter_layers_t.append(DIU(dims[i_layer]))
        self.apply(self._init_weights)

    def _init_weights(self, m: nn.Module):

        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def mdei(self, stage, x_v, x_d, x_t):
        vss = self.layers[stage]
        v, d, t = (vss(x).permute(0, 3, 1, 2).contiguous() for x in (x_v, x_d, x_t))
        return (
            self.inter_layers_v[stage](v, d, t),
            self.inter_layers_d[stage](d, v, t),
            self.inter_layers_t[stage](t, v, d),
        )

    def forward(self, x_v, x_d, x_t):
        x_ret_v = []
        x_ret_d = []
        x_ret_t = []
        xv_h_list = []
        xd_h_list = []
        xt_h_list = []
        x_v = self.patch_embed2(x_v)
        x_d = self.patch_embed2(x_d)
        x_t = self.patch_embed2(x_t)
        x_v = self.pos_drop(x_v)
        x_d = self.pos_drop(x_d)
        x_t = self.pos_drop(x_t)
        for s in range(self.num_layers):
            x_vi, x_di, x_ti = self.mdei(s, x_v, x_d, x_t)
            x_ret_v.append(x_vi)
            x_ret_d.append(x_di)
            x_ret_t.append(x_ti)
            if s < len(self.downsamples):
                x_v, x_vh = self.downsamples[s](x_vi)
                xv_h_list.append(x_vh)
                x_d, x_dh = self.downsamples[s](x_di)
                xd_h_list.append(x_dh)
                x_t, x_th = self.downsamples[s](x_ti)
                xt_h_list.append(x_th)
                x_v = x_v.permute(0, 2, 3, 1).contiguous()
                x_d = x_d.permute(0, 2, 3, 1).contiguous()
                x_t = x_t.permute(0, 2, 3, 1).contiguous()
        return (x_ret_v, x_ret_d, x_ret_t, xv_h_list, xd_h_list, xt_h_list)

class HDF(nn.Module):

    def __init__(self, in_channels: int=0, hidden_dim: int=0, drop_path: float=0, norm_layer: Callable[..., torch.nn.Module]=partial(nn.LayerNorm, eps=1e-06), attn_drop_rate: float=0, d_state: int=16, **kwargs):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, **kwargs)
        self.drop_path = DropPath(drop_path)
        self.dwconv = get_dwconv_layer(2, in_channels=in_channels, out_channels=hidden_dim, kernel_size=3)

        self.gate = get_dwconv_layer(2, hidden_dim, hidden_dim, kernel_size=3)

    def forward(self, input: torch.Tensor):
        x = self.dwconv(input)
        x = x * torch.sigmoid(self.gate(x)) + x
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.drop_path(self.self_attention(self.ln_1(x)))
        x = x.permute(0, 3, 1, 2)
        return x

class LCF(nn.Module):

    def __init__(self, in_channels: int=0, hidden_dim: int=0, drop_path: float=0, norm_layer: Callable[..., torch.nn.Module]=partial(nn.LayerNorm, eps=1e-06), attn_drop_rate: float=0, d_state: int=16, **kwargs):
        super().__init__()
        self.ln_1 = norm_layer(hidden_dim)
        self.self_attention = SS2D(d_model=hidden_dim, dropout=attn_drop_rate, d_state=d_state, **kwargs)
        self.drop_path = DropPath(drop_path)
        self.dwconv = get_dwconv_layer(2, in_channels=in_channels, out_channels=hidden_dim, kernel_size=3)
        self.dwconv1_1 = get_dwconv_layer(2, in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=3)
        self.ddwconv3_3 = get_dilation_dwconv_layer(2, in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=3, dilation_rate=3)
        self.ddwconv5_5 = get_dilation_dwconv_layer(2, in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=3, dilation_rate=5)

    def forward(self, input: torch.Tensor):
        x = self.dwconv(input)
        x1 = self.dwconv1_1(x)
        x3 = self.ddwconv3_3(x)
        x5 = self.ddwconv5_5(x)
        x = x1 + x3 + x5
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.drop_path(self.self_attention(self.ln_1(x)))
        x = x.permute(0, 3, 1, 2)
        return x

def get_dwconv_layer(spatial_dims: int, in_channels: int, out_channels: int, kernel_size: int=3, stride: int=1, bias: bool=False):
    depth_conv = Convolution(spatial_dims=spatial_dims, in_channels=in_channels, out_channels=in_channels, strides=stride, kernel_size=kernel_size, bias=bias, conv_only=True, groups=in_channels)
    point_conv = Convolution(spatial_dims=spatial_dims, in_channels=in_channels, out_channels=out_channels, strides=1, kernel_size=1, bias=bias, conv_only=True, groups=1)
    return torch.nn.Sequential(depth_conv, point_conv)

def get_dilation_dwconv_layer(spatial_dims: int, in_channels: int, out_channels: int, kernel_size: int=3, stride: int=1, bias: bool=False, dilation_rate=1):
    depth_conv = Convolution(spatial_dims=spatial_dims, in_channels=in_channels, out_channels=in_channels, strides=stride, kernel_size=kernel_size, bias=bias, conv_only=True, groups=in_channels, padding=dilation_rate * (kernel_size - 1) // 2, dilation=dilation_rate)
    point_conv = Convolution(spatial_dims=spatial_dims, in_channels=in_channels, out_channels=out_channels, strides=1, kernel_size=1, bias=bias, conv_only=True, groups=1)
    return torch.nn.Sequential(depth_conv, point_conv)

class LayerNorm2d(nn.LayerNorm):

    def forward(self, x):
        return super().forward(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class FeatureDecoder(nn.Module):

    def __init__(self, spatial_dims: int, in_channels: int, out_channels: int,  kernel_size: int=3, act: tuple | str=('RELU', {'inplace': True})) -> None:
        """
        Args:
            spatial_dims: number of spatial dimensions, could be 1, 2 or 3.
            in_channels: number of input channels.
            kernel_size: convolution kernel size, the value should be an odd number. Defaults to 3.
            act: activation type and arguments. Defaults to ``RELU``.
        """
        super().__init__()
        if kernel_size % 2 != 1:
            raise AssertionError('kernel_size should be an odd number.')
        self.norm1 = LayerNorm2d(in_channels)
        self.norm2 = LayerNorm2d(out_channels)
        self.act = get_act_layer(act)
        self.conv = get_dwconv_layer(2, in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size)

    def forward(self, x):
        x = self.norm1(x)
        x = self.act(x)
        x = self.conv(x)
        x = self.norm2(x)
        x = self.act(x)
        return x

class MFDRNet(nn.Module):

    def __init__(self, init_filters=16, in_channels=3, out_channels=1):
        super().__init__()
        if init_filters < 16 or init_filters % 4:
            raise ValueError('init_filters must be a multiple of 4 and at least 16')
        self.spatial_dims = 2
        self.init_filters = init_filters
        self.out_channels = out_channels
        self.blocks_up = (1, 1, 1)
        self.act = ('RELU', {'inplace': True})
        self.act_mod = get_act_layer(self.act)
        (self.up_layers, self.up_samples, self.fusion_HH, self.fusion_HL,
         self.fusion_LH, self.fusion_LL, self.conv_fuse,
         self.conv_final1) = self._make_up_layers()
        self.conv_final31 = self._make_final_conv(init_filters * 4, out_channels)
        self.up2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.up4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
        self.up8 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)
        self.up16 = nn.Upsample(scale_factor=16, mode='bilinear', align_corners=True)
        self.encoder = MFDREncoder(in_chans=in_channels,
                                  dims=[init_filters * 2**i for i in range(4)])
        self.fusion0 = LCF(init_filters * 24, init_filters * 4)
        self.idwt = IDWT()

    def _make_up_layers(self):
        up_layers, up_samples = nn.ModuleList(), nn.ModuleList()
        hdf_hh, hdf_hl, hdf_lh = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        lcf, conv_fuse, heads = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i, depth in enumerate(self.blocks_up):
            channels = self.init_filters * 2 ** (len(self.blocks_up) - i - 1)
            up_layers.append(nn.Sequential(*[
                FeatureDecoder(self.spatial_dims, channels, channels // 2, act=self.act)
                for _ in range(depth)
            ]))
            up_samples.append(nn.Sequential(get_dwconv_layer(self.spatial_dims, channels, channels)))
            for branch in (hdf_hh, hdf_hl, hdf_lh):
                branch.append(nn.Sequential(HDF(3 * channels, channels)))
            lcf.append(nn.Sequential(LCF(3 * channels, channels)))
            heads.append(nn.Sequential(self._make_final_conv(channels // 2, self.out_channels)))
            conv_fuse.append(nn.Sequential(get_dwconv_layer(self.spatial_dims, channels, channels)))
        return up_layers, up_samples, hdf_hh, hdf_hl, hdf_lh, lcf, conv_fuse, heads

    def _make_final_conv(self, in_channels, out_channels):
        return nn.Sequential(
            LayerNorm2d(in_channels),
            self.act_mod,
            get_dwconv_layer(2, in_channels, in_channels // 4, kernel_size=3, bias=True),
            get_dwconv_layer(2, in_channels // 4, out_channels, kernel_size=1, bias=True),
        )

    def fmf(self, stage, low, high):
        ll = self.fusion_LL[stage](torch.cat(low, dim=1))
        hl, lh, hh = zip(*high)
        return (
            ll,
            self.fusion_HL[stage](torch.cat(hl, dim=1)),
            self.fusion_LH[stage](torch.cat(lh, dim=1)),
            self.fusion_HH[stage](torch.cat(hh, dim=1)),
        )

    def fru(self, stage, decoder, ll, hl, lh, hh):
        reconstructed = self.idwt(torch.cat((decoder, hl, lh, hh), dim=1))
        reconstructed = self.conv_fuse[stage](reconstructed)
        return self.up_layers[stage](self.up_samples[stage](ll) + reconstructed)

    def decode(self, down_xv, down_xd, down_xt, down_xvh, down_xdh, down_xth):
        decoder = self.fusion0(torch.cat((down_xv[-1], down_xd[-1], down_xt[-1]), dim=1))
        s3 = self.conv_final31(self.up2(decoder))
        outputs = []
        for stage, level in enumerate(reversed(range(len(self.blocks_up)))):
            low = (down_xv[level], down_xd[level], down_xt[level])
            high = (down_xvh[level], down_xdh[level], down_xth[level])
            fused = self.fmf(stage, low, high)
            decoder = self.fru(stage, decoder, *fused)
            outputs.append(self.conv_final1[stage](self.up2(decoder)))
        s2, s1, s0 = outputs
        return self.up2(s0), self.up4(s1), self.up8(s2), self.up16(s3)

    def forward(self, x_v, x_d, x_t):
        return self.decode(*self.encoder(x_v, x_d, x_t))
