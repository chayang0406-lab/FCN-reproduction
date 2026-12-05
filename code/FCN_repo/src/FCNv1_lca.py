# -*- coding: utf-8 -*-
"""FCN 改进方案 A：LCA 压缩率参数化。

原始 LCA 把交叉层的投影维度固定为 d = D/2（D 为交叉层输入维度），
本模块引入压缩率 r，令 d = round(rD)，并在两路投影拼接后做无参数的宽度恢复：

    2d = D  → 直接输出（r = 0.5，与原实现一致）
    2d < D  → 沿特征维重复并截取到 D 维
    2d > D  → 补齐到 D 的整数倍后按组求和

r = 1.0 时退化为单个 D×D 投影，不创建 γ/β，也不做拼接与恢复。
"""
import torch
from torch import nn
import torch.nn.functional as F

from .FCNv1 import FCNv1
from .ECN import ExponentialCrossNetwork
from .LCN import LinearCrossNetwork


def lca_proj_dim(input_dim, ratio):
    """按压缩率计算投影维度；r=0.5 沿用原实现的整数除法。"""
    if abs(ratio - 0.5) < 1e-9:
        return input_dim // 2
    return max(1, int(round(ratio * input_dim)))


def restore_width(H, D):
    """把宽度 2d 的拼接结果恢复为 D 维（无可学习参数）。"""
    cur = H.shape[-1]
    if cur == D:
        return H
    if cur < D:
        reps = (D + cur - 1) // cur
        H = H.repeat(*([1] * (H.dim() - 1)), reps)
        return H[..., :D]
    k = (cur + D - 1) // D
    pad = k * D - cur
    if pad > 0:
        H = F.pad(H, (0, pad))
    return H.reshape(*H.shape[:-1], k, D).sum(dim=-2)


class _RatioCrossMixin:
    """为 ECN / LCN 提供压缩率路径。"""

    def _init_ratio(self, input_dim, num_cross_layers, ratio,
                    batch_norm, layer_norm, net_dropout, num_heads):
        self.ratio = float(ratio)
        self.input_dim = input_dim
        self.full_proj = abs(self.ratio - 1.0) < 1e-9
        d = lca_proj_dim(input_dim, self.ratio)
        self.proj_dim = d
        self.layer_norm = nn.ModuleList()
        self.batch_norm = nn.ModuleList()
        self.dropout = nn.ModuleList()
        self.w = nn.ModuleList()
        self.b = nn.ParameterList()
        self.gamma = nn.ParameterList()
        self.beta = nn.ParameterList()
        for i in range(num_cross_layers):
            if self.full_proj:
                self.w.append(nn.Linear(input_dim, input_dim, bias=False))
            else:
                self.w.append(nn.Linear(input_dim, d, bias=False))
                if layer_norm:
                    self.layer_norm.append(nn.LayerNorm(d))
                else:
                    self.gamma.append(nn.Parameter(torch.ones(d)))
                    self.beta.append(nn.Parameter(torch.zeros(d)))
            self.b.append(nn.Parameter(torch.empty((input_dim,))))
            if batch_norm:
                self.batch_norm.append(nn.BatchNorm1d(num_heads))
            if net_dropout > 0:
                self.dropout.append(nn.Dropout(net_dropout))
            nn.init.uniform_(self.b[i].data)
        self.fc = nn.Linear(input_dim, 1)

    def _cross_layer(self, x, x_anchor, i):
        H_1 = self.w[i](x)
        if self.full_proj:
            H = H_1
        else:
            if len(self.layer_norm) > i:
                H_2 = self.layer_norm[i](H_1)
            else:
                H_2 = self.gamma[i] * H_1 + self.beta[i]
            H = restore_width(torch.cat([H_1, H_2], dim=-1), self.input_dim)
        if len(self.batch_norm) > i:
            H = self.batch_norm[i](H)
        x = x_anchor * (H + self.b[i]) + x
        if len(self.dropout) > i:
            x = self.dropout[i](x)
        return x


class ExponentialCrossNetworkRatio(_RatioCrossMixin, nn.Module):
    def __init__(self, input_dim, num_cross_layers=3, ratio=0.5, batch_norm=True,
                 layer_norm=False, net_dropout=0.1, num_heads=1):
        nn.Module.__init__(self)
        self.num_cross_layers = num_cross_layers
        self._init_ratio(input_dim, num_cross_layers, ratio, batch_norm, layer_norm,
                         net_dropout, num_heads)

    def forward(self, x):
        for i in range(self.num_cross_layers):
            x = self._cross_layer(x, x, i)      # 指数交叉：anchor 为当前 x
        return self.fc(x)


class LinearCrossNetworkRatio(_RatioCrossMixin, nn.Module):
    def __init__(self, input_dim, num_cross_layers=3, ratio=0.5, batch_norm=True,
                 layer_norm=False, net_dropout=0.1, num_heads=1):
        nn.Module.__init__(self)
        self.num_cross_layers = num_cross_layers
        self._init_ratio(input_dim, num_cross_layers, ratio, batch_norm, layer_norm,
                         net_dropout, num_heads)

    def forward(self, x):
        x_a = x
        for i in range(self.num_cross_layers):
            x = self._cross_layer(x, x_a, i)    # 线性交叉：anchor 固定为输入
        return self.fc(x)


class FCNv1LCA(FCNv1):
    """方案 A：可指定 LCA 压缩率的 FCNv1。ratio=0.5 时与原实现等价。"""

    def __init__(self, feature_map, lca_ratio=0.5, **kwargs):
        super(FCNv1LCA, self).__init__(feature_map, **kwargs)
        input_dim = feature_map.sum_emb_out_dim()
        num_heads = kwargs.get("num_heads", 1)
        self.lca_ratio = float(lca_ratio)
        self.ECN = ExponentialCrossNetworkRatio(
            input_dim=input_dim,
            num_cross_layers=kwargs.get("exp_num_layers", 3),
            ratio=self.lca_ratio,
            net_dropout=kwargs.get("net_dropout", 0.2),
            batch_norm=kwargs.get("batch_norm", True),
            layer_norm=kwargs.get("layer_norm", False),
            num_heads=num_heads)
        self.LCN = LinearCrossNetworkRatio(
            input_dim=input_dim,
            num_cross_layers=kwargs.get("lin_num_layers", 3),
            ratio=self.lca_ratio,
            net_dropout=kwargs.get("net_dropout", 0.2),
            batch_norm=kwargs.get("batch_norm", True),
            layer_norm=kwargs.get("layer_norm", False),
            num_heads=num_heads)
        self.compile(kwargs["optimizer"], kwargs["loss"], kwargs["learning_rate"])
        self.model_to_device()
