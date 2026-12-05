# -*- coding: utf-8 -*-
"""FCN 改进实验（第二批）：在融合 logit 上增设显式交互项。

动机：
  ECN 通过指数交叉建模高阶乘性交互，LCN 建模加性交叉；
  二者都在"交叉网络"的空间里做。补充两类经典显式项可检验
  是否仍有未被覆盖的信号：
    - FM 二阶项（无新增参数，复用同一嵌入）
    - Wide 线性项（对拼接嵌入做一层线性映射）
假设：
  H4 若 ECN/LCN 已覆盖低阶交互，FM 项无增益；
  H5 Wide 项提供直通路径，可能改善收敛与最终指标。
"""
import torch
from torch import nn

from .FCNv1_fusion import FCNv1Fusion


class FCNv1Enh(FCNv1Fusion):
    def __init__(self,
                 feature_map,
                 fm=False,
                 wide=False,
                 **kwargs):
        super(FCNv1Enh, self).__init__(feature_map, fusion="avg", **kwargs)
        self.use_fm = bool(fm)
        self.use_wide = bool(wide)
        input_dim = feature_map.sum_emb_out_dim()
        num_heads = kwargs.get("num_heads", 1)
        flat_dim = input_dim * num_heads
        if self.use_wide:
            self.wide = nn.Linear(flat_dim, 1)
            nn.init.zeros_(self.wide.weight)
            nn.init.zeros_(self.wide.bias)
        self.compile(kwargs["optimizer"], kwargs["loss"], kwargs["learning_rate"])
        self.model_to_device()

    def forward(self, inputs):
        X = self.get_inputs(inputs)
        feature_emb = self.embedding_layer(X)          # B × H × (FD/H)
        ecn_logit = self.ECN(feature_emb).mean(dim=1)
        lcn_logit = self.LCN(feature_emb).mean(dim=1)
        logit = (ecn_logit + lcn_logit) * 0.5

        if self.use_wide or self.use_fm:
            emb = feature_emb.flatten(start_dim=1)      # B × FD
        if self.use_wide:
            logit = logit + self.wide(emb)
        if self.use_fm:
            # FM 二阶：0.5 * [(Σf e_f)² - Σf e_f²] 求和
            b = emb.size(0)
            d = emb.size(1)
            s = emb.view(b, d)
            sq_sum = s.sum(dim=1) ** 2
            sum_sq = (s ** 2).sum(dim=1)
            fm_term = (0.5 * (sq_sum - sum_sq)).unsqueeze(-1)
            logit = logit + fm_term
        return {"y_pred": self.output_activation(logit),
                "y_d": self.output_activation(ecn_logit),
                "y_s": self.output_activation(lcn_logit)}
