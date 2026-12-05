# -*- coding: utf-8 -*-
"""FCN 改进实验：ECN/LCN 融合方式的对照。

原实现：logit = (ecn_logit + lcn_logit) * 0.5  （固定等权）
问题动机：两个分支分别建模乘性（指数交叉）与加性（线性交叉）交互，
         固定等权隐含"两者在每个样本上同样可靠"的强假设。
假设：
  H1 可学习凸权重（1 参数）可匹配或略优固定等权；
  H2 样本级门控（输入相关）可在分支可靠度随样本变化时带来提升；
  H3 线性融合（3 参数）与凸权重差别不大，但更灵活。

所有变体保持 Tri-BCE 的 add_loss 接口不变（仍输出 y_pred / y_d / y_s）。
"""
import torch
from torch import nn

from .FCNv1 import FCNv1


class FCNv1Fusion(FCNv1):
    def __init__(self,
                 feature_map,
                 fusion="avg",
                 gate_hidden=64,
                 **kwargs):
        super(FCNv1Fusion, self).__init__(feature_map, **kwargs)
        self.fusion = fusion
        input_dim = feature_map.sum_emb_out_dim()
        num_heads = kwargs.get("num_heads", 1)
        flat_dim = input_dim * num_heads

        if fusion == "scalar":
            # 凸组合：alpha=0 时退化为原模型的等权（sigmoid(0)=0.5）
            self.alpha = nn.Parameter(torch.zeros(1))
        elif fusion == "linear":
            # 仿射融合：a*ecn + b*lcn + c，初始化为等权
            self.fuse_w = nn.Parameter(torch.tensor([0.5, 0.5]))
            self.fuse_b = nn.Parameter(torch.zeros(1))
        elif fusion == "gate":
            # 样本级门控：由特征嵌入决定分支权重
            self.gate = nn.Sequential(
                nn.Linear(flat_dim, gate_hidden),
                nn.ReLU(),
                nn.Linear(gate_hidden, 1))
            nn.init.zeros_(self.gate[-1].weight)
            nn.init.zeros_(self.gate[-1].bias)
        elif fusion == "avg":
            pass
        else:
            raise ValueError("unknown fusion: %s" % fusion)
        # 关键：父类 __init__ 中已调用过 compile()，此时新增的融合参数尚未存在，
        # 因此不会被优化器收集；此处重新 compile 以把融合参数纳入优化。
        self.compile(kwargs["optimizer"], kwargs["loss"], kwargs["learning_rate"])
        self.model_to_device()

    def _fuse(self, ecn_logit, lcn_logit, feature_emb):
        if self.fusion == "avg":
            return (ecn_logit + lcn_logit) * 0.5
        if self.fusion == "scalar":
            a = torch.sigmoid(self.alpha)
            return (1 - a) * ecn_logit + a * lcn_logit
        if self.fusion == "linear":
            return self.fuse_w[0] * ecn_logit + self.fuse_w[1] * lcn_logit + self.fuse_b
        if self.fusion == "gate":
            h = feature_emb.flatten(start_dim=1)
            g = torch.sigmoid(self.gate(h))
            return (1 - g) * ecn_logit + g * lcn_logit
        raise ValueError(self.fusion)

    def forward(self, inputs):
        X = self.get_inputs(inputs)
        feature_emb = self.embedding_layer(X)
        ecn_logit = self.ECN(feature_emb).mean(dim=1)
        lcn_logit = self.LCN(feature_emb).mean(dim=1)
        logit = self._fuse(ecn_logit, lcn_logit, feature_emb)
        return {"y_pred": self.output_activation(logit),
                "y_d": self.output_activation(ecn_logit),
                "y_s": self.output_activation(lcn_logit)}
