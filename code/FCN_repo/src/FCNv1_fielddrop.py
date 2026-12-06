# -*- coding: utf-8 -*-
"""P4：训练时字段丢弃（field dropout），用于提升上游特征缺失时的鲁棒性。

真实场景：线上特征由上游服务提供，可能整列不可用（服务故障）或单条缺失（超时）。
未做处理的模型在字段缺失时进入训练中未见过的状态，输出会明显退化。

做法：训练阶段以概率 p 对每个字段独立地整列置为 OOV（id=0），
使 OOV 嵌入被真正训练成"缺失默认值"，并让模型学会用其他字段兜底。
推理阶段不做任何改动（训练/推理行为分离）。
"""
import torch

from .FCNv1 import FCNv1


class FCNv1FieldDrop(FCNv1):
    def __init__(self, feature_map, field_drop_prob=0.0, field_drop_until_step=0, **kwargs):
        super(FCNv1FieldDrop, self).__init__(feature_map, **kwargs)
        self.field_drop_prob = float(field_drop_prob)
        # >0 表示只在前 field_drop_until_step 个训练步做丢弃，之后用干净数据微调
        self.field_drop_until_step = int(field_drop_until_step)
        self._train_step = 0
        self.model_to_device()

    def forward(self, inputs):
        X = self.get_inputs(inputs)
        if self.training and self.field_drop_prob > 0:
            self._train_step += 1
            active = (self.field_drop_until_step <= 0) or (self._train_step <= self.field_drop_until_step)
            if active:
                for k in list(X.keys()):
                    if torch.rand(1).item() < self.field_drop_prob:
                        X[k] = torch.zeros_like(X[k])
        feature_emb = self.embedding_layer(X)
        ecn_logit = self.ECN(feature_emb).mean(dim=1)
        lcn_logit = self.LCN(feature_emb).mean(dim=1)
        logit = (ecn_logit + lcn_logit) * 0.5
        return {"y_pred": self.output_activation(logit),
                "y_d": self.output_activation(ecn_logit),
                "y_s": self.output_activation(lcn_logit)}
