# -*- coding: utf-8 -*-
"""跨模型族验证用的两个标准 CTR 基线（DeepFM / DCNv2）。

实现于 fuxictr 的 BaseModel 之上，与 FCNv1 共享特征嵌入与输出激活，
便于在同一套数据与评估流程下比较校准行为。
"""
import torch
from torch import nn
from fuxictr.pytorch.models import BaseModel
from fuxictr.pytorch.layers import FeatureEmbedding
from fuxictr.pytorch.layers.blocks.mlp_block import MLP_Block


class DeepFM(BaseModel):
    def __init__(self,
                 feature_map,
                 model_id="DeepFM",
                 gpu=-1,
                 learning_rate=1e-3,
                 embedding_dim=16,
                 hidden_units=[64, 64, 64],
                 net_dropout=0,
                 batch_norm=False,
                 embedding_regularizer=None,
                 net_regularizer=None,
                 **kwargs):
        super(DeepFM, self).__init__(feature_map,
                                     model_id=model_id,
                                     gpu=gpu,
                                     embedding_regularizer=embedding_regularizer,
                                     net_regularizer=net_regularizer,
                                     **kwargs)
        self.embedding_layer = FeatureEmbedding(feature_map, embedding_dim)
        input_dim = feature_map.sum_emb_out_dim()
        self.dnn = MLP_Block(input_dim=input_dim,
                             output_dim=1,
                             hidden_units=hidden_units,
                             hidden_activations="relu",
                             output_activation=None,
                             dropout_rates=net_dropout,
                             batch_norm=batch_norm)
        self.compile(kwargs["optimizer"], kwargs["loss"], learning_rate)
        self.reset_parameters()
        self.model_to_device()

    def forward(self, inputs):
        X = self.get_inputs(inputs)
        feature_emb = self.embedding_layer(X)                 # B x F x D
        s = feature_emb.sum(dim=1)                            # B x D
        fm = 0.5 * ((s ** 2) - (feature_emb ** 2).sum(dim=1)).sum(dim=1, keepdim=True)
        dnn = self.dnn(feature_emb.flatten(start_dim=1))
        y_pred = self.output_activation(fm + dnn)
        return {"y_pred": y_pred}


class CrossNetV2(nn.Module):
    """DCNv2 的 cross 层：x = x0 * (x·w + b) + x"""

    def __init__(self, input_dim, num_layers=3):
        super(CrossNetV2, self).__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.randn(input_dim)) for _ in range(num_layers)])
        self.biases = nn.ParameterList([nn.Parameter(torch.zeros(input_dim)) for _ in range(num_layers)])

    def forward(self, x0):
        x = x0
        for w, b in zip(self.weights, self.biases):
            x = x0 * (torch.matmul(x, w.unsqueeze(-1)) + b) + x
        return x


class DCNv2(BaseModel):
    def __init__(self,
                 feature_map,
                 model_id="DCNv2",
                 gpu=-1,
                 learning_rate=1e-3,
                 embedding_dim=16,
                 num_layers=3,
                 hidden_units=[64, 64, 64],
                 net_dropout=0,
                 batch_norm=False,
                 embedding_regularizer=None,
                 net_regularizer=None,
                 **kwargs):
        super(DCNv2, self).__init__(feature_map,
                                    model_id=model_id,
                                    gpu=gpu,
                                    embedding_regularizer=embedding_regularizer,
                                    net_regularizer=net_regularizer,
                                    **kwargs)
        self.embedding_layer = FeatureEmbedding(feature_map, embedding_dim)
        input_dim = feature_map.sum_emb_out_dim()
        self.cross_net = CrossNetV2(input_dim, num_layers=num_layers)
        self.dnn = MLP_Block(input_dim=input_dim,
                             output_dim=1,
                             hidden_units=hidden_units,
                             hidden_activations="relu",
                             output_activation=None,
                             dropout_rates=net_dropout,
                             batch_norm=batch_norm)
        self.compile(kwargs["optimizer"], kwargs["loss"], learning_rate)
        self.reset_parameters()
        self.model_to_device()

    def forward(self, inputs):
        X = self.get_inputs(inputs)
        feature_emb = self.embedding_layer(X).flatten(start_dim=1)
        cross = self.cross_net(feature_emb)
        dnn = self.dnn(feature_emb)
        y_pred = self.output_activation(cross.sum(dim=1, keepdim=True) + dnn)
        return {"y_pred": y_pred}
