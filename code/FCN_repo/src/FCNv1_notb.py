"""FCNv1 的消融变体：去掉 Tri-BCE 辅助损失，只用融合输出的 BCE。

用于回答局限 3：论文的辅助损失是否是概率失准的来源。
结构与 FCNv1 完全相同，只改损失。
"""
from .FCNv1 import FCNv1


class FCNv1NoTB(FCNv1):
    def add_loss(self, inputs):
        return_dict = self.forward(inputs)
        y_true = self.get_labels(inputs)
        return self.loss_fn(return_dict["y_pred"], y_true, reduction='mean')
