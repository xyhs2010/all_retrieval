# 实验计划

- 单层权重，专家模型和 ivf 的相似度（moe_as_ivf）
- 单层权重，稀疏化的损失（one_layer_sparse_loss）
- 用 IVF 代替 MOE，用簇中心代替 router （ivf_inference）
- 最后一层 ffn + lm_head 的线性变换实验（lm_linear）
- 将 lm_linear 的实验结果推广试试（tune）
- 用 softmax 直接finetune gate_w ，并祈祷自动学出稀疏性（softmax）
