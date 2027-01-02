# 实验计划

- 单层权重，专家模型和 ivf 的相似度（moe_as_ivf）
- 单层权重，稀疏化的损失（one_layer_sparse_loss）
- 用 IVF 代替 MOE，用簇中心代替 router （ivf_inference）
- 最后一层 ffn + lm_head 的线性变换实验（lm_linear）
- 将 lm_linear 的实验结果推广试试（tune）
- 用 softmax 直接finetune gate_w ，并祈祷自动学出稀疏性（softmax）
- 用 grad 来判断哪些神经元值得被激活，由此来寻找更合适的权重匹配策略 (grad)
- log 距离的优化(fitlog)
- 对长尾权重的拟合(tail)
- 初始权重只有router(router_init)
