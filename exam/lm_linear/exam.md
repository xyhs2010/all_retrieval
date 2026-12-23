# lm_linear

## 数据集构造
下面用 爱因斯坦下标法
忽略 rms norm 的 norm 部分
- logit_i = lm_ij * gamma_j * (h_j + shared_expert_result_j + weight_k * up_kl * x_l * down_kj)
- 原实现这里 weight_k 是 router、silu(linear(gate_proj, x)) 的函数
- 整理得到 logit_i = C_i + lm_ij * gamma_j * weight_k * up_kl * x_l * down_kj ，C_i 是常数（对每一个样本来说）
- 我希望得到 32 * (4k-1) 个样本，每个样本由这些内容组成：
  - C_i，这里的 i 并不取全体词表，而是正常推理得到的 logits 中的 top(N-1) 再加上 gt，N 比如取 128
  - base_ik = lm_ij * gamma_j * up_kl * x_l * down_kj 的结果，大小应该是 N * (256 * 512)
  - barew_k = silu(gate_kl * x_l)，大小应该是 (256 * 512)
  - 聚类结果，大小应该是 (256 * 512)
- 基于这些数据，结合 router ，应该能复现正常推理的结果。即weight_k = normed_router_k * barew_k，其中 normed_router_k 是 router 选出的 top8 归一化的结果。如果结果和正常推理对得上（得到的 logit_i 排序和正常推理排序一致），则说明数据集构成正确
