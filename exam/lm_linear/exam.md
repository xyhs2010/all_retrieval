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

### hint：如果光靠距离不够，能不能在底库的基础上加上 router 的部分？
- 选 router 也是距离，定位底库也是距离（都非负），最后两个距离相乘。
- 可以这样：用很多 x 得到的距离来训练。最后一层可以考虑用正确 logit 来训练
- 如果发现 router 距离比较小的最好忽略，则可以 max(w_router - c, 0) 这样，或者更激进的 softmax
- 在此之前，先要搞定一件事情。不考虑 ivf，用上所有 expert 需要比只用少数 expert 效果好，否则没有意义

## 手动实验
- 发现最后一层，silu 中比较小的部分(包括负的部分)权重有意义！
- 需要看一下这部分意义是怎么来的，能不能稀疏化。不能稀疏化就麻烦了！

### 结果
可以稀疏化！

## exam2
为什么 sparse_bw_exam2 比 sparse_bw_exam 差？

### 尝试1: rw = rw ** 2 奏效

## exam3
按照 sparse_bw_exam2 的方法，得到新 ffn ，从 39 层开始逐层替代原来的 ffn，看看 logits top1 表现如何
