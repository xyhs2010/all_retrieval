# moe_as_ivf

1. 选择 32 个测试文本样本，放在 data/text 下，每个样本长度 4k
2. 进行 prefill，得到 40 个 32 * 4k 的数据集（每一层一个数据集），数据集中每一个样本是 2048 维的向量（进入 ffn 前）
3. 每个数据集提取 257 个 （gate_proj、up_proj、down_proj 三个（2048, 512）矩阵），以及选择专家的 Router gate 权重
4. 把数据集看成 1 个固定簇 + IVF 中的 256 个簇。那么 gate_proj、up_proj 实际上代表簇中 512 个向量。只不过这里的距离计算有一点特别，不是简单的欧式距离，而是 silu(linear(gate, x)) * linear(up,x)
5. 得到(模长归一化后的)簇中心. mean_gate = mean(gate_proj) * mean(norm(gate_proj)) / norm(mean(gate_proj))，mean_up 也是一样
6. 对每一个数据集的每个样本，计算通过 Router 得到的 8 个簇和通过最近邻簇中心（选择近邻时不考虑固定簇，用silu(linear(mean_gate, x)) * linear(mean_up,x)距离，不要用欧式距离）选出的8个簇的重合度。
