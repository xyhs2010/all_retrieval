# one_layer_sparse_loss

## 初始
- 复用 moe_as_ivf 的数据集
- 尝试激活所有 257 个专家，得到参考结果 gt (按 router 权重加权得到)
- 对 257 * 512 个底库向量，按 silu(linear(gate, x)) * linear(up,x) 计算距离，对距离进行统计（比如 histogram 计算）
- 对所有底库向量进行加权平均（加归一化），把结果 y_all 与gt对比，看看绝对误差和相对误差
  - 具体来说，把 257 个 gate_proj 聚合在一起，形成 (4096, 257 * 512) 的权重 gate_w_all，同样得到 up_w_all, down_w_all
  - 计算 silu(linear(gate, x)) * linear(up,x) 得到 257 * 512 个距离 dist
  - linear(dist, down_w_all) 得到结果 y
  - y_all = y * norm(gt) / norm(y)
- 按距离选 topk 底库向量，进行加权平均，把结果 y_k 和 y_all 对比，看误差怎么随着 k 变化。k 取（256/512/1024/2048）
  - index = arg_topk(abs(dist), k)
  - linear(dist[index], down_w_all[index]) 得到结果 y
  - y_k = y * norm(gt) / norm(y)

### 结果
