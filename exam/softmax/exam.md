# softmax

## exam0
- 用 gate_proj 做初始化，用 coef = softmax(linear(gate1_proj, x) * scale) * scale1 * linear(up_proj, x) 作为加权的权重，ffn_sm = coef * linear(down_proj, x)，用 ffn_sm 拟合 ffn_normal。gate1_proj 、scale 和 scale1 是可学习参数。
- 拿一层权重和 4096 token 训练，试一试。

## exam1
- 把 mean(exp(linear(router_w, x_list)) 给乘到对应的 gate_proj 上作为初始化

## exam2
- 在 exam0 的基础上，只取 linear(gate1_proj, x) 的 topk 进行 softmax 计算，最终结果记为 ffn_sm_sparse，k = 256 * 512 * 0.01 ,看看有多大影响。
- 计算 diff = ffn_normal - ffn_sm_sparse, 用 x 去最小二乘拟合 diff，得到 diff_weights，然后用 ffn_sm_combine = ffn_sm_sparse + linear(diff_weights, (x,1)) 对比 ffn_normal 看看

## exam3
- 在所有层替换的前提下，用 logits 对最后一层的 gate1_proj 和 diff_weights 进行 finetune 吧。如果 finetune 后 top1 不如 normal，finetune 后两层，直到 top1 超过 normal（当然也可能一直超不过）
- 我是希望连gate1_proj都训。为了解决欠定，我在想是不是对每个神经元的gate1_w 给一个初始为1的放缩参数，这样拟合参数量就是 256 * 512

## exam4
- 针对过拟合严重的情况，对 exam2 进行改造：gate1_proj = gate_proj * scale，scale维度是 256 * 512 维，初始化全为 exam0 里的 scale。coef = softmax(linear(gate1_proj, x)) * scale1 * linear(up_proj, x)。训练时，只有 scale 和 scale1 是可学习参数。然后 diff_weights 也是最小二乘得到的。
- 在 3584 train set 上逐层训练，并报告逐层替代时 train set 和 valid set 上的 top1 表现

## exam5
- 如果不选 topk，用全部 gate1_proj 来算 logit top1，不加 diff，结果怎么样？加diff 结果又如何？
- finetune, 参数有 scale, scale1, diff_weights

### 结果
- finetune 基本上是在训 diff_weights，scale 训练收益很小

## exam6
- 用 exam4 的方法训练得到 scale 和 scale1，用 linear(scale * gate_proj, x) 选出 topk，然后对这 topk 进行 coef = softmax(linear(router_w, x) * 2) * linear(gate_proj, x) * linear(up_proj, x) 的加权，得到 ffn_sm6 = coef * linear(down_proj, x)。在此基础上得到 diff_weights。
- 逐层替代，看看结果是否比 exam4 好

## exam7
- 在 exam6 的基础上，finetune diff_weights（scale 保持不变）。逐层 finetune，直到和 normal 差不多

## exam8
- 统计一下，对 normal 中被选中的 router 对应的 gate_proj，其 silu(linear(gate_proj, x)) 结果大于 0 / 0.5 / 0.8 的比例有多大，不同 router 之间差别大吗？同一 router 不同 x 之间差别大吗
- 对于 y = silu(linear(gate_proj, x)), np.mean(y[y < thresh]) 是多少？ thresh 分别等于 0 / 0.5 / 0.8 。这个结果不同 router 之间差别大吗？同一 router 不同 x 之间差别大吗
