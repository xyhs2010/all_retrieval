# tune

这些实验为了方便并行化， kv cache 都用正常推理得到的 kv cache（也在早期实验中避免多次迭代误差放大）

## exam0
- 通过 rw = softmax(linear(router_w, x), rw = rw ** 2, rw = rw / sum(rw) 这样的处理，能让所有 expert 同时工作吗？

### 结果
比只用 shared_expert 还差

## exam1
- 对每一层，得到 diff = ffn_normal - ffn_sparse，其中 ffn_sparse 是只选择 512 * 256 权重中 topk 重要的权重，重要性是通过 rw * linear(gate_w, x), rw 按 exam0 的定义，不用做 silu 因为取 topk ，silu 和不做是一样的。k 取 256 * 512 * 0.01。
- 用 x 去拟合 diff

## exam2
- 用 ffn_sparse + diff 代替 ffn_normal，看最后 logit 表现

## exam3
- 现在的权重是 （softmax(linear(router_w, x)) ** 2） * linear(gate_w, x) , 看能不能学出 gate1_w，使得 topk(linear(gate1_w, x)) 与 topk(weights) 差别尽量小

## exam4
- 用 linear(gate1_w, x) 代替原来的 bw * rw，看最后 logit 表现

## exam5
- 在 exam4 基础上，用 gt logit  finetune 一下看看能不能更好

## exam6
- 在 exam3 基础上，加上 ffn_norm - ffn_dist 做loss，ffn_dist 是按 dot 距离选出 topk 且按 dot 距离加权计算的 ffn。前期 topk loss 权重大，后期 ffn diff loss 权重

## exam7
- 在 exam3 基础上，加上 ffn_norm - diff - ffn_dist 做loss，ffn_dist 是按 dot 距离选出 topk 且按 dot 距离加权计算的 ffn。前期 topk loss 权重大，后期 ffn diff loss 权重，diff 的权重也可训

## exam8
- 在 exam7 基础上，不加 topk loss

## exam9
- 在 exam8 基础上，加权平均时不用距离，而是距离乘一个系数后的 softmax

## exam10
- 我希望 linear(log_w, x) 可以拟合 log(linear(gate_w, x)) (可以差一个 bias), 这样，exp(linear(log_w + 2 * router_w, x)) 就可以和 （exp(linear(router_w, x)) ** 2） * linear(gate_w, x) 对齐了
- linear(log_w, x) 不需要在所有值域都拟合 log(linear(gate_w, x)) ，只需要在 linear(gate_w, x) > 0.5 的范围能对上就差不多了。再加上 linear(gate_w, x) 本身有上限，所以区间应该不至于太大
- 我的感觉，可以先让 log_w = gate_w * scale + randn(2048) * scale1 试一试，也许在那个范围 log 函数比较接近线性。randn(2048) * scale1 是一个随机扰动，其大小用来调整截距
- 具体做法，选择比较多的x，对每一个 gate_w，找到 exp(linear(router_w, x)) ** 2） * linear(gate_w, x) 相对大的那些 x，选出来，用最小二乘找到合适的 scale 和 scale1 （或者先试更简单的，用 linear(gate_w, x) 比较大和比较小的两个 x 标定 scale 和 scale1 即可）。
- 这么做和之前的 ffn_sparse 差一个归一化项（sum(exp(linear(router_w, x)) ** 2)）, 我觉得可以考虑用 exp(linear(log_w + 2 * router_w, x)) 做归一化再乘一个常数，常数大小使得新 ffn_log 和 旧 ffn 量级保持一致

## exam11
- 让 log_w 固定等于 gate_w * scale。计算权重时，当 linear(log_w, x) 小于 2 时用 exp，大于2 时用线性。加上diff

## exam12
- exam11 基础上，重算 diff（按 exam1 方法）

## exam13
- 让 log_w 固定等于 gate_w * scale，用 linear(log_w + 2 * router_w, x) 来选 topk，但权重还是exam2的rw * linear(gate_w, x)，加同样的 diff

## exam14
- 尝试一下这样：对某一个神经元的 gate_w, 找到离它最近的那些 x，按照 exp(linear(gate_w, x)) 加权平均得到 x_mean ，试一下 log_w = gate_w - s * x_mean + b0，选择合适的 s 使得 exp(linear(log_w, x)) 和 linear(gate_w, x) 匹配的比较好。b0 对所有神经元为定值。先测试一些神经元找一找规律，再并行化计算 log_w

## exam15
- log_w = gate_w - s * x_mean，s = rate * norm(gate_w) / norm(x_mean)。同时计算加权平均的权重时加入逐神经元的 bias，加在 linear(log_w + 2 * router_w, x) 上。rate 可以取 0.1, 0.01, 0.03，测试一下 topk 重合率
