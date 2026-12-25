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
- 用 logits 对最后一层的 gate1_proj 和 diff_weights 进行 finetune 吧。如果 finetune 后 top1 不如 normal，finetune 后两层，直到 top1 超过 normal（当然也可能一直超不过）
