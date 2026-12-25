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
