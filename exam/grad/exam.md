# grad

## exam0
- 我理解，ffn = sum(w_i * down_proj_i), 其中 w_i 是router_w, gate_w, up_w 与 x 共同作用的结果. 我们可以计算 gt logit loss 对 ffn 的梯度 grad 。一定程度我们可以认为 dot(-grad，down_proj_i / norm(down_proj_i)) 越大，down_proj_i 越值得选，这个有道理吗？
- 基于此，看一下 dot(-grad，down_proj_i / norm(down_proj_i)) 的分布，以及前 1% 重要的神经元中，有多大比例在被选中的 expert 中，多大比例不在

## exam1
- 对每层每个token，按照 dot(-grad，down_proj_i / norm(down_proj_i)) 选出最大的 1% 神经元并据此加权平均(加权平均的对象是 down_proj_i / norm(down_proj_i)，而不是原始 down_proj_i)，得到 ffn_sparse0。最小化 norm(ffn_normal - s * ffn_sparse0)，得到 ffn_sparse = s * ffn_sparse0(s为标量)。和之前的实验一样，把 diff = ffn_normal - ffn_sparse 作为学习对象（ffn_normal 不包括 shared_expert），拟合 diff=diff_weights * x + diff_bias。然后逐层替代 ffn_normal 为 ffn_sparse + diff ，看看 logits top1 表现如何。

## exam2
直接变过去确实变化太大，这么做：
- 给每个 token 的每一层增加 256 * 512 个参数 w_i，ffn_new = w_i * down_proj_i 。初始的 w_i 和 normal 的权重一样 (w_router * silu(linear(gate_proj, x) * linear(up_proj, x)))。
- loss 就是 gt logit 对应的loss。另外加两个正则，l2(ffn_new - ffn_normal) 越小越好(这里 ffn_normal 固定成常数了), l1(w_i) 越小越好。正则的权重看怎么调一下
- 这样的话，(除了 shared_expert) router 权重、gate_proj、up_proj 都不用常驻显存，down_proj 也不用存梯度，看看可以跑多少层
- 这个是 per token 的参数，不存在过拟合。可以先用 1024 个token试一试
- attn 的 state 不重新计算，用原来的

## exam3
- 对 n 个 token ，单层 exam2 训出了 n * 256 * 512 个参数 w，同时 linear(gate_proj, x), linear(up_proj, x), linear(router_w, x) 也都有 n * 256 * 512 个参数（router 那个需要扩展一下）。看能不能对后三组权重进行线性组合，使得其排序和 w 的排序尽可能保持一致（接近0的就不要排序了）。这个就两个参数（第一个可以认为权重是1）我觉得不用梯度下降，遍历搜索一下就行，或者用 nevergrad 优化也可以。不过，怎么定义 loss 需要想一想

