# log

## exam0
- 对某一层，准备一些 x （多一点，比如 32 * 1024 tokens, 甚至更多），找几个神经元，试着学一组参数gate_proj1 和 bias ，使得 log(linear(gate_proj, x)) 尽可能好的被 linear(gate_proj1, x) + bias 拟合。
- 这个拟合对于不同的 x 的看重程度是不一样的，重要性和 linear(gate_proj, x) 成正比。然后只考虑那些 linear(gate_proj, x) > 0.7 的就好
- 这个拟合的学习，神经元之间是相互独立的。所以，可以先不 batch 起来学习，而是一个一个的试，比如试10个神经元

## exam1
- 用 exp(linear(gate_proj1, x) + bias) 可以近似 linear(gate_proj, x). 因此, 选出 top1% 的 w = linear(gate_proj1 + 2 * router_weight, x) + bias , 用 exp(w) * linear(up_proj, x) 对 down_proj 加权, 得到 ffn_sparse .用 ffn_sparse 代替 ffn_normal ,看看 gt logits top1 表现如何
- exp(linear(router_weight,x) * 2) 本来需要归一化这里没有归一化,所以只能找一个经验值.我是这么想的,找一个固定值 scale, 使得 ffn_normal - ffn_sparse 的模长对所有 x 平均最小
- 计算 diff = ffn_normal - ffn_sparse, 用 x 去最小二乘拟合 diff，得到 diff_weights/diff_bias，然后用 ffn_combine = ffn_sparse + linear(diff_weights, (x,1)) 替换 ffn_normal 看看

## exam2
- 不加 diff , 改 w = linear(s_gate * gate_proj1 + s_router * router_weight, x) + bias . 这里 s_gate 和 s_router 都是 256 * 512 维度, 然后 s_gate/ s_router/ bias/ scale 可训, s_gate 初始全为1, s_router 初始全为2
- finetune. 因为要梯度下降,所以数据量大一点,比如 32 个sample 来训

## exam3
- 在 exam2 的配置下,给每个 expert 加两个参数, up_c 和 down_c ,维度都是 2048 维. 推理时,计算 激活的expert 的router 权重 w_r , 然后 sum (w_r * dot(up_c, x) * down_c) ,加到 ffn sparse 上. 一开始用 ffn_normal - ffn_sparse 给 up_c 和 down_c 初始化, 后续参与到 finetune
### 结果
- 没比 exam2 好

## exam4
- 逐层增加替换,并finetune. 先是替换 39 层, finetune .在此基础上替换 38 层.此时有两种处理
  - 放开 38, 39 层一起训
  - 先固定 39, 训 38. 等38 有收敛趋势,再放开38, 39 一起训
- 逐渐逐层替换, 但发现 top1 掉的太厉害就停下来

## exam5
- 开放 router 权重进行训练

## exam6
- 用 LoRA/低秩 增量进行训练 

## exam7
- 不用exp(w) * linear(up_proj, x)加权,用 softmax(w) * linear(up_proj, x) .不过这样 scale 需要重新初始化. 用这种配置进行 exam5 + exam6 的实验.
- 筛选比例不限定在 1%, 逐层在 3%~6% 之间搜索
