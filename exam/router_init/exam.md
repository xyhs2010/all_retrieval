# router_init

## exam0
- 如果在选 top3% 时所用的权重就是 router 权重平铺给所有神经元，而之后的步骤和普通的一样，那么结果就和 Normal 一样了；
- 以此为初始，再加一个LORA的findtune 权重，可能能学到好的结果
- 问题是，normal 的步骤中，router 带来的权重是按照 expert 整个选中来的，按神经元选中的情况下，router 权重该怎么加？

## exam1
- 在不降低性能(和normal相比)的前提下降低激活的神经元数量
