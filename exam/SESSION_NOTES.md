# Session Notes（exam / tune）

> 下一个 session 开始前先读这个文件。

## 1. 模型与数据基本事实

- 模型：`data/model/Qwen3.5-35B-A3B`（`data` 是指向 `/root/autodl-tmp/data` 的 symlink；实际文件 67GB）。
- 结构：40 层，hidden=2048，256 routed experts + 1 shared expert，`moe_intermediate_size=512`，router top-8，vocab=248320。
- attention 类型：linear_attention 与 full_attention 混合，full_attention 在 layer 3,7,11,15,19,23,27,31,35,39。
- 每个 routed expert 的参数：
  - `mlp.experts.gate_up_proj` shape `(256, 1024, 2048)`：每个 expert 前 512 行是 gate，后 512 行是 up。
  - `mlp.experts.down_proj` shape `(256, 2048, 512)`。
  - 把 256×512 个中间神经元展平为 `NK = 131072` 个“神经元/底库”：`k = expert * 512 + neuron`；base vector 是 `e=k//512`, `j=k%512`。
  - gate/up 向量是 reshape 成 `(131072, 2048)` 的对应行；down 向量是 `down_proj.permute(0,2,1).reshape(131072,2048)` 的对应行。
- router：`mlp.gate.weight` shape `(256, 2048)`，原始 logits `r = linear(router_w, x)`；正常推理取 top8 后归一化（top8 weights sum=1）。
- shared expert：独立 `shared_expert` MLP + `shared_expert_gate` sigmoid 门控，输出 `sigmoid(shared_expert_gate(x)) * shared_expert(x)`。
- 最终 RMSNorm：实现是 `output = x/rms(x) * (1 + norm.weight)`，所以 `gamma = 1 + weight`（不是裸 weight）。
  - 前面的检查结论：如果只乘 gamma 不除 rms，词表排序几乎不变（数学上只差正标量，bf16 舍入导致约 99.3% argmax 一致）；但实际 gamma mean≈2.58 / range 0.76~3.48，去掉整个 RMSNorm 会让 argmax 一致率只有 87.1%。
- 数据：
  - `data/text/tokens.npy`：`(32, 4096)` int32，32 个 wikitext 文本 chunk。
  - `data/moe_as_ivf/layers/layer_XX.npy`：每层 `(32, 4096, 2048)` fp16，内容是 **FFN 输入 x（post_attention_layernorm 输出）**，展平为 `(131072, 2048)`。
  - `data/moe_as_ivf/layers/router_topk_XX.npy`：正常推理每 token 的 router top8 expert id。
- 缓存：
  - `data/tune/cache_sample0_1024.npz`：sample0 前 1024 token 的正常 prefill 缓存；含 `tokens`, `layer_inputs` `(40,1024,2048)`（进入 decoder layer 的 hidden）、`z`（layer39 后最终 hidden）、以及 full-attention 层正常 K/V `k{l}`, `v{l}`。
  - `exam/tune/cache_sample0_1024.npz`：旧缓存，含 sample0 的 `tokens,z,h,x`（h=layer39 MLP 前残差，x=post_attention_layernorm 输出）。
  - `data/tune/cache_multi_6samples.npz`：samples 0..5、前 1024 token 的 layer39 h/x。
  - `data/tune/cache_last2_6samples.npz` / `cache_last2_24samples.npz` / `cache_last2_32samples.npz`：最后两层训练缓存（h38/x38、layer39 正常 K/V；32samples 中顺序是 train 0..19, 24..31, val 20..23，前 512 token）。
  - `data/tune/exam14/`（当前）：`x.npy` `(8192,2048)` fp32（layer39 的 8192 个随机 token x，seed0）；`gate_w.npy` `(404,2048)` fp32（在这 8192 个 x 上 `max(g·x) > 6` 的 gate 行）；`gate_idx.npy` 原始展平 neuron index；`meta.json`。阈值历史：x=8192 时 >4 有 7222，>5 有 1623，>6 有 404，>7 126，>8 62，>10 6；max 11.337。
  - `data/tune/exam1/weights/`：`layer_XX_all_W.npy` fp16 `(2048,2048)`、`layer_XX_all_b.npy` float32 `(2048,)`；40 层的旧 exam1 diff 线性映射（`_A/_B` 是两半集拟合，`_all` 全量）。
  - `data/tune/exam10/`：layer39 的 `layer_39_a.npy`（per-neuron affine 斜率）、`layer_39_b.npy`（per-neuron bias）、`layer_39_a_nobias.npy`、`layer_39_a_global.npy`。
  - `data/tune/exam11_cals.json`：40 层 exam11 selfnorm 的标定常数 `C_l`。
  - `data/tune/exam12/weights/`、`data/tune/exam13/weights/`、`data/tune/exam13_silu/weights/`：逐层新 diff 权重（命名同 exam1 `<...>_all_W.npy` / `_all_b.npy`）。

## 2. 记号 / 黑话

- `x`：FFN 的输入（post_attention_layernorm 输出，2048 维）。
- `h`：进入该层 MLP 前的残差 hidden（post-attention residual，尚未加 FFN 输出）。
- `z`：层残差加 FFN 后的 hidden；sample0 cache 中的 `z` 是 layer39 后的最终 hidden（未做最终 RMSNorm）。
- `gate_w` / `g_k`：展平后的 routed expert gate 行；`y_k(x) = linear(gate_w,x)_k = g_k·x`。
- `rw`（exam0 定义）：`p = softmax(linear(router_w,x))`，`rw = p**2`，`rw = rw / sum(rw)`（等价于 `exp(2r)/sum_e exp(2r)`，注意不是 `(sum exp(r))^2`）。
- `p2_norm`：同 `rw`；`barew`：`silu(linear(gate_w,x))`。
- 正常 FFN（routed 部分）：top8 router 专家（softmax 后 top8 再归一化）× `silu(g·x) * (up·x) * down`；shared expert 另外加。
- `topk` 默认 `SPARSE_K = round(131072 * 0.01) = 1311`。
- `ffn_sparse`（exam1/exam2）：按重要性 `p2_norm * linear(gate_w,x)` 选 top 1311 个神经元；输出权重有 silu 和 no-silu 两种口径都被测过（见 exam13 说明）。
- `diff`（exam1）：`ffn_normal - ffn_sparse`；用线性 `xW + b` 拟合，闭式岭回归 `λ_rel = 0.3 * trace(Cxx)/d`，x/diff 中心化；权重文件在 `data/tune/exam1/weights/`。
- `ffn_normal`：正常 routed FFN（原模型 top8，不含 shared）；shared 在两版里都不包含并以 `shared_expert` 单独加回。
- `gate1_w`（exam3）：形状 `(131072, 2048)` 的逐神经元线性门，用于替代 `bw * rw` / `linear(gate_w,x)`。
- `ffn_dist`（exam6）：选 topk=1311 个神经元（按 dot 距离 `t=linear(gate1_w,x)` 最大），权重用选中的 `t` 本身（原始可正可负、未归一化），输出 `Σ t_k*(up_k·x)*down_k`。
- `ffn_log`（exam10/11/12）：用 `exp(linear(log_w + 2*router_w, x))` 近似 `p2_unnorm * gate_w·x` 之类的 dense 权重；exam11 加了分段函数 `f(u)=exp(u) (u<=2)；exp(2)*(u-1) (u>2)`、self-normalize over 131072 neurons 和每层常数 `C_l`。
- `exam11` 选择：`log_w = gate_w * scale`，全局 `scale` 扫过，用户选定 `1.0`；权重为 `f(scale*y + 2*r_e)` 对全神经元 selfnorm 再乘 `C_l`；加旧 exam1 diff。
- `exam13` 选择：用 `linear(log_w + 2*router_w, x) = scale*y + 2*r_e` 选 topk=1311，权重仍是 exam2 的 `rw * ...`（nosilu / silu 两版都测过），加同一份 diff。
- `exam14`：`log_w = gate_w - s*x_mean + b0`；`x_mean` 是每个神经元在 `y=g·x` 最大的 topK=64 token 上按 `exp(g·x)`（等价 softmax）加权平均得到的 2048 维向量；`s` 拟合；`b0` 文档是所有神经元相同的量。
  - **重要：用户已确认文档里 b0 是加在 `log_w` 向量里（所以 `linear(log_w,x)` 会多 b0·x，与逐神经元 scalar bias 不同），而之前我们的 `exam14_b0.py` 把 b0 当成指数里的共享标量，不符合文档，结果不要当最终依据。**
- `exam15`：`log_w = gate_w - s*x_mean + b0`，`s = rate * ||gate_w|| / ||x_mean||`，`b0` 共享（文档向量写法），另有 131072 个逐神经元 bias `b_k` 加在 `linear(log_w + 2*router_w, x) + b_k` 上；`rate ∈ {0.1, 0.01, 0.03}`；测与 exam2 的 topk 重合率。
  - 当前实现 `exam15_layer39.py` 用 log 空间线性最小二乘拟合 `b0`（2048 维）和 `b_k`，目标 `y - s*z + b0·x + b_k ≈ log y`（mask `y>0.5`）；topk 在 sample0 1023 token 上比较，k=1311。

## 3. 固定实验约定

- **KV cache 约定**：tune 下所有替换 FFN 的实验都固定使用正常 prefill 的 attention KV cache（`FixedKV` 对 full_attention 返回正常缓存 K/V，linear_attention 按当前 hidden 正常算）；suffix last-k 实验从正常 `layer_inputs[40-k]` 开始，逐层往上跑到 layer39。
- 替换 FFN 时统一 `FFN(x) = shared_expert(x) + routed_variant(x) + optional diff_hat(x)`（exam1/2 中 shared 项两边都省略再单独加回）。
- “逐层/逐层替代”此前模式是 **从最后一层往前做 suffix**：k=1 只替换 layer39，k=2 替换 38+39，…，记录 top1 / mean rank / soft-logit。
- soft-logit：正确答案 token 的 `logit_gt - log(sum(exp(logits)))`，即 log-softmax 的 gt 项；在 1023 个预测位置（seq_len 1024 去掉最后一个位置）上取平均。
- 正常基线 top1（sample0，1023 位置，正常模型）= **0.6647**；mean rank 72.4；soft -1.5695。
- `normal_top_logits.npy` 等 lm_linear 结果中 gt 已被放到第 0 列（top(N-1)+gt，N=128）；`data/lm_linear/base.npy` 等 33GB 数据集在 `data/lm_linear/`。
- `data/lm_linear/router_w.npy` 是 `(1023,256)` 全 256 专家 softmax 概率；top8 归一化是 `p[idx]/sum(p[idx])`。

## 4. 实验简表（定义与主要实现口径）

- **exam0**：测试 `rw = softmax(router)^2 归一化`（dense_square）、dense_softmax 是否能让所有 expert 工作。结果比 shared-only 差；suffix sweep 记录在 `exam/tune/results/sweep_metrics.json`。
- **exam1**：`diff = ffn_normal - ffn_sparse`，拟合 `diff ≈ xW+b`（闭式岭回归）。`exam1_fit.py`；结果 `exam1_metrics.json`。验证相对误差 layer39≈0.576、cos≈0.797，其他层 rel≈0.7~0.9、cos≈0.4~0.5；多 token全量拟合后权重 `data/tune/exam1/weights/`。
- **exam2**：`ffn_sparse + diff_hat` 替换 `ffn_normal`，固定 KV suffix sweep。`exam2_sweep.py` → `exam2_metrics.json`。top1 k=1 0.6598、k=40 0.6373；一致性对比（256 token，全层）：sparse cos mean 0.749 / rel 0.676；sparse+diff cos 0.775 / rel 0.579；layer39 sparse cos 0.855/rel 0.701，+diff cos 0.899/rel 0.410（`exam2_consistency.py` / `exam2_consistency.json`）。
- **exam3**：学 `gate1_w` 匹配 teacher 权重 `p2_norm * linear(gate_w,x)` 的 topk；loss = uniform topk CE + hard-negative pair；init `W1 = diag(c_e)*gate_w`，`c_e=mean p2_e`；`exam3_fit_gate.py`，40 层权重 `data/tune/exam3/layer_XX_both_W.npy`。recall@k 0.270→0.515，top1_match 0.124→0.084（top1 掉，后续放弃这类指标做 loss）。
- **exam4**：用 gate1_w 替换 `bw*rw` 看 logits 的 suffix sweep（`exam4_sweep.py`）；早期 k1 top1 0.0528，很差。
- **exam5**：gt logit finetune gate1_w（+可选 diff）；`exam5_finetune.py`, `exam5_finetune_multi.py`, `exam5_last2.py`。单层 sample0 val top1 0.055→0.560（normal val≈0.695）；6 样本 val sample5 .026→.504/.512（normal .600）；last2 6样本 best .499（normal .6125）；24/32样本 val4 last2 best≈.462~.466 vs normal .528；冻结 gate1 只训 diff 更差（.403/.431）。
- **exam6**：混合 loss `(1-p)*L_topk + p*L_ffn`，`ffn_dist`=topk 按 dot t 选+按 t 加权；target=ffn_normal。变体：`--pure-ffn`（无 topk）、`--full-softmax`、`--softmax-weight`、`--target sparse`、`--target normal_minus_diff`、`--target normal_joint_diff`（可训 diff）。关键结果 layer39：
  - normal target 混合：val mse .00309、cos .720、logit top1 0.6530；+exam1diff 0.6579。
  - pure ffn normal：val mse .00248、cos .778、logit 0.6520。
  - full-softmax constant beta：val mse .00239、cos .807、logit **0.6598**（最好之一）；beta growth 2/8 会发散（因为有效神经元数掉太快/优化不稳定）。
  - softmax-weight（topk 内 softmax）：logit 0.6530（自归一化 + C）。
  - target sparse/nmd/jointdiff 都更差；jointdiff pure .6510。
  - 除最后一层外，全 40 层已训 `data/tune/exam6/layer_XX_normal_W.npy`。
- **exam7-9**：基于 exam6 的 diff 也训、纯 ffn、softmax 权重等变体；结论是正常 target 比 sparse target 好，diff 可训但容易过拟合，softmax 归一化权重加 b0 之前实现有偏差。
- **exam10**：`linear(log_w,x)≈log(linear(gate_w,x))`。`exam10_fit.py`（per-neuron `a_k*g_k + b_k` log 拟合）、`exam10_logits.py`、`exam10_logits_f.py`、`exam10_scale_sweep.py`。
  - 选择范围统计 `exam1_selected_y.py`：exam1 topk 对应的 y 全为正；整体 median .535、p95 1.43、max 13.25；y>0.5 占 54%，浅层只有 13.6%，layer39 85.3%。
  - 随机旋转实验 `exam11_rotation_test.py`：找到 layer38 neuron3849 / token45874 y=13.25，以及同 w dot=0.6 的 x1；随机旋转对 x0/x1 绝对扰动相近，大角度按 cosθ，不解决尾部。
  - 分段 f（exp≤2, linear>2）：与 gate 因子结合 + selfnorm；各种 logits 结果在 `exam10*_logits.json`，最好约 top1 0.6569（带旧 diff），不如 exam6 0.6598。
- **exam11**：`log_w=gate_w*scale` 全局 scale 扫过，取 1.0；权重 `f(scale*y + 2r)` 自归一化*C_l + 旧 diff；suffix sweep 结果在 `exam11_metrics.json`（k1 .6549，k10 .5816，均值退化快；已停止）。
- **exam12**：在 exam11 基础上重算 diff（`exam12_diff.py`: diff = ffn_normal - C_l*ffn_log，线性拟合 xW+b；`exam12_all_diffs.py`）。layer39 新 diff top1 .6520 vs 旧 diff .6549，基本没改善；反向逐层计算+评估中止于 k~7/13。
- **exam13**：选择用 `scale*y + 2*r_e` 选 topk，权重仍 exam2 的 `rw*linear(gate_w,x)`（nosilu / silu 两个变体），加 diff。`exam13_consistency.py`、`exam13_diff.py`、`exam13_sweep.py`。
  - 一致性：nosilu 权重 cos mean .784 / rel 1.131（+diff .788/1.154）；silu 权重 cos .850 / rel .585（+diff .817/rel .526）；layer39 silu+旧diff cos .9005/rel .4075。
  - 新 diff：nosilu layer39 cos .845→.900、rel .681→.438（与旧 diff 几乎一样）；全层反序逐层新 diff sweep：nosilu k1 top1 .6569、k2 .6500、k3 .6530、k5 .6393、k10 .6100、k30 .5494（保存至 k30/31）；silu k1 .6540、k2 .6491、k3 .6452、k5 .6334、k10 .6139、k30 .5445、k31 .5357（保存至 k31）。
- **exam14**：`x_mean` topK=64 max(g·x) token 的 softmax(g·x) 加权平均；`log_w = g - s*x_mean + b0`。测试脚本：`exam14_test.py`（log-space 拟合 s，对比 affine/no-bias；修正版加 b0 的实现有待按文档重做）、`exam14_direct.py`/`exam14_direct_bins.py`（直接 loss `(y-exp(log_w·x))²` 网格拟合 s）、`exam14_b0.py`（共享标量 b0 迭代，后确认不符合文档 b0 定义）、`exam14_b0_weighted.py`（y 加权，得 s 分布很小：L0 ~2.5e-4, L20 ~3e-4, L39 ~7e-4）、`exam14_pred_weight.py`（用 exp(linear(log_w,x)) 做样本权重会退化解：s 撞上界、loss→0）。
  - 之前结果（标量 b0 实现）：rel_med L0 .053、L20 .060、L39 .133；大 y 分桶 L39 y∈[3,5] rel .783、93.5% 偏大；y 加权后 L39 rel .124、[3,5] rel .587/82.6% 偏大。
- **exam15**：定义见上；`exam15_layer39.py` 已跑 layer39 全 K 的 log-space 拟合 b0/bk + sample0 topk 重叠（k=1311，exam2 vs exam15）：
  - rate 0.1: mean overlap .7215, median .7307, top1 .3930
  - rate 0.01: .7684 / .7773 / .4575（最好）
  - rate 0.03: .7601 / .7689 / .4457
  - 随机基线 .01；b0 范数 ~0.0065~0.0535，bk 范数 ~310~361（median ~ -0.86~-1.01）。
  - 之前 exam2 vs exam11 layer39 topk 重合率：mean .778, median .784, top1 .488。

## 5. 曾经踩过的坑 / 用户明确纠正的点

- **不要用推测性解释**（例如“单个标量不足以描述非线性”之类），用户只要实测结果和数据；分析要基于测量。
- **文档写法必须严格遵守**，不要擅自换等价物：exam14/15 的 `b0` 是加在 `log_w` 向量里的（`linear(log_w,x)` 含 `b0·x`），不是指数里的共享标量；有疑问先确认再跑。
- 用户区分 `bw`（barew，silu(gate·x)）与 `linear(gate_w,x)`；exam13 权重带不带 silu 是不同实验，之前都测了。
- 模型正常 FFN 权重是 `top8 router 归一化 * silu(g·x) * (up·x) * down`；exam1 的 importance 用 `p2_norm * linear(gate_w,x)` 为选 topk 忽略 silu，但实际输出权重有 silu 版本，不要混淆。
- 共享随机正交旋转不会改变 gate 向量之间的夹角/距离，也不能有选择地拉开近的保留远的；已用 layer38 neuron3849 的 13.25 与 0.6 案例实测。
- 使用 full-softmax 时 β 后期放大如果过猛会拟合崩溃（β=7.5 有效神经元只有 ~2 个，不是 1%）；1% 有效神经元约需 β~2.3。
- b0 用指数里的 scalar 是所有神经元共享、会被约掉/不等价于向量 b0，已确认错误。
- 分层任务杀进程时注意：`pkill -f`/`pgrep -f` 模式会匹配到自己的 Bash 命令，用 `TaskStop` 或锚定 `^\.venv/bin/python ...`。
- 后台长时间任务可能被 kill（exit 137/143），要用已保存的 metrics/ranks 继续（脚本一般都按 sample/k 增量保存，`--k-start`/`--diff-dir` 支持续跑）。

## 6. 主要文件

- `exam/tune/exam.md`：实验定义（exam0..15）的唯一来源；用户会直接更新它。
- `exam/tune/` 脚本：
  - 基础/缓存：`prepare_cache.py`, `bench_k1.py`, `run_sweep.py`
  - exam1：`exam1_fit.py`, `exam1_selected_y.py`
  - exam2：`exam2_sweep.py`, `eval_exam2.py`, `exam2_consistency.py`
  - exam3：`exam3_fit_gate.py`
  - exam4：`exam4_sweep.py`
  - exam5：`exam5_finetune.py`, `exam5_finetune_multi.py`, `exam5_last2.py`
  - exam6：`exam6_fit_gate.py`, `exam6_sweep.py`
  - exam10–13：`exam10_fit.py`, `exam10_logits.py`, `exam10_logits_f.py`, `exam10_scale_sweep.py`, `exam11_sweep.py`, `exam12_diff.py`, `exam12_all_diffs.py`, `exam13_consistency.py`, `exam13_diff.py`, `exam13_sweep.py`
  - exam14–15：`exam14_prepare.py`, `exam14_*`, `exam15_layer39.py`
- 结果：`exam/tune/results/*.json`, `*.npz`（各实验 metrics/ranks/soft）；`exam/tune/results/` 下还有 exam12/13 等的 sweep metrics，命名带后缀。
- `exam/ivf_inference/`：早期 IVF 聚类推理（`cluster.py`, `run.py`, `check_rmsnorm.py`）；`data/lm_linear/` 是 33GB lm_linear 数据集。
- `exam/plan.md`：总实验列表。

## 7. 协作偏好（来自 CLAUDE.md / 会话）

- 代码量严控，结构简单、解耦；不要为兼容加分支/参数；先讨论方案确认再实现；重构改动尽量小。
- Python 用 `.venv`（`uv venv --system-site-packages` 创建，系统装 GPU 大库；不用 uv sync/lock）。
- 长实验要估算时间、挂监控；每轮只汇报实测结果，不写猜测性长分析。
- 目前没有正在运行的后台任务（截至本笔记写入时）；下个 session 先读 `exam/tune/exam.md`（用户可能已更新 exam16+）和本文件。
