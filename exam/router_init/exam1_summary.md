# exam1 总结（交接文档）

> 面向新 session 的交接。按时间顺序的完整流水账在 `exam1_plan.md`（187 行），
> 本文只留结论、代码接口和下一步。所有数字以日志/JSON 为准
> （期间出现过 2 次 task-notification 数字与日志不符，勿信通知）。

## 1. 问题与约束

在 `Qwen3.5-35B-A3B`（MoE，256 expert × 512 神经元 = 131072/层，router top-8 = 4096）上，
**在不降低 benchmark 表现的前提下，尽量减少每 token 激活的神经元数**。

用户给的硬约束：**选中神经元所依据的打分必须是 x 的线性变换**（这样推理时可用 ANN / MIPS 加速）。
值的计算可以精确（`silu(g_i·x)·(u_i·x)·d_i`），权重用 B：`p_e/Σ_top8 p`。

判据（dev 判，test 确认）：dev 均分 ≥ normal − 0.5pt；LAMBADA NLL ≤ normal + 0.01；val CE ≤ normal。
用户明确要求：**以 benchmark 为准，KL/CE 只作诊断**；不是蒸馏问题，normal 是起点而非上限。

## 2. 最终方案（union3 + 阈值 + per-expert LoRA + KD）

```
候选召回：在 router top-8 expert 内，三路 MIPS 各取 K 个候选（共 3K）
          route 1: argmax  g_i·x        （gate 内积）
          route 2: argmax  u_i·x        （up 内积）
          route 3: argmax −u_i·x        （up 内积的负向）
重排：    对候选精确算 |w_e · silu(g_i·x) · (u_i·x)| · ‖d_i‖
截断：    每层一个阈值（token 自适应个数），保留分数超阈值者
值：      out = Σ_{i∈S} w_e · silu(g_i·x) · (u_i·x) · d_i + shared_expert(x)
可训练：  per-expert LoRA r=8（gate/up/down，可合并回原权重）+ 逐神经元 θ/scale + router
损失：    CE + 3.0 · KL(normal ‖ student)，normal teacher 在线算（同一份权重）
```

三路都是标准 MIPS，**满足线性约束**。重排用的内积在检索时已经得到，不需额外计算。
最终只对保留下来的神经元读 `down_proj` 行。

**注意计算口径**：3K 个候选需要知道 g·x 和 u·x。ANN 检索时这些内积顺带得到；
若精确计算则要读候选的 gate/up 行。论文里必须说清按哪种口径计节省。

## 3. 关键结论

### 3.1 CATS 只看 gate 激活值是不够的（最重要的发现）

神经元真实贡献是 `|silu(g·x) · (u·x)| · ‖d‖`，CATS 只按 `|silu(g·x)|` 排序，丢掉了 `u·x`。
把 `u·x` 补进召回后，未训练就能大幅改善（dev 均分 / LAMBADA NLL）：

| 选择方式（top-8 内保留 32% = 1311 个 = 全体 1%） | 线性? | dev 均分 / NLL |
|---|---|---|
| `\|silu(z)\|`（CATS 式） | 否 | 0.798 / 0.954 |
| `z`（纯 gate 线性 top-K） | 是 | 0.744 / 1.453 |
| `\|silu(z)·u\|` | 否 | 0.813 / 0.840 |
| `\|w·silu·u\|·‖d‖`（oracle-M） | 否 | 0.810 / 0.843 |
| **union2 三路召回 + 重排** | **是** | **0.8125 / 0.837** |
| union2 + 每层阈值 | 是 | **0.8135 / 0.831**（= normal） |

normal：0.8135 / 0.827。**union3 + 阈值 ≈ oracle-M + 阈值**，说明线性召回这一步已无损。

### 3.2 SiLU 负半轴不能丢，也不能低秩近似

- z<0 的神经元占 `|c|·‖d‖` 的 46–76%（浅层高、深层低）。
- 直接 ReLU 化：dev 均分 0.8135 → 0.7135；按 z 做线性 top-K 截断等价于 ReLU 化（z>0 仅占 ~27%）。
- 渐进 β 退火 + per-expert LoRA 训练 400 步，只能恢复到 ~0.78，**追不平**。
- 稠密低秩补偿（`--comp 64`，`out += C2·silu(C1·x)`）反而更差（训练不稳，gn 2–4）。
- 这与用户早期 `exam/tail` 的结论一致：负半轴方向随机、低秩拟合不了，只能逐个神经元召回。
- **结论：保留 SiLU，用 route 2/3（±u·x）把负半轴中 |u·x| 大的神经元召回来。**

### 3.3 逐步降 K、热启动都不如直接在目标 K 上训

- cubic 降 K（4096→1311 / 4096→655）：都不如直接在目标 K 训练，到达目标 K 后继续训反而变差。
- 从 K=4096 训好的 ckpt 热启动到小 K：**发散**（训练 loss 更低但 held-out 持续变差），
  因为 K4096 学到的 sg/W1W2 与小 K 的直通梯度不匹配。
- 整 expert 级对照在高稀疏下远差于神经元级：
  top-1 expert（512 个）训练后 0.725，而神经元级 K=655 未训练就有 0.777。
- MoE 降 top-k 时按 top-k 重归一化权重**有害**（top-3: 0.714，top-2: 0.606）；
  保持 `p_e/Σ_top8` 明显更好。

### 3.4 训练的作用高度分化（test 配对检验）

`compare_e1.txt`，括号内为相对 normal 的差值和 paired-bootstrap 95% CI（区间不含 0 才显著）：

| 任务 | 未训练 K655 | **kd3 K655** | 未训练 K328 | kd3 K328 |
|---|---|---|---|---|
| LAMBADA | −2.02 [−2.64,−1.42] | **+0.06 [−0.54,+0.66]** | −4.35 [−5.14,−3.57] | −2.27 [−3.01,−1.55] |
| PIQA | −0.05 [−0.87,+0.76] | −0.82 [−1.58,−0.11] | −0.60 [−1.69,+0.44] | −0.33 [−1.31,+0.71] |
| HellaSwag | +0.65 [−0.15,+1.50] | −0.55 [−1.30,+0.20] | −0.90 [−1.85,+0.10] | −0.90 [−1.80,+0.05] |
| ARC-e | −0.46 [−1.35,+0.38] | −0.04 [−0.88,+0.84] | −0.93 [−2.02,+0.17] | −0.21 [−1.22,+0.88] |
| ARC-c | +0.77 [−0.68,+2.39] | +0.26 [−1.11,+1.71] | +0.60 [−1.19,+2.39] | +0.34 [−1.28,+1.96] |
| ARC-e norm | +0.97 [+0.00,+2.02] | **+1.52 [+0.63,+2.44]** | +0.67 | **+1.94 [+0.84,+3.16]** |
| HellaSwag norm | −0.95 [−1.90,−0.05] | −1.20 [−2.10,−0.35] | −1.90 [−3.10,−0.75] | −1.65 [−2.75,−0.55] |
| LAMBADA NLL | 1.003 | 0.966 | 1.072 | 1.021 |

**K=655（全体 0.5%）训练后：5 个任务里 4 个与 normal 无显著差异**，
只有 PIQA 显著低 0.82pt；ARC-e norm 显著高 1.52pt，HellaSwag norm 显著低 1.20pt。

**训练只在 LAMBADA 上有大增益**（K655: −2.02 → +0.06）。未训练在 PIQA / HellaSwag / ARC-c 上
本已 ≈ normal，训练反而略降（但除 PIQA 外均不显著）。
→ 曾一度以为"不训练就够"，配对检验否定了：LAMBADA 的 2pt 差距是显著的，必须靠训练补。

**K=328（全体 0.25%）未达标**：训练后 LAMBADA 仍显著低 2.27pt。

### 3.5 训练漂移问题（未完全解决）

在通用语料上用 CE 训练，约 100 步后 **val CE 继续降、LAMBADA NLL 反而升**。
- 不是语料问题：英文-only 与中英混合持平（曾怀疑 46% 的 wiki_zh，已排除）。
- 不是 lr 问题（lr 3e-4 vs 1e-3 仅略有差别）。
- KD 能减轻但没根除：keep1 的 NLL 涨幅 无KD +0.057 / kd1 +0.019 / kd3 +0.015。
- 因此 best ckpt 基本都落在 step 100–200；更长训练没有收益。

## 4. 代码

`exam1_train.py`（由 `exam0_train.py` 复制而来，原文件未改）。新增开关：

| 开关 | 说明 |
|---|---|
| `--mode act` | 本方案的模式：可训 θ（逐神经元阈值）/ sc（逐神经元输出缩放）/ router |
| `--keep-by union` | 三路 MIPS 召回 + 精确重排（线性合规）。其他取值：`absf`(=CATS) / `z` / `absa` / `absc`(=oracle-M) |
| `--cand-mult 3` | 候选总数 = 3 × 保留数（实测 3 优于 2，尤其小 K） |
| `--keep-mode thresh` | 每 chunk 一个阈值（token 自适应个数），优于 `topk`；部署时每层离线定阈值 |
| `--keep-train 0.16` | 训练时的截断比例（相对 4096） |
| `--keep-eval 1,0.16,0.08` | 评估时测多档；`--keep-sel` 指定按哪档选 best ckpt |
| `--lora-exp 8` | per-expert LoRA（gate/up/down，可合并）。**注意 `--lora-ffn` 是展开共享版，容量太弱** |
| `--kd 3.0` | CE + w·KL(normal‖student)，normal teacher 在线算（复用同一份权重，每步多一次 no_grad 前向，约 +2s/step） |
| `--beta-max / --anneal` | Swish-β 退火（1→∞ 即 ReLU）。本方案保留 SiLU，设 `--beta-max 1` |
| `--comp r` | 稠密低秩补偿（已验证无效） |
| `--act-grid "β:keep,..."` / `--act-stats` | 只评估：扫 β 和截断比例 / 统计 z<0 的贡献占比 |
| `--test-only` | test 集评测（LAMBADA/PIQA/HellaSwag 2000/ARC-e/ARC-c），存每题对错 |
| `--rank-w` / `--recon-w` | 排序 BCE / 逐层重建 relMSE 辅助项，**均未跑通验证**（rank 曾因死神经元 NaN，已修） |

**复现最优结果**：
```bash
.venv/bin/python exam/router_init/exam1_train.py --mode act --K 4096 --beta-max 1 \
  --lora-exp 8 --keep-by union --cand-mult 3 --keep-mode thresh \
  --keep-train 0.16 --keep-eval 1,0.16,0.08 --steps 200 --lr 1e-3 --kd 3.0 \
  --out-dir /root/autodl-tmp/data/router_init/e1_<tag> \
  --res-file exam/router_init/results_e1_<tag>.json
```
约 26 s/step，每次评估约 26 min（3 档），显存峰值约 71 GB。

**test 评测**（每组约 40 min，比 normal 的 dense 路径慢很多）：
```bash
.venv/bin/python exam/router_init/exam1_train.py --test-only --dev-n 10 \
  --mode act --K 4096 --lora-exp 8 --keep-by union --cand-mult 3 --keep-mode thresh \
  --keep-sel 0.16 --init-dir <ckpt>/best --res-file exam/router_init/test_<tag>.json
```
配对比较：`python compare_tests.py normal <tag1> <tag2> ...`

## 5. 产物位置

- 最优 ckpt：`/root/autodl-tmp/data/router_init/e1_uthr16_kd3.0/best`（= step200）
- test 结果：`test_{normal,kd3_k16,kd3_k08,untrained_k16,untrained_k08}.json`（含每题对错）
- 配对检验：`compare_e1.txt`
- 训练曲线：`results_e1_*.json`、`train_e1_*.log`
- 诊断：`results_keepdiag_*.json`、`results_act_diag.json`、`act_diag.log`
- 队列脚本：`exam1_q*.sh`（多为一次性，q15/q16 是最后的串行版本）

**坑**：多个队列脚本若等同一个 `.done` 标记会同时启动并 OOM（两个模型放不下 96GB）。
务必串行，或用 `while kill -0 <pid>` 等前一个进程退出。

## 6. 下一步建议（未做）

1. **K=328 直接训练**（原 `uthr08_kd3`，已写好命令但未跑）：`--keep-train 0.08 --keep-sel 0.08 --kd 3.0`。
   目前 0.25% 这一档是用 16% 训练的模型降档推理得到的，差 2.27pt。
2. **PIQA 唯一显著下降 0.82pt 的原因诊断**：是否集中在某些层 / 某类题。
3. **更强 KD**（`--kd 10`，已排队未跑）：看 NLL 差距能否从 +0.023 进一步收窄。
4. **论文主轴建议**：固定"与 normal 无显著差异"，报告可达的最低激活比例，
   与 CATS（未训练 1.56% 档 = 保留 50%）、TEAL、整 expert 降 top-k 对比。
   现有曲线档位：1.56% / 1% / 0.5% / 0.25% / 0.125%。
5. **合并验证**：把 per-expert LoRA 合并回 G/U/D，确认推理结构与 normal 完全一致。
6. 训练数据目前只有通用语料约 1800 万 token（`clean_pilot`，已去污染、去 QA split）；
   扩数据可能同时缓解漂移。
