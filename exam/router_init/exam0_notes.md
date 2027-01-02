# exam0 实验记录（Claude 维护，exam.md 由用户维护）

脚本：`exam0.py`；日志 `exam0_sweep*.log`、`exam0_bench.log`；结果 `results_exam0.json`。

## 结构
- 打分（线性）：`s_i = r_e(i) + λ·(g_i·x/a0_i + bias_i)`，r 为 router logit 平铺到 512 个神经元；a0/bias 来自 exam40 prep
- 选择：`S = topK(s)`
- 值精确：`silu(g_i·x)·(u_i·x)·d_i`，再乘权重
  - B：`p_e / Σ_top8 p`（与 S 无关；非 top-8 expert 的神经元权重非 0）
  - M：B，但非 top-8 expert 权重为 0
  - C：`512·softmax_S(s)`（神经元级 MoE 路由）
- C、λ=0、K=4096 时严格等于 normal

## clean val_small（25 样本）对 teacher 的 KL / CE（teacher CE=1.791）
| 配置 | KL | CE |
|---|---:|---:|
| C 4096 λ0（=normal，数值下限） | 0.0077 | 1.791 |
| C 3% λ0 | 0.012 | 1.794 |
| B 3% λ0.1 | 0.032 | 1.798 |
| M 3% λ0.1 | 0.016 | 1.785 |
| B 1% λ0 | 0.216 | 1.900 |
| B 1% λ0.05 / 0.1 / 0.2 / 0.3 | 0.168 / 0.145 / 0.142 / 0.156 | 1.831 / 1.819 / 1.819 / 1.831 |
| M 1% λ0.1 / 0.3 / 1 | 0.141 / 0.153 / 0.267 | 1.821 / 1.828 / 1.954 |
| C 1% λ0 / 0.03 / 0.1 / 0.3 / 1 | 0.53 / 0.64 / 1.02 / 3.7 / 13.0 | 2.29 / 2.40 / 2.76 / 5.46 / 14.7 |
| 参考：exam40 prep 线性打分 + 精确值 1% / 3% | 0.191 / 0.164 | 1.887 / 1.906 |
| 参考：旧结构 clean v2（训练后，3%） | — | ≈2.35 |

## 结论
- C 不可用：在选中集合上重归一化会放大输出（1% λ0 即 0.53）；λ 项进入 softmax 等于对激活重复加权，λ 越大越崩
- 破除并列项只应进入选择，不进入权重；B/M 在 1% 下 λ≈0.1–0.2 最好，未训练 CE 仅比 teacher 高 ≈0.03
- 3% 时非 top-8 expert 的神经元有害（B 0.032 vs M 0.016）；1% 时 B≈M
- 后续训练：打分加 LoRA（零初始化），以 B 为主线，M 作对照；C 的梯度通路不能直接用，B/M 需直通门控把梯度传给打分

## Benchmark（未训练；LAMBADA openai test 5153 / PIQA valid 1838）
| 配置 | LAMBADA last-tok | LAMBADA word | NLL | PIQA |
|---|---:|---:|---:|---:|
| normal | 78.34 | 72.77 | 0.956 | 82.43 |
| B 1% λ0 | 76.07 | 70.72 | 1.046 | 80.03 |
| B 1% λ0.2 | 74.66 | 68.89 | 1.082 | 81.99 |
| M 1% λ0.1 | 75.57 | 69.80 | 1.050 | 82.37 |
| B 3% λ0.1 | 77.22 | 71.57 | 0.988 | 82.75 |
| M 3% λ0.1 | 78.01 | 72.46 | 0.966 | 82.75 |
| 参考 旧结构 run_v32 3% | 64.16 | — | 1.792 | 70.78 |
- KL 排序与 LAMBADA 排序不一致（λ 降 KL 但伤 LAMBADA、帮 PIQA）→ KL 只作诊断
- PIQA 3% 高于 normal 0.3pt（≈6 题，噪声内）

## 训练（exam0_train.py）
- 起点 = normal：K=4096、score=r_e+sg·g+b+W1W2x，sg=b=W1=0，B 权重；仅 CE；直通门控（top-2K 候选，σ((s−τ)/T)）
- 对照 `--mode router`：只训 router（同门控），区分"神经元级"与"在该数据上微调"
- dev：LAMBADA validation（cimec 原版格式，1000）+ PIQA train（1000）+ clean val_small CE（去 QA）
- 数据：clean pilot train 去掉 qa_choice_en（440–1101）

### 上限实验（未训练，LAMBADA test / PIQA valid / val CE）
| 配置 | LAMBADA | PIQA | CE |
|---|---:|---:|---:|
| normal | 78.34 | 82.43 | 1.791 |
| dense B / dense P（全部 expert） | 70.6 / 46.2 | 79.3 / 68.5 | 2.27 / 3.23 |
| oracle 4096 全 expert（按 \|w·a\|·‖d‖） | 73.7 | 81.5 | 1.95 |
| oracle 1% 全 expert | 73.8 | 81.4 | 1.89 |
| **oracle 1% 仅 top-8 内** | **78.05** | **82.59** | **1.792** |
- top-8 内 1% 神经元即等于 normal → 神经元级检索加速空间大
- 按贡献把 top-8 以外神经元选进来总是有害；dense 更差 → 无启发式能超过 normal，只能靠训练

### 训练第一轮（300 步，K=4096，CE only；dev=LAMBADA dev 1000 / PIQA train 1000）
| | val CE | LAMBADA dev | NLL | PIQA dev | top-8 外比例 | 涉及 expert |
|---|---:|---:|---:|---:|---:|---:|
| normal | 1.759 | 82.3 | 0.827 | 80.4 | 0 | 8 |
| router_v1（lr_router 1e-5） | 1.706 | 81.9 | 0.830 | 80.7 | 3% | 8 |
| neuron_v1（lr 1e-3） | **1.672** | 81.6 | 0.860 | 81.0 | 25% | 54 |
- 神经元级 held-out CE 降幅约 router 的 1.6 倍；学到的选择 25% 来自 top-8 以外（与启发式 oracle 相反，学到的是有益的）
- 两者 benchmark dev 均与 normal 持平（±2.4pt 噪声内）；neuron 的 LAMBADA NLL 稳定变差
- 浅层（0–4）偏移最大：~50% top-8 外，~140 个 expert

### 训练第二轮（300 步）
| | val CE | LAMBADA dev | NLL | PIQA dev | dev 均分 |
|---|---:|---:|---:|---:|---:|
| normal | 1.759 | 82.3 | 0.827 | 80.4 | 0.8135 |
| neuron lr3e-4（通用语料） | 1.674 | 82.2 | 0.835 | 81.5 | 0.8185 |
| task_router（任务 train split） | 1.736 | 81.6 | 0.834 | 81.0 | 0.813 |
| **task_neuron（任务 train split，lr1e-3）** | 1.723 | 82.4 | **0.819** | **82.6** | **0.825** |
- 任务数据 = PIQA train[1000:] + ARC-e/c train + HellaSwag train 15k，只在答案 token 上算 CE（`prepare_task_tokens.py`）
- 同数据下神经元级全面优于 router 级；lr 3e-4 保住 LAMBADA NLL（1e-3 时 0.860）

### Test 基线（normal，exam0_train.py --test-only，精确值 dense 路径）
LAMBADA 78.56（NLL 0.956）/ PIQA 82.32 / HellaSwag(前 2000) 54.25, norm 72.65 / ARC-e 84.13, norm 79.46 / ARC-c 59.30, norm 62.88
- 其余 checkpoint 的 test 评测被用户暂停（未跑）；`compare_tests.py` 做配对 bootstrap 比较

### Test 配对比较（task 训练 300 步；括号为相对 normal 的差及配对 bootstrap 95% CI）
| 任务 | normal | task_router | task_neuron | neuron − router |
|---|---:|---:|---:|---:|
| LAMBADA（未参与训练） | 78.56 | 78.27 (−0.29 [−0.68,+0.08]) | 78.46 (−0.10 [−0.66,+0.50]) | +0.19 [−0.35,+0.76] |
| PIQA | 82.32 | 82.15 (−0.16) | 83.03 (+0.71 [−0.38,+1.85]) | +0.87 [−0.22,+1.96] |
| HellaSwag (2000) | 54.25 | 56.75 (+2.50) | **61.75 (+7.50 [+6.25,+8.85])** | +5.00 [+3.80,+6.20] |
| HellaSwag norm | 72.65 | 74.05 (+1.40) | **78.65 (+6.00)** | +4.60 [+3.30,+5.90] |
| ARC-e | 84.13 | 85.52 (+1.39) | **88.80 (+4.67)** | +3.28 [+2.31,+4.25] |
| ARC-e norm | 79.46 | 83.88 (+4.42) | **90.36 (+10.90)** | +6.48 [+5.30,+7.70] |
| ARC-c | 59.30 | 61.60 (+2.30) | **67.66 (+8.36)** | +6.06 [+4.35,+7.85] |
| ARC-c norm | 62.88 | 63.99 (+1.11) | **71.84 (+8.96)** | +7.85 [+5.97,+9.98] |
| LAMBADA NLL | 0.956 | 0.959 | 0.950 | |
- 同数据同步数，神经元级在 HellaSwag/ARC 上显著优于 router 级（CI 均不含 0），LAMBADA 不退化
- 注意：HellaSwag/ARC/PIQA 的 train split 参与了训练（有监督设定，非 zero-shot）

### Test 配对比较（compare_tests.py，paired bootstrap 95% CI，相对 normal）
| 任务 | normal | task_neuron | task_router |
|---|---:|---:|---:|
| LAMBADA | 78.56 | −0.10 [−0.66,+0.50] | −0.29 [−0.68,+0.08] |
| PIQA | 82.32 | +0.71 [−0.38,+1.85] | −0.16 |
| HellaSwag(2000) / norm | 54.25 / 72.65 | **+7.50 / +6.00** | +2.50 / +1.40 |
| ARC-e / norm | 84.13 / 79.46 | **+4.67 / +10.90** | +1.39 / +4.42 |
| ARC-c / norm | 59.30 / 62.88 | **+8.36 / +8.96** | +2.30 / +1.11 |
| LAMBADA NLL | 0.956 | 0.950 | 0.959 |
- 任务 train split 训练（有监督，非 zero-shot）：神经元级在 HellaSwag/ARC 上大幅显著提升，约为 router 级的 3–4 倍；LAMBADA（未训练任务）不掉
