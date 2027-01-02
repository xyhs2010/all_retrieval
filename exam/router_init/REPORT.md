# router_init 阶段报告：神经元级线性检索 FFN（exam0 + exam1）

> 本文按主题归纳结论，不按时间记录。过程细节见 `exam0_notes.md`、`exam1_plan.md`、`exam1_summary.md`。
> 所有数字以日志 / JSON 为准（task-notification 推送的数字曾两次与日志不符）。
> 2027-01-02 整理。

---

## 0. 一页结论

**设定**：Qwen3.5-35B-A3B，每层 256 expert × 512 神经元 = 131072 个神经元，router top-8 = 4096 个。
约束：选择神经元所依据的打分是 x 的线性变换（推理时用 ANN/MIPS）；值精确计算。

1. **结构改对之后，起点就是 normal。** 旧方案（fitlog/exam40）用 `softmax(logits)·scale` 近似值，训练几千步后仍比 normal 低 12–15pt；
   新方案值精确、router 打分平铺给神经元，初始化严格等于 normal。这是后面所有结果的前提。
2. **top-8 expert 内部高度冗余。** 按真实贡献只保留 top-8 内 1%（全体）的神经元，LAMBADA/PIQA 与 normal 持平。
3. **线性召回可以逼近 oracle 选择。** 关键是贡献 `|silu(g·x)|·|u·x|·‖d‖` 同时依赖 gate 和 up：
   只看 gate（CATS 式）不够，负半轴也不能丢。用 `g·x`、`u·x`、`−u·x` 三路 MIPS 召回 + 重排，未训练即 ≈ oracle。
4. **exam0（能否超过 normal）**：在任务 train split 上 CE 训练 300 步，神经元级在 HellaSwag/ARC 上比 normal 高 5–11pt，
   比同数据只训 router 高 3–8pt（配对检验显著），LAMBADA（未训练）不退化。但这是**有监督设定**，且存在参数量混淆（§5）。
5. **exam1（能降多少 K）**：全体 0.5%（top-8 内 16%）训练后，5 个任务中 4 个与 normal 无显著差异；
   PIQA 显著低 0.82pt、HellaSwag(norm) 显著低 1.20pt。0.25% 档 LAMBADA 仍显著低 2.27pt。
6. **训练的主要障碍是漂移**：在通用语料上约 100 步后 val CE 继续降、LAMBADA NLL 回升。KD 能减轻但不能根除。

---

## 1. 问题设定

### 1.1 模型结构（新）

```
candidate/select :  S = topK( s(x) ),  s(x) = A·x + b            ← 唯一的线性约束（ANN/MIPS）
value            :  c_i = w_e(i) · silu(g_i·x) · (u_i·x)          ← 精确
weight (方案 B)   :  w_e = p_e / Σ_{top8} p                        ← 与 S 无关
out              :  Σ_{i∈S} c_i · d_i  +  shared_expert(x)
```

- 初始化 `s_i = r_e(i)`（router logit 平铺），K=4096 时严格等于 normal（数值下限 KL 0.0077）。
- 可训练部分（exam0）：router `W_r`，逐神经元 `sg_i·(g_i·x) + b_i`，LoRA `W1·W2·x`（rank 16，W1 零初始化）。
  推理时可合并成每个神经元一个 2049 维 key，仍是一个 MIPS 索引。
- 梯度通路：前向硬 top-K；反向对 top-2K 候选用 `σ((s−τ)/T)` 做直通代理，让落选的神经元也有梯度。

### 1.2 两条研究问题

| | exam0 | exam1 |
|---|---|---|
| 问题 | 从 normal 出发，按神经元选能否**超过** normal | 不掉性能的前提下，K 能降到多小 |
| K | 4096（= top-8 的神经元数） | 1311 / 655 / 328 / 164（全体 1% / 0.5% / 0.25% / 0.125%） |
| 选择范围 | 全部 256 expert | router top-8 内（先 router 后神经元） |
| 训练对象 | 只有打分 | 打分 + per-expert LoRA（gate/up/down，可合并）+ 逐神经元 θ/scale |

### 1.3 评测口径

- **主判据：benchmark**（用户明确：不是蒸馏问题，KL/CE 只作诊断）。
- dev（选 ckpt）：LAMBADA validation 前 1000 题，PIQA train 前 1000 题（不参与训练），clean val_small CE（去 QA）。
- test（只在里程碑测）：LAMBADA test 5153、PIQA valid 1838、HellaSwag val 前 2000、ARC-e test 2376、ARC-c test 1172。
- 比较：逐题配对 bootstrap 95% CI（`compare_tests.py`）。1000 题 dev 上 ±2.4pt 以内视为噪声，结论以 test 配对检验为准。
- 所有 test 数字（含 normal 基线）都用同一条精确值计算路径（`--test-only`），normal LAMBADA 为 78.56；
  旧 `eval_benchmark.py` 的 HF 原生路径为 78.34，差异来自 bf16 数值，不跨口径比较。

### 1.4 数据

- 通用语料：`data/clean_pilot`（wikitext train / wiki_en / wiki_zh / gutenberg，文档级切分、13-gram 去污染、MinHash 去重），去掉 QA 部分后约 1800 万 token。
- 任务数据（exam0 有监督实验）：PIQA train[1000:] + ARC-e/c train + HellaSwag train 15k，只对答案 token 算 CE（`prepare_task_tokens.py`）。
- 旧数据的污染：WikiText-103 test 的 72 个 chunk 就是旧 `tokens455[0:72]`，包括旧 val9 的 sample 7 和 prep 用的 0–15 号样本 → 旧链路的 WikiText PPL 全部作废，新实验不再使用旧数据/旧 prep。

---

## 2. 为什么放弃旧方案（fitlog / exam40）

| 问题 | 表现 | 处理 |
|---|---|---|
| 值的近似 | `softmax(vals)·scale` 丢掉逐 token 幅度；诊断显示这是主要误差来源，不是选择 | 值改为精确计算 |
| 选模型的指标 | 在 9–25 个样本的 soft_mean 上爬山，v32 的 best 在 step 1（噪声）；benchmark 在 test 上做决策 | benchmark dev 选、test 确认 |
| 数据污染 | 见 §1.4 | 重建干净数据 |
| 起点 | prep 解析初始化，离 normal 很远 | 以 normal 为起点 |

同样 3% 稀疏度下的对比（test，未训练的新结构 vs 训练后的旧结构）：

| | LAMBADA | PIQA |
|---|---:|---:|
| 旧结构 run_v32（训练后） | 64.16 | 70.78 |
| 新结构 M 3% λ0.1（**未训练**） | 78.01 | 82.75 |
| normal | 78.34 | 82.43 |

---

## 3. 核心发现（按主题）

### 3.1 top-8 内部高度冗余，top-8 以外的神经元按贡献引入有害

未训练，LAMBADA test / PIQA valid / val CE（`results_exam0.json`）：

| 配置 | LAMBADA | PIQA | CE |
|---|---:|---:|---:|
| normal | 78.34 | 82.43 | 1.791 |
| **oracle：top-8 内按贡献选 1%** | **78.05** | **82.59** | **1.792** |
| oracle：全部 expert 中按贡献选 1% | 73.8 | 81.4 | 1.89 |
| oracle：全部 expert 中按贡献选 4096 | 73.7 | 81.5 | 1.95 |
| dense，全部 expert，权重 `p_e/Σtop8` | 70.6 | 79.3 | 2.27 |
| dense，全部 expert，权重 `p_e` | 46.2 | 68.5 | 3.23 |

- **冗余**：在 top-8 内只留 1/3 的神经元（全体 1%）就无损。这是神经元级检索加速的空间。
- **router 外的神经元**：即使输出贡献大，按贡献选进来也有害；让所有 expert 参与更差。
  原因是模型在"top-8 + 重新归一化"下训练，top-8 以外的输出对下游层是分布外的。
- 推论：**没有现成的启发式能超过 normal**，要超过只能靠训练；要降 K，选择应先限定在 top-8 内（exam1 的设计依据）。

### 3.2 选择标准：贡献同时依赖 gate、up 和负半轴

神经元贡献 = `|w_e · silu(g·x) · (u·x)| · ‖d‖`。top-8 内保留 32%（全体 1%），未训练，dev 均分 / LAMBADA NLL
（normal 0.8135 / 0.827；`results_keepdiag_*.json`）：

| 选择方式 | 线性? | 均分 / NLL |
|---|---|---|
| `z = g·x`（纯 gate 线性 top-K） | 是 | 0.744 / 1.453 |
| `\|silu(z)\|`（CATS 式） | 否 | 0.798 / 0.954 |
| `\|silu(z)·u\|` | 否 | 0.813 / 0.840 |
| `\|w·silu·u\|·‖d‖`（oracle） | 否 | 0.810 / 0.843 |
| **三路 MIPS 召回（z, u, −u）+ 重排** | 召回线性 | **0.8125 / 0.837** |
| 三路召回 + 每层阈值 | 召回线性 | **0.8135 / 0.831**（= normal） |

- **只看 gate 丢了 up 的信息**：补上 `u·x` 后，从 CATS 的 0.798 升到 0.813。
- **SiLU 负半轴不能丢**：z<0 的神经元占贡献的 46–76%（浅层高）。按 z 做线性 top-K 等价于 ReLU 化
  （z>0 只占约 27%）。ReLU 化直接掉到 0.7135；β 退火 + LoRA 训练 400 步只能恢复到约 0.78；稠密低秩补偿更差。
  这与早期 `exam/tail` 的结论一致：负半轴方向随机，低秩拟合不了，只能逐个神经元召回。
- **`−u·x` 这一路**专门召回 `z<0`（silu 为负）且 `u·x<0` 的神经元，它们乘积为正、贡献大。
- 三路召回 + 阈值 ≈ oracle + 阈值（keep 16%：0.8045/0.872 vs 0.8045/0.873），**召回这一步已经无损**，剩下的差距来自 oracle 本身。
- 阈值（每层一个，token 自适应个数）稳定优于固定 top-K；候选数取 3 倍保留数优于 2 倍。

### 3.3 权重怎么加：保持 `p_e/Σtop8 p`，不要对选中集合重归一化

| 权重 | 结果 | 结论 |
|---|---|---|
| B：`p_e/Σtop8 p`（与选择无关） | 1% 未训练 CE 1.819 | 主线 |
| M：B，但 top-8 外为 0 | 3% 时优于 B（KL 0.016 vs 0.032），1% 时 ≈ B | 限定 top-8 的版本 |
| C：`512·softmax_S(s)`（神经元级 MoE 路由） | 1% 即 KL 0.53，λ 越大越崩 | 放弃：重归一化放大输出，λ 进入指数造成重复加权 |
| 整 expert 降 top-k，按 top-k 重归一化 | top-3 0.714、top-2 0.606（dev 均分） | 远差于同选择但保持 `p_e/Σtop8` |

- 打分里用来"破除并列"的项只能用于选择，不能进入权重。

### 3.4 神经元级 vs expert 级

| 对比 | 结果 |
|---|---|
| 同数据（任务 split）同步数，K=4096 | 神经元级在 HellaSwag/ARC 上显著高 3–8pt（§4.1） |
| 同数据（通用语料）同步数，K=4096 | 神经元级 held-out CE 降幅是 router 的 1.6 倍（1.672 vs 1.706） |
| 同预算 K=1536 | 神经元级 NLL 0.888 / val CE 1.726 vs 整 expert top-3 0.909 / 1.805；dev 均分持平 |
| 高稀疏 | 整 expert top-1（512 个）训练后 0.725；神经元级 K=655 **未训练**即 0.777 |

- 训练后选择确实离开了 router：神经元级选中的神经元 25% 来自 top-8 以外，每 token 平均涉及 54 个 expert（浅层 0–4 约 50% / 140 个）；
  只训 router 时这一比例是 3%，仍是 8 个 expert。
- 注意 §3.1：按贡献引入 top-8 以外的神经元有害，但**训练学到的**这 25% 让 held-out CE 更低——学到的不是"选贡献大的"。

### 3.5 训练：什么有效，什么无效

| 做法 | 结论 |
|---|---|
| 损失 | 只用 CE。K=4096、λ=0 起点处 KL 恒为 0、梯度为 0，只能起锚定作用，不能推动超过 normal。降 K 时 KD 作为正则有用（见下） |
| 步数 | 最优点几乎都在 step 100–200；更长训练没有收益 |
| lr（神经元级参数） | 1e-3 下 LAMBADA NLL 变差（0.860），3e-4 保住 NLL（0.835）且 CE 收益几乎不变 |
| 直接在目标 K 上训 vs 逐步降 K | 直接训更好；cubic 降 K 两次都更差，到达目标 K 后继续训还会变差 |
| 从 K=4096 的 ckpt 热启动到小 K | 发散：训练 loss 更低但 held-out 持续变差（学到的 sg/W1W2 与小 K 的直通梯度不匹配） |
| 小 K 的初始化 | λ 取 0.1（`sg=λ/a0`，`b=λ·bias+λ·log‖d‖`）；各 λ 差距在噪声内 |
| 展开共享 LoRA vs per-expert LoRA | 共享 16 维子空间容量太弱；per-expert r=8 明显更好 |
| 训练语料 | 纯英文与中英混合持平，排除了 wiki_zh 导致漂移的假设 |

**漂移（未解决）**：通用语料上约 100 步后 val CE 继续降、LAMBADA NLL 回升。
KD（CE + w·KL(normal‖student)，teacher 在线算）越大漂移越小：keep1 的 NLL 涨幅 无 KD +0.057 / kd1 +0.019 / kd3 +0.015。

---

## 4. 两条主线的当前最好结果（test，配对检验）

括号内为相对 normal 的差值，方括号为 95% CI；**加粗** = CI 不含 0（显著）。

### 4.1 exam0：从 normal 出发能否更好（K=4096，任务 train split，300 步）

| 任务 | normal | 只训 router | 神经元级 | 神经元级 − router |
|---|---:|---:|---:|---:|
| LAMBADA（未参与训练） | 78.56 | 78.27（−0.29） | 78.46（−0.10） | +0.19 [−0.35, +0.76] |
| PIQA | 82.32 | 82.15（−0.16） | 83.03（+0.71） | +0.87 [−0.22, +1.96] |
| HellaSwag | 54.25 | 56.75（**+2.50**） | 61.75（**+7.50**） | **+5.00** [+3.80, +6.20] |
| HellaSwag norm | 72.65 | 74.05（**+1.40**） | 78.65（**+6.00**） | **+4.60** [+3.30, +5.90] |
| ARC-e | 84.13 | 85.52（**+1.39**） | 88.80（**+4.67**） | **+3.28** [+2.31, +4.25] |
| ARC-e norm | 79.46 | 83.88（**+4.42**） | 90.36（**+10.90**） | **+6.48** [+5.30, +7.70] |
| ARC-c | 59.30 | 61.60（**+2.30**） | 67.66（**+8.36**） | **+6.06** [+4.35, +7.85] |
| ARC-c norm | 62.88 | 63.99（+1.11） | 71.84（**+8.96**） | **+7.85** [+5.97, +9.98] |
| LAMBADA NLL | 0.956 | 0.959 | 0.950 | |

- 通用语料上训练（zero-shot 设定）：held-out CE 降 0.085，但 dev benchmark 与 normal 持平（±噪声），没有做 test。
- ckpt：`/root/autodl-tmp/data/router_init/task_neuron/step300`、`task_router/step300`。

### 4.2 exam1：降 K（三路召回 + 阈值 + per-expert LoRA + KD w=3，通用语料 200 步）

| 任务 | normal | 未训练 0.5% | **训练 0.5%** | 未训练 0.25% | 训练 0.25% |
|---|---:|---:|---:|---:|---:|
| LAMBADA | 78.56 | **−2.02** | +0.06 [−0.54, +0.66] | **−4.35** | **−2.27** |
| PIQA | 82.32 | −0.05 | **−0.82** [−1.58, −0.11] | −0.60 | −0.33 |
| HellaSwag | 54.25 | +0.65 | −0.55 | −0.90 | −0.90 |
| HellaSwag norm | 72.65 | **−0.95** | **−1.20** [−2.10, −0.35] | **−1.90** | **−1.65** |
| ARC-e | 84.13 | −0.46 | −0.04 | −0.93 | −0.21 |
| ARC-e norm | 79.46 | +0.97 | **+1.52** [+0.63, +2.44] | +0.67 | **+1.94** |
| ARC-c | 59.30 | +0.77 | +0.26 | +0.60 | +0.34 |
| ARC-c norm | 62.88 | −0.60 | −0.34 | −0.26 | +0.34 |
| LAMBADA NLL | 0.956 | 1.003 | 0.966 | 1.072 | 1.021 |

（0.5% = top-8 内 16% = 655 个；0.25% = 328 个。0.25% 档是用 16% 训练的模型降档推理得到，没有直接在 328 上训。）

- 训练的作用高度集中在 LAMBADA（0.5%：−2.02 → +0.06），对 PIQA/HellaSwag 反而略降。
- ckpt：`/root/autodl-tmp/data/router_init/e1_uthr16_kd3.0/best`（= step200）。

---

## 5. 结论的证据强度与风险

### 5.1 可以写进论文、证据较强的

- 新结构（线性检索 + 精确值）未训练即远好于旧近似结构（§2）。
- top-8 内 1% 神经元按 oracle 即无损；线性三路召回 ≈ oracle（§3.1、§3.2）。
- CATS 式 gate-only 选择不够，需要 up 和负半轴（§3.2）；整 expert 降 top-k 远差于神经元级（§3.4）。

### 5.2 需要先补实验才能下结论的

| 问题 | 为什么重要 | 建议 |
|---|---|---|
| **线性约束的边界** | exam1 的召回是线性的，但最终保留由 `\|c\|·‖d‖` 重排决定，它是 `g·x`、`u·x` 的非线性函数。需要你确认：这是否仍满足"选择依据是 x 的线性变换" | 若不满足，改为"三路召回的并集全部保留"或"只按某一路截断"，并重测 |
| **加速的计算口径** | 重排要用 3K 个候选的 `g·x`、`u·x`。ANN 检索时顺带得到；精确算则要读候选的 gate/up 行 | 论文里明确按哪种口径计节省；最好实测 ANN 召回率 |
| **exam0 的参数量混淆** | 神经元级约 2.9M 参数/层（sg、b、W1W2 + router），router 级约 0.52M/层（exam1 约 16.5M/层，其中 per-expert LoRA 约 15.7M），lr 也不同（1e-3 vs 1e-5）。"神经元级更好"可能部分来自参数多 | 加参数量匹配的对照：如 expert 级选择 + 同参数量 LoRA，或 router 级用更高 lr |
| **有监督 vs zero-shot** | exam0 的大幅提升来自任务 train split，是有监督微调，不能与 zero-shot 结果混报 | 论文分开报告；zero-shot 设定下目前没有超过 normal 的证据 |
| 单 seed、HellaSwag 只测 2000 题 | CI 只反映题目抽样，不反映训练随机性 | 关键结论补 2–3 个 seed，HellaSwag 测全量 10042 |
| exam1 PIQA 显著 −0.82 | 是 0.5% 档唯一显著下降的主任务 | 诊断集中在哪些层 / 哪类题 |
| 漂移 | 限制了训练长度和可达精度 | 扩数据、更强 KD（kd10 已排队未跑） |

---

## 6. 下一步建议（按优先级）

1. **确认线性约束的边界**（§5.2 第一行），它决定 exam1 的主方法是否成立。
2. **exam0 补参数量匹配的对照**，否则"按神经元选上限更高"的 claim 站不住。
3. **exam1 直接在 K=328 上训练**（命令已写好未跑），以及 kd=10 的对照。
4. **把 per-expert LoRA 合并回 G/U/D**，验证推理结构与 normal 完全一致。
5. **论文主图**：固定"与 normal 无显著差异"，画 K（1.56% / 1% / 0.5% / 0.25% / 0.125%）vs 平均准确率，
   对照 normal、整 expert 降 top-k、CATS、线性未训练、oracle、本方法。
6. 扩通用语料（当前约 1800 万 token），可能同时缓解漂移。

---

## 7. 代码与产物

| 文件 | 作用 |
|---|---|
| `exam0.py` | 未训练诊断：权重方案 B/M/P/C、λ、oracle、dense；clean val KL/CE 与 LAMBADA/PIQA |
| `exam0_train.py` | exam0 训练（`--mode neuron/router`，直通门控，CE），`--test-only` 做 test 评测并存每题对错 |
| `exam0_analyze.py` | 训练后选择偏移统计（top-8 外比例、涉及 expert 数、router 漂移） |
| `exam1_train.py` | exam1 训练：`--mode act`、`--keep-by union`、`--keep-mode thresh`、`--lora-exp`、`--kd` 等，接口见 `exam1_summary.md` §4 |
| `prepare_task_tokens.py` | 任务 train split 打包 + 答案 token 权重 |
| `compare_tests.py` | test 结果逐题配对 bootstrap 比较 |

- test 结果：`test_{normal,task_neuron,task_router,untrained_k16,kd3_k16,untrained_k08,kd3_k08}.json`
- ckpt：`/root/autodl-tmp/data/router_init/{neuron_v1,neuron_lr3e-4,router_v1,task_neuron,task_router,e1_*}/`
- dev/test 数据：`data/bench/{lambada_dev,piqa_train,hellaswag_val,arc_easy_test,arc_challenge_test}.parquet`
- 运维注意：两个完整模型放不下 96GB，队列必须串行（用 `while kill -0 <pid>` 等前一个进程退出，不要多个队列等同一个标记文件）。
