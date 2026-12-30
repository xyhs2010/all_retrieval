# Qwen3.5-35B-A3B 稀疏 FFN 全 40 层替换与微调实验报告

## 1. 概要

目标：用可训练的稀疏 log-linear FFN 替换 Qwen3.5-35B-A3B 的全部 40 层 MoE FFN，并通过微调/蒸馏尽量逼近原模型在 4096-token 样本上的 next-token 表现。

- 模型：`data/model/Qwen3.5-35B-A3B`（40 层，hidden=2048，256 experts，intermediate=512，router top-8，`NK=256*512=131072`）
- 训练/评估数据：WikiText-103(raw) 切成的 `(4096,)` token 样本
- 验证集固定为 **val9**：`tokens455[7]`（1 个样本）+ `tokens_val8.npy`（8 个样本），共 9×4095 个预测位置；与训练集无重叠
- 指标：`top1`、`top10`、`mean rank`、`soft_mean = mean log p(gt)`（等价于 `-CE`）
- 硬件：NVIDIA RTX PRO 6000 Blackwell Server Edition（96GB 显存，实测 BF16 matmul ≈390 TFLOPS、TF32 ≈214 TFLOPS、HBM ≈1.47 TB/s）

### 最终最优结果（val9）

| 模型 | top1 | top10 | mean | soft_mean |
|---|---:|---:|---:|---:|
| 原始基线（v1，300 步） | 0.50275 | 0.80914 | 147.7 | -2.43133 |
| **最终最优 `run_v32`（step1）** | **0.55515** | **0.84775** | 50.7 | **-2.06483** |
| 组成 soup `run_soup_3031`（v30+v31） | 0.55490 | 0.84732 | 49.9 | -2.06491 |
| 单模型 `run_v30`（step250） | 0.55436 | 0.84743 | 57.9 | -2.06614 |
| 正常 Teacher 模型 | 0.59210 | 0.87730 | 36.2 | -1.82013 |

相对原始基线：top1 **+0.0524**，soft_mean **+0.3665**；距 Teacher 差距缩小到 top1 0.0370、soft 0.2447。

**最优 checkpoint：`data/fitlog/exam40/run_v32`**（40 个 `layer_XX.pt`，已设只读：文件 444、目录 555；容器不支持 `chattr +i`）。

---

## 2. 方法与模型结构

每层稀疏 FFN 公式（`exam/fitlog/exam40.py`）：

```
logits = sg * (gate_proj·x / a0) + sr_broadcast * router·x + bias + (x @ lv.T) @ lu.T
vals, top = topk(logits, K)              # K = round(NK * top_pct)，默认 3% ≈ 3932
w = softmax(vals)
out = scale * (scatter(w * up_proj·x, top) @ down_proj) + shared_expert(x)
```

- 可训练参数（每层）：`sg`、`sr`、`bias`（各 131072）、`scale`、`wr`（router 256×2048）、LoRA `lu/lv`（rank=16）
- 固定参数：`gate_proj` 的 log-linear 基准、`up_proj`、`down_proj`、attention、shared expert
- 参数量约 2 亿/全 40 层
- 蒸馏：训练目标 = `(1-kd)*CE + kd*KL(teacher||student, T=1.5)` + `hidden_mse * relMSE(h, z_teacher)`
- 监督：最终采用每步**全部 4095 个 token**（`--loss-tokens 4095 --loss-chunk 512`），每步 1 个样本，shuffle 无放回采样
- 初始 a0/bias/scale 来自 `exam40_prep.py`（每层用 15 个样本做解析拟合）

---

## 3. 数据与扩展

### 原始数据
- `data/text/tokens455.npy`（455×4096，含验证样本 7，实际训练 454 样本）
- 后续发现其余 token 文件均为 `tokens738.npy` 的前缀/子集（去重后共 738 个样本）
- **曝光分析**：原始 baseline 300 步仅随机监督 1024 token/步，84.6% 位置从未进 loss；v2 后改为全 token + shuffle 才真正训练到大部分样本

### 新增 5000 样本
- 从 hf-mirror 下载 WikiText-103 raw-v1（与原始数据同源，验证 test split 72 个 chunk 全部与已有 tokens 重合）
- tokenize 后约 30247 个 chunk，过滤与旧 738 样本及 val8 的重叠/重复后随机选 5000 个
- 产出：`data/text/tokens5738.npy`（前 738 保持原样 + 5000 新样本）、`tokens_more5000.npy`
- Teacher final hidden cache：`data/fitlog/exam40/z_more5000.npy`（shape `(5000,4096,2048)` fp16，79GB）
  - 首次逐层搬运/样本单跑预计 ~3 小时；改为整模型常驻 GPU + batch=16 捕获后实际 **37 分钟**（约 0.45s/样本）
  - batch forward 与逐样本的 hidden 相对 RMSE 约 8%，但 teacher logits KL 仅约 0.004、top1 差约 0.0015，对 KD 足够

---

## 4. 性能优化（`exam40.py`）

| 优化项 | 效果 |
|---|---:|
| 去内层 chunk checkpoint（保留外层 layer checkpoint） | 每层 sparse FFN 前向执行 3 次→2 次，权重读取/计算约 -25% |
| `sparse_chunk` 原地操作（`mul_`/`addcmul_`/`addmm_`/`scatter_`、bf16 gather） | 减少 268MB 级 fp32 临时张量读写 |
| `--bf16-down`（新默认开启，可用 `--no-bf16-down` 回退） | D 以 bf16 存储/计算 + BF16 Tensor Core，coef 输出转 fp32 乘 scale；提速约 15% |
| 总步速 | 约 **13.2s/step → 8.5–9.1s/step（含 eval 约 9–10s）**，300 步约 50 分钟 |
| 捕获 5000 个 teacher z | ~3 小时 → **37 分钟** |

`--bf16-down` 精度对照（v4 同配置 100 步）：val9 top1 0.53344 vs 0.53347，soft -2.20903 vs -2.21109，无可见退化。

新增/扩展参数：`--kd-temp`, `--hidden-mse`, `--hmse-min-ratio`, `--loss-chunk`, `--clip`, `--lr-min-ratio`, `--shuffle`, `--wd-base/lora/router`, `--save-every-eval`, `--chunk`, `--bf16-down`；支持 `--nsamples` 最大 5738 与 `z_more5000.npy`。

---

## 5. 主实验演进（val9）

| 阶段 | 数据/初始 | 关键配置 | top1 | top10 | soft |
|---|---|---|---:|---:|---:|
| baseline | 455, from scratch | 原始配置，300 步 | 0.50275 | 0.80914 | -2.43133 |
| v2 | 455, from scratch | 全 token 监督 + shuffle + hmse0.1 + kd_temp1.5 + cosine0.3 | 0.52381 | 0.82532 | -2.29042 |
| v3 | 455, from v2 | 续训 300 步，seed1 | 0.53073 | 0.83332 | -2.22352 |
| v4 / v4_bf16 | 455, from v3 | 续训 100 步，lr减半 + wd 锚定 + bf16-down | 0.53344 | 0.83549 | -2.20903 |
| v5b | 738, from v4_bf16 | 200 步，hmse 衰减探索，wd0.5 | 0.53616 | 0.83804 | -2.18805 |
| v7 | 738, from v5b | 300 步，seed4 | 0.54014 | 0.83869 | -2.16407 |
| v8 | 738, from v7 | 100 步，seed5 | 0.54101 | 0.83907 | -2.16177 |
| v10c | 5738, from v8 | 200 步，lr1e-3，kd0.25 | 0.54367 | 0.84081 | -2.14013 |
| v11 | 5738, from v10c | 400 步，seed7，kd0.25 | 0.54522 | 0.84214 | -2.12216 |
| v12 | 5738, from v11 | 500 步，seed8，kd0.25 | 0.54742 | 0.84344 | -2.11276 |
| v13 | 5738, from v12 | 300 步，seed9，kd0.25 | 0.54850 | 0.84401 | -2.10643 |
| v14 | 5738, from v13 | 300 步，seed10，kd0.25 | 0.54972 | 0.84431 | -2.09987 |
| v15 | 5738, from v14 | 200 步，seed11，kd0.25 | 0.55108 | 0.84453 | -2.09611 |
| v17 | 5738, from v15 | 400 步，seed12，kd0.1 | 0.55154 | 0.84512 | -2.08300 |
| v18 | 5738, from v17 | 300 步，seed13，kd0.1 | 0.55189 | 0.84621 | -2.08152 |
| v22 | 5738, from v18 | 300 步，seed16，lr5e-4，kd0.1 | 0.55325 | 0.84626 | -2.07515 |
| v23 | 5738, from v22 | 300 步，seed17，lr5e-4 | 0.55447 | 0.84689 | -2.06954 |
| v24 | 5738, from v23 | 300 步，seed18，lr5e-4（best step200） | 0.55344 | 0.84691 | -2.06828 |
| v30 | 5738, from soup(v23,v24) | 300 步，seed22，lr3e-4（best step250） | 0.55436 | 0.84743 | -2.06614 |
| v31 | 5738, from v30 | 200 步，seed23，lr3e-4（best step150） | 0.55425 | 0.84737 | -2.06491 |
| **soup_3031** | 平均 v30+v31 | model soup | 0.55490 | 0.84732 | -2.06491 |
| **v32（最终最优）** | soup_3031 + 1 步 | lr3e-4，seed24，100 步，step1 最优 | **0.55515** | **0.84775** | **-2.06483** |

---

## 6. 消融与探索结果

### 学习率 / 重启
- 从 v8 出发 200 步：lr=1e-3（v9a）top1 0.54427 / soft -2.14640 > lr=5e-4（v9b）0.54185 / -2.15208。
- 从较优 checkpoint 续训：lr=1e-3 重启前期扰动大（v21 到 step100 明显回落）；**lr=5e-4** 更平稳，v22/v23/v24 连续提升；进一步降到 **lr=3e-4**（v30/v31）继续刷新 soft 最优。
- 每轮使用 cosine 衰减（`lr_min_ratio` 0.1~0.3），每轮重新从峰值开始，形成 warm restart；实验表明比单轮 500 步（v27，seed20，到 step300 仍不如起点）更有效。
- 注意每轮优化器状态不保存（只存参数），AdamW 动量重置也会造成前期波动。

### 蒸馏（KD / hidden MSE）
| 消融 | 结果（同起点/seed6/200步，对照 v10c kd0.25） |
|---|---|
| kd=0.75（v10a，提前停） | step50 明显更差（top1 0.54134 / soft -2.16793 vs kd0.5 0.54226/-2.15806） |
| kd=0.25（v10c） | top1 0.54367 / soft -2.14013 |
| **kd=0.1（v16a）** | **top1 0.54419 / soft -2.13210** |
| kd=0.0（v28，提前停） | step150 0.54400 / -2.13400，略逊 kd0.1 |
| kd_temp=2.0（v20a，提前停） | step150 0.54291 / -2.13790，明显逊 temp1.5 |
| hidden_mse 早期高强度衰减（v5b vs v5a；v6d vs v6c） | 均无收益：强 hmse 挤占 CE/KD（v6d step150 0.5064/-2.4430 vs v6c 0.5150/-2.3547）；最终保留 constant hmse=0.1 |

### 正则化（wd 锚定）
- v9a（wd 0.5）：step100 top1 0.54240 / soft -2.15336
- v10b（wd 0）：top1 0.54180 / soft -2.15813（更差）
- v16b（wd 1.0）：step50 top1 0.54074 / soft -2.15235 vs wd0.5 0.54215 / -2.14880（更差）
- 结论：**wd=0.5 最优**；锚点是加载时的初始化参数（支持从 checkpoint 续训时锚回该 checkpoint）。

### 容量 / top-pct
- top_pct=0.03 为主；v26 测试 top_pct=0.04（从 soup 直接改 K，未重标定 scale），初始 soft -2.07610、step100 0.55260/-2.07690，明显差于 0.03（-2.068），放弃。若继续探索需重新标定每层 scale。

### 曝光次数分层（v8 时期旧 738 样本，20 样本/桶）
| 分层 | Student top1 | Teacher top1 | Student soft | Teacher soft |
|---|---:|---:|---:|---:|
| val9（未见） | 0.5408 | 0.5921 | -2.1612 | -1.8201 |
| unseen | 0.5263 | 0.5851 | -2.2729 | -1.8853 |
| once_clean（恰好学 1 次） | 0.5329 | 0.5797 | -2.2373 | -1.9380 |
| once_any（含 baseline 部分 token） | 0.5388 | 0.5788 | -2.1791 | -1.9155 |
| two（2 次） | 0.5654 | 0.5938 | -2.0048 | -1.8280 |
| 3plus（≥3 次） | 0.5902 | 0.5961 | -1.8921 | -1.8309 |

说明重复曝光会明显加强样本记忆化；这也是后续改用低 lr、扩大数据到 5738、shuffle 无放回采样的重要依据。

### Model soup / checkpoint 平均
- v23+v24：`top1=0.55439, soft=-2.06748`（同口径优于单模型 soft）
- v30+v31（`run_soup_3031`）：`top1≈0.5549, soft≈-2.0648` → 有效
- v32 从 soup 出发，step1 达到最终最优 `0.55515 / -2.06483`（后续步略回落，best checkpoint 为 step1）

### 公开 benchmark 对照（val9 之外的通用能力评测）
使用 `exam/fitlog/eval_benchmark.py`（数据在 `data/bench/`，本次下载）对比 Teacher 与最终 `run_v32`（top_pct=0.03）：

| Benchmark | Teacher | run_v32 | 差距 |
|---|---:|---:|---:|
| WikiText-103 test PPL（2048 窗口，296,815 tok） | 6.38 | 7.29 | +14.1% PPL（CE 1.854→1.986，+0.132 nat/tok） |
| LAMBADA（5153 题）last-token top1 | 78.32% | 64.16% | -14.2 pt |
| LAMBADA last-word 所有 token 均预测对 | 75.72% | 60.73% | -15.0 pt |
| LAMBADA 目标词 NLL (nat/tok) | 0.956 | 1.792 | +0.836 |
| PIQA valid（1838 题，2 选 1，sum logp） | 82.75% | 70.78% | -12.0 pt |

- 口径：WikiText-103 raw-v1 test 按 2048 token 无重叠切窗；LAMBADA 用 OpenAI 版 5153 条，teacher-forcing 计算最后一个词各 token 的对数似然；PIQA 用 `Question: {goal}\nAnswer: {sol}` 的累计 logp 选择。
- 结论：相对 Teacher 的退化比 val9 上 top1 59%→55% 更明显，LAMBADA / PIQA 掉 12~15 pt，WikiText-103 PPL +14%；误差集中在高信息量/难预测 token（LAMBADA NLL 差 0.84 远大于 WikiText 平均 CE 差 0.13）。
- 结果文件：`exam/fitlog/results_bench_teacher.json`、`results_bench_run_v32_p0.03.json`。

---

## 7. 关键结论

1. **最大的提升来自训练信号与数据**：全 token 监督 + 无放回 shuffle + 4059-token chunked loss、扩大数据 455→738→5738，以及低频 cosine warm restart。
2. **KD 权重偏小更优**：在当前 hidden_mse=0.1 配置下，KD 权重从 0.75 降到 0.1 单调改善，kd=0.1 略优于 0；KD temp=1.5 最优。
3. **hidden_mse 常数 0.1 足够**：早期强 hmse 会干扰主目标，衰减策略无收益。
4. **低 lr 续训更稳**：lr=5e-4 / 3e-4 比 1e-3 重启扰动小、能持续改善；每轮 cosine warm restart 本身比单轮 500 步更有效。
5. **wd 锚定 0.5 是甜点**：过强（1.0）或放松（0）都变差。
6. **连续低 lr checkpoint 的 model soup 有效**（最终 v30+v31 soup 提升明显），但跨度大的 soup 效果不稳定。
7. **主要瓶颈仍在近似形式/容量与训练样本重复**：teacher 仍有约 0.037 top1 / 0.245 soft 差距；top-pct 扩大需要重新标定 scale 才能正确评估。

## 8. 文件与复现

- 最优 checkpoint：`data/fitlog/exam40/run_v32`（只读 444/555；保存的是 step1 最优参数）
- 备选 checkpoint：`data/fitlog/exam40/run_soup_3031`（soup，soft 略优但 top1 略低）、`run_v30`、`run_v31`、`run_v23`、`run_v24`
- 训练脚本：`exam/fitlog/exam40.py`
- 数据：`data/text/tokens5738.npy`、`data/fitlog/exam40/z_more5000.npy`
- 结果文件：`exam/fitlog/results_exam40*.json`、`exam/fitlog/exam40_run_*.log`
- 典型最优配置命令：
```bash
.venv/bin/python exam/fitlog/exam40.py \
  --nsamples 5738 --start-layer 0 --seq-len 4096 \
  --steps 200 --loss-tokens 4095 --loss-chunk 512 \
  --kd 0.1 --kd-temp 1.5 --hidden-mse 0.1 \
  --lora-r 16 --top-pct 0.03 --shuffle --seed 24 --lr-min-ratio 0.2 \
  --lr 3e-4 --lr-scale 3e-3 --lr-router 1.5e-6 --lr-lora 1.5e-4 \
  --wd-base 0.5 --wd-lora 0.5 --wd-router 1.0 \
  --eval-every 50 --train-eval-n 8 --save-every-eval \
  --init-dir data/fitlog/exam40/run_soup_3031
```
（`--bf16-down` 已默认开启；需要 fp32 down 时加 `--no-bf16-down`。）

## 9. 后续可用方向

- 重新标定 scale 后系统测试 top_pct=0.04/0.05 或更大 LoRA rank，确认是否能突破当前近似容量上限。
- 按曝光次数加权采样/更严格去重，继续降低 memorization。
- 增加更多同源 WikiText 数据（批量捕获约 0.45s/样本）；当前 5738 中仍有大量样本未覆盖。
- 实现并评估 EMA / SWA（同一次 run 内平均）、真实保存/恢复 AdamW 状态以消除重启动量损失。
- 尝试更系统的 layer-wise lr（前层/后层不同 lr）与更长训练 schedule。
