# pragmatiq / PRAGMA 学习与复现计划

> 本文件是项目「记忆」：新开 agent 应优先阅读这里，再动手改代码或开跑实验。  
> 入口也写在仓库根目录 `AGENTS.md` / `CLAUDE.md`。

## 背景

**目的**：在可复现的开源栈上跑通一定规模的 PRAGMA 式预训练，再用下游任务验证表征是否有效，并摸清如何把合成数据换成自有银行行为数据。

**起点**：论文 *PRAGMA: Revolut Foundation Model*（Ostroukhov et al., arXiv:2604.08649）描述了多源银行事件序列的 foundation model；开源仓 **pragmatiq**（Dynamiq）是其独立实现，用合成数据把「生成 → tokenize → 预训练 → probe/LoRA」整条链路跑通。论文不提供官方代码与绝对指标；本仓也不宣称复现 Revolut 产线数字。

**可比的基础事实**

| 项 | 内容 |
| --- | --- |
| 论文 | arXiv [2604.08649](https://arxiv.org/abs/2604.08649)；本地 PDF：`~/Library/Mobile Documents/com~apple~CloudDocs/references/PRAGMA Revolut Foundation Model.pdf`（21 页） |
| 代码仓 | 本仓库 `pragmatiq/`（Apache-2.0）；公共 API：`synthesize / tokenize / pretrain / finetune / embed / probe` |
| 论文主结果口径 | 相对提升 `(x/baseline − 1)%`；Table 2 对照 **内部 task-specific / 产线模型**（未公开算法与绝对分） |
| 本仓默认验收 | 合成数据上 probe（默认 GBDT）vs **同一分类器的 raw-count baseline**；看 ROC-AUC / PR-AUC 差值 |
| 当前机器环境（h1） | conda-pack 环境 `~/envs/py311`（Python 3.11.15）；`pragmatiq==0.1.0b4`；`torch 2.6.0+cu124`；`cuda_available=True`；计划用 8 卡 |
| 当前大任务状态 | 目标：500k 合成用户 + `medium`（~100M）+ 8 GPU + `max_steps=30000`；**卡在 tokenize 未完成**（缺 `data/tokenized_500k/tokenizer/tokenizer.json`），预训练尚未真正开跑 |

### 论文关键位置（不贴原文，只指路）

| 主题 | 原文位置 | 读什么 |
| --- | --- | --- |
| 问题与动机：多源事件 vs 文本序列化失败 | §1 Introduction | 为何要 KVT + 专用 encoder，而非当纯文本喂 Transformer |
| 数据：事件历史 / profile / 预训练时间窗 | §2.1（含 2.1.1–2.1.3） | `events` + `profiles`（attributes + lifelong）的语义；截断与时间范围 |
| Tokenization：key–value–time、数值/类别/文本、时间变换 | §2.2 | 与仓内 `pragmatiq/data/tokenizer.py` 对应；时间 `8·ln(1+Δt/8)` |
| 模型：Token / Profile / Event / History；TimeRoPE；MLM 与三级 mask | §2.3（2.3.1–2.3.5） | 三编码器 + 3d MLM head；mask 15%/10%/10% + `[UNK]` dropout |
| 工程：packing、动态 batch、截断 caps；算力 | §2.4 | event≤24 tok、profile≤200、≤6500 events；S/M 用 16×H100，**L(1B) 用 32×H100约 2 周** |
| 下游：probe vs LoRA；任务定义 | §3.1–3.2 | credit / fraud / LTV / comms / recurrent / product rec. |
| 主结果与对照 | §3.3 Table 2 | 对照内部产线模型；**未写清 baseline 算法** |
| Ablation：规模、scratch、Emb vs LoRA、profile、uplift、Nemotron、AML | §3.3.1–3.4.5 | AML（Table 9）点明孤立用户表征不够，需图/关系特征 |
| 模型尺寸表 | Table 1 | S/M/L：10M / 100M / 1B；深度 profile/event/history |

### 代码仓关键位置

| 主题 | 路径 |
| --- | --- |
| 架构说明（教学向） | `docs/architecture.md` |
| 公共 API / CLI | `pragmatiq/api.py`，`pragmatiq/cli.py` |
| 数据契约 | `pragmatiq/data/schema.py`，`pragmatiq/validate.py`；README「Using your own data」 |
| 合成数据 | `pragmatiq/data/synthetic/` |
| Tokenizer / packing | `pragmatiq/data/tokenizer.py`，`collate.py`，`sharding.py` |
| 模型 | `pragmatiq/models/{pragmatiq,embeddings,layers,heads,lora,gnn}.py` |
| 训练 | `pragmatiq/training/{pretrainer,masking,probe,finetuner}.py` |
| 配置 | `configs/pretrain.yaml`，`configs/model/{small,medium,large}.yaml`，`configs/data/synthetic.yaml` |
| 换自有数据字段说明 | README「Using your own data」：`events.parquet` / `profiles.parquet` / `transfers.parquet` / `labels/*.parquet` |

## 整体目标

1. **阶段 1 判定**：能否在 8×GPU 上稳定跑完一次「一定规模」预训练（有 checkpoint、loss/MLM acc 曲线、可 `embed`），而不是只跑通 `quickstart` nano 烟测。成功标准：`runs/<name>/checkpoints/last.pt` 存在，且 `pragmatiq embed` 不因 tokenizer/hash 失败。
2. **阶段 2 判定**：同一预训练骨干上，下游 probe（及可选 LoRA）是否稳定优于 raw-count baseline。成功标准：至少 `default_12m` 上 probe PR-AUC 或 ROC-AUC **明显高于**同头 baseline（合成书上 README 示例量级为数个点以上；以当次跑出的表为准，不与论文 Table 2 产线相对值混比）。
3. **阶段 3 判定**：说清自有数据要换成什么 schema、多大规模才有意义、缺哪些字段会伤哪些任务。成功标准：有一份「字段映射 + 最小可训切片」说明，能指向 `validate` 通过的目录布局。

## 实验项目

### 实验一：一定规模预训练（阶段 1）

先把数据与多卡预训练链路跑实：合成足够用户 → tokenize → `medium` 级模型在 8 卡上训到计划步数。这是后面一切下游的前置；当前阻塞点是 tokenize 产物不完整。读结果时先看是否训完与吞吐，再看 loss/MLM acc 是否下降，不与论文绝对指标对比。

**结果记录**

| 运行 | 模型 | 用户数（合成） | 卡数 | max_steps | token_budget | 状态 | 备注 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| quickstart 烟测（参考） | nano | ~2k（若按对话命令） | 1（auto） | 80 | 默认/小 | 环境已具备 CUDA | 仅验证安装 |
| **8gpu_medium_10h（进行中）** | medium（~100M，`configs/model/medium.yaml`） | **500_000** 目标 | **8** | **30_000** | **16_384** | **tokenize 未完成 → 预训练未启动** | 缺 `data/tokenized_500k/tokenizer/tokenizer.json` |
| 论文 PRAGMA-M（对照，不可复现） | 100M | Revolut 私有（207B tokens / 24B events 量级，见 §2.4） | 16×H100 | — | 动态 token budget | 论文已完成 | 仅作量级参照 |

**明细（有结果后补）**

| 运行 | 最终 step | 末次 loss | MLM acc | 约 tok/s（聚合） | checkpoint 路径 | embed 是否成功 |
| --- | --- | --- | --- | --- | --- | --- |
| 8gpu_medium_10h | 待跑 | 待跑 | 待跑 | 待跑 | `runs/8gpu_medium_10h/`（预期） | 待跑 |

<details>
<summary>⚙️ 严格口径（agent 必读；口径变更同步改这里）</summary>

1. **自变量**：合成用户规模、模型档位、`max_steps` / `token_budget` / 可见 GPU 数；**不变量**：PRAGMA 式 MLM 目标与默认 mask 率（`p_token=0.15, p_event=0.10, p_key=0.10, p_unk=0.10`），Muon's+AdamW 默认 LR（见配置）。
2. **数据**：`pragmatiq synth generate --out data/synth_500k --n-users 500000 --seed 0`；再 `pragmatiq tokenize data/synth_500k --out data/tokenized_500k`。预训练输入必须是 tokenize 完成目录（含 `tokenizer/tokenizer.json`）。
3. **模型**：`--model-size medium`（约 100M，对齐论文 Table 1 的 M，非 1B）。
4. **训练配置文件**：`configs/pretrain_8gpu_10h.yaml`（若缺失则按对话约定重建：`max_steps: 30000`, `token_budget: 16384`, `devices: 8`, `warmup_steps: 1500`, `checkpoint_every_min: 30`）。
5. **启动**：`CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 pragmatiq pretrain data/tokenized_500k --name 8gpu_medium_10h --model-size medium --config configs/pretrain_8gpu_10h.yaml`。Fabric DDP，`devices: 8`；中断用 `--resume auto`。
6. **环境**：激活 `source ~/envs/py311/bin/activate`（或 `conda activate py311` 若已 symlink）；确认 `torch.cuda.is_available()` 与 `device_count()==8`。驱动偏旧时不可用 cu130；当前可用 `2.6.0+cu124`。
7. **成功定义**：存在 `runs/8gpu_medium_10h/checkpoints/last.pt`；`pragmatiq embed data/tokenized_500k --run runs/8gpu_medium_10h ...` 能写出 embedding parquet。
8. **不做**：本阶段不追求对齐论文 Table 2 相对涨幅；不默认上 `large`/1B；不依赖 flash-attn（可选）。
9. **阻塞处理**：若报缺 `tokenizer.json`，先检查 `data/synth_500k` 是否完整，再重跑 tokenize，禁止在残缺 shard 上 pretrain。

</details>

### 实验二：下游任务验证训练有效（阶段 2）

预训练完成后，用冻结表征 + probe（必要时再 LoRA）看是否学到比原始计数更有用的用户向量。优先信用违约标签 `default_12m`，再扩展 churn / LTV 等合成标签。读表时只和**同一次数据、同一 probe 头**的 raw-count baseline 比，不和论文内部产线 baseline 比。

**结果记录**

| 模型/设定 | default_12m ROC-AUC | default_12m PR-AUC | vs baseline（ROC） | vs baseline（PR） | 备注 |
| --- | --- | --- | --- | --- | --- |
| raw-count baseline（同 GBDT 头） | 待跑 | 待跑 | — | — | 基线 |
| 8gpu_medium_10h + probe（gbdt） | 待跑 | 待跑 | 待跑 | 待跑 | 主验证 |
| 8gpu_medium_10h + LoRA（可选） | 待跑 | 待跑 | 待跑 | 待跑 | 二级 |

**明细（有结果后补）**

| 评估标签 | probe_auc | baseline_auc | probe_prauc | baseline_prauc | 标签路径 |
| --- | --- | --- | --- | --- | --- |
| default_12m | 待跑 | 待跑 | 待跑 | 待跑 | `data/synth_500k/labels/default_12m.parquet` |

<details>
<summary>⚙️ 严格口径（agent 必读；口径变更同步改这里）</summary>

1. **自变量**：下游适配方式（probe / LoRA）与标签任务；**不变量**：阶段 1 同一 run 的骨干与 tokenizer。
2. **命令**：`pragmatiq probe data/tokenized_500k --run runs/8gpu_medium_10h --label data/synth_500k/labels/default_12m.parquet`；可选 `pragmatiq finetune ... --config configs/finetune/credit.yaml`。
3. **标签**：合成器写出的 forecast 标签；含 `user_id, eval_ts, label`；embed/probe 时按 `eval_ts` 截断历史（仓内已实现）。
4. **主指标**：ROC-AUC 与 PR-AUC；低患病率任务以 PR-AUC 为主叙述。
5. **不做**：不把合成 AUC 写成「复现论文 Table 2」；AML 图实验单列，不作为阶段 2 主判定。
6. **依赖**：实验一 checkpoint + 完整 tokenized 目录。

</details>

### 实验三：数据样式、规模与自有数据替换（阶段 3）

弄清仓内合成数据长什么样、多大规模在训，以及换成自有数据时最小契约是什么。重点是 schema 与时间截断语义，而不是一次灌入全量仓。读完应能回答：四类 parquet 各要哪些列、`fields` 怎么扁平化、缺 lifelong/transfers 时哪些实验仍可做。

**结果记录**

| 检查项 | 状态 | 结论摘要 |
| --- | --- | --- |
| 合成 `events/profiles/labels` 字段与样例行 | 待做 | |
| 500k 用户 tokenize 后 token/用户分布 | 待做 | |
| 自有数据 → schema 映射草案 | 待做 | |
| `pragmatiq validate` 在自有小样上 | 待做 | |

**明细（有结果后补）**

| 数据源 | n_users | 平均 events/user | 平均 tokens/user | validate | 备注 |
| --- | --- | --- | --- | --- | --- |
| synth_500k | 待测 | 待测 | 待测 | 待测 | |
| 自有切片（名待定） | 待测 | 待测 | 待测 | 待测 | |

<details>
<summary>⚙️ 严格口径（agent 必读；口径变更同步改这里）</summary>

1. **自变量**：数据来源（合成 vs 自有）与切片规模；**不变量**：`pragmatiq/data/schema.py` 契约与 tokenizer 拟合流程。
2. **必需文件**：
   - `events.parquet`：`user_id` (str), `ts` (timestamp[us]), `source` ∈ {transaction, app, trading, communication}, `fields` map&lt;string,string&gt;
   - `profiles.parquet`：`user_id`, `as_of`, `attributes` map, `lifelong` list&lt;struct&lt;key,ts&gt;&gt;
   - 可选 `transfers.parquet`：AML/GNN 用
   - 可选 `labels/*.parquet`：`user_id, eval_ts, label`（或 AML 的 `observed_through`）
3. **替换步骤**：自有导出 → 目录布局对齐合成出盘 → `pragmatiq validate` → `tokenize` → `pretrain`；tokenizer 必须与 run 一致（hash mismatch 会拒绝）。
4. **文档权威**：字段级 SQL 示例与说明以 README「Using your own data」为准；架构以 `docs/architecture.md` 为准。
5. **不做**：阶段 3 不要求一次达到论文 24B events；先定「可训最小切片」与字段映射。
6. **依赖**：阶段 1 跑通有助于知道「多大规模 / 多少 step」在本机 8 卡上的墙钟与显存现实。

</details>

## Todo

- [ ] 确认 `data/synth_500k` 是否已完整生成；缺则重跑 `pragmatiq synth generate --out data/synth_500k --n-users 500000 --seed 0 --n-workers 32`
- [ ] 重跑并完成 `pragmatiq tokenize data/synth_500k --out data/tokenized_500k --n-workers 32`，确认存在 `data/tokenized_500k/tokenizer/tokenizer.json`
- [ ] 确认 `configs/pretrain_8gpu_10h.yaml` 存在且 `devices: 8`；缺失则按实验一口径重建
- [ ] 启动 8 卡预训练 `8gpu_medium_10h`；用 `nvidia-smi` 与 `runs/8gpu_medium_10h/metrics.jsonl` 确认在用 GPU，并把吞吐/step 回填实验一明细表
- [ ] 预训练结束后：`embed` + `probe`（`default_12m`），把 AUC 回填实验二表格
- [ ] （可选）同一 run 上再跑 churn/LTV 多任务 probe 或 credit LoRA
- [ ] 阅读并笔记：合成样例行 + README 自有数据契约；起草「自有字段 → events/profiles」映射表（实验三）
- [ ] 若有自有小样：跑通 `pragmatiq validate`，记录规模与缺口

---

### Agent 接手备忘

- 小赢 pip：`https://pip.xiaoying.io/xy/simple`
- 环境：`source ~/envs/py311/bin/activate`；列表里可能需 `ln -s ~/envs/py311 ~/.conda/envs/py311`
- 驱动 CUDA 12.4 → 不要用 cu130 torch；当前可用 `2.6.0+cu124`
- 论文产线 baseline **未公开实现细节**；本仓对比用 raw-count baseline
- 更新本计划时：改表格 + 勾 Todo；口径变更只改对应 `<details>`
