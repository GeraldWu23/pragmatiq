# pragmatiq / PRAGMA 学习与复现计划

> 本文件是项目「记忆」：新开 agent 应优先阅读这里，再动手改代码或开跑实验。  
> 入口也写在仓库根目录 `AGENTS.md` / `CLAUDE.md`。

## 背景

**目的**：在可复现的开源栈上跑通一定规模的 PRAGMA 式预训练，再用下游任务验证表征是否有效，并摸清如何把合成数据换成自有银行行为数据。

**起点**：论文 *PRAGMA: Revolut Foundation Model*（Ostroukhov et al., arXiv:2604.08649）描述了多源银行事件序列的 foundation model；开源仓 **pragmatiq**（Dynamiq）是其独立实现，用合成数据把「生成 → tokenize → 预训练 → probe/LoRA」整条链路跑通。论文不提供官方代码与绝对指标；本仓也不宣称复现 Revolut 产线数字。

**可比的基础事实**


| 项                | 内容                                                                                                                                                                |
| ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 论文               | arXiv [2604.08649](https://arxiv.org/abs/2604.08649)；本地 PDF：`~/Library/Mobile Documents/com~apple~CloudDocs/references/PRAGMA Revolut Foundation Model.pdf`（21 页） |
| 代码仓              | 本仓库 `pragmatiq/`（Apache-2.0）；公共 API：`synthesize / tokenize / pretrain / finetune / embed / probe`                                                                 |
| 论文主结果口径          | 相对提升 `(x/baseline − 1)%`；Table 2 对照 **内部 task-specific / 产线模型**（未公开算法与绝对分）                                                                                        |
| 本仓默认验收           | 合成数据上 probe（默认 GBDT）vs **同一分类器的 raw-count baseline**；看 ROC-AUC / PR-AUC 差值                                                                                        |
| 当前机器环境（3.3 / h1） | 10.131.3.3；conda-pack 环境 `~/envs/py311`（Python 3.11.15）；`pragmatiq==0.1.0b4`；`torch 2.6.0+cu124`；8×A100-SXM4-80GB                                                 |
| 当前大任务状态          | **阶段 1 预训练已完成**：`runs/8gpu_medium_10h` 训满 `max_steps=30000`，`checkpoints/last.pt` 存在（~646MB，2026-08-05）；**阶段 2（embed + probe）尚未跑**                                |


### 论文关键位置（不贴原文，只指路）


| 主题                                                          | 原文位置                | 读什么                                                                          |
| ----------------------------------------------------------- | ------------------- | ---------------------------------------------------------------------------- |
| 问题与动机：多源事件 vs 文本序列化失败                                       | §1 Introduction     | 为何要 KVT + 专用 encoder，而非当纯文本喂 Transformer                                     |
| 数据：事件历史 / profile / 预训练时间窗                                  | §2.1（含 2.1.1–2.1.3） | `events` + `profiles`（attributes + lifelong）的语义；截断与时间范围                      |
| Tokenization：key–value–time、数值/类别/文本、时间变换                   | §2.2                | 与仓内 `pragmatiq/data/tokenizer.py` 对应；时间 `8·ln(1+Δt/8)`                       |
| 模型：Token / Profile / Event / History；TimeRoPE；MLM 与三级 mask  | §2.3（2.3.1–2.3.5）   | 三编码器 + 3d MLM head；mask 15%/10%/10% + `[UNK]` dropout                        |
| 工程：packing、动态 batch、截断 caps；算力                              | §2.4                | event≤24 tok、profile≤200、≤6500 events；S/M 用 16×H100，**L(1B) 用 32×H100约 2 周** |
| 下游：probe vs LoRA；任务定义                                       | §3.1–3.2            | credit / fraud / LTV / comms / recurrent / product rec.                      |
| 主结果与对照                                                      | §3.3 Table 2        | 对照内部产线模型；**未写清 baseline 算法**                                                 |
| Ablation：规模、scratch、Emb vs LoRA、profile、uplift、Nemotron、AML | §3.3.1–3.4.5        | AML（Table 9）点明孤立用户表征不够，需图/关系特征                                               |
| 模型尺寸表                                                       | Table 1             | S/M/L：10M / 100M / 1B；深度 profile/event/history                               |


### 代码仓关键位置


| 主题                  | 路径                                                                                                           |
| ------------------- | ------------------------------------------------------------------------------------------------------------ |
| 架构说明（教学向）           | `docs/architecture.md`                                                                                       |
| 公共 API / CLI        | `pragmatiq/api.py`，`pragmatiq/cli.py`                                                                        |
| 数据契约                | `pragmatiq/data/schema.py`，`pragmatiq/validate.py`；README「Using your own data」                               |
| 合成数据                | `pragmatiq/data/synthetic/`                                                                                  |
| Tokenizer / packing | `pragmatiq/data/tokenizer.py`，`collate.py`，`sharding.py`                                                     |
| 模型                  | `pragmatiq/models/{pragmatiq,embeddings,layers,heads,lora,gnn}.py`                                           |
| 训练                  | `pragmatiq/training/{pretrainer,masking,probe,finetuner}.py`                                                 |
| 配置                  | `configs/pretrain.yaml`，`configs/model/{small,medium,large}.yaml`，`configs/data/synthetic.yaml`              |
| 换自有数据字段说明           | README「Using your own data」：`events.parquet` / `profiles.parquet` / `transfers.parquet` / `labels/*.parquet` |


## 整体目标

1. **阶段 1 判定**：能否在 8×GPU 上稳定跑完一次「一定规模」预训练（有 checkpoint、loss/MLM acc 曲线、可 `embed`），而不是只跑通 `quickstart` nano 烟测。成功标准：`runs/<name>/checkpoints/last.pt` 存在，且 `pragmatiq embed` 不因 tokenizer/hash 失败。
2. **阶段 2 判定**：同一预训练骨干上，下游 probe（及可选 LoRA）是否稳定优于 raw-count baseline。成功标准：至少 `default_12m` 上 probe PR-AUC 或 ROC-AUC **明显高于**同头 baseline（合成书上 README 示例量级为数个点以上；以当次跑出的表为准，不与论文 Table 2 产线相对值混比）。
3. **阶段 3 判定**：说清自有数据要换成什么 schema、多大规模才有意义、缺哪些字段会伤哪些任务。成功标准：有一份「字段映射 + 最小可训切片」说明，能指向 `validate` 通过的目录布局。

## 实验项目

### 实验一：一定规模预训练（阶段 1）

先把数据与多卡预训练链路跑实：合成足够用户 → tokenize → `medium` 级模型在 8 卡上训到计划步数。这是后面一切下游的前置。读结果时先看是否训完与吞吐，再看 loss/MLM acc 是否下降，不与论文绝对指标对比。

**结果记录**


| 运行                   | 模型                                      | 用户数（合成）                                        | 卡数              | max_steps  | token_budget    | 状态                | 备注                                                   |
| -------------------- | --------------------------------------- | ---------------------------------------------- | --------------- | ---------- | --------------- | ----------------- | ---------------------------------------------------- |
| quickstart 烟测（参考）    | nano                                    | ~2k（若按对话命令）                                    | 1（auto）         | 80         | 默认/小            | 环境已具备 CUDA        | 仅验证安装                                                |
| **8gpu_medium_10h**  | medium（~100M，`dim=512` / depths 3–16–6） | **500_000**（`n_events≈547M`）                   | **8×A100-80GB** | **30_000** | **16_384**      | **已完成（训满 steps）** | 机器 3.3；`meta.json` seed=0；tokenizer_hash=`d935fb24…` |
| 论文 PRAGMA-M（对照，不可复现） | 100M                                    | Revolut 私有（207B tokens / 24B events 量级，见 §2.4） | 16×H100         | —          | 动态 token budget | 论文已完成             | 仅作量级参照                                               |


**明细**


| 运行              | 最终 step   | 末次 loss   | MLM acc                          | 约 tok/s（聚合）                                       | checkpoint 路径                                      | embed 是否成功                                                                                 |
| --------------- | --------- | --------- | -------------------------------- | ------------------------------------------------- | -------------------------------------------------- | ------------------------------------------------------------------------------------------ |
| 8gpu_medium_10h | **30000** | **1.762** | **0.698**（峰值 0.839 @ step 16160） | **~9.0×10⁴**（warmup 后均值；末次 ~8.8×10⁴；峰值 ~2.25×10⁵） | `runs/8gpu_medium_10h/checkpoints/last.pt`（~646MB） | **全历史 embed 已落盘** `embeddings_500k.parquet`（~1.5GB；**无 eval_ts 截断**，不可直接用于 forecast probe） |


⚙️ 严格口径（agent 必读；口径变更同步改这里）

1. **自变量**：合成用户规模、模型档位、`max_steps` / `token_budget` / 可见 GPU 数；**不变量**：PRAGMA 式 MLM 目标与默认 mask 率（`p_token=0.15, p_event=0.10, p_key=0.10, p_unk=0.10`），Muon's+AdamW 默认 LR（见配置）。
2. **数据**：`pragmatiq synth generate --out data/synth_500k --n-users 500000 --seed 0`；再 `pragmatiq tokenize data/synth_500k --out data/tokenized_500k`。预训练输入必须是 tokenize 完成目录（含 `tokenizer/tokenizer.json`）。
3. **模型**：`--model-size medium`（约 100M，对齐论文 Table 1 的 M，非 1B）。
4. **训练配置文件**：`configs/pretrain_8gpu_10h.yaml`（若缺失则按对话约定重建：`max_steps: 30000`, `token_budget: 16384`, `devices: 8`, `warmup_steps: 1500`, `checkpoint_every_min: 30`）。
5. **启动**：`CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 pragmatiq pretrain data/tokenized_500k --name 8gpu_medium_10h --model-size medium --config configs/pretrain_8gpu_10h.yaml`。Fabric DDP，`devices: 8`；中断用 `--resume auto`。
6. **环境**：激活 `source ~/envs/py311/bin/activate`（或 `conda activate py311` 若已 symlink）；确认 `torch.cuda.is_available()` 与 `device_count()==8`。驱动偏旧时不可用 cu130；当前可用 `2.6.0+cu124`。
7. **成功定义**：存在 `runs/8gpu_medium_10h/checkpoints/last.pt`；`pragmatiq embed data/tokenized_500k --run runs/8gpu_medium_10h ...` 能写出 embedding parquet。
8. **不做**：本阶段不追求对齐论文 Table 2 相对涨幅；不默认上 `large`/1B；不依赖 flash-attn（可选）。
9. **阻塞处理**：若报缺 `tokenizer.json`，先检查 `data/synth_500k` 是否完整，再重跑 tokenize，禁止在残缺 shard 上 pretrain。

### 实验二：下游任务验证训练有效（阶段 2）

预训练完成后，用冻结表征 + probe（必要时再 LoRA）看是否学到比原始计数更有用的用户向量。优先信用违约标签 `default_12m`，再扩展 churn / LTV 等合成标签。读表时只和**同一次数据、同一 probe 头**的 raw-count baseline 比，不和论文内部产线 baseline 比。

**结果记录**


| 模型/设定                         | default_12m ROC-AUC | default_12m PR-AUC | vs baseline（ROC） | vs baseline（PR） | 备注  |
| ----------------------------- | ------------------- | ------------------ | ---------------- | --------------- | --- |
| raw-count baseline（同 GBDT 头）  | 待跑                  | 待跑                 | —                | —               | 基线  |
| 8gpu_medium_10h + probe（gbdt） | 待跑                  | 待跑                 | 待跑               | 待跑              | 主验证 |
| 8gpu_medium_10h + LoRA（可选）    | 待跑                  | 待跑                 | 待跑               | 待跑              | 二级  |


**明细（有结果后补）**


| 评估标签        | probe_auc | baseline_auc | probe_prauc | baseline_prauc | 标签路径                                         |
| ----------- | --------- | ------------ | ----------- | -------------- | -------------------------------------------- |
| default_12m | 待跑        | 待跑           | 待跑          | 待跑             | `data/synth_500k/labels/default_12m.parquet` |


⚙️ 严格口径（agent 必读；口径变更同步改这里）

1. **自变量**：下游适配方式（probe / LoRA）与标签任务；**不变量**：阶段 1 同一 run 的骨干与 tokenizer。
2. **命令**：`pragmatiq probe data/tokenized_500k --run runs/8gpu_medium_10h --label data/synth_500k/labels/default_12m.parquet`；可选 `pragmatiq finetune ... --config configs/finetune/credit.yaml`。
3. **标签**：合成器写出的 forecast 标签；含 `user_id, eval_ts, label`；embed/probe 时按 `eval_ts` 截断历史（仓内已实现）。
4. **主指标**：ROC-AUC 与 PR-AUC；低患病率任务以 PR-AUC 为主叙述。
5. **不做**：不把合成 AUC 写成「复现论文 Table 2」；AML 图实验单列，不作为阶段 2 主判定。
6. **依赖**：实验一 checkpoint + 完整 tokenized 目录。

### 实验三：数据样式、规模与自有数据替换（阶段 3）

弄清仓内合成数据长什么样、多大规模在训，以及换成自有数据时最小契约是什么。重点是 schema 与时间截断语义，而不是一次灌入全量仓。读完应能回答：四类 parquet 各要哪些列、`fields` 怎么扁平化、缺 lifelong/transfers 时哪些实验仍可做。

**结果记录**


| 检查项                                | 状态  | 结论摘要 |
| ---------------------------------- | --- | ---- |
| 合成 `events/profiles/labels` 字段与样例行 | 待做  |      |
| 500k 用户 tokenize 后 token/用户分布      | 待做  |      |
| 自有数据 → schema 映射草案                 | 待做  |      |
| `pragmatiq validate` 在自有小样上        | 待做  |      |


**明细（有结果后补）**


| 数据源        | n_users | 平均 events/user | 平均 tokens/user | validate | 备注  |
| ---------- | ------- | -------------- | -------------- | -------- | --- |
| synth_500k | 待测      | 待测             | 待测             | 待测       |     |
| 自有切片（名待定）  | 待测      | 待测             | 待测             | 待测       |     |


⚙️ 严格口径（agent 必读；口径变更同步改这里）

1. **自变量**：数据来源（合成 vs 自有）与切片规模；**不变量**：`pragmatiq/data/schema.py` 契约与 tokenizer 拟合流程。
2. **必需文件**：
  - `events.parquet`：`user_id` (str), `ts` (timestamp[us]), `source` ∈ {transaction, app, trading, communication}, `fields` map<string,string>
  - `profiles.parquet`：`user_id`, `as_of`, `attributes` map, `lifelong` list<struct<key,ts>>
  - 可选 `transfers.parquet`：AML/GNN 用
  - 可选 `labels/*.parquet`：`user_id, eval_ts, label`（或 AML 的 `observed_through`）
3. **替换步骤**：自有导出 → 目录布局对齐合成出盘 → `pragmatiq validate` → `tokenize` → `pretrain`；tokenizer 必须与 run 一致（hash mismatch 会拒绝）。
4. **文档权威**：字段级 SQL 示例与说明以 README「Using your own data」为准；架构以 `docs/architecture.md` 为准。
5. **不做**：阶段 3 不要求一次达到论文 24B events；先定「可训最小切片」与字段映射。
6. **依赖**：阶段 1 跑通有助于知道「多大规模 / 多少 step」在本机 8 卡上的墙钟与显存现实。

### 实验四：自有数据 byo_500k（XY `*_0811` → 可训切片）

用全量 `events_0811` / `profiles_0811` 抽 **50 万用户及其完整事件历史**，前处理后通过 `validate → tokenize →` 短/正式预训练，验证自有信贷行为数据能否接进 pragmatiq。读结果时先看契约与链路是否通，再看 loss/吞吐；不与论文 24B events 比绝对规模。

**全量对照（已确认 metadata）**


| 文件          | 路径                                                  | 规模                                                 |
| ----------- | --------------------------------------------------- | -------------------------------------------------- |
| events      | `/ldata/share_data/pragmatiq/events_0811.parquet`   | 22.2 GB，≈22.84 亿行                                  |
| profiles    | `/ldata/share_data/pragmatiq/profiles_0811.parquet` | 11.4 GB，≈4030 万行                                   |
| raw 抽样（已完成） | `/ldata/share_data/pragmatiq/byo_500k_raw/`         | `scripts/sample_byo_users.py`；profiles/events 分片   |
| 前处理产物       | `/ldata/share_data/pragmatiq/byo_500k/`             | `events.parquet` + `profiles.parquet`（validate OK） |


**运行记录（按时间顺序；机器 10.131.3.3，env `~/envs/py311`）**


| #   | 日期    | 命令 / 动作                                                                                                                                                  | 耗时                       | 结果                                                                                                                                     |
| --- | ----- | -------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------ | -------------------------------------------------------------------------------------------------------------------------------------- |
| 1   | 08-14 | notebook 06 Chapter A：抽 10M events + 1M profiles 做字段审计                                                                                                   | 分钟级                      | 确认 events 全量 22.84 亿行 / profiles 4030 万行；source 只有 `action/apply/repay/adj_limit`，无新增映射需求                                              |
| 2   | 08-14 | notebook 06 §8：`fields` key 全清单 + 每 key 2 个样例                                                                                                            | 分钟级                      | 共 21 个 key；确认唯一时间串是 `plan_date`，唯一类 UID 是 `apply_id`                                                                                   |
| 3   | 08-14 | `python scripts/sample_byo_users.py --n-users 500000 --seed 0 --out /ldata/share_data/pragmatiq/byo_500k_raw`                                            | **28.5 min**（1712 s）     | 499_924 users / 28_508_335 events / 15 shards；`manifest.json` 已写                                                                       |
| 4   | 08-14 | `python scripts/byo_preprocess.py --raw-dir …byo_500k_raw --out-dir …byo_500k`                                                                           | 约 5 min                  | 写出 `events.parquet` + `profiles.parquet`（但 dtype 不合契约）                                                                                 |
| 5   | 08-14 | `validate_dataset('…/byo_500k')`                                                                                                                         | 秒级                       | **FAILED 5 errors**：`user_id`/`source` 为 `large_string`，`fields`/`attributes` 为嵌套 `list` 而非 `map`                                      |
| 6   | 08-14 | 修 `byo_preprocess.py`：显式按 `EVENTS_SCHEMA`/`PROFILES_SCHEMA` 建表 + 新增 `--recast-only`；`python scripts/byo_preprocess.py --recast-only --out-dir …byo_500k` | 分钟级                      | dtype 修正完成，无需重跑前处理逻辑                                                                                                                   |
| 7   | 08-14 | `validate_dataset('…/byo_500k')`（默认 `max_rows=2_000_000`）                                                                                                | 秒级                       | **OK 0 error / 1 warn**（warn = 只查了前 200 万行）                                                                                            |
| 8   | 08-14 | `validate_dataset('…/byo_500k', max_rows=None)` 全量                                                                                                       | 分钟级                      | **OK 0 error**；排序 / 用户连续性 / source 合法性全量通过                                                                                             |
| 9   | 08-14 | `pragmatiq tokenize /ldata/share_data/pragmatiq/byo_500k --out data/tokenized_byo_500k --n-workers 8`                                                    | **6.0 min**（1380 user/s） | tokenizer：**129 keys / vocab 6367**（290 BPE）；**126 shards**，`total_tokens=129_361_106`（仅事件），`total_events=28_348_418`；hash=`e869952f…` |


**结果记录**


| 步骤                                   | 状态  | 备注                                                                                                                               |
| ------------------------------------ | --- | -------------------------------------------------------------------------------------------------------------------------------- |
| 抽 50 万用户 + 流式滤事件/profiles 分片         | 完成  | `byo_500k_raw/`：499924 users，28508335 events，15 shards；seed=0                                                                    |
| 前处理 → `byo_500k/`（单文件或可 validate 目录） | 完成  | `ByoPreprocessor` → `/ldata/share_data/pragmatiq/byo_500k/`                                                                      |
| `pragmatiq validate`                 | 通过  | 0 error（含 `max_rows=None` 全量 2850 万行）；写出前需用 `EVENTS/PROFILES_SCHEMA` 显式建表，否则 pandas 回写成 `large_string`/`list` 会报 5 个 dtype error |
| `tokenize`                           | 完成  | `data/tokenized_byo_500k`：126 shards / vocab 6367 / 129.4M 事件 token（+ ≈55M profile token，manifest 不计）；6 min                      |
| pretrain / embed 烟测                  | 进行中 | 先 **small**：`configs/pretrain_byo_small.yaml`（`max_steps=3000`，`devices=8`，`token_budget=16384`）≈2.1 epoch                       |


**明细（有结果后补）**


| 数据源          | n_users | events 行数  | validate | tokenize | 备注                                                                                          |
| ------------ | ------- | ---------- | -------- | -------- | ------------------------------------------------------------------------------------------- |
| synth_500k   | 500_000 | ≈547M      | OK       | OK       | 合成基线                                                                                        |
| byo_500k_raw | 499_924 | 28_508_335 | —        | —        | 未前处理；15 shards                                                                              |
| byo_500k     | 499_924 | 28_508_335 | OK       | OK       | ≈57 events/user；**实测 4.56 token/event**；预算 token/epoch ≈ **185M**（129.4M 事件 + ≈55M profile） |


**全量规模外推（若 `*_0811` 全部用上）**


| 量             | 数值                    | 依据                                                                             |
| ------------- | --------------------- | ------------------------------------------------------------------------------ |
| users         | 40_298_932            | profiles 全量行数                                                                  |
| events        | 2_284_001_501         | events 全量行数                                                                    |
| 事件 token      | ≈ **10.4B**           | 22.84 亿 × 4.56                                                                 |
| profile token | ≈ **4.4B**            | 4030 万 × ≈110                                                                  |
| **合计**        | ≈ **15B token/epoch** | 论文 207B 的 ~7%                                                                  |
| 适配模型          | **medium（100M）**      | 20 tok/param 需 ≈2B ⇒ 全量可喂 7.5 epoch；large(1B) 需 ≈20B（不足）且 8×A100 单 epoch ≈17 天 |


⚙️ 严格口径（agent 必读；口径变更同步改这里）

1. **自变量**：用户子集 seed/规模与前处理规则；**不变量**：全量 `*_0811` 只读；抽样脚本 `scripts/sample_byo_users.py`。
2. **抽样**：先 profiles 抽 N 用户 → `user_set`；events `iter_batches` + `is_in` 滤全历史；禁止先抽散落 events。输出分片目录，不全量进 RAM。
3. **events 前处理（raw → 可训）**——实现类 `scripts/byo_preprocess.py`::`ByoPreprocessor`：
  - `source`：原值写入 `fields.xy_business_type`；映射 `action→app`，`repay→transaction`，`apply/adj_limit→communication`。
  - **丢** `apply_id`。
  - **时间 value（已定）**：`plan_date` **不要**原样保留；一律用相对事件 `ts` 的 `**days_diff` 形式**（数值天字符串）表征——若行上已有可靠 `days_diff` 则保留并丢 `plan_date`；若无则由 `plan_date - ts` 算出再写入 `days_diff` 后丢 `plan_date`。其它日期类 value 待人工过目后再同样处理。
  - 保留有限枚举 `product_id` 与数值金额类字段；fields 值全部 stringify。
  - 全表 `ORDER BY (user_id, ts)`，用户行连续后写出。
4. **profiles**（同 `ByoPreprocessor`）：`xy_user_id`→`user_id`；默认丢 attributes `birthday`/`UPPA007`/`UPPA008`，并由 `birthday+as_of` 派生 `age_years`；与 events 用户对齐。
5. **落盘**：`ByoPreprocessor.transform_raw_dir(raw, out)` → `out/{events,profiles}.parquet`；建议 `/ldata/share_data/pragmatiq/byo_500k/`。
6. **时间语义**：论文 temporal（TimeRoPE / 日历 / Δt）只吃事件列 `ts` 与 profile `lifelong.ts`；**fields 的 value 即使是日期串也不会走 temporal 通道**——见下文「时间 value」约定。
7. **不做**：本实验不要求 labels/probe（无标签则停在 embed）；不改 Git remote；不宣称复现论文 Table 2。
8. **命令骨架**：`pragmatiq validate <dir>` → `pragmatiq tokenize <dir> --out ...` → `pragmatiq pretrain ...`（勿对自有数据直接 `quickstart`）。
9. **写盘 dtype（踩过坑）**：`pd.DataFrame` → parquet 不能走 `pa.Table.from_pandas`，会得到 `large_string` + 嵌套 `list`，validate 直接 5 个 error。必须用 `byo_preprocess.events_df_to_arrow` / `profiles_df_to_arrow` 按 `EVENTS_SCHEMA`/`PROFILES_SCHEMA` 显式建表；已有产物可用 `--recast-only` 只修类型。
10. **validate 默认只查前 200 万行**：结论以 `max_rows=None` 全量那次为准。
11. **规模估算（用于定 `max_steps`）**：≈57 events/user，每事件 ≈8 tokens → events ≈230M tok，profiles ≈75M tok，合计 **≈0.3B tokens/epoch**；8 卡 `token_budget=16384` ⇒ **131_072 tokens/step**，即 1 epoch ≈ **2_290 steps**。`configs/pretrain_8gpu_10h.yaml` 的 30_000 steps ≈ 3.9B tok ≈ **13 epoch**；若只要 ~2B tok 则改 `max_steps: 15000`（CLI 无 `--max-steps`）。
12. **wandb 落盘位置**：代码里 `wandb.init(dir=run_dir)`，`WANDB_DIR` 无效 → `runs/<name>/wandb/`（离线为 `offline-run-`*）。务必带 `WANDB_MODE=offline`：在线模式若无外网，`wandb.init` 异常被 `MetricLogger` 静默吞掉，会以为在记其实没记。

### 实验五：全量自有数据 + 留出评估集（byo_full，medium）

**背景**：实验四证明链路可用，但 small（10M）在 byo_500k 上 step 400 就走平（loss≈1.4、mlm_acc≈0.91），是模型容量/数据熵到顶而非表征变好——这份数据的 MLM 任务偏易（129 keys / vocab 6367 / 4.56 token per event）。因此上全量 + medium，并第一次划出**用户级留出集**。

**目标**：全量 4030 万用户中留出 **100 万用户**（考虑只有放款件有标签，可用评估样本要打折），其余训练一个 medium（~100M）。评估集用途是下游 probe/finetune 的干净验证与 tokenizer 防泄漏，**不是** pretrain 的 val loss（`TrainConfig` 无 `val_`* 字段，pretrain 只记训练指标）。


| 项                  | 值                                                                                                                                                                  |
| ------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 源数据                | `events_0811.parquet`（22.2GB / 2_284_001_501 行）、`profiles_0811.parquet`（11.4GB / 40_298_932 行）                                                                     |
| 划分                 | seed=0，排序去重后置换取前 100 万为 eval；`user_ids_{train,eval}.parquet` 落盘                                                                                                    |
| 产物                 | `/ldata/share_data/pragmatiq/byo_full_{train,eval}/{events,profiles}.parquet`                                                                                      |
| tokenized          | `/ldata/share_data/pragmatiq/tokenized_byo_full_{train,eval}`（放 `/ldata`：LMDB 约 150GB，`/home` 只剩 742G）                                                             |
| 模型                 | medium（`dim=512`，depths 3/16/6），`configs/pretrain_byo_medium.yaml`                                                                                                 |
| 预计                 | 前处理 ~1h，tokenize ~3h，预训练 50_000 steps ≈ **0.8 epoch ≈ 24h**                                                                                                        |
| 实测 tokenize（train） | profile store 1h43m（39_298_932 行，map 150GiB）+ encode 6h59m（1562 user/s，32 workers）                                                                                 |
| 实测产物（train）        | 39_298_932 users / 9_597 shards / **10_128_785_255 event tokens** / 2_218_571_644 events / vocab 6340；`tokenizer_hash=4e21ab2a…9fac8`                              |
| 标签覆盖（eval）         | 100 万用户中 **98_824 有标签**（9.88%），正样本 9_527（prevalence 9.64%），每用户恰好 1 个申请件；`eval_ts` 跨 2025 全年                                                                        |
| 实测 probe（eval）     | `byo_full_medium` + gbdt：ROC **0.597** / PR **0.127** vs raw-count **0.560 / 0.112**（n_test=29_648，prevalence=0.0964）。业务口径：0.60 已是可用的补充信号，用途是给现有特征加一组变量，不是单模型取代申请分 |


**运行步骤（按序；每一相位可单独重跑）**


| #   | 命令                                                                                                                                                                                | 说明                                                            |
| --- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| 1   | `python scripts/byo_full_prepare.py --n-eval 1000000 --n-procs 16`                                                                                                                | 五个相位 `split,scatter,transform,concat,profiles`；`--phases` 可选跑 |
| 2   | `pragmatiq validate /ldata/share_data/pragmatiq/byo_full_train`（eval 同）                                                                                                           | 默认只查前 200 万行；结论以 `max_rows=None` 为准                           |
| 3   | `pragmatiq tokenize …/byo_full_train --out …/tokenized_byo_full_train --n-workers 32`                                                                                             | 只在 train 上拟合 tokenizer                                        |
| 4   | `pragmatiq tokenize …/byo_full_eval --out …/tokenized_byo_full_eval --tokenizer-dir …/tokenized_byo_full_train/tokenizer`                                                         | 复用 tokenizer，hash 一致                                          |
| 5   | `WANDB_MODE=offline CUDA_VISIBLE_DEVICES=0..7 pragmatiq pretrain …/tokenized_byo_full_train --name byo_full_medium --model-size medium --config configs/pretrain_byo_medium.yaml` | 中断用 `--resume auto`                                           |
| 6   | `python scripts/byo_label_prepare.py --n-procs 24`                                                                                                                                | apply_id→user_id 桥 + 用户级标签表 + 覆盖率报告；可与 3~5 并行                 |
| 7   | `pragmatiq probe …/tokenized_byo_full_eval --run runs/byo_full_medium --label …/labels_user_eval.parquet`                                                                         | **直接在分片上 probe，不要先 embed**（见口径 13）                            |


⚙️ 严格口径（agent 必读；口径变更同步改这里）

1. **自变量**：数据规模（全量 vs 500k 切片）与模型尺寸（medium vs small）；**不变量**：实验四的字段口径（`ByoPreprocessor` 全部规则原样复用）、seed=0。
2. **划分口径**：eval 用户 = `np.unique(profiles.user_id)` 后用 `default_rng(0).permutation` 取前 `--n-eval`。只依赖 seed，与文件顺序无关，可复算；两份 id 清单必须随产物一起留档。
3. **为什么分桶而不是全局排序**：契约只要求同一用户的行**相邻** + 用户内 `ts` 升序，不要求 `user_id` 全局有序。按用户哈希进桶 ⇒ 桶内排序后顺序拼接即满足；22.8 亿行不做全局排序。`scripts/byo_full_prepare.py` 的 `scatter → transform → concat` 就是这个结构。
4. **RAM 口径**：一个 train 桶会被单个 worker 整体读进 pandas，`bucket_rows = events / n_buckets`（默认 128 ⇒ 约 1800 万行 ⇒ 每 worker 约 12GB）。降 RAM 就加 `--n-buckets` 或减 `--n-procs`；scatter 侧另有 `--max-buffer-rows` 全局上限（默认 2400 万行）。
5. **无 profile 的事件行直接丢**（scatter 阶段计数上报）；profiles 按 `user_id` 去重保留首次出现，避免 validate 的 duplicate 警告。
6. **row group 必须 100 万行**（`--row-group-size`）：`parallel_tokenize` 对单个 row group 超过 400 万行会退回单进程；同时 2300 个 row group 才够 32 workers 切分。
7. **LMDB map_size（踩过坑前置修复）**：500k 用户的 `user_index.lmdb` 已 1.9GB（约 4KB/用户，主要是 profile blob），4000 万用户外推约 150GB，远超原来硬编码的 16GiB → 会在 tokenize 末尾 `MapFullError`。现由 `ShardWriter._txn_put()` 在 `MapFullError` 时翻倍 `set_mapsize` 重试（`map_size` 参数退化为下限），测试见 `tests/test_sharding_dataset.py::TestLmdbMapSizing`。
8. **tokenizer 只在 train 上 fit**，eval 走 `--tokenizer-dir`；eval 里的新取值落 `[UNK]` 并告警，这是预期行为，不是错误。
9. `**token_budget` 定为 30720**：这是 `token_budget_for("cuda","medium",mem_gib=80)` 的推荐值（small 89600 / large 12800）。medium 在 16384 时实测显存峰值 16.8GB；不要自己往上凑 32768/65536，超出库自己的安全包线后 OOM 会在几万步之后才发作。改 budget 后 `max_steps` 必须按新的每步 token 重算。
10. **steps/epoch 的换算锚点（实测）**：`runs/byo_500k_small/checkpoints/last.pt` 里 `tokens_seen=32_767_003`、`step=3000` ⇒ 每 rank 每步 10_922 token（预算的 67%），且 `epoch=2` 与 `129.4M/(8×10922)≈1480 steps/epoch` 吻合。据此 train 侧 ≈10.2B 事件 token、budget 30720 ⇒ 约 62k steps/epoch，50k steps ≈ 0.8 epoch。
11. **评估集不参与 pretrain**：pretrain 只喂 `tokenized_byo_full_train`。若日后想要 held-out MLM loss，需自己写前向脚本（仓库无此功能），不要往 pretrain 里塞。
12. **不做**：不用 `pragmatiq quickstart`；不在 `/home` 落 tokenized 产物；不改实验四的字段规则（若要改，先改 `ByoPreprocessor` 并回填实验四口径）。
13. **评估必须走 `probe`，不能先 `embed` 再 probe**：`api.embed` 不接受标签表、不做截断，产出的向量含 `eval_ts` 之后的全部行为；本数据 `eval_ts` 跨 2025 全年而事件到 2026-08，泄漏窗口最长 20 个月。`api.probe` 内部 `cutoffs_from_labels` → `TruncatingCollator` 按每用户 `eval_ts` 截断，baseline 用同一套截断，才是干净口径（实验一那份 `embeddings_500k.parquet` 就是因为没截断而不可用）。截断依赖分片里的 `prof_ts` 列，本轮 tokenize 已写入。`api.probe` 把标签表的 `user_id` 传给 `embed_users`，只前向带标签用户（本轮约 9.88 万 / 100 万），单卡大约 5 分钟量级。
14. **encode 阶段的两处内存爆点（2026-08-17 实测并修复）**：① `_load_profiles` 的 `{user_id: (attributes, lifelong, as_of)}` dict 实测 **约 6KB/用户** ⇒ 3930 万用户单进程 **222GiB**，parent + 32 worker 各一份约 7TB（机器 2TB）——现在超过 `PROFILE_STORE_MIN_ROWS`（50 万）就改建 LMDB `profile_store.lmdb`，**parent 建、worker 只读挂载**，靠 page cache 共享；路由由 parent 决定后把路径传给 worker（不能让 worker 自己判断：`spawn` 下重新 import 会不一致，且重建会删掉别人正在读的目录）。② `ShardWriter` 原本把 `UserMeta` + profile blob 全攒到 `close()`（另外 150GB+），现在每 10 万条刷一个写事务，常驻只剩 `__order__` 的 id 列表和几列 `array` 统计。两条路线输出逐字节一致，测试见 `tests/test_tokenize_parallel.py::TestProfileStore`。**症状识别**：`tokenize: 0user` 卡住、只有 1 个进程、RSS 往几百 GiB 涨 ⇒ parent 在建 dict。
15. **fit 收尾是单进程且没有进度条**：`tokenizer fit (profiles)` 走完后还有 `_finalize`——数值键的 reservoir 回放是纯 Python 循环（实测 137 万次/秒 ⇒ 每 10 亿个值约 12 分钟单核），加上高基数键的 `Counter.most_common()` 排序；全量 train 上这一段约 1 小时。看到 `tokenizer fitted: N keys, vocab=…` 才算结束。**fit 一结束就 `tok.save(out/"tokenizer")`**，所以 encode 崩了也不用重 fit，重跑加 `--tokenizer-dir` 即可。
16. **走 LMDB profile store 的 `tokenize` 一定用 `spawn` 起 worker（2026-08-18 修复）**：py-lmdb 在进程内有全局登记表，同一个环境不允许开两次；`fork` 出来的 worker 连同 parent 打开的句柄一起继承了这张表，于是每个 worker 的 `attach_profiles()` 都抛 `lmdb.Error: The environment … is already open in this process`，pool 在第一个 task 之前就 `BrokenProcessPool`。parent 必须留着这个环境（跨 task 边界拼接的用户由 parent 自己 encode），所以改成 worker 换新解释器：`store is not None` 时把 `fork` 提升为 `spawn`；若 `__main__` 不可重入（stdin / `python -c` / notebook）则告警退单进程而不是崩。回归测试 `tests/test_tokenize_parallel.py::TestProfileStore::test_store_route_never_forks`。**注意**：train 那轮之所以没撞上，是因为它 row group 太大退了单进程（RSS 只有 1 个进程 222GiB 即为此），eval 才第一次真正走到并行路径。
17. `**total_tokens` 只是 event tokens**：manifest 的 10.13B 不含 profile tokens，而 `DynamicBatchSampler` 的预算是 `n_tokens + n_prof_tokens + 1`（`[USR]`）。换算 epoch 要用口径 10 的实测锚点（每 rank 每步 10_922 event token，已含 profile/padding 占用），不要拿 `total_tokens / (devices × token_budget)` 直接除。

### 实验六：按申请月切分的时间外推 probe（实验五模型的下游验证）

这一组是 **实验五模型 `byo_full_medium` 的下游验证**，不训新骨干。随机 70/30 把 1 月和 12 月的申请混在同一折里，看不出补充变量有没有随申请月衰减。只动 **GBDT 头的拟合/打分划分**：骨干仍是 `byo_full_medium`，样本仍是那 98,824 个带标签 eval 用户。从 2025 年 1 月起切出完整自然月，训练头用最早的约 1/4–1/3，其余月份打分；既看评估月合计排序，也看每个评估月自己的 AUC，用来判断稳不稳、掉得明显不明显。

**上次随机划分（对照，不要和本组混比）**


| 划分                | probe ROC | probe PR | baseline ROC | baseline PR | n_test | 备注                       |
| ----------------- | --------- | -------- | ------------ | ----------- | ------ | ------------------------ |
| 70/30 分层随机，seed=0 | 0.597     | 0.127    | 0.560        | 0.112       | 29,648 | 实验五；accuracy 0.904 = 多数类 |


**月份分布与划分（脚本启动先打印，回填本表）**

`eval_ts` 跨 2025-01-01～2025-12-31，**前高后低**：1 月 15.9%，12 月 2.6%。1+2 月合计 29.5%，第一次落入 [25%, 33%]，故锁定 **1–2 月训练（29,123 人 / 2,483 正）、3–12 月评估（69,701 人 / 7,044 正）**。底率 1 月 8.2% → 6 月 12.3% → 12 月 4.9%，后几个月样本和正例都薄，分月 AUC 方差会变大。


| 月       | n      | n_pos | 份额    | 底率    | 角色    |
| ------- | ------ | ----- | ----- | ----- | ----- |
| 2025-01 | 15,713 | 1,282 | 15.9% | 8.2%  | train |
| 2025-02 | 13,410 | 1,201 | 13.6% | 9.0%  | train |
| 2025-03 | 14,961 | 1,432 | 15.1% | 9.6%  | eval  |
| 2025-04 | 11,828 | 1,366 | 12.0% | 11.5% | eval  |
| 2025-05 | 9,844  | 1,141 | 10.0% | 11.6% | eval  |
| 2025-06 | 8,161  | 1,005 | 8.3%  | 12.3% | eval  |
| 2025-07 | 6,907  | 773   | 7.0%  | 11.2% | eval  |
| 2025-08 | 5,852  | 555   | 5.9%  | 9.5%  | eval  |
| 2025-09 | 3,779  | 295   | 3.8%  | 7.8%  | eval  |
| 2025-10 | 3,252  | 195   | 3.3%  | 6.0%  | eval  |
| 2025-11 | 2,564  | 157   | 2.6%  | 6.1%  | eval  |
| 2025-12 | 2,553  | 125   | 2.6%  | 4.9%  | eval  |


**结果记录**


| 模型                  | 评估月合计 ROC | 评估月合计 PR  | AUC 月较差 (max−min) | 首评估月 − 末评估月 | 备注              |
| ------------------- | --------- | --------- | ----------------- | ----------- | --------------- |
| raw-count（同头，训在训练月） | 0.521     | 0.108     | 0.080             | 0.011       | 地板              |
| embedding + gbdt    | **0.552** | **0.117** | **0.102**         | **0.051**   | 3–8 月单调往下掉，衰减明显 |


**按评估月明细**


| 月       | n      | n_pos | probe AUC | probe PR | baseline AUC | baseline PR |
| ------- | ------ | ----- | --------- | -------- | ------------ | ----------- |
| 2025-03 | 14,961 | 1,432 | 0.585     | 0.120    | 0.559        | 0.109       |
| 2025-04 | 11,828 | 1,366 | 0.562     | 0.137    | 0.518        | 0.121       |
| 2025-05 | 9,844  | 1,141 | 0.555     | 0.137    | 0.534        | 0.126       |
| 2025-06 | 8,161  | 1,005 | 0.549     | 0.142    | 0.511        | 0.130       |
| 2025-07 | 6,907  | 773   | 0.529     | 0.123    | 0.514        | 0.120       |
| 2025-08 | 5,852  | 555   | 0.519     | 0.104    | 0.479        | 0.092       |
| 2025-09 | 3,779  | 295   | 0.483     | 0.074    | 0.479        | 0.075       |
| 2025-10 | 3,252  | 195   | 0.490     | 0.058    | 0.490        | 0.063       |
| 2025-11 | 2,564  | 157   | 0.518     | 0.067    | 0.480        | 0.062       |
| 2025-12 | 2,553  | 125   | 0.534     | 0.056    | 0.547        | 0.062       |


怎么读：3–8 月（正样本还够）probe 从 0.585 掉到 0.519，单调、较差 0.07，**衰减明显**。9–12 月正例只剩 125–295，AUC 在 0.48–0.53 晃，不能当稳定性证据。整体 0.552 低于实验五随机 70/30 的 0.597，是时间外推 + 训练月更少，不是表征坏了。3–6 月仍明显高于 raw-count，近窗补充变量还在；越远越接近地板。

⚙️ 严格口径（agent 必读；口径变更同步改这里）

1. **自变量**：GBDT 头的时间划分（训练月 vs 评估月）；**不变量**：`byo_full_medium` 冻结骨干、`eval_ts` 截断、同一 `gbdt` 头、同一 raw-count 四维地板、标签表 `labels_user_eval.parquet`。
2. **人群**：实验五 eval 留出里有标签的 98,824 用户；每人 1 件。不把 train 划分里的 3900 万用户拉进来。
3. **时间**：`eval_ts` = 该件申请时刻。训练月 = `[2025-01, 训练截止月]` 的闭区间完整月；评估月 = 其余有样本的月。申请落在训练月的人只用于拟合头，不进入整体/分月 AUC。
4. **标签**：与实验五相同，`y` 来自 `labels_user_eval.parquet`；截断右开，看不到 `eval_ts` 及之后。
5. **指标**：评估月合计 ROC-AUC / PR-AUC；每个评估月单独再算一遍（同一套已拟合的头，不重训）。稳定性 = 有限 AUC 的 `max−min` 以及首评估月减末评估月。
6. **落盘**：`logs/time_split_probe/{months,split,metrics}.json`、`report.md`、`labels_time_{train,eval}.parquet`、`scores.parquet`（每个 scored `user_id` 的 `probe_score` / `baseline_score`，含 train/eval）。脚本 `scripts/byo_time_split_probe.py`。
7. **不做**：不重训骨干；不走 `api.embed`；不和实验五的 0.597 做「谁更大」的主比较；不拆开自然月。
8. **定位**：实验五的下游验证（时间外推 probe），不是新的预训练实验。



### 实验七：进件级更大数据 + large 预训练

实验五/六的序列键是 **uid**（一个用户一条历史）。这一组要训更大的模型（`large`，约 1B，`configs/model/large.yaml`），并且换更大的训练数据。

**备忘**：更大的源表 + `large`。probe 留最近三个月全部进件并冻结这些人；train 只在其余人上按人去重。序列键仍是 `apply_id` 写入 `user_id` 槽。先抽样确认再写全量脚本。

先做数据 overview，再谈 tokenize / 划分 / 预训练。overview 只求看清长什么样：随机抽 **10 万** profiles；events（36 亿行 / 33.49 GB）**不全表扫描**，只随机读若干 row group 再抽 200 万行。1M profiles + `is_in` 全扫 events 实测约 1h，这条路径目标 <10 min。notebook：3.3 `pragmatiq/notebooks/07_byo_applied_overview.ipynb`。不要用 `*_0811`。

**源数据（2026-08-31 进件级 dump）**

体量来自 3.3 上 notebook 7 Chapter A 的 `stat`（2026-09-02）。写全量读写、进内存、全局排序或 `read_table` 之前先看这列 GB。


| 文件       | parquet      | zip      | 对照 `*_0811` | 路径                                                                |
| -------- | ------------ | -------- | ----------- | ----------------------------------------------------------------- |
| events   | **33.49 GB** | 26.91 GB | 22.19 GB    | `/ldata/share_data/pragmatiq/events_v2_20260831.parquet`          |
| profiles | **26.92 GB** | 22.96 GB | 11.41 GB    | `/ldata/share_data/pragmatiq/profiles_byapplyid_20260831.parquet` |
| labels   | **0.31 GB**  | 0.25 GB  | —           | `/ldata/share_data/pragmatiq/labels_byapplyid_20260831.parquet`   |


**结果记录**


| 步骤                                                     | 状态  | 备注                                                  |
| ------------------------------------------------------ | --- | --------------------------------------------------- |
| notebook 7 overview（10 万 profiles + 200 万 events peek） | 待跑  | 不再全扫 events                                         |
| 字段 / source / 进件键审计                                    | 进行中 | peek 里多 3 个 source：`app_install` / `kefu` / `vip`   |
| apply_id : xy_user_id 十次 peek                          | 已测  | 均 `apply_per_user=1.002`，`share_one=0.998`          |
| notebook 7 抽样前处理                                       | 已跑一版 | 100k profiles：probe 19445 件 / 3270 有标签；train 80417；uid 重合 0。时间窗跑 `# 抽样检查` |
| 全量前处理 → validate                                       | 默认 2M 已过 | train/probe 各 0 error；warn=截断 2M + `byapplyid` 未知 task |
| train 事件 vs 申请时点（随机 RG）                                 | 已过  | seed=4，12 个 events RG，786_432 行 / 12_963 进件，全部 `ts < apply_date`；`as_of` 对齐 |
| tokenize                                               | train 完成 | 17_612_128 序列 / 4304 shards / 4.711B event tok / vocab 7074；约 1115 万件无申请前事件未入分片 |
| pretrain `large`                                       | **中断@63_600/140_000** | 跑了 31.98h 被外部杀掉（无 traceback、无 `debug/`、无收尾 ckpt）；`last.pt` 7.38 GB ≈ step 62.6k、`lr_factor=0.654` 未退火。曲线见下 |


**明细（有结果后补）**


| 数据源                     | n 序列（applied_id） | events 行数              | validate | tokenize | 备注                                                      |
| ----------------------- | ---------------- | ---------------------- | -------- | -------- | ------------------------------------------------------- |
| 实验五 `*_0811`（对照，uid）    | 40_298_932 users | 2_284_001_501          | OK       | OK       | 不做本实验主训                                                 |
| 实验七全量 train | 28_764_627 进件 / **17_612_128** 有事件 | 993_167_729 → tok 990_624_022 | 默认 2M OK | OK | 4.711B event tok；hash=`26e61241…`；vocab 7074 |
| 实验七全量 probe | 14_677_558 | 2_035_539_847 | 默认 2M OK | 待做 | 同上；标签文件名 `byapplyid` 不在 `LABEL_TASKS` |
| notebook 7 抽样           | 100_000 profiles | ~2_000_000 events peek | —        | —        | seed=0；events 随机 row group，不全扫                          |



| 运行                  | 模型                                 | 卡数     | max_steps | 状态  | 备注        |
| ------------------- | ---------------------------------- | ------ | --------- | --- | --------- |
| byo_full_medium（对照） | medium ~100M                       | 8×A100 | 50_000    | 已完成 | 实验五；uid 级 |
| 实验七 large           | large ~1B（dim=1024，depths 9/45/18） | 8×A100 | 140_000   | **中断@63_600** | `byo_applied_large`；budget 12800；实际吃 ~4.33B event tok ≈ **0.92 epoch** / ~4.3 tok/param |


**预训练曲线（`byo_applied_large`，run `9adarfnt`，step 1→63_600）**

数据源 `runs/byo_applied_large/metrics.jsonl`（3252 行，含首次启动的 1400 步；下面只算最后一段 3181 行）。

| 指标 | 末值 | 走势（步区间均值） | 读法 |
| --- | --- | --- | --- |
| `loss` | 1.494（min 1.234） | 7k–20k **1.502** → 20k–35k 1.598 → 35k–50k 1.507 → 50k–63.6k **1.483** | 仍在降但极慢：最后两个 20% 窗口只差 −0.007，对 log(step) 斜率 −0.14/e 倍 |
| `loss_token` | 1.356 | 1.435 → 1.386 | 三个头里最低，早就趋平 |
| `loss_key` | 1.513 | 1.769 → 1.650 | **最难、改善最少**，后半段基本不动 |
| `loss_event` | 1.651 | 1.832 → 1.533 | 后半段主要收益来自这里 |
| `mlm_acc` | 0.892 | 0.885 → 0.884 | **已饱和**，后半段无提升（斜率在噪声内） |
| `grad_norm` | 0.151 | 稳定 0.23–0.24 | 无尖峰；`grad_clip=1.0` 预热后从未触发 |
| `lr_factor` | 0.654 | 1.0（warmup 7k 结束）→ 0.654 | cosine **只走了 1/3，未退火** |
| `tokens_per_sec` | 37_665 | 稳定 ~37.6k | = event token/s（`PackedBatch.n_tokens` 不含 profile 槽）×8 卡 |
| `gpu_mem_gb` | 46.85 | 稳定 46.85 | 80 GB 卡只用一半 ⇒ budget 12800 偏保守 |

- **健康度**：0 次 NaN skip（无 `skipped` 字段、无 `runs/*/debug/`），grad_norm 平稳，吞吐平稳 ⇒ 训练本身没病，纯粹是**跑不完就被杀**。
- **packing 实测对齐口径 6**：68_172 event tok/步（8_521/卡，占 12800 预算 **66.6%**），与假设的 67% 一致 ⇒ 1 epoch = **69_112 步**（原估 68_700）。
- **速率**：0.5525 步/s = 1_989 步/h；补完剩下 76_400 步需约 **38.4 h**，全程 140k ≈ 70 h。
- 15 行缺 `loss_key`：该步没有 key 被 mask（`p_key=0.1` 偶发抽空），`_micro_backward` 只在该类型有 target 时写指标 —— 正常，不是丢数。
- 早期 loss 先降到 1.33 再回升到 1.65，是 warmup（7k 步）内低 LR 下的假低点，LR 拉满后回升属预期，不是发散。


⚙️ 严格口径（agent 必读；口径变更同步改这里）

1. **自变量**：数据规模（比 `*_0811` 更大）、模型档位 `large`；probe 按进件、train 按人去重。**不变量**：PRAGMA 式 MLM 与默认 mask 率；机器仍是 3.3、8×A100。
2. **颗粒度**：见口径 10。probe 一人可多件；train 一人一件且这些人完全不出现在 probe。契约槽 `user_id` = 该序列的 `apply_id` 字符串。
3. **overview 抽样（notebook 7）**：`SAMPLE_K_PROFILES=100_000`，`SAMPLE_K_EVENTS=2_000_000`，`SAMPLE_SEED=0`。profiles 仍按 batch 比例抽。events **只读随机 row group**（`ParquetFile.read_row_group`），再 downsample 到 200 万行；禁止 `iter_batches` / `is_in` 扫完 3.65B 行。目的是看 schema / source / 样例，不是还原这些进件的完整历史。
4. **全量路径与体量**（只读 parquet，zip 是备份；GB 为磁盘占用，2026-09-02 Chapter A）：
  - events：`/ldata/share_data/pragmatiq/events_v2_20260831.parquet` — **33.49 GB**（zip 26.91 GB）
  - profiles：`/ldata/share_data/pragmatiq/profiles_byapplyid_20260831.parquet` — **26.92 GB**（zip 22.96 GB）
  - labels：`/ldata/share_data/pragmatiq/labels_byapplyid_20260831.parquet` — **0.31 GB**（zip 0.25 GB）
   events+profiles ≈ **60 GB** 磁盘。禁止 `read_table` / `to_pandas()` 全表；禁止把 `*_0811` 当成实验七主数据。
5. **落盘**：抽样逻辑在 notebook 7；全量 `scripts/byo_applied_prepare.py` → `byo_applied_train/` 与 `byo_applied_probe/`。源表只读，不改写 `*_20260831`。
6. **模型**：`--model-size large`；配置锚点 `configs/model/large.yaml`，训练配置 `configs/pretrain_byo_large.yaml`。`token_budget=12800`（`token_budget_for("cuda","large",80)`，不是 medium 的 30720）。步数按**模型该吃多少 token**定，不是按「扫完数据一遍」：train 只有 4.711B event token，1B 模型按 20 tok/参数要 ~200 亿，本语料给不出；取 **2 epoch = 140_000 步 ≈ 9.4B token（约 9 tok/参数）**，再往上只是重复看同一批进件历史。每步换算用实验五实测 packing（预算的 67% 是 event token）：12800×0.67×8 卡 ≈ 68_608 tok/步。**2026-09-06 实测已确认**：68_172 tok/步（66.6% 填充）⇒ 1 epoch = 69_112 步，140k = 2.03 epoch。另：峰值显存只用到 46.85/80 GB，下一轮可考虑把 budget 抬到 ~20000 换吞吐（会改变步数换算，需同步改 `max_steps`）。
7. **不做**：不重训 `byo_full_medium`；不在 overview 阶段启动 pretrain；不把实验六的时间外推 AUC 当作 large 的验收。
8. **SOURCE_MAP（已定）**：`action→app`，`apply→communication`，`repay→transaction`，`adj_limit→communication`，`app_install→app`，`kefu→communication`，`vip→trading`。Chapter E 已按此 remap。
9. **FIELD_KEY_MAP** 第一层是映射前的 source：`{原source: {old_key: new_key}}`。查找顺序：`fields.xy_business_type` → 否则当前 `source`（须在 SOURCE_MAP 之前，或 E 已把原 source 写入 `xy_business_type`）。Chapter E 写 `xy_business_type` 时只用原 source，不写映射后的值；同一循环里按原 source 做 field key rename。现有：`kefu.title1/2/3 → archive_title`*；`apply.product/product_id → apply_product*`。
10. **实验七预处理步骤**（与 notebook 7 抽样同一套；全量脚本 `scripts/byo_applied_prepare.py`）：
    1. events 列名 `user_id` 改为 `xy_user_id`（源列装的是人）。
    2. FIELD_KEY_MAP：按映射前 source（`fields.xy_business_type` 否则 `source`）改 key；`kefu.title1/2/3→archive_title*`。
    3. SOURCE_MAP 压到四类；原 source 写入 `fields.xy_business_type`，不写映射后的值。
    4. `fields` 丢掉身份键 `apply_id` / `xy_user_id` / `plan_date` / `user_id`。id 一律字符串。
    5. 有标签 = `apply_id` 出现在 `labels_byapplyid`（946 万件）。
    6. **probe**：`apply_date` 日历日 > **2025-09-30** 的进件全部留下，不去重；记下这些 `xy_user_id`。
    7. **train**：`xy_user_id` 不在上一步集合里的进件，按人去重（有标签优先，再最新 `apply_date`，同日用 `apply_id`）。probe 里的人更早进件丢掉。train∩probe 的人必须为 0。
    8. 按 `xy_user_id` 把事件挂到留下的每个 `apply_id`；只留 **`ts` 严格早于该件 `apply_date`**。
    9. 写出契约：`user_id=str(apply_id)`，events `(user_id, ts)` 相邻升序；profiles `as_of` 用该进件时点；labels 只留留下的 `apply_id`，`eval_ts=apply_date`。目录 `byo_applied_train` / `byo_applied_probe`。
11. **8 卡长跑护栏（2026-09-07 定；下次启动必带）**。首跑死于 NCCL watchdog 超时（口径 17），当时没有任何诊断信息可用，只能靠推理。以后启动 `pretrain` 一律带：
    - `TORCH_NCCL_TRACE_BUFFER_SIZE=2000 TORCH_NCCL_DUMP_ON_TIMEOUT=1`：超时时 dump flight recorder，直接指出**哪个 rank 落后在哪个集合通信**上。
    - `NCCL_DEBUG=WARN`：NCCL 层的错误进日志。
    - stdout **必须重定向到 `logs/pretrain_<run>.log`**。首跑没留，traceback 是事后从终端回滚才拿到的。
    - `checkpoint_every_min` 建议 30 → **15**：崩溃最坏损失从 28 min 降到 15 min，代价是每 15 min 写 7.4 GB。
    - 想让续跑接在同一条 wandb 曲线上：`WANDB_RUN_ID=<上轮 rank0 run id> WANDB_RESUME=allow`（`MetricLogger` 已是 `resume="allow"`，只缺 id）。非零 rank 的 `wandb.init` 已在 `tracking.py` 里按 `RANK`/`LOCAL_RANK` 关掉。

17. **首跑中断死因（2026-09-06 01:10，step 63_600）**：`[Rank 6] Watchdog caught collective operation timeout: WorkNCCL(SeqNum=7124920, OpType=BROADCAST, NumelIn=66400, Timeout=1800000ms)` → rank 6 abort（code -6）→ Lightning 杀光其余 rank。
    - **性质**：超时的是 DDP 每步例行的 buffer broadcast（SeqNum 已 712 万 ≈ 63.6k 步 × 每步上百个集合通信），**不是**某个特殊操作。rank 6 到了汇合点等满 30 min，说明**另有 rank 30 min 没走到这一步**，卡在集合通信之外。
    - **已排除**：epoch 边界各 rank 步数不齐导致的死锁 —— `DynamicBatchSampler._plan` 会先把 batch 数 pad 到 world size 整数倍再按 rank 取步长，八卡步数必然相等。
    - **已排除**：checkpoint 写盘阻塞 —— `last.pt` 落盘在 00:42，之后又正常训练了 28 min 到 01:10 才冻住；下一次 ckpt 截止时间（01:12）还没到。
    - **判别实验结论**：2026-09-07 两次续跑（10:12、11:37）都在写完 step 63_600 后原地冻住，**同点三连复现 ⇒ 确定性故障**，与 I/O 抖动、硬件抖动无关。

18. **真死因（2026-09-07 12:35，flight recorder 实锤）**：带 `TORCH_NCCL_TRACE_BUFFER_SIZE=2000 TORCH_NCCL_DUMP_ON_TIMEOUT=1` 复跑后，八个 rank 的栈在同一个 SeqNum=97_033 上分成两组：
    - rank 0/1/2/3/4/5/7 → `_agree` (`pretrainer.py:285`)，来自 `fit:502`，做 `ALLREDUCE(numel=1)`；
    - **rank 6** → DDP `_pre_forward` 的 `BROADCAST(66400)`，来自 **`fit:510`** —— 即 `except torch.cuda.OutOfMemoryError:` 里的那次重试。
    - **机制**：step 63_601 那个 batch 让 rank 6 在**前向**里 OOM。旧代码 `fit()` 捕获 OOM 后 `empty_cache()` 并**单独重跑** `_train_step`，重跑的前向又发一次 buffer broadcast；此时其余七卡已过完前向、等在 `_agree` 的 all-reduce 上。同一 SeqNum 上 op type 不一致，NCCL 永久挂起，30 min 后 watchdog 抓超时并拉掉整个进程组。**OOM 被重试逻辑伪装成了 hang**，所以前两次日志里根本看不到 OOM traceback。
    - **修复**（2026-09-07 已上远端）：把 OOM 变成集体决定，而不是 rank 本地的控制流分支。
      - `_micro_backward`：前向套 `try/except torch.cuda.OutOfMemoryError`，OOM 只置 `local_oom` 标志，**复用原有那次 `_agree` 投票**（OOM 的 rank 此刻发出的集合通信数与其余 rank 完全一致，seq 天然对齐）；任一 rank OOM ⇒ 全体丢弃这个 micro-batch、`empty_cache()`、`_train_step` 返回 `None`、`fit` 跳过该 step。14 万步里丢一两个 batch 可忽略。
      - `fit()`：删掉本地重试。能走到这里的只剩**反向**里的 OOM——那时出事的 rank 已经吃掉了一部分梯度 all-reduce 流，单独重试必死锁，改为立刻 `RuntimeError` 报错退出（fail fast 而不是 hang 30 min）。
    - **附带护栏**：启动再加 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，减少长跑碎片化导致的 OOM。
    - **2026-09-07 16:33，step 64_004 再死一次**：长用户带里 `max_batch_tokens` 丢掉若干 16–26k batch 之后，flight recorder 又是同一 SeqNum 两种 op——rank 4 在 `model()` 的 DDP `BROADCAST(66400)`，其余 rank 在 `_agree` 的 `ALLREDUCE(numel=1)`。后者不是投票本身，是 Fabric `_sync_ddp` 在 `all_reduce` 前面多插的 `barrier`（NCCL 里 barrier 就是 numel=1 的 allreduce）。`_agree` 已改成单次 `torch.distributed.all_reduce(MAX)`，不再走 Fabric。此前 nvidia-smi 八卡 100% util / ~90 W 就是这次 NCCL 空转，不是在算 16k attention。
    - **定点 checkpoint**：新增 `TrainConfig.checkpoint_at_steps`（按步号存，叠加在 `checkpoint_every_min` 的时间节奏之上；已加入两处 `*_OPERATIONAL_KEYS` 白名单，故旧 checkpoint 仍能续跑）。`configs/pretrain_byo_large.yaml` 设 `[63560]`：前三次都因为 30 min 节奏的 ckpt 停在 ~62_600，每次续跑要白跑 1000 步才回到雷点，现在改成 40 步。
19. **第四次（2026-09-07 15:10，step 63_615）——OOM 现形，改为长度上限**：修复后不再挂 30 min，而是立刻 fail fast 并打出真因：`OutOfMemoryError: Tried to allocate 270.00 MiB. GPU 6 ... 79.12 GiB in use`，`RuntimeError: CUDA OOM in the backward of a 26000-token micro-batch at step 63615`。
    - **两点确认**：① 上次死在 63_601、这次跑到 63_615，说明**前向** OOM 的全体投票已生效（`_micro_backward` 里那条路把 63_601 接住了）；② 现在暴露的是**反向**里的 OOM，即口径 18 里故意做成报错退出的那条路——DDP 下反向 OOM 不可恢复（出事的 rank 已消费了部分梯度 all-reduce 流），所以唯一安全的处理是**根本不让它开始**。
    - **定点 checkpoint 已验证**：`last.pt` 落盘于 15:08:47 = step 63_560，续跑只差 55 步到雷点（原来要白跑 1000 步）。
    - **修复：`TrainConfig.max_batch_tokens`**（None = 关闭，保持既有行为）。在 `_micro_backward` 最开头、任何数据上卡之前判 `batch.token_budget() > cap`，并走同一个 `_agree` 投票，故八卡决定一致、不会错位。超限 batch 全体丢弃，`_train_step` 返回 `None`，该 step 不计数。
    - **阈值 16_000 的算法**：正常步峰值 46.85 GiB @ 预算 12_800；出事 batch ≈26_500 token @ 77.28 GiB ⇒ 斜率 ≈2.22 MiB/token、基座 ≈18.4 GiB。16_000 ⇒ 预计 ≈54 GiB，79 GiB 卡上余量充足。当时以为「只丢极少数超长用户」，**实测并非如此，见口径 21**。
    - **口径妥协（须知）**：`max_batch_tokens` 严格说会改变 batch 流（丢了几个 batch），并非纯运行期参数，但仍加进了两处 `*_OPERATIONAL_KEYS` 白名单——否则旧 checkpoint 会因配置不一致拒绝续跑，代价是整轮作废。已在代码注释里写明这是有意豁免。
    - **长期正解**：下次重建语料时把 tokenize 期的 `max_events_per_user` 从 6500 降下来（按长度截断保留近期行为），而不是在训练期丢用户；现在改它要重新 tokenize 全量、作废 shard 与 checkpoint，故不做。

20. **第五次（2026-09-07 15:31 启动，wandb `offline-run-20260907_153159-3r1zbv7b`）——修复生效，但超长用户是「一整段」不是「几个点」**：顺利跨过 63_615，无 hang、无报错，同步命令 `sh logs/sync_wandb.sh byo_applied_large offline-run-20260907_153159-3r1zbv7b`。
    - **丢弃实测（step 63_615→63_686）**：339 次丢弃、覆盖 55 个步号；被丢 batch 的 token 数 min 16_008 / median 19_649 / max 28_556。单个步号下丢弃数可超过 8（最多 24），因为丢掉的 window 不推进 `self.step`，同一步号下可能连丢两三个 window 才成一个——不是异常。
    - **吞吐代价**：36_378 → 32_063 → 28_180 → 24_921 tok/s（每 20 步一档，持续下滑），ETA 从 ~2_600 min 涨到 ~4_400 min。
    - **成因（推断，待 probe 证实）**：`_plan` 按 `np.unique(self.bands)` **升序**遍历 band，所以最长的用户全部聚在每个 epoch 的**末尾**。epoch 0 = 69_112 步，现在 63_686 正好进入最后那个超长 band ⇒ 这是一段几千步的尾巴，而非孤立雷点；epoch 1 重排后同一个 band 仍会落在末尾，即这批用户两个 epoch 都会被丢。
    - **待定选项**（按代价排序）：① 什么都不做，接受丢掉最长 band 的大部分（当前状态）；② 把 cap 抬到 20_000（预计峰值 ≈62.8 GiB，仍有余量；median 19_649 ⇒ 约能救回一半被丢 batch），代价是再续跑一次；③ 用 `scripts/byo_batch_token_probe.py` 先量清这条尾巴到底多长、涉及多少用户，再决定 ①/②。**若这批超长用户在下游 probe 里重要（他们是行为最丰富的老客），②/③ 值得做。**

21. **实验七 v2 的决定（2026-09-07 定）——按 token 硬封顶 + 重新 tokenize + 从第 0 步重训**。当前这轮 `byo_applied_large` 让它带着 `max_batch_tokens=16000` 跑完（ETA 约 73 h），切分/封顶只作用于**下一轮**。
    - **新增 `TokenizerConfig.max_tokens_per_user`**（默认 `None` = 关闭，其他实验不受影响）。位置在 `encode()` 收尾、profile cap 之后：`room = cap - len(pk_l) - 1`（`[USR]` 占一格），再用 `searchsorted(offsets, len(k_l) - room)` 找到最早那个「后缀恰好装得下」的事件，**丢最老的**、保留近期，与 `max_events_per_user` 的取向一致。
    - **为什么截后缀比按时间截简单**：`time_log` 以最后一个事件为参照、`prof_time_log` 以 `as_of` 为参照，截前缀两个参照点都不动，所以**不需要重算任何时间编码**（`truncate_record` 那套重算逻辑在这里用不上），只需切数组并把 `event_offsets` 减去起点。
    - **取值 12800 = `token_budget`**：这样「没有任何用户能单独超过一个 batch」变成**数据的性质**，而不是训练期要靠 `max_batch_tokens` 去兜的运行时行为；`_plan` 里那条「单人超预算自成一 batch」的分支再也不会触发，显存峰值锁在实测的 46.85 GiB。日后想抬 `token_budget` 换吞吐**不需要再重新 tokenize**（cap 只需 ≤ budget）。
    - **必须重新 fit，不能用 `--tokenizer-dir`**：`PragmaTokenizer.load` 会从 `tokenizer.json` 读回**旧的** config，新 cap 不会生效。所以走 `--config configs/data/tokenizer_byo_applied_v2.yaml`。
    - **v2 tokenizer 配置的来源**：读 `runs/byo_applied_large/tokenizer/tokenizer.json` 里 `state["config"]` 反查出上一轮实际用的就是 `configs/data/tokenizer.yaml`（`n_buckets=64` / `categorical_threshold=1000` / `target_vocab=28000` 吻合）。v2 = 该文件逐字复制 + 一行 `max_tokens_per_user: 12800`，其余不动，保证两代数据可比。
    - **`tokenizer_hash` 会变**（`content_hash` 覆盖 `_state()`，而 `_state()` 含 config），故现有 checkpoint 按铁律 3 会被拒绝 ⇒ **必须从第 0 步重训**。这也是为什么先让当前这轮跑完再切换。
    - **命名（避免与 `byo_applied_large` 混淆）**：分片 `tokenized_byo_applied_train_v2`，run 名 `byo_applied_large_v2`，训练配置 `configs/pretrain_byo_large_v2.yaml`（待建）。
    - **步数要重算**：封顶后每 epoch 的总 token 数会比 4.711B 略少（只有超长尾被截），实测 packing 后再定 `max_steps`，不要直接照抄 140_000。

22. **`token_budget` 不是元凶**：`_plan` 只在打包多个用户时才受预算约束，单个用户超预算会自成一个不限长度的 batch（上限由 tokenize 期的 `max_events_per_user=6500 × max_event_tokens=24 = 156k` 决定，可达预算的 12 倍）。调小 `token_budget` 对这种单人巨型 batch 无效、只损吞吐；根治要重新 tokenize，代价是作废现有 shard 与 checkpoint，故不做。离线定位工具见 `scripts/byo_batch_token_probe.py`（CPU 重放 `_plan`，几分钟列出所有超预算 batch 落在哪个 rank 的哪一步）。

## Todo

- [x] 确认 `data/synth_500k` 完整（`manifest.json`：`n_users=500000`，`n_events≈547M`，seed=0）
- [x] 完成 `tokenize` → `data/tokenized_500k/tokenizer/tokenizer.json` 存在
- [x] `configs/pretrain_8gpu_10h.yaml` 存在且 `devices: 8`
- [x] 8 卡预训练 `8gpu_medium_10h` 训满 30000 steps；吞吐/loss/MLM 已回填实验一明细表
- [x] 全历史 8 卡 embed → `embeddings_500k.parquet`（无 eval_ts 截断）
- [ ] **下一步（阶段 2）**：跑 cutoff-aware `bash scripts/run_probe_default12m_8gpu.sh`，把 AUC 回填实验二表格
- [ ] （可选）同一 run 上再跑 churn/LTV 多任务 probe 或 credit LoRA
- [ ] 阅读并笔记：合成样例行 + README 自有数据契约；起草「自有字段 → events/profiles」映射表（实验三）
- [x] **实验四**：抽样 `byo_500k_raw`（499_924 users / 28_508_335 events，28.5 min）
- [x] **实验四**：`ByoPreprocessor` 前处理 → `/ldata/share_data/pragmatiq/byo_500k/`
- [x] **实验四**：`validate` 全量通过（`max_rows=None`，0 error）
- [x] （实验四口径）`plan_date` → `days_diff`（相对事件 `ts` 的天数）；已确认样本内仅此一个时间 value；禁止日期串进 BPE
- [x] **实验四**：`pragmatiq tokenize … --n-workers 8` 完成（6 min，126 shards，vocab 6367）
- [x] **实验四**：`byo_500k_small` 训满 3000 steps（16 min，末步 loss 1.461 / mlm_acc 0.915 / 262k tok/s；`runs/byo_500k_small/checkpoints/last.pt` 42MB）
- [x] **实验五**：前置修复 LMDB `map_size` 自适应 + `scripts/byo_full_prepare.py`（分桶流式前处理）+ `configs/pretrain_byo_medium.yaml`；`tests/test_byo_full_prepare.py` 12 项通过（含 `validate` 0 error）
- [x] **实验五**：`scripts/byo_full_prepare.py` 完成（train 39_298_932 users / eval 1_000_000 users）
- [x] **实验五**：修复 encode 阶段两处内存爆点（LMDB profile store + `ShardWriter` 流式写索引），见口径 14
- [x] **实验五**：`tokenize` train 完成（8h42m 合计，9_597 shards，10.13B event tokens，vocab 6340）
- [x] **实验五**：`tokenize` eval 完成（247 shards，1_000_000 users，56.3M events，257.2M event tokens）；`tokenizer_hash` 与 train 一致（`4e21ab2a…9fac8`）、`vocab_size=6340` 一致 ⇒ 词表复用无误。首跑因 fork + LMDB 撞 `BrokenProcessPool`，修复见口径 16
- [x] （实验五切分校验）eval 占全量 users 2.54% / events 2.54% / tokens 2.54% 三者齐平，每用户 56.3 事件、每事件 4.57 token 与 train 持平 ⇒ 随机切分无量级偏移
- [x] **实验五**：`scripts/byo_label_prepare.py` 通过 gate（eval 98_824 带标签用户 / 9_527 正样本；AUC 标准误约 0.003）
- [x] **实验五**：`pretrain byo_full_medium` 训完（用户确认 2026-08-20）
- [x] **实验五**：`probe` eval 分片（gbdt）：ROC 0.597 / PR 0.127 vs raw-count 0.560 / 0.112；n_test=29_648。过地板；0.60 按业务口径是补充变量，不是单模型天花板
- [x] **实验六**：时间切分 probe（实验五 `byo_full_medium` 的下游验证）：评估月合计 ROC 0.552 / PR 0.117 vs raw-count 0.521 / 0.108；3–8 月从 0.585 掉到 0.519，衰减明显
- [x] **实验七**：全量路径已填（`events_v2_20260831` / `profiles_byapplyid_20260831` / `labels_byapplyid_20260831`）
- [x] **实验七**：source map 已定；`apply_id:xy_user_id` 十次 peek ≈ 1.002
- [x] **实验七**：抽样前处理口径已落到 notebook 7 + 口径 10
- [x] **实验七**：全量脚本 `scripts/byo_applied_prepare.py`（用户在 3.3 跑）
- [x] **实验七**：`validate` 默认 2M（train+probe）0 error
- [x] **实验七**：tokenize train（17.6M 序列，4.711B event tok）
- [ ] **实验七 v2**：`max_tokens_per_user=12800` 已加（`configs/data/tokenizer_byo_applied_v2.yaml`）；待 `tokenize` → `tokenized_byo_applied_train_v2`，再建 `configs/pretrain_byo_large_v2.yaml` 并以 run 名 `byo_applied_large_v2` 从第 0 步重训（口径 21）
- [ ] **实验七**：`pretrain` large（`configs/pretrain_byo_large.yaml`，140k steps ≈ 2 epoch）—— 首跑 2026-09-06 01:10 挂在 63_600 步，2026-09-07 两次续跑同点复现；死因已由 flight recorder 定位为「rank 6 前向 OOM + 本地重试导致 DDP 集合通信错位」（口径 18）；第四次续跑不再 hang，直接暴露反向 OOM（26_000-token 单人 batch，口径 19），已加 `max_batch_tokens=16000` 长度上限；**第五次（15:31 启动）已跨过雷点、正常训练中**，但代价是最长 band 的大部分被丢、吞吐降到 ~25k tok/s（口径 20，含待定选项）
- [ ] **实验七**：决定续跑口径 —— A) `--resume auto` 补满 140k（+38.4h，拿满 2 epoch + 完整退火）；B) 把 YAML `max_steps` 改 70000 再 `--resume auto --config …`，用剩 ~6.4k 步把 LR 从 0.654 退到 0（+3.2h，得到 ≈1 epoch 的退火 ckpt）；C) 直接用当前未退火 ckpt 进 probe（最省，但 mid-cosine ckpt 下游通常偏弱）。`max_steps` 在 `_RESUME_OPERATIONAL_KEYS` 里，改它不触发 resume 配置校验；`pretrain` CLI **没有** `--max-steps`，只能改 YAML
- [ ] **实验七**：tokenize probe（`--tokenizer-dir` 复用 train）→ probe
- [ ] **实验五下一步**：把截断后的用户向量落成变量（`eval_ts` 截断，不要走 `api.embed`），叠到现有特征上看增量 AUC/KS
- [ ] （实验四待议）profiles `attributes` 有 60+ 个键，profile ≤200 token 会截断——是否要显式裁剪特征清单（改 `drop_attribute_keys`）

---

### Agent 接手备忘

- 训练机：**10.131.3.3**（JupyterHub `:6655`）；项目路径 `~/pragmatiq`（contents API：`pragmatiq/`）
- 小赢 pip：`https://pip.xiaoying.io/xy/simple`
- 环境：终端**默认已在 `py311` 里**，给用户的命令**不要**再带 `source ~/envs/py311/bin/activate`；列表里可能需 `ln -s ~/envs/py311 ~/.conda/envs/py311`
- 驱动 CUDA 12.4 → 不要用 cu130 torch；当前可用 `2.6.0+cu124`；硬件 8×A100-80GB
- 论文产线 baseline **未公开实现细节**；本仓对比用 raw-count baseline
- 自有全量（实验四/五，uid）：`/ldata/share_data/pragmatiq/{events,profiles}_0811.parquet`；切片抽样 `scripts/sample_byo_users.py`，全量 train/eval 划分 `scripts/byo_full_prepare.py`
- 实验七：`apply_date>2025-09-30` 的进件全部进 probe 并冻结这些人；其余人去重后进 train；事件按 `xy_user_id` 挂到留下的 `apply_id` 且 `ts` 早于该件申请时间。先跑 notebook 7 `# Sample preprocess`。
- 磁盘：`/ldata` 14T（剩 11T）放数据与 tokenized 产物；`/` 985G（剩 742G）只放 `runs/`；机器 128 核 / 2TB RAM
- 本地看 wandb：`sh logs/sync_wandb.sh <run>`（自动挑 rank0 的 offline-run；8 卡下每 rank 都会 `wandb.init`，只有 rank0 记指标）
- 更新本计划时：改表格 + 勾 Todo；口径变更只改对应 `<details>`

