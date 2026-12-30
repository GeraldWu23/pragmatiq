# pragmatiq / PRAGMA 学习与复现计划

> 本文件是项目记忆。新开 agent 先读这里，再改代码或开跑。操作过程、排障和门禁流水在 [`docs/plan-pragma-archive.md`](plan-pragma-archive.md)，那里不覆盖本文件的结论。
>
> pragmatiq 是受 PRAGMA 论文（arXiv 2604.08649）启发的独立实现，与 Revolut 无关，也未获其认可。

## 背景

**目的**：在自有进件行为上训出可用的用户/进件表征，看它作为现有评分的补充变量是否比「只数事件」更有排序，以及换字段编码之后排序有没有变好。

**起点**：论文 *PRAGMA: Revolut Foundation Model*（arXiv 2604.08649）描述了多源银行事件的 foundation model，没有官方代码。本仓 pragmatiq 用「事件序列 → tokenizer → 预训练 → 冻结骨干 + GBDT 头」把这条链路跑在自有数据上。序列槽名叫 `user_id`：第一份模型里它是人（`xy_user_id`），后两份里它是进件（`apply_id`），人仍要另查 `xy_user_id`。

**可比的基础事实**

主指标是冻结骨干之后 GBDT 头的 ROC-AUC / PR-AUC。raw-count 是同一套头、同一套时间截断下、只用事件计数的地板。三份模型的评估人群不一样，只有第二份和第三份可以横比。

| 模型 | 规模 | 序列 | 主评估 | ROC | PR | 地板 ROC / PR |
| --- | --- | --- | --- | --- | --- | --- |
| `byo_full_medium` | ~100M | 用户 | 留出用户随机 70/30 | 0.597 | 0.127 | 0.560 / 0.112 |
| `byo_applied_large` | ~1B | 进件 | 2025-11+12，去掉 10 月出现过的人 | 0.576 | 0.082 | 未跑 |
| `byo_applied_large_v3` | ~1B | 进件 | 与上一行同一批人 | 0.570 | 0.080 | 未跑 |

## 整体目标

1. 表征要高于同一口径的 raw-count。随机留出上 medium 已经高出约 0.04 ROC，这个差距算数。
2. 同一评估口径下，两份骨干的合计 ROC 相差不到 0.01，视为没有拉开。2025-11/12 上 v3 相对实验二是 −0.006；2026-01 至 03 上是 −0.006。两轮都没有拉开。效果接近时选用 v3，理由写在 2026 评估的结论里。
3. 不把用户级 0.597 和进件级 0.576 比大小：序列键、标签、窗口都不同。

## 实验项目

### 实验一：用户级 medium

自有全量行为按人做成一条序列，训一个约 100M 的模型，看留出用户上的排序。这是三份里唯一在用户粒度上打过分的骨干。随机 70/30 的 0.597 把 1 月和 12 月混在一起；改成用 2025 年 1–2 月拟合头、3–12 月打分之后，合计 ROC 掉到 0.552，3–8 月从 0.585 单调降到 0.519。近月仍高于 raw-count，越远越接近地板。

**结果记录**

| 模型 | 随机留出 ROC | 随机留出 PR | 时间外推 ROC | 时间外推 PR | 备注 |
| --- | --- | --- | --- | --- | --- |
| raw-count | 0.560 | 0.112 | 0.521 | 0.108 | 同一套头、同一截断 |
| `byo_full_medium` | 0.597 | 0.127 | 0.552 | 0.117 | 时间外推的头只在 1–2 月拟合 |

**模型与训练**

| 项 | 值 |
| --- | --- |
| 结构 | medium：`dim=512`，profile / event / history 深度 3 / 16 / 6 |
| 数据 | 约 4030 万用户中留出 100 万；train 39,298,932 人，10.13B event token |
| 步数 | 50,000（约 0.8 epoch） |
| 打包 | `token_budget=30720`，8×A100 |
| 优化 | warmup 2500；Muon 0.003 / AdamW 0.0003；weight decay 0.01；grad clip 1.0；seed 0 |
| 配置 | `configs/model/medium.yaml`，`configs/pretrain_byo_medium.yaml` |
| 权重 | `runs/byo_full_medium` |

<details>
<summary>⚙️ 严格口径（agent 必读；口径变更同步改这里）</summary>

1. **自变量**：用户级全量 + medium；**不变量**：`ByoPreprocessor` 的字段口径、seed=0。合成数据上的 `8gpu_medium_10h` 和 50 万切片上的 `byo_500k_small`（约 10M）只验过链路，不在本表。
2. **人群**：`np.unique(profiles.user_id)` 后 `default_rng(0).permutation` 取前 100 万为 eval，其余 train。源表 `events_0811.parquet` / `profiles_0811.parquet`。产物在 `/ldata/share_data/pragmatiq/byo_full_{train,eval}/` 与 `tokenized_byo_full_{train,eval}`。
3. **标签**：eval 里 98,824 人有标签（正样本率 9.64%），表为 `labels_user_eval.parquet`。随机 probe 的测试折 n=29,648。时间外推：2025-01 与 2025-02 拟合头（29,123 人），2025-03 至 2025-12 打分（69,701 人）。
4. **截断**：`eval_ts` 右开，看不到申请时刻及之后。随机划分走 `pragmatiq probe`（内部会截断）。禁止先 `api.embed` 再拿向量打分，那会吃进申请之后的事件。
5. **落盘**：随机划分是 probe 命令的当次输出。时间外推在 `logs/time_split_probe/`，脚本 `scripts/byo_time_split_probe.py`。
6. **不做**：不把本实验的 0.597 拿去和实验二、实验三比大小；不在 `/home` 落 tokenized 产物；预训练不读 eval 分片。

</details>

### 实验二：进件级 large

序列从「一个人一条」改成「一件申请一条」，模型加大到约 1B。probe 留 `apply_date` 晚于 2025-09-30 的进件，训练只用其余人。OOT 打分固定为：10 月有标签进件里抽 5 万拟合 GBDT，11 月和 12 月去掉 10 月出现过的 `xy_user_id` 之后打分。合计 ROC 0.576、PR 0.082。11 月 ROC 0.583，12 月 0.565。raw-count 没跑。

**结果记录**

| 模型 | 评估合计 ROC | 评估合计 PR | 2025-11 ROC | 2025-12 ROC | 备注 |
| --- | --- | --- | --- | --- | --- |
| raw-count | 未跑 | 未跑 | 未跑 | 未跑 | 逐人扫分片约 66 小时，已跳过 |
| `byo_applied_large` | 0.576 | 0.082 | 0.583 | 0.565 | 11 月 PR 0.091，12 月 PR 0.072 |

**模型与训练**

| 项 | 值 |
| --- | --- |
| 结构 | large：`dim=1024`，深度 9 / 45 / 18 |
| 数据 | 17,612,128 条有申请前事件的进件；4.711B event token；vocab 7074 |
| 步数 | 140,000（约 2 epoch），2026-09-09 训完。末步 loss 1.230，MLM acc 0.989 |
| 打包 | `token_budget=12800`，`max_batch_tokens=16000`，8×A100 |
| 优化 | warmup 7000；Muon 0.003 / AdamW 0.0003；weight decay 0.01；grad clip 1.0；seed 0 |
| 配置 | `configs/model/large.yaml`，`configs/pretrain_byo_large.yaml` |
| 权重 | `runs/byo_applied_large`，tokenizer hash `26e61241…` |

<details>
<summary>⚙️ 严格口径（agent 必读；口径变更同步改这里）</summary>

1. **自变量**：进件级语料 + large；**不变量**：字段类型仍由启发式决定，没有 `force_text` / `force_numeric`。只截超长、没改字段类型的 v2 分片没有开训，禁止启动 `byo_applied_large_v2`。
2. **人群**：源表 `events_v2_20260831.parquet`、`profiles_byapplyid_20260831.parquet`。`apply_date > 2025-09-30` 的进件全部进 probe 并冻结这些人；其余人按人去重后进 train。分片槽 `user_id` = `apply_id`。
3. **OOT 打分**：标签 `if_P6M2`，`y=1` ⟺ 值等于 1，`y=0` ⟺ 值等于 0，其它丢掉。例：2025-10 某件 `if_P6M2=1` 是训头正样本。头只用 2025-10，分层抽 50,000（实嵌 49,880）。评估是 2025-11 与 2025-12，且 `xy_user_id` 没有出现在 10 月训头里（1,153,386 件，实嵌 1,149,706）。`eval_ts` 右开。
4. **截断**：用 `scripts/byo_applied_oot_probe.py`。禁止 `pragmatiq probe`（随机 70/30）和 `api.embed`（不截断）。结果在 `logs/applied_oot_probe/metrics.json`。分片 `tokenized_byo_applied_probe`，hash 必须是 `26e61241…`。
5. **不做**：不 `--resume` 这一份去训实验三；不把 0.576 和实验一的 0.597 比大小；不把分月 PR 直接横比（正样本率 11 月 7.02%、12 月 5.85%，PR 会跟着掉）。

</details>

### 实验三：同一批进件，强制字段类型后再训一份 large

实验二编 OOT 时，新出现的计数值和标题、礼包名整格变成 `[UNK]`。这一组不加人：还是那约 1761 万进件。变的是字段类型——计数和金额走数值桶，标题和礼包名走 BPE，所以同样的事件变成更多 token（4.711B → 9.677B），然后从第 0 步重训。OOT 与实验二同一批人。合计 ROC 0.570、PR 0.080，比实验二低 0.006 / 0.002，按整体目标不算拉开。11 月和 12 月也各低约 0.005–0.007 ROC。

**结果记录**

| 模型 | 评估合计 ROC | 评估合计 PR | 2025-11 ROC | 2025-12 ROC | 备注 |
| --- | --- | --- | --- | --- | --- |
| `byo_applied_large`（实验二） | 0.576 | 0.082 | 0.583 | 0.565 | 基线 |
| `byo_applied_large_v3` | 0.570 | 0.080 | 0.576 | 0.560 | 11 月 PR 0.089，12 月 PR 0.070 |

**模型与训练**

| 项 | 值 |
| --- | --- |
| 结构 | 与实验二同一份 large（`dim=1024`，深度 9 / 45 / 18） |
| 数据 | 17,613,238 条进件；9.677B event token；vocab 4708。人没有增加 |
| 字段 | `configs/data/tokenizer_byo_applied_v3.yaml`：`force_text`、`force_numeric`；`text_max_chars=12`。`product_id` 不强制 |
| 步数 | 130,986（1 epoch），2026-10-15 训完 |
| 打包 | `token_budget=12800`，`max_batch_tokens=12800`，8×A100 |
| 优化 | warmup 7000；Muon 0.003 / AdamW 0.0003；weight decay 0.01；grad clip 1.0；seed 0 |
| 配置 | `configs/pretrain_byo_large_v3.yaml` |
| 权重 | `runs/byo_applied_large_v3`，tokenizer hash `ca8eb2a80975…` |

<details>
<summary>⚙️ 严格口径（agent 必读；口径变更同步改这里）</summary>

1. **自变量**：字段强制类型，以及由此改变的 token 序列；**不变量**：large 结构、学习率、8 卡、`token_budget=12800`、OOT 人群与 `if_P6M2`。禁止把「数据更大」理解成多了一批人。
2. **语料**：`events_v3_20260910` prepare 到 `/ldata/share_data/pragmatiq/applied_v3/`，不要写进 v1 的 `byo_applied_train`。tokenizer 只在 `as_of < 2025-09-01` 上 fit，9 月用同一份 `--tokenizer-dir` 编码后合并。合并目录 `tokenized_byo_applied_v3_to_sep`。hash `ca8eb2a80975…`。
3. **OOT**：encode `applied_v3/byo_applied_probe` 到 `tokenized_byo_applied_v3_probe`（11,010,003 人）。打分脚本仍是 `scripts/byo_applied_oot_probe.py`，10 月抽 50,000（实嵌 49,881），评估实嵌 1,149,835 / 1,153,386。结果在 `logs/applied_oot_probe_v3/metrics.json`。`--skip-baseline`。
4. **截断**：与实验二相同，`eval_ts` 右开。禁止 `pragmatiq probe` 和 `api.embed`。
5. **已知例外**：`BH_G011` 在 `force_numeric` 里，但没有可分桶的数值样本，实际仍是 text。`city_fromip` 在 9 月普查里有 4 次 `[UNK]`，不因此重 fit。
6. **不做**：不覆盖 `tokenized_byo_applied_probe` 和 `logs/applied_oot_probe`；不 `--resume` 实验二或 v2；不把实验二的 `max_batch_tokens: 16000` 抄进 v3。训练必须 `WANDB_MODE=offline`。

</details>

### 2026 年 1–3 月评估（实验二与实验三）

`if_P6M2` 要等满 6 个月才成熟。2026 年画像收到 8 月，能当 OOT 的只有 1、2、3 月；4 月及以后整月不用。训头用预训练没看过的 2025 年 10、11、12 月，从这三月的有标签进件里按标签分层抽 100,000 拟合 GBDT。要跑的两份是实验二 `byo_applied_large`（events_v2 上训的那份 1B）和实验三 `byo_applied_large_v3`。只截过长度、没有开训的 `byo_applied_large_v2` 没有权重，不跑。两份读同一批人，合计 ROC 相差不到 0.01 仍视为没有拉开。2026 标签在 `labels_byapplyid_26.parquet`。1–3 月有标签 1,244,771 件（正样本 59,160）；去掉 2025-10 至 12 出现过的人之后评估集 658,307（正样本 30,340）。5–8 月的 `if_P6M2` 全是 0，不进评估。实验二、实验三都已在同一份 2026 评估上打完，实嵌都是 646,719 / 658,307（正样本 29,817，正样本率 4.61%）。实验二合计 ROC 0.538、PR 0.052；实验三合计 ROC 0.532、PR 0.051。相差 0.006 ROC、0.001 PR，不到 0.01，两份没有拉开。实验二三个月 ROC 在 0.537–0.539；实验三在 0.531–0.534。两边的 PR 都只比正样本率高约 0.005–0.006。结论：当前数据上实验二略高，可能是因为原先没有按正确类型编码的字段出现得不多，强制类型的好处还没显出来。差距不到 0.01，按合理性选用 v3。v3 把计数和金额放进数值桶、把标题和礼包名放进 BPE，字段类型是合理的；以后这些字段出现新取值时，更容易落进已有类型，而不是整格变成 `[UNK]`。后续下游默认用 `byo_applied_large_v3`。

**结果记录**

| 模型 | 2026-01 ROC | 2026-02 ROC | 2026-03 ROC | 合计 ROC | 合计 PR | 备注 |
| --- | --- | --- | --- | --- | --- | --- |
| `byo_applied_large` | 0.538 | 0.537 | 0.539 | 0.538 | 0.052 | 实嵌 646,719 / 658,307。1 月 PR 0.057，2 月 0.044，3 月 0.046。`logs/applied_oot_26q1/metrics.json` |
| `byo_applied_large_v3` | 0.534 | 0.531 | 0.533 | 0.532 | 0.051 | 实嵌 646,719 / 658,307。1 月 PR 0.057，2 月 0.043，3 月 0.045。`logs/applied_oot_v3_26q1/metrics.json` |

<details>
<summary>⚙️ 严格口径（agent 必读；口径变更同步改这里）</summary>

1. **自变量**：训头改为 2025-10 至 2025-12 的有标签进件里分层抽 100,000，评估改为 2026-01 至 2026-03；**不变量**：两份已训完的骨干权重、两份 tokenizer、标签列 `if_P6M2`、`eval_ts` 右开、seed 0。禁止为这次评估重训 large，禁止重新 fit tokenizer，禁止启动 `byo_applied_large_v2`。
2. **训头**：候选是 `eval_ts` ∈ `[2025-10-01, 2026-01-01)` 且 `if_P6M2` ∈ {0, 1}。拟合和嵌向量只用其中按 `label` 分层抽出的 100,000，seed 0，三个月合在一起抽，不是每月 10 万。例：2025-12-15 某件 `if_P6M2=0` 可以进候选，抽中才进 GBDT。`--train-sample-n 100000`。旧切分日志里候选规模是 10 月 967,364（正 81,207）、11 月 768,376（正 54,304）、12 月 718,413（正 43,190），合计 2,454,153；新跑以当次标签表重数为准。
3. **评估**：`apply_date` ∈ `[2026-01-01, 2026-04-01)`。画像行数（2026-10-19，尚未滤标签、尚未按人去重）：1 月 4,289,230、2 月 2,623,215、3 月 2,707,661，合计 9,620,106。退出评估的人是训头**候选全集**里出现过的 `xy_user_id`，不是只看抽中的 10 万。同一人在 2026 年 1–3 月有多件都留下。`y=1` ⟺ `if_P6M2=1`，`y=0` ⟺ `if_P6M2=0`，其它丢掉。例：2026-02-10 某件 `if_P6M2=1`，且该 `xy_user_id` 不在 2025-10 至 12 的候选里，是 OOT 正样本；这件的 6 个月表现期到 2026-08-10。2026-04 及以后整月不进。标签到齐后核对 1–3 月是否都已满 6 个月；未成熟的月份整月退出，截点之前的 0 不能当负样本。
4. **2026 文件**：事件 `/ldata/share_data/pragmatiq/events_26/events_26.parquet`。画像 `profiles_byapplyid_26.parquet`，18,359,903 件，1–8 月都有，没有 `if_P6M2`。标签 `/ldata/share_data/pragmatiq/labels_byapplyid_26.parquet`，2,401,163 行，列含 `apply_id, apply_date, xy_user_id, if_P6M2`，值只有 0 和 1。按月：1 月 615,356（正 32,132）、2 月 313,752（正 13,526）、3 月 315,663（正 13,502）、4 月 321,137（正 9,677）。5–8 月正样本是 0。评估只用 1–3 月。这 1,244,771 件都在 `applied_26q1` 的 kept 里。
5. **2025 侧**：训头序列已经在分片里，禁止再 tokenize，也禁止覆盖。实验二读 `tokenized_byo_applied_probe`（hash `26e61241…`），实验三读 `tokenized_byo_applied_v3_probe`（11,010,003 序列，hash `ca8eb2a80975…`）。两份打分用同一份标签和同一份 `kept_applies` 产生同一个 100,000 名单：`applied_v3/byo_applied_probe/labels/byapplyid.parquet` 与 `applied_v3/byo_applied_tmp/kept_applies.parquet`。已有 npz 是 10 月 5 万和去掉 10 月 uid 的 11+12 月，不能复用，100,000 写到新目录。
6. **2026 序列**：只切 `[2026-01-01, 2026-04-01)`，命令是 `--apply-after 2025-12-31 --apply-before 2026-04-01`（两边都是开区间）。事件按人挂到每件申请上，保留 `ts < apply_date`，分片槽 `user_id` 写成 `apply_id`。输出 out-root `/ldata/share_data/pragmatiq/applied_26q1`。禁止写进 v1 的 `byo_applied_train` 或 `applied_v3/byo_applied_{train,probe}`。`--labels` 先传现有的 `labels_byapplyid_20260831.parquet`，只为 `has_label`；这三月对不上，`has_label` 会是 0。phases 用 `keep,profiles,scatter,transform,concat`，先不跑 `labels`。编码只编码 `applied_26q1/byo_applied_probe`。
7. **编码**：实验二只用 `runs/byo_applied_large/tokenizer`，实验三只用 `runs/byo_applied_large_v3/tokenizer`，都不传 `--config`。目录：`tokenized_byo_applied_26q1` 与 `tokenized_byo_applied_v3_26q1`。打分：`logs/applied_oot_26q1` 与 `logs/applied_oot_v3_26q1`。
8. **打分脚本**：默认仍是 `--train-months 2025-10 --eval-months 2025-11,2025-12 --train-sample-n 50000`。这次训头已经在两个 `--out` 里嵌完：实验二 `logs/applied_oot_26q1` 实嵌 99,794 / 100,000；实验三 `logs/applied_oot_v3_26q1` 实嵌 99,799 / 100,000。评估名单用 `--phases eval-labels --eval-labels labels_byapplyid_26.parquet`，只覆盖 `labels_oot_eval.parquet`，禁止再跑 `--phases split` 把训头表冲掉。去掉训头 1,682,869 个 `xy_user_id` 之后，评估 658,307（正 30,340）：1 月 361,672（正 18,495）、2 月 152,057（正 5,944）、3 月 144,578（正 5,901）。评估 embed 读 `tokenized_byo_applied_26q1` 与 `tokenized_byo_applied_v3_26q1`，不是 2025 的 probe 分片。两份评估 embed 都是 646,719 / 658,307，缺 11,588。实验三 probe 已写入 `logs/applied_oot_v3_26q1/metrics.json`（训头实嵌 99,799，缺 201）。
9. **选用**：2026 评估上实验二 ROC 0.538 / PR 0.052，实验三 ROC 0.532 / PR 0.051，差距不到 0.01。判定选用 `byo_applied_large_v3`。当前集上原先类型划错的字段出现不多，所以实验二略高；v3 的字段类型才是数值桶和 BPE，以后同类字段的新取值更不容易整格变成 `[UNK]`。后续下游默认用 `runs/byo_applied_large_v3` 及其 tokenizer。
10. **不做**：不覆盖 `tokenized_byo_applied_probe`、`tokenized_byo_applied_v3_probe`、`logs/applied_oot_probe`、`logs/applied_oot_probe_v3`。不把这次的 ROC 和实验二的 0.576、实验三的 0.570 比大小。两份模型之间可以比。不跑实验一的 medium。不把 4 月及以后放进评估。不因为实验二略高就退回实验二。

</details>

## Todo

- [x] 实验一：`byo_full_medium` 训完。随机留出 ROC 0.597 / PR 0.127；时间外推 ROC 0.552 / PR 0.117
- [x] 实验二：`byo_applied_large` 训完（140,000 步）。OOT ROC 0.576 / PR 0.082
- [x] 实验三：`byo_applied_large_v3` 训完（130,986 步）。OOT ROC 0.570 / PR 0.080，相对实验二没有拉开
- [x] 2026-01 至 03 评估：实验二合计 ROC 0.538 / PR 0.052，实验三合计 ROC 0.532 / PR 0.051（同一 646,719 件）。相差不到 0.01，没有拉开。选用 v3。禁止再跑 split 覆盖训头表
- [ ] （搁置）实验二、实验三的 OOT raw-count。解锁条件：愿意花约 66 小时逐人扫分片。不挡现有结论
- [ ] （搁置）profile 字段 mask，用来回填付费第三方分。解锁条件：用户给出要 mask 的 key 名单。名单未定禁止开训，禁止 `--resume` 现有三份权重
- [ ] （搁置）把实验一截断后的向量叠到现有特征上，看增量。解锁条件：用户指定特征表和评估口径
