# KGQA-Hybrid

> 面向知识图谱多跳推理的混合路径搜索框架
> A*/MCTS + 遗传算法 + 大模型语义引导 + 小样本校准 + 对比式检索

《人工智能》期末课程论文配套代码。

## 当前进度

- [x] 数据下载脚本（MetaQA，HF 镜像）
- [x] 知识图谱加载 / 实体链接
- [x] 词法打分基线（TF-IDF）
- [x] A* 路径搜索（带语义启发）
- [x] LLM 语义打分（OpenAI 兼容接口，按模板缓存 + 打包打分）
- [x] 关系重复衰减（修正路径打分并列问题）
- [x] 位置感知打分（最后一跳 vs 桥接跳，`src/positional.py`）
- [x] MCTS 路径搜索（`src/search_mcts.py`）
- [x] 遗传算法路径优化（`src/ga.py`）
- [x] 误差诊断脚本（`experiments/error_analysis.py`）
- [x] 混合搜索实验入口（`experiments/run_hybrid.py`）
- [x] 小样本特征校准（Platt scaling，ECE / Brier，`src/calibrate.py`）
- [x] 对比式检索与拒答（`src/contrastive.py`）
- [x] FastAPI + Streamlit 界面（含证据子图与基线对比模式）
- [ ] DEMO 视频

## 快速开始

```bash
cd kgqa_hybrid
pip install -r requirements.txt

# 1. 下载数据（约 64MB）
python data/download_metaqa.py

# 2. 跑词法基线（不需要 API Key）
python experiments/run_baseline.py --hop 1 --limit 200 --scorer lexical

# 3. 配置免费 LLM 后：先预热缓存，再评测（评测阶段零调用）
cp .env.example .env      # 填入 ZHIPU_API_KEY
python experiments/run_baseline.py --hop 2 --limit 200 --scorer llm --warm-only
python experiments/run_baseline.py --hop 2 --limit 200 --scorer llm
```

## 免费 LLM 配置

使用智谱开放平台的免费 Flash 系列模型（官方定价：输入/输出/缓存均免费）：

1. 打开 https://open.bigmodel.cn/ 注册并登录
2. 进入控制台 → API Key → 创建密钥
3. 把密钥写入 `.env` 的 `ZHIPU_API_KEY`

```
LLM_BASE_URL=https://open.bigmodel.cn/api/paas/v4
LLM_MODEL=glm-4.5-flash            # 主模型
LLM_FALLBACK_MODELS=glm-4.5-flash,glm-4-flash
LLM_THINKING=disabled              # 混合思考模型必须关思考，否则 content 为空
LLM_MIN_INTERVAL=1.5               # 两次请求最小间隔（秒）
LLM_BATCH_SIZE=4                   # 一次请求打包几个问题模板
```

### 为什么不用 GLM-4.7-Flash

实测 `glm-4.7-flash` 在免费额度下频繁返回 `429 该模型当前访问量过大`，单次响应可拖到 30 秒以上；同平台 `glm-4.5-flash` 单次 0.8 秒。代码内置了**限流自动切换备用模型**，并在重试耗尽后**抛错让调用方降级为词法打分**，绝不把失败当作 0 分写进结果。

### 省钱/省调用的关键：按模板缓存 + 打包打分

- MetaQA 只有 9 个关系，且问题去掉主题实体后**只剩几十个模板**；LLM 打分只依赖「模板 + 关系」，与实体无关。
- 因此打分以模板为键做磁盘缓存（`results/llm_cache.json`），一次请求给全部 9 个关系打分。
- 先用 `--warm-only` 批量预热缓存（每 4 个模板一次请求），再跑评测时**零调用、纯读缓存**，可反复复现。

## 目录结构

```
kgqa_hybrid/
├─ data/
│  └─ download_metaqa.py     # 下载 MetaQA 到 data/metaqa/
├─ src/
│  ├─ kg.py                  # 图谱加载、邻接表、实体链接
│  ├─ scorer.py              # 词法打分 / LLM 打分 / 混合打分
│  ├─ positional.py          # 位置感知打分（last / bridge）
│  ├─ search.py              # A* 路径搜索 + 统一打分入口
│  ├─ search_mcts.py         # MCTS 路径搜索
│  ├─ ga.py                  # 遗传算法路径优化
│  ├─ contrastive.py         # 对比式证据打分 + 拒答
│  ├─ calibrate.py           # Platt scaling / ECE / Brier
│  ├─ pipeline.py            # 打分器装配 + 单题推理 + 记录收集
│  └─ metrics.py             # Hits@1 / F1
├─ experiments/
│  ├─ run_baseline.py        # 基线实验入口（A*）
│  ├─ run_hybrid.py          # A* / MCTS / GA / 集成
│  ├─ warm_pos.py            # 预热位置感知打分缓存
│  ├─ error_analysis.py      # 误差诊断
│  ├─ run_calibration.py     # 校准实验（dev 拟合 / test 评估）
│  ├─ run_abstain.py         # 拒答实验（风险—覆盖率曲线）
│  └─ make_figures.py        # 论文图表
├─ app/
│  ├─ backend.py             # FastAPI（/api/ask, /api/compare, /api/examples）
│  └─ frontend.py            # Streamlit（证据子图 + 对比模式）
└─ results/
```

## 数据说明

- 来源：`camazlucas/MetaQA`（HuggingFace 镜像）
- `kb.txt`：134,741 条三元组，`subject|relation|object`
- `1-hop / 2-hop / 3-hop` 各含 `qa_train.txt`、`qa_dev.txt`、`qa_test.txt`
- 问题中主题实体用 `[ ]` 标出，例如 `[Joe Thomas] appears in which movies`
- 评测时使用官方 `qa_test.txt`，`--limit` 控制抽样条数

## 实验记录

MetaQA test 前 200 题，A* 搜索（`top_k=3`）。`d` 为关系重复衰减系数，`d=1` 即无衰减。

| 跳数 | 词法 d=1 | 词法 d=0.5 | LLM d=0.5 | 混合 d=0.5 | 混合+位置感知 |
|---|---|---|---|---|---|
| 1-hop | 0.995 | 0.995 | 1.000 | 1.000 | 1.000 |
| 2-hop | 0.560 | 0.800 | 0.880 | 0.900 | **0.915** |
| 3-hop | 0.360 | 0.460 | 0.555 | 0.575 | **0.885** |

对应的 F1 见 `results/baseline_*_d*.json`。

**搜索策略对比（同一打分，200 题 Hits@1）**

| 跳数 | A* | MCTS(128 模拟) | GA(pop50×gen30) | 三者集成 |
|---|---|---|---|---|
| 2-hop | **0.915** | 0.865 | 0.795 | 0.870 |
| 3-hop | **0.885** | 0.800 | 0.870 | 0.880 |

MCTS 把模拟预算加到 512 仍是 0.780–0.800，未追上 A*；GA 以 A* 候选做种子 + 精英保留，但选择算子仍受并列影响，略低于 A*。
**结论：在 9 个关系、深度 ≤3 的图上，瓶颈不在搜索策略，而在打分的位置无关性**——
把打分修对之后，A* 3-hop 从 0.575 直接到 0.885。MCTS/GA 作为消融负结果写进论文。

### 并列裁决（support tie-breaking）

路径分只依赖「关系序列」、与实体无关，因此同一关系序列指向的多个候选答案常常**完全同分**
（3-hop 有 90% 的题最高分与第二名并列）。若只按得分排序，并列时由堆的弹出顺序决定，
结果会随 `top_k` 漂移（实测 hop2 在 top_k=3/20 之间差 10 个点）。
`src/search.py` 因此在得分之后加入「证据支持度」（同一答案被多少条候选路径支持）作为确定性裁决依据：
2/3-hop 各 +1 个点，且不再依赖实现细节。

### 两个关键发现

1. **关系重复衰减是独立贡献，不是调参**。不加衰减时，3-hop 上 `directed_by→directed_by→directed_by` 这种
   重复同一高分关系的路径也能累加到满分，与正确路径并列后由堆顺序随机决定输出——诊断脚本
   `experiments/error_analysis.py` 显示 25 例「词法对、LLM 错」中 **0 例是模型认错关系**，
   全部是并列导致选错路径。加上衰减后：词法 2-hop 0.560→0.800、3-hop 0.350→0.455；
   LLM 2-hop 0.700→0.880、3-hop 0.335→0.550。衰减系数 0.0–0.7 结果稳定，仅 `d=1`（不衰减）明显变差。
2. **LLM 打分是二值的**（缓存中 0/1 占 97%），单独使用时并列最多；把它与词法分按 0.9:0.1 混合，
   相当于用词法做细粒度并列裁决，2-hop/3-hop 再各涨约 1.5–2.5 个百分点。
3. **位置感知打分是最大的一块增益**。位置无关打分把「written_by→written_by→release_year」和
   「release_year→release_year→written_by」判成同分（关系集合相同），后者答的是作家而不是年份。
   让 LLM 对每个模板判断「最后一跳关系（last）」与「桥接关系（bridge）」，作为小幅加分（eps=0.3）
   只用于打破并列：3-hop 0.575→**0.875**，2-hop 0.895→**0.905**。
   用「加分」而非「替换」是因为位置判断本身有约 4% 出错（如 "co-writers of X" 被理解成 X 演过的电影的编剧），
   纯替换会把基础分里正确的判断一起丢掉。
4. **并列是 3-hop 的主要误差来源**。3-hop 中 90% 的题最高分并列（并列时准确率 86.7%，唯一时 99.7%），
   而路径分本身几乎不含置信信息（3-hop 上预测正确性的 AUC≈0.46–0.52）。
   这直接决定了后两节的做法：置信度不能直接用路径分，必须引入证据结构特征（并列规模、支持度份额等）。

> LLM 使用智谱 `glm-4.5-flash`（免费额度）。打分以「问题模板 + 关系」为键缓存在 `results/llm_cache.json`
> （2077 条），评测阶段零调用、可完全离线复现。

## 置信度校准与拒答（test 前 200 题，top_k=3）

**校准**（dev 前 200 题拟合，test 前 200 题评估）

| 跳数 | 置信度来源 | ECE | Brier | AUC |
|---|---|---|---|---|
| 2-hop | raw 路径分直接当概率 | 0.084 | 0.084 | 0.788 |
| 2-hop | raw + 一维 Platt | 0.061 | 0.078 | 0.788 |
| 2-hop | 证据结构特征（6 维逻辑回归） | 0.071 | 0.081 | **0.828** |
| 3-hop | raw 路径分直接当概率 | 0.112 | 0.122 | 0.461 |
| 3-hop | raw + 一维 Platt | **0.003** | 0.102 | 0.461 |
| 3-hop | 证据结构特征（6 维逻辑回归） | 0.041 | 0.097 | **0.700** |

> 3-hop 那一行藏着一个必须说清的点：一维 Platt 把 ECE 压到 0.003，但 AUC 仍是 0.461——
> 它只是把概率校准到基率 0.885 附近（接近常数预测），**ECE 低不等于置信度有用**。
> 所以本文同时报 AUC；证据结构特征在 ECE 与 AUC 上同时改善，才是有意义的校准。

**拒答**（按置信度降序，只回答最靠前的比例；指标为已回答中的错误率与 AURC）

| 跳数 | 信号 | AURC | 覆盖 50% | 覆盖 80% | 覆盖 100% |
|---|---|---|---|---|---|
| 2-hop | raw 路径分 | 0.025 | 0.010 | 0.050 | 0.085 |
| 2-hop | 朴素对比分（最高−第二名） | 0.048 | 0.070 | 0.075 | 0.085 |
| 2-hop | 校准概率 | **0.021** | 0.010 | 0.050 | 0.085 |
| 3-hop | raw 路径分 | 0.117 | 0.140 | 0.113 | 0.115 |
| 3-hop | 朴素对比分 | 0.085 | 0.100 | 0.119 | 0.115 |
| 3-hop | 校准概率 | **0.049** | 0.050 | 0.094 | 0.115 |

3-hop 上拒答 50% 的题后，错误率从 11.5% 降到 5.0%；AURC 从 0.117 降到 0.049。
图见 `results/figures/risk_coverage_3hop.png`、`reliability_3hop.png`。

**证据结构特征**（`src/contrastive.py: FEATURES`）：路径分 `raw`、并列规模 `tie_size`、
候选答案数 `n_cand`、支持度份额 `sup_share`、支持度比 `sup_ratio`、是否唯一最高 `unique_top`。

> 朴素对比式 `S(a)=max s(a) − λ·max s(¬a)` 在这里**退化**：并列使 90% 的 3-hop 题 S(a)=0，
> 它作为拒答信号的 AURC（0.085）明显差于校准概率（0.049）。这条负结果写进论文「问题与改进」。

## 运行界面

```bash
# 终端 1：后端
uvicorn app.backend:app --port 8000
# 终端 2：前端
streamlit run app/frontend.py
```

界面功能：示例问题下拉、跳数/λ/τ 调节、证据路径子图、候选答案对比式重排表，
以及「基线对比」模式——同一问题并排显示词法基线与完整框架的答案、置信度与路径。
