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
- [ ] 小样本特征校准
- [ ] 对比式检索与幻觉抑制
- [ ] FastAPI + Streamlit 界面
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
│  └─ metrics.py             # Hits@1 / F1
├─ experiments/
│  ├─ run_baseline.py        # 基线实验入口（A*）
│  ├─ run_hybrid.py          # A* / MCTS / GA / 集成
│  ├─ warm_pos.py            # 预热位置感知打分缓存
│  └─ error_analysis.py      # 误差诊断
├─ app/
│  ├─ backend.py             # FastAPI
│  └─ frontend.py            # Streamlit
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
| 2-hop | 0.560 | 0.800 | 0.880 | 0.895 | **0.905** |
| 3-hop | 0.350 | 0.455 | 0.550 | 0.575 | **0.875** |

对应的 F1 见 `results/baseline_*_d*.json`。

**搜索策略对比（同一打分，200 题 Hits@1）**

| 跳数 | A* | MCTS(128 模拟) | GA(pop50×gen30) | 三者集成 |
|---|---|---|---|---|
| 2-hop | **0.905** | 0.865 | **0.905** | 0.895 |
| 3-hop | 0.875 | 0.800 | 0.875 | **0.880** |

MCTS 把模拟预算加到 512 仍是 0.780–0.800，未追上 A*；GA 与 A* 结果完全一致（A* 候选做种子 + 精英保留）。
**结论：在 9 个关系、深度 ≤3 的图上，瓶颈不在搜索策略，而在打分的位置无关性**——
把打分修对之后，A* 3-hop 从 0.575 直接到 0.875。MCTS/GA 作为消融负结果写进论文。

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

> LLM 使用智谱 `glm-4.5-flash`（免费额度）。打分以「问题模板 + 关系」为键缓存在 `results/llm_cache.json`
> （2077 条），评测阶段零调用、可完全离线复现。

## 下一步

1. 小样本特征校准（Platt scaling，ECE / Brier）
2. 对比式检索与拒答（幻觉率）
3. FastAPI + Streamlit 界面，录 60 秒 DEMO
4. 搭前端，录 DEMO
