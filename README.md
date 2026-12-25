# KGQA-Hybrid

> 面向知识图谱多跳推理的混合路径搜索框架
> A*/MCTS + 遗传算法 + 大模型语义引导 + 小样本校准 + 对比式检索

《人工智能》期末课程论文配套代码。

## 当前进度

- [x] 数据下载脚本（MetaQA，HF 镜像）
- [x] 知识图谱加载 / 实体链接
- [x] 词法打分基线（TF-IDF）
- [x] A* 路径搜索（带语义启发）
- [x] LLM 语义打分（OpenAI 兼容接口，带缓存）
- [ ] 遗传算法路径优化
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

# 3. 配置免费 LLM 后跑 LLM 打分
cp .env.example .env      # 填入 ZHIPU_API_KEY
python experiments/run_baseline.py --hop 1 --limit 50 --scorer llm
```

## 免费 LLM 配置

使用智谱开放平台 **GLM-4.7-Flash**（官方定价页：输入/输出/缓存全部免费）：

1. 打开 https://open.bigmodel.cn/ 注册并登录
2. 进入控制台 → API Key → 创建密钥
3. 把密钥写入 `.env` 的 `ZHIPU_API_KEY`

接口兼容 OpenAI 格式：

```
base_url = https://open.bigmodel.cn/api/paas/v4
model    = glm-4.7-flash
```

## 目录结构

```
kgqa_hybrid/
├─ data/
│  └─ download_metaqa.py     # 下载 MetaQA 到 data/metaqa/
├─ src/
│  ├─ kg.py                  # 图谱加载、邻接表、实体链接
│  ├─ scorer.py              # 词法打分 / LLM 打分 / 混合打分
│  ├─ search.py              # A* 路径搜索
│  └─ metrics.py             # Hits@1 / F1
├─ experiments/
│  └─ run_baseline.py        # 基线实验入口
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

| 日期 | 实验（test 前 200 题） | Hits@1 | F1 |
|---|---|---|---|
| 2026-12-25 | 1-hop 词法基线 | 0.995 | 0.762 |
| 2026-12-25 | 2-hop 词法基线 | 0.560 | 0.313 |
| 2026-12-25 | 3-hop 词法基线 | 0.350 | 0.169 |
| 2026-12-25 | 1-hop LLM 打分（20 题） | 1.000 | 0.705 |

> LLM 使用智谱 GLM-4.7-Flash，需在 `.env` 中设置 `LLM_THINKING=disabled`（该模型为混合思考模型，开启思考会导致 `content` 为空）。1-hop 本身接近饱和，LLM 的效果要看 2/3-hop。

## 下一步

1. 跑通 1-hop 词法基线，得到第一个 Hits@1
2. 接入 GLM-4.7-Flash，比较 `lexical` / `llm` / `composite`
3. 加 MCTS、GA、校准、对比式检索
4. 搭前端，录 DEMO
