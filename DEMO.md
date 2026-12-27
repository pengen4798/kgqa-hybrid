# 60 秒 DEMO 录制脚本

## 录制前准备（约 3 分钟）

```powershell
cd D:\期末论文\人工智能\kgqa_hybrid
# 终端 1：后端
python -m uvicorn app.backend:app --host 127.0.0.1 --port 8000
# 终端 2：前端
python -m streamlit run app/frontend.py
```

浏览器打开 http://localhost:8501 ，确认侧栏显示「后端: http://127.0.0.1:8000」。
用 OBS / Win+G 录屏，分辨率 1920×1080，先练两遍再正式录。

> 示例问题都在 test 集前 200 题里，模板已预热，**查询 1–2 秒返回**，不会因等待卡壳。

## 分镜（总时长约 60 秒）

| 时间 | 画面 | 旁白要点 |
|---|---|---|
| 0–8s | 浏览器停在首页，侧栏展示「模式 / 跳数 / λ / τ」，下方示例问题下拉 | "这是知识图谱多跳问答系统，支持 1/2/3 跳推理，可以在完整框架与词法基线之间切换对比。" |
| 8–20s | 选 **基线对比**，跳数 3，示例选 `what are the genres of the films whose actors also appear in [Walk the Line]`，点查询 | "同一个三跳问题，左边是词法打分基线，右边是完整框架。" |
| 20–30s | 鼠标指左侧结果：答案 `Michael Sheen`，置信度 0.3 左右，路径 `starred_actors → …` 关系序列错；指右侧：`Drama`，置信度 0.999，路径 `starred_actors → starred_actors → has_genre` | "基线只按词面相似度选关系，把类型问题答成了人名；完整框架用大模型判断每跳关系，并区分最后一跳与桥接跳，路径和答案都对了。" |
| 30–42s | 切回 **完整框架**，示例选 `who are the screenwriters that the directors of their movies also directed [100 Girls]`，点查询；展示证据子图（三行链式路径）与候选答案表 | "证据子图把每条路径的实体与关系画出来，候选表给出每个答案的支持路径数与对比分，答案可以逐跳核查。" |
| 42–52s | 把侧栏 **拒答阈值 τ** 拉到 0.75，示例选 `who are the directors of the movies written by the writer of [She]`，点查询，出现橙色拒答提示 | "这道题两个候选答案并列、支持度份额只有 0.33，校准置信度 0.74 低于阈值，系统拒答而不是硬猜——这正是抑制幻觉的机制。" |
| 52–60s | 侧栏下拉里选一个 2 跳示例，点查询，显示答案与置信度 | "两跳问题同样可用，跳数由侧栏控制。" |

## 演示用问题（已实测）

| 用途 | 问题 | 基线 | 完整框架 | 置信度 |
|---|---|---|---|---|
| 对比模式 | `what are the genres of the films whose actors also appear in [Walk the Line]` | Michael Sheen（错） | Drama（对） | 0.999 |
| 对比模式 | `who are the screenwriters that the directors of their movies also directed [100 Girls]` | Clive Owen（错） | Michael Davis（对） | 0.998 |
| 拒答演示（τ=0.75） | `who are the directors of the movies written by the writer of [She]` | — | 拒答（候选并列 2、份额 0.33） | 0.745 |

## 常见问题

- **页面显示"语义打分暂不可用，已降级"**：说明该问题的模板不在缓存里且 API 不可用。示例问题不会出现；手输新问题会在线补打（约 10–30 秒），失败才降级。
- **查询超过 30 秒**：手输的问题需要现场调 LLM；演示时统一用下拉示例。
- **端口被占用**：`uvicorn ... --port 8001` 后设环境变量 `API_URL=http://127.0.0.1:8001` 再启动前端。
- **录屏分辨率**：浏览器缩放 100%，窗口最大化；证据子图区域可横向滚动，别把鼠标停在滚动条上。
