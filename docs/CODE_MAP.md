# 代码地图与面试防拷问速查手册（CODE_MAP）

> **阅读目的**：不需要背 Python 语法！只要在脑子里记住 **“5 个抽屉 + 2 条数据流 + 6 道拷问定位表”**，无论面试官怎么指着录屏问“这段逻辑放哪了、那个配置在哪改”，你都能 3 秒精准定位、从容应答。

---

## 一、建立「标准 AI 项目」脑内地图：所有文件只分 5 个抽屉

行业里绝大多数 Python AI 工程（包括小哲课程和企业真实仓库），目录习惯都是通用的。把咱们仓库按 **“5 个抽屉”** 记住就永远不会迷路：

```text
D:\tangqing_aiProject\
│
├── 【抽屉 1：根目录散件】 ──── 项目的“门牌、开关与工具清单”
│   ├── .env                   # 真实密钥与连接地址（机密！被 .gitignore 锁死，绝不传 GitHub）
│   ├── .env.example           # 配置模板（给别人看需要配哪些参数，传 GitHub）
│   ├── .gitignore             # 防泄密清单（规定 .env、.venv、storage 不许上传）
│   ├── requirements.txt       # Python 依赖包清单（pip install -r 它就能复现环境）
│   ├── docker-compose.infra.yml # 基础设施编排（一键在虚拟机拉起 PostgreSQL + Qdrant）
│   ├── pyproject.toml         # pytest 测试配置（让测试找得到 app 目录）
│   └── README.md              # 项目门面说明书（GitHub 首页第一眼看到的内容）
│
├── 【抽屉 2：docs/】 ───────── “图纸与交付文档”（你的老本行优势区）
│   ├── PRD.md                 # 需求规格说明书（背景、三级角色权限、功能、验收指标）
│   ├── ARCHITECTURE.md        # 技术架构图、LangGraph 状态机、选型权衡与表结构
│   └── CODE_MAP.md            # 本文件：代码地图与面试防拷问速查表
│
├── 【抽屉 3：data/】 ───────── “原始业务素材与灌库脚本”
│   ├── kb_docs/               # 7 份原始 Markdown 知识库文档（L1/L2/L3 + 2025/2026 版本）
│   └── init_biz_db.py         # 往虚拟机 PostgreSQL 灌 12 店 30 天业务表的脚本
│
├── 【抽屉 4：app/】 ────────── “真正干活的后端车间”（按职责分 4 个工位）
│   ├── main.py                # 车间大门：启动 FastAPI 服务、挂载路由、提供 /api/health
│   ├── config.py              # 总控参数表：自动读取 .env，把路径/阈值/地址分发给所有模块
│   ├── schemas.py             # 数据通行证：定义三级角色权限、切片结构、Trace、工单模型
│   ├── api/
│   │   └── routes.py          # 接待前台：定义所有 HTTP 接口（/kb/documents, /rag/query 等）
│   ├── providers/
│   │   └── model_gateway.py   # 外部模型网关：统一封装 DeepSeek 推理 + 硅基流动 Embedding/Rerank
│   ├── rag/                   # 【Phase 2 核心】企业级知识库引擎（入库 → 检索 → 生成一条线）
│   │   ├── ingestion.py       # ① 切割与入库（父子分块、表格保护、旧版归档、写 Trace）
│   │   ├── retriever.py       # ② 混合检索（RBAC/版本硬过滤 + Qdrant向量 + BM25 + Rerank）
│   │   └── service.py         # ③ 业务门面（相关性自检、Query改写、双层拒答、原文溯源）
│   ├── sql/                   # 【Phase 3 预留】Text2SQL 语义层 + 只读/RLS 安全校验 + 报错自愈
│   └── agent/                 # 【Phase 3 预留】LangGraph 状态机编排 + 工单人工确认（HITL）
│
└── 【抽屉 5：storage/ & tests/】 ── “运行产物仓库 & 自动化质检部”
    ├── storage/               # 运行时自动生成（不上传 GitHub）
    │   ├── bm25_index.json    # 本地 BM25 关键词索引库（与 Qdrant 保持同步）
    │   └── traces/
    │       ├── ingest_latest.json   # 最近一次切割入库 Trace 报告（字数分布/切割规则/告警）
    │       └── query_traces.jsonl   # 每次 RAG 查询的持久化追踪日志
    └── tests/
        └── test_rag_security.py     # 自动化安全与精度测试（5 道核心红线测试）
```

---

## 二、记住两条「数据流」，面试画架构图随手拈来

### 数据流 1：离线入库链路（文档怎么变成 Qdrant 里的切片？）
```text
.env（配目录与阈值）
  → app/config.py（读入配置）
  → data/kb_docs/*.md（读取 7 份文档）
  → app/rag/ingestion.py
      ├── parse_markdown_frontmatter()    提取文档头部密级/版本号
      ├── split_sections_parent_child()   按章节/段落/表格切出父子块
      ├── model_gateway.embed_texts()     调硅基流动 bge-m3 转成 1024 维向量
      ├── _archive_older_versions()       新版入库时把旧版 is_latest 置为 False
      └── 写入虚拟机 Qdrant + storage/bm25_index.json + storage/traces/ingest_latest.json
```

### 数据流 2：在线问答链路（用户提一个问题，经过哪几个文件？）
```text
用户请求（带角色 role，如 store_manager）
  → app/api/routes.py（接住 POST /api/rag/query，查出预设角色权限 UserContext）
  → app/rag/service.py（RAGService.answer）
      ├── 1. 调 app/rag/retriever.py（HybridRetriever.search）
      │     ├── _build_qdrant_filter()    先拼 RBAC 密级 + is_latest=True 硬过滤
      │     ├── _dense_search()           查虚拟机 Qdrant（向量捞 Top-12）
      │     ├── _bm25_search()            查本地 BM25（关键词捞 Top-12）
      │     ├── _rrf_fuse()               RRF 融合去重
      │     └── model_gateway.rerank()    调 bge-reranker-v2-m3 精排留 Top-4
      ├── 2. 相关性自检：若 Top-1 分数 < 0.45 → 调 DeepSeek 改写 Query 重查 1 次
      ├── 3. 双层拒答防线：分数 < 0.30 直接拒答；否则喂完整父章节给 DeepSeek 生成带出处答案
      └── 4. 持久化轨迹 → 追加写入 storage/traces/query_traces.jsonl
```

---

## 三、面试官 6 大高频“指着代码拷问”速查表

| 面试官怎么问？ | 你立刻打开哪个文件 & 怎么答？ |
| :--- | :--- |
| **Q1：你的数据库、模型 Key、切片字数参数都配在哪里？换环境要改代码吗？** | 指 **`.env` + `app/config.py`**。<br>答：“所有环境参数全收口在 `.env` 并由 Pydantic `Settings` 统一加载，包括文档目录、PG/Qdrant 地址、切片上限与告警阈值。开发连本地虚拟机，上线切生产库或私有化模型只需改 `.env`，业务代码零改动。” |
| **Q2：文档是怎么切的？遇到表格切坏了怎么办？怎么知道切得好不好？** | 指 **`app/rag/ingestion.py` 的 `split_sections_parent_child()`** + **`storage/traces/ingest_latest.json`**。<br>答：“采用结构化父子分块：按 `##` 保留完整章节作父块，表格整块保护（`table_intact`），超长表按行拆并自动续表头（`table_split_with_header`）。每条切片 Payload 都记录了 `chunk_index`、`chunk_rule`、`child_chars`，入库后自动生成 Trace 报告统计字数分布和超长告警。” |
| **Q3：怎么保证店长绝对搜不到总部机密文档？靠 Prompt 防吗？** | 指 **`app/schemas.py`（角色权限映射）+ `app/rag/retriever.py` 的 `_build_qdrant_filter()` 与 `_bm25_search()`**。<br>答：“绝不靠 Prompt！在向量检索（Qdrant Payload Filter）和 BM25 检索**之前**，都强制按用户登录态注入 `access_level IN allowed_levels` 做前置物理过滤，无权文档根本进不了模型上下文。” |
| **Q4：制度经常更新，2025 旧版和 2026 新版怎么防止答混？** | 指 **`app/rag/ingestion.py` 的 `_archive_older_versions()`** + **`app/rag/retriever.py`**。<br>答：“文档带 `doc_id + version + is_latest`，同 `doc_id` 新版入库时自动把旧版切片置为 `is_latest=False` 归档留痕；默认查询硬过滤 `is_latest=True`，只有用户明确问‘2025 旧版规定’时才放开历史版本。” |
| **Q5：如果用户问得太口语搜不到，或者问库外问题胡编怎么办？** | 指 **`app/rag/service.py` 的 `retrieve()` 和 `answer()`**。<br>答：“做了两层保障：第一是 Agentic Query 改写，首次 Rerank 得分 `< 0.45` 时自动改写成规范业务词重查 1 次；第二是双层拒答防线——检索得分 `< 0.30` 直接拦截不烧生成 Token，命中实体但无答案时由强约束 Prompt 在生成层触发 Grounding 拒答。” |
| **Q6：你说做了这些防线，怎么验证真的有效？** | 指 **`tests/test_rag_security.py`** + **`storage/traces/query_traces.jsonl`**。<br>答：“专门写了 5 条自动化安全与精度红线测试，覆盖店长越权、总部正常查机密、2025/2026 版本切换、精确报错码/表格命中和库外诱导拒答，全部真实调库跑通；每次查询轨迹都持久化在 `query_traces.jsonl` 可随时回放。” |

---

## 四、后续阶段同步更新规则
- 每完成一个新阶段（Phase 3 / Phase 4），都会同步更新本文件的「目录地图」「数据流」与「面试官拷问速查表」，确保你随时打开这一份文档就能把整个项目从头到尾讲透。
