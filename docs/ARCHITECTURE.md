# 技术架构与实施方案（ARCHITECTURE）：雪盾智链 OpsCopilot

> **设计原则**：轻量无冗余（本地 10G 可用内存轻松丝滑运行）、高内聚分层（借鉴生产级 Agent 服务分层，核心代码控制在 15 个左右清晰模块内）、面试经得起逐行深挖、支持云端低成本验证与私有化一键切换。

---

## 1. 总体系统架构

```mermaid
flowchart TB
    subgraph UI["前端层：双栏 Web 交互与可观测控制台 (HTML/JS/Tailwind, 零构建依赖)"]
        ChatPanel["左侧：角色切换 + SSE 流式对话 + 引用溯源 + 工单确认卡片"]
        TracePanel["右侧：实时 Trace 面板 (路由/检索得分/SQL/耗时/Token)"]
    end

    subgraph API["接口层：FastAPI 服务 (app/api/)"]
        ChatAPI["POST /api/chat/stream (SSE流式)"]
        ApproveAPI["POST /api/chat/approve (HITL人工确认恢复)"]
        KBAPI["GET/POST /api/kb/* (文档列表/版本入库)"]
        HealthAPI["GET /api/health"]
    end

    subgraph Agent["编排层：LangGraph 状态机 (app/agent/)"]
        Guard["入口鉴权 & 上下文注入 (RBAC/RLS Context)"]
        Router["意图路由器 (RAG / Text2SQL / Hybrid / Clarify)"]
        RAGNode["Agentic RAG 节点 (含自检与 Query Rewrite)"]
        SQLNode["Text2SQL 节点 (语义层 + 安全校验 + 报错自愈)"]
        OrderNode["工单生成节点 + interrupt 人工确认断点"]
        SynthNode["综合生成节点 (强引用溯源 + 流式输出)"]
    end

    subgraph Core["能力引擎层 (app/rag/ & app/sql/ & app/providers/)"]
        Parser["文档解析 & 父子分块器"]
        Hybrid["混合检索引擎 (Qdrant/Chroma + BM25 + RRF)"]
        Reranker["精排器 (API Cross-Encoder Rerank)"]
        SQLGuard["SQL 只读校验器 + RLS 行级权限硬注入"]
        Gateway["统一模型网关 (OpenAI 兼容接口，支持云端/私有化一键切)"]
    end

    subgraph Storage["企业级容器化存储层 (Linux 虚拟机 / Codespaces Docker 部署)"]
        VecDB[("Qdrant 向量数据库\n(192.168.35.100:6333 + Web Dashboard)")]
        BM25Idx[("BM25 倒排索引\n(本地持久化索引)")]
        BizDB[("PostgreSQL 16 业务数据库\n(192.168.35.100:5432)")]
        StateDB[("Checkpointer 状态持久化\n(PostgreSQL / SQLite)")]
    end

    ChatPanel <--> ChatAPI
    ChatPanel <--> ApproveAPI
    ChatPanel <--> KBAPI
    TracePanel <-- SSE Trace Events --> ChatAPI

    ChatAPI --> Guard --> Router
    Router --> RAGNode
    Router --> SQLNode
    Router --> SynthNode
    RAGNode --> OrderNode
    SQLNode --> OrderNode
    RAGNode --> SynthNode
    SQLNode --> SynthNode
    OrderNode --> SynthNode
    ApproveAPI --> StateDB

    RAGNode --> Hybrid --> Reranker
    Parser --> VecDB
    Parser --> BM25Idx
    Hybrid --> VecDB
    Hybrid --> BM25Idx
    SQLNode --> SQLGuard --> BizDB
    Agent --> StateDB
    Core --> Gateway
```

---

## 2. LangGraph 状态机流转设计

为了做到“可控、可观测、可打断、防死循环”，核心 Agent 编排采用显式状态机：

```mermaid
stateDiagram-v2
    [*] --> load_context: 注入角色 RBAC/RLS 上下文
    load_context --> intent_router: 识别意图与是否缺关键粒度

    intent_router --> clarify_node: 意图/口径模糊需追问
    intent_router --> rag_retrieve: 纯知识库问答 / 复合任务第一步
    intent_router --> text2sql_exec: 纯数据查询

    rag_retrieve --> rag_grade: 评估召回得分与相关性
    rag_grade --> query_rewrite: 得分 < 0.45 且未重试过
    query_rewrite --> rag_retrieve: 二次检索 (最多1次)
    rag_grade --> text2sql_exec: 复合任务仍需查数
    rag_grade --> check_action: 知识充足，判断是否需建工单

    text2sql_exec --> sql_repair: 执行报错且重试 < 2
    sql_repair --> text2sql_exec: 携带报错信息修复 SQL
    text2sql_exec --> rag_retrieve: 复合任务还需查 SOP
    text2sql_exec --> check_action: 数据就绪，判断是否需建工单

    check_action --> draft_work_order: 需创建报障/调拨工单
    check_action --> synthesize_answer: 无需写操作，直接综合回答

    draft_work_order --> hitl_interrupt: 暂停等待人工确认 (interrupt)
    hitl_interrupt --> execute_work_order: 用户点「确认」
    hitl_interrupt --> synthesize_answer: 用户点「取消」
    execute_work_order --> synthesize_answer: 落库并返回真实工单号

    clarify_node --> [*]
    synthesize_answer --> [*]
```

### 关键工程防护设计
- **死循环熔断**：`AgentState.step_count` 每经过一个 Node 自增 1；在所有条件边中强制判断 `if step_count >= 6: return "synthesize_answer"`。
- **Checkpointer 持久化**：使用 `langgraph-checkpoint-sqlite` 将每个 `thread_id` 的状态存入本地 SQLite；当流程停在 `hitl_interrupt` 时，前端展示确认卡片，用户点击确认后调用 `/api/chat/approve` 携带 `thread_id` 无缝唤醒继续执行。
- **SSE 双通道事件流**：`/api/chat/stream` 返回标准 Server-Sent Events，区分 4 种事件类型：
  - `event: trace`（节点进入/退出、召回列表、SQL 语句、耗时）→ 驱动右侧调试面板实时刷新；
  - `event: token`（正文增量文本）→ 驱动左侧打字机效果；
  - `event: approval_required`（工单草案 JSON）→ 驱动左侧弹出人工确认卡片；
  - `event: done`（引用源列表、汇总耗时、Token 统计）。

---

## 3. 技术栈选型与权衡说明（面试高频考点）

| 层级 | 选型方案 | 为什么选它？（权衡与亮点） |
| :--- | :--- | :--- |
| **Web 框架** | `FastAPI` + `Uvicorn` | 异步原生支持 SSE 流式输出，Pydantic 强类型校验，生态最贴合企业 Python AI 服务。 |
| **RAG 核心** | `LlamaIndex` 核心组件 + 自研轻量混合检索与治理层 | 贴合简历技能栈；用 LlamaIndex 优雅处理父子/窗口分块与文档解析，同时把 **RBAC 硬过滤、版本治理、BM25+Vector RRF 融合、Rerank 阈值拒答** 写成清晰可控的模块化代码，面试时每一行都能讲透，不当“黑盒调包侠”。 |
| **Agent 编排** | `LangGraph` + `langchain-openai` | 显式 `State / Node / Conditional Edge` 天然适配企业可控流程、状态持久化与 `interrupt` 人工确认。 |
| **向量存储** | `Qdrant`（Docker 独立服务，部署于 Linux 虚拟机 `:6333`） | Rust 编写、单容器仅占 ~200MB 内存，原生支持强大 Payload Metadata 前置过滤（`access_level`、`is_latest`、`doc_id`），自带 Web Dashboard 直观展示切片与权限标签。 |
| **关键词检索** | `rank_bm25` + `jieba` 中文分词 | 轻量纯 Python，对中文餐饮/供应链专有名词（如 `SKU-LM01`、`ZZ-001`、条款编号）精确召回极佳。 |
| **业务数据库** | `PostgreSQL 16`（Docker 独立服务，部署于 Linux 虚拟机 `:5432`） | 与个人过往 PostgreSQL / KingbaseES 复杂 SQL 调优履历高度契合，通过 `SQLAlchemy` 访问，兼顾生产级 Text2SQL 演示与行级权限（RLS）校验。 |
| **模型解耦层** | **双模式可插拔网关**：<br>推理：`DeepSeek 官方 API` (`deepseek-chat`)<br>Embedding / Rerank：支持云端 API（硅基流动 `BAAI/bge-m3` + `bge-reranker-v2-m3`）或本地超轻量 ONNX（`FastEmbed`）一键切换 | **核心解决内存瓶颈**：零 PyTorch/本地大模型权重占用；统一走配置解耦，私有化交付只需修改 `.env` 指向本地 vLLM / Xinference，业务代码零改动。 |
| **前端界面** | 单个干净的原生 `HTML + Tailwind CDN + Marked.js` 页面（由 FastAPI 托管） | 无需装 Node/npm 打包工具，省内存、零环境坑，且能做出媲美商用控制台的双栏流式 + Trace 调试体验。 |

---

## 4. 精炼项目目录规划

控制在约 15 个核心代码文件，结构清晰、无废代码：

```text
D:\tangqing_aiProject\
├── docs/
│   ├── PRD.md                    # 产品需求规格说明书（本文档配套）
│   └── ARCHITECTURE.md           # 技术架构与实施方案（本文件）
├── data/
│   ├── kb_docs/                  # 高仿真连锁饮品企业知识库文档（含版本迭代、表格、三级密级）
│   │   ├── 01_门店现制饮品操作SOP_v2.md            (L1_PUBLIC, is_latest=true)
│   │   ├── 02_原料效期与食品安全红线_2025_v1.md     (L1_PUBLIC, is_latest=false -> 旧版测试用)
│   │   ├── 02_原料效期与食品安全红线_2026_v2.md     (L1_PUBLIC, is_latest=true  -> 新版覆盖)
│   │   ├── 03_门店常见设备故障排查与报障手册.md      (L1_PUBLIC, is_latest=true)
│   │   ├── 04_区域督导巡店稽核与评分细则.md         (L2_SUPERVISOR, is_latest=true)
│   │   ├── 05_2026原料库存预警与紧急调拨SOP.md      (L2_SUPERVISOR, is_latest=true)
│   │   └── 06_总部2026加盟返利与毛利考核机密政策.md  (L3_HQ_CONFIDENTIAL, is_latest=true)
│   └── init_biz_db.py            # 一键初始化仿真业务库（门店/日销售/原料库存/工单表）
├── app/
│   ├── config.py                 # 环境变量与模型网关配置（支持一键切云端/私有化）
│   ├── schemas.py                # Pydantic 请求/响应/角色上下文/Trace 数据模型
│   ├── providers/
│   │   └── model_gateway.py      # 统一封装 LLM、Embedding、Rerank API 调用与 Token 统计
│   ├── rag/
│   │   ├── ingestion.py          # 文档解析、父子分块、版本覆盖与入库（Qdrant + BM25）
│   │   ├── retriever.py          # RBAC/版本硬过滤 + 混合检索(RRF) + Cross-Encoder Rerank
│   │   └── service.py            # 检索门面（含置信度判断、原文溯源格式化）
│   ├── sql/
│   │   ├── semantic_layer.py     # Schema 元数据 + 标准业务口径字典（PSD/DOS/AOV）
│   │   ├── guard.py              # SQL 只读校验 + RLS 行级权限硬注入
│   │   └── engine.py             # Text2SQL 生成、安全执行与报错自愈重试
│   ├── agent/
│   │   ├── state.py              # LangGraph AgentState 定义
│   │   ├── tools.py              # 工单创建等业务工具（含数据库写入与审计日志）
│   │   └── graph.py              # LangGraph 状态机节点、条件边、熔断与 HITL interrupt
│   ├── api/
│   │   └── routes.py             # FastAPI 路由：/chat/stream, /chat/approve, /kb/*, /health
│   └── main.py                   # 应用入口 + 托管静态双栏前端页面
├── web/
│   └── index.html                # 高颜值双栏交互 + 右侧实时 Trace 面板 + 工单确认弹窗
├── eval/
│   ├── golden_dataset.json       # 30 条黄金测试集（覆盖 6 大评测维度）
│   └── run_eval.py               # 一键对比 Baseline vs Optimized 输出量化评测报告
├── tests/
│   └── test_security_and_rag.py  # 权限拦截、版本过滤、SQL 注入防线核心单元测试
├── .env.example                  # API Key 与模型配置模板
├── requirements.txt              # 精简 Python 依赖清单
├── Dockerfile                    # 生产级容器化参考配置
└── README.md                     # 项目说明书、架构图、启动指南与评测成绩单
```

---

## 5. 业务数据库 Schema 规划（用于 Text2SQL 智能问数）

在 `data/init_biz_db.py` 中生成 4 张高度仿真的连锁业务表（覆盖郑州大区 `HN-ZZ`、洛阳大区 `HN-LY`、华东上海大区 `SH-HD` 共 12 家门店、近 30 天真实波动数据，特意埋入低库存预警与营收下滑样本方便演示）：

1. **`stores`（门店档案表）**
   - `store_id` (PK, 如 `ZZ-001`), `store_name` (如 `郑州正弘城店`), `region_id` (`HN-ZZ`), `region_name` (`郑州大区`), `city`, `store_tier` (`A级核心商圈/B级社区/C级校园`), `open_date`, `manager_name`
2. **`daily_sales`（门店日经营流水表）**
   - `id`, `store_id`, `biz_date`, `order_count`（订单数）, `cup_count`（出杯量）, `revenue`（营业额元）, `avg_ticket`（客单价）, `refund_count`（退单数）, `top_sku`（当日爆品）
3. **`store_inventory`（门店核心原料库存表）**
   - `id`, `store_id`, `sku_code`（如 `SKU-LM01` 鲜柠檬、`SKU-SY02` 果糖浆、`SKU-ML03` 厚乳）, `sku_name`, `category`, `stock_qty`（当前库存）, `unit`, `avg_daily_usage`（近7日日均消耗）, `updated_at`
   - *注：故意设置 `ZZ-001`、`ZZ-003` 的鲜柠檬/糖浆 `DOS < 2.5` 天，方便演练“问数查预警 → 查调拨 SOP → 人工确认下工单”全链路闭环！*
4. **`work_orders`（巡检/报障/调拨工单表）**
   - `order_id` (PK, 如 `WO-20261226-001`), `store_id`, `region_id`, `order_type` (`紧急调拨 / 设备报障 / 督导整改`), `priority` (`高/中/低`), `title`, `detail`, `created_by_role`, `status` (`已提交/处理中/已完成`), `created_at`

---

## 6. 分阶段实施路线（4 个里程碑）

| 阶段 | 核心交付物 | 阶段验收标准（Definition of Done） |
| :--- | :--- | :--- |
| **Phase 1：地基与数据底座** | 目录骨架、`docker-compose.infra.yml`（虚拟机拉起 PostgreSQL 16 + Qdrant）、`requirements.txt`、`.env.example`、7 份高仿真知识库文档（含 2025/2026 版本冲突与三级密级）、PostgreSQL 业务库初始化脚本、统一模型网关 `model_gateway.py` | 虚拟机 PostgreSQL + Qdrant 启动且从 Windows 实测连通；PostgreSQL 成功生成 12 店 30 天仿真数据；代码与文档已同步至 GitHub 仓库。 |
| **Phase 2：企业级高级 RAG 引擎** | `ingestion.py`（父子分块+版本治理）、`retriever.py`（RBAC 硬过滤 + 向量/BM25 混合检索 + Rerank）、`service.py`（溯源+拒答）、知识库管理 API | 单元测试通过：店长查不到 L3 机密文档（100% 拦截）；新版 2026 效期规则自动屏蔽 2025 旧版；普通问答输出带 `[文档 §章节]` 引用。 |
| **Phase 3：Text2SQL + LangGraph 编排 + HITL** | `semantic_layer.py`、`guard.py`（只读+RLS硬注入）、`engine.py`（报错自愈）、`graph.py`（完整状态机 + 熔断 + 工单人工确认）、SSE 流式接口 | 跑通 3 大核心场景：① 越权查别店营收被硬拦截；② 查郑州低库存门店自动算 DOS；③ 复合指令“查低库存 + 查调拨 SOP + 建工单”在人工确认处暂停，点确认后真实写入 `work_orders` 表。 |
| **Phase 4：双栏 Trace 控制台 + 30 题评测 + 简历升级** | `web/index.html`（双栏流式+实时 Trace+工单确认卡片）、`eval/golden_dataset.json` & `run_eval.py`（Baseline vs Optimized 对比）、`Dockerfile`、`README.md` | 浏览器打开零报错完成全流程演示；跑出真实评测对比表格；把项目亮点和真实数据更新进你的求职简历并完成一轮高压模拟面试。 |
