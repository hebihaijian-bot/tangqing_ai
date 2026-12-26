# 雪盾智链 OpsCopilot — 企业级知识库与智能问数 Agent 平台

面向超大型现制饮品连锁企业的 **RAG 企业知识库 + Text2SQL 智能问数 + LangGraph 多步 Agent 编排** 工程实战项目。

## 核心能力亮点

- **企业级高级 RAG 知识库**：结构化切片（父子分块）+ `Qdrant` 向量检索 & `BM25` 中文关键词混合检索（RRF 融合）+ Cross-Encoder Rerank 精排 + 置信度拒答与强制 `[文档 §章节]` 原文溯源。
- **三级 RBAC 权限与版本治理**：模拟 `门店店长 / 区域督导 / 总部运营` 登录态，检索前 Metadata 硬过滤防越权泄密；通过 `doc_id + version + is_latest` 治理解决 2025 旧版与 2026 新版制度打架问题。
- **Text2SQL 智能问数 + 行级权限（RLS）**：内置标准语义层业务口径（日均单店营收 PSD、库存可用天数 DOS、客单价 AOV），代码层强制只读拦截 + 行级权限硬注入 + SQL 报错自愈重试。
- **LangGraph 状态机 + 人工确认（HITL）**：显式可控流转 + 最大步数熔断；创建报障/紧急调拨工单前自动 `interrupt` 暂停，经用户人工确认后落库回执。
- **可观测性 + 30 题黄金评测**：双栏 SSE 流式交互 + 右侧全链路 Execution Trace 调试台；内置 Baseline vs Optimized 量化对比评测脚本。

## 项目文档

- 产品需求规格说明书：[docs/PRD.md](docs/PRD.md)
- 技术架构与实施方案：[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## 快速启动（Phase 1 基础设施）

### 1. 启动 PostgreSQL 16 + Qdrant 中间件（Linux 虚拟机或 GitHub Codespaces）
```bash
docker compose -f docker-compose.infra.yml up -d
```

### 2. 配置本地 Python 环境与 `.env`
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# 编辑 .env 填入你的 DeepSeek API Key（及 Embedding/Rerank 配置）
```

### 3. 初始化仿真业务库并启动服务
```powershell
python data/init_biz_db.py
uvicorn app.main:app --reload --port 8000
```
访问 `http://127.0.0.1:8000/api/health` 查看 PostgreSQL 与 Qdrant 连通状态；访问 `http://192.168.35.100:6333/dashboard` 查看 Qdrant 可视化控制台。
