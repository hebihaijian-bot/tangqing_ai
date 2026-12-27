"""Agentic RAG 业务门面：相关性自检 + Query 自动改写 + 防幻觉拒答 + 强制原文溯源。"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Optional

from app.config import Settings, get_settings
from app.providers.model_gateway import ModelGateway, get_model_gateway
from app.rag.retriever import HybridRetriever
from app.schemas import RetrievedChunk, TraceEvent, UserContext

_HISTORY_QUERY_RE = re.compile(r"(2025|旧版|以前|历史版本|老版本|废止|对比.*旧)")

_REWRITE_SYSTEM_PROMPT = """你是现制饮品连锁企业知识库检索优化助手。
任务：将用户口语化或简略的提问，改写为 1 条精准、规范的中文业务检索语句（适合同时命中向量检索和关键词检索）。
规则：
1. 保留原始核心实体、SKU编码（如 SKU-LM01）、报错码（如 E03/F12/C01）及年份要求；
2. 补全常见业务同义词（如“柠檬能放多久”→“鲜柠檬切片 保存条件 使用效期 标准”）；
3. 严禁回答问题，只输出改写后的单行检索文本，不超过 60 字。"""

_RAG_ANSWER_SYSTEM_PROMPT = """你是「雪盾智链 OpsCopilot」企业级运营知识库助手。
你必须严格遵守以下企业级零幻觉规则：
1. **只能基于下方【参考知识切片】中的事实回答**，严禁使用切片外知识猜测或编造数字、条款、政策。
2. 如果参考切片中没有直接证据能回答用户问题，必须明确回答：“当前权限下的知识库中未检索到相关规定”，禁止强行拼凑。
3. **强制原文溯源**：每一条关键结论或数字后面，必须用 `[文档标题 §章节 | 版本]` 格式标注出处（例如 `[门店原料效期与食品安全红线规范（2026新版） §1. 2026 年最新原料及半成品效期标准表 | 2026.v2]`）。
4. 回答结构清晰、重点突出（善用分点或精简表格），便于一线店长、督导或总部运营立即执行。"""


@dataclass
class RAGRetrievalResult:
    original_query: str
    effective_query: str
    rewritten: bool
    include_history_versions: bool
    top_score: float
    chunks: list[RetrievedChunk]
    traces: list[TraceEvent] = field(default_factory=list)


@dataclass
class RAGAnswerResult:
    answer: str
    refused: bool
    retrieval: RAGRetrievalResult
    citations: list[dict[str, str]]
    total_tokens: int = 0


class RAGService:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        gateway: Optional[ModelGateway] = None,
        retriever: Optional[HybridRetriever] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway or get_model_gateway()
        self.retriever = retriever or HybridRetriever(self.settings, self.gateway)

    @staticmethod
    def _best_score(chunks: list[RetrievedChunk]) -> float:
        if not chunks:
            return 0.0
        top = chunks[0]
        if top.rerank_score is not None:
            return top.rerank_score
        return top.dense_score

    def _rewrite_query(self, query: str) -> str:
        resp = self.gateway.chat(
            messages=[
                {"role": "system", "content": _REWRITE_SYSTEM_PROMPT},
                {"role": "user", "content": query},
            ],
            temperature=0.0,
        )
        rewritten = resp.content.strip().strip('"').strip("'")
        return rewritten or query

    def retrieve(
        self,
        query: str,
        user: UserContext,
        include_history_versions: bool = False,
        mode: Literal["hybrid", "baseline"] = "hybrid",
        enable_rewrite: bool = True,
    ) -> RAGRetrievalResult:
        traces: list[TraceEvent] = []

        # 自动感知用户是否显式询问 2025/旧版历史规定
        want_history = include_history_versions or bool(_HISTORY_QUERY_RE.search(query))

        t0 = time.perf_counter()
        chunks = self.retriever.search(
            query=query,
            user=user,
            include_history_versions=want_history,
            mode=mode,
        )
        top_score = self._best_score(chunks)
        traces.append(
            TraceEvent(
                node="rag_retrieve_first",
                duration_ms=int((time.perf_counter() - t0) * 1000),
                detail={
                    "mode": mode,
                    "query": query,
                    "allowed_levels": user.allowed_access_levels,
                    "include_history_versions": want_history,
                    "hits": len(chunks),
                    "top_score": top_score,
                    "top_docs": [
                        {
                            "doc": c.doc_title,
                            "section": c.section,
                            "version": c.version,
                            "access_level": c.access_level,
                            "dense": c.dense_score,
                            "bm25": c.bm25_score,
                            "rerank": c.rerank_score,
                        }
                        for c in chunks
                    ],
                },
            )
        )

        effective_query = query
        rewritten = False

        # Agentic RAG 相关性自检：若 Rerank 首条得分偏低则触发 1 次 Query Rewrite 重查
        if (
            mode == "hybrid"
            and enable_rewrite
            and top_score < self.settings.rag_rewrite_threshold
        ):
            t1 = time.perf_counter()
            new_query = self._rewrite_query(query)
            if new_query and new_query != query:
                retry_chunks = self.retriever.search(
                    query=new_query,
                    user=user,
                    include_history_versions=want_history,
                    mode=mode,
                )
                retry_score = self._best_score(retry_chunks)
                traces.append(
                    TraceEvent(
                        node="rag_query_rewrite_retry",
                        duration_ms=int((time.perf_counter() - t1) * 1000),
                        detail={
                            "rewritten_query": new_query,
                            "prev_top_score": top_score,
                            "retry_top_score": retry_score,
                            "adopted": retry_score > top_score,
                        },
                    )
                )
                if retry_score > top_score:
                    chunks = retry_chunks
                    top_score = retry_score
                    effective_query = new_query
                    rewritten = True

        return RAGRetrievalResult(
            original_query=query,
            effective_query=effective_query,
            rewritten=rewritten,
            include_history_versions=want_history,
            top_score=top_score,
            chunks=chunks,
            traces=traces,
        )

    @staticmethod
    def build_context_and_citations(
        chunks: list[RetrievedChunk],
        use_parent: bool = True,
    ) -> tuple[str, list[dict[str, str]]]:
        """对命中切片按父章节去重拼接，避免把同一完整章节重复塞进上下文浪费 Token。"""
        seen_parents: set[tuple[str, str, str]] = set()
        blocks: list[str] = []
        citations: list[dict[str, str]] = []

        for ch in chunks:
            key = (ch.doc_id, ch.version, ch.section)
            if key in seen_parents:
                continue
            seen_parents.add(key)
            idx = len(blocks) + 1
            text_body = ch.parent_content if (use_parent and ch.parent_content) else ch.content
            blocks.append(
                f"--- [参考片段 {idx}] 文档：《{ch.doc_title}》 | 章节：{ch.section} | "
                f"版本：{ch.version} | 密级：{ch.access_level} ---\n{text_body}"
            )
            citations.append(
                {
                    "index": str(idx),
                    "doc_id": ch.doc_id,
                    "doc_title": ch.doc_title,
                    "section": ch.section,
                    "version": ch.version,
                    "access_level": ch.access_level,
                    "score": str(
                        ch.rerank_score if ch.rerank_score is not None else ch.dense_score
                    ),
                }
            )
        return "\n\n".join(blocks), citations

    def answer(
        self,
        query: str,
        user: UserContext,
        include_history_versions: bool = False,
        mode: Literal["hybrid", "baseline"] = "hybrid",
        enable_rewrite: bool = True,
    ) -> RAGAnswerResult:
        retrieval = self.retrieve(
            query=query,
            user=user,
            include_history_versions=include_history_versions,
            mode=mode,
            enable_rewrite=enable_rewrite,
        )

        # 低置信度拒答防线（仅在 hybrid + rerank 可用时按阈值拦截；无命中时直接拦截）
        threshold = (
            self.settings.rag_refusal_threshold
            if (mode == "hybrid" and self.settings.rerank_provider == "api")
            else 0.25
        )
        if not retrieval.chunks or retrieval.top_score < threshold:
            refusal_msg = (
                f"抱歉，在您当前角色（**{user.display_name}**，可访问密级：`{', '.join(user.allowed_access_levels)}`）"
                f"对应的知识库中，**未检索到与该问题直接相关的有效规定**（最高相关度得分：`{retrieval.top_score:.4f}`）。\n\n"
                "可能原因：\n"
                "1. 该内容属于更高密级（如督导受控或总部机密政策），当前账号无权查阅；\n"
                "2. 知识库尚未收录该主题，请核对关键词或联系总部营运补充文档。"
            )
            refusal_res = RAGAnswerResult(
                answer=refusal_msg,
                refused=True,
                retrieval=retrieval,
                citations=[],
                total_tokens=0,
            )
            self._persist_query_trace(user=user, query=query, result=refusal_res)
            return refusal_res

        context_text, citations = self.build_context_and_citations(
            retrieval.chunks, use_parent=(mode == "hybrid")
        )
        t_gen = time.perf_counter()
        llm_resp = self.gateway.chat(
            messages=[
                {"role": "system", "content": _RAG_ANSWER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"当前提问用户：{user.display_name}\n"
                        f"用户问题：{query}\n\n"
                        f"【参考知识切片】\n{context_text}"
                    ),
                },
            ]
        )
        llm_refused = "当前权限下的知识库中未检索到相关规定" in llm_resp.content
        retrieval.traces.append(
            TraceEvent(
                node="rag_generate_answer",
                duration_ms=int((time.perf_counter() - t_gen) * 1000),
                detail={
                    "total_tokens": llm_resp.total_tokens,
                    "citations": len(citations),
                    "refused_by_llm_grounding": llm_refused,
                },
            )
        )

        res = RAGAnswerResult(
            answer=llm_resp.content,
            refused=llm_refused,
            retrieval=retrieval,
            citations=[] if llm_refused else citations,
            total_tokens=llm_resp.total_tokens,
        )
        self._persist_query_trace(user=user, query=query, result=res)
        return res

    def _persist_query_trace(
        self,
        user: UserContext,
        query: str,
        result: RAGAnswerResult,
    ) -> None:
        """将每次 RAG 查询的完整执行轨迹追加写入 storage/traces/query_traces.jsonl。"""
        log_path = self.settings.traces_dir / "query_traces.jsonl"
        entry = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "user_role": user.role.value,
            "allowed_levels": user.allowed_access_levels,
            "query": query,
            "effective_query": result.retrieval.effective_query,
            "rewritten": result.retrieval.rewritten,
            "refused": result.refused,
            "top_score": result.retrieval.top_score,
            "total_tokens": result.total_tokens,
            "citations_count": len(result.citations),
            "traces": [t.model_dump() for t in result.retrieval.traces],
        }
        with log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
