"""知识库文档解析、结构化父子分块、版本治理、入库 Trace 与 Qdrant + BM25 双索引入库。

新手阅读顺序（从配置到入库一条线）：
1. 路径与数据库连接来源：app/config.py（读取 .env 中的 KB_DOCS_DIR、QDRANT_URL、RAG_CHUNK_MAX_CHARS）
2. 切割核心函数：split_sections_parent_child()（决定文档如何按章节、段落、表格切成父子块）
3. 入库主流程：KBIngestionPipeline.ingest_file() / ingest_directory()
4. 切割可观测报告：每次入库自动落盘至 storage/traces/ingest_latest.json
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import jieba
import yaml
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from app.config import Settings, get_settings
from app.providers.model_gateway import ModelGateway, get_model_gateway

# 业务高频专有名词提前加入 jieba 词典，避免切碎 SKU/口径词
_DOMAIN_WORDS = [
    "冰鲜柠檬水",
    "黑糖珍珠",
    "果糖浆",
    "厚乳基底",
    "茉莉绿茶",
    "紧急调拨",
    "日均单店营收",
    "库存可用天数",
    "食安红线",
    "效期标签",
    "巡店稽核",
    "督导整改",
    "设备报障",
    "郑州中心仓",
    "正弘城店",
]
for _w in _DOMAIN_WORDS:
    jieba.add_word(_w)

_CODE_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-\.]{1,}")


def tokenize_zh_en(text: str) -> list[str]:
    """中英文混合分词：保留精确 SKU/报错码/门店编码（如 SKU-LM01, E03, ZZ-001）+ jieba 搜索分词。"""
    codes = [m.group(0).lower() for m in _CODE_PATTERN.finditer(text)]
    words = [w.strip().lower() for w in jieba.lcut_for_search(text) if w.strip()]
    clean_words = [w for w in words if re.search(r"[\u4e00-\u9fffA-Za-z0-9]", w)]
    return clean_words + codes


@dataclass
class ChunkPiece:
    """切割阶段产出的单条父子切片（带可观测诊断信息）。"""

    section: str
    content: str
    parent_content: str
    chunk_rule: str  # paragraph_single / paragraph_merge / table_intact / table_split_with_header
    overlap_chars: int = 0  # 普通父子切分为 0；超长表续表头时为表头字符数


@dataclass
class KBChunkRecord:
    """最终写入 Qdrant Payload 与本地 BM25 索引的完整切片记录。"""

    chunk_id: str
    chunk_index: int          # 文档内顺序编号（0, 1, 2...）
    chunk_rule: str           # 切割规则标记（一眼看出怎么切的）
    child_chars: int          # 子切片字数（质检是否切过大/过碎）
    parent_chars: int         # 完整父章节字数
    overlap_chars: int        # 重叠字数（普通父子块为 0，续表头表格为表头字数）
    doc_id: str
    doc_title: str
    section: str
    version: str
    effective_date: str
    is_latest: bool
    access_level: str
    department: str
    source_file: str
    content: str
    parent_content: str
    tokens: list[str]


def get_qdrant_client(settings: Optional[Settings] = None) -> QdrantClient:
    cfg = settings or get_settings()
    # trust_env=False 跳过 Windows 局域网代理干扰
    return QdrantClient(url=cfg.qdrant_url, timeout=15.0, trust_env=False)


def parse_markdown_frontmatter(raw_text: str, fallback_name: str) -> tuple[dict[str, Any], str]:
    """解析 Markdown 头部 YAML Frontmatter，返回 (metadata, body)。"""
    match = re.match(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n(.*)$", raw_text, flags=re.DOTALL)
    if match:
        meta = yaml.safe_load(match.group(1)) or {}
        body = match.group(2).strip()
    else:
        meta = {}
        body = raw_text.strip()

    meta.setdefault("doc_id", re.sub(r"[^a-zA-Z0-9_\-]+", "_", Path(fallback_name).stem))
    meta.setdefault("title", Path(fallback_name).stem)
    meta.setdefault("version", "2026.v1")
    meta.setdefault("effective_date", "2026-01-01")
    meta.setdefault("is_latest", True)
    meta.setdefault("access_level", "L1_PUBLIC")
    meta.setdefault("department", "通用营运")
    meta["effective_date"] = str(meta["effective_date"])
    meta["is_latest"] = bool(meta["is_latest"])
    return meta, body


def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages.append(f"## 第 {idx} 页\n{txt}")
    return "\n\n".join(pages)


def split_sections_parent_child(
    body: str,
    doc_title: str,
    child_max_chars: int = 340,
) -> list[ChunkPiece]:
    """【核心切割函数】结构化父子分块（Parent-Child Chunking）。

    具体切割逻辑（4 条规则）：
    1. 先按二级标题 `## ` 拆成完整章节 -> 作为 Parent（父块，命中后完整喂给大模型）。
    2. 每个章节内再按空行拆成自然段落或 Markdown 表格块。
    3. 遇到 Markdown 表格（以 `|` 开头）：
       - 长度 <= 2 * child_max_chars 或 <= 4 行：整表保护不拆分（规则：table_intact）。
       - 超长表格：按行分组拆分，且每块自动续上表头两行（规则：table_split_with_header，记录 overlap_chars=表头字数）。
    4. 普通文字段落：按 child_max_chars 上限尽量合并相邻短段落（paragraph_merge / paragraph_single），
       不在句子中间硬切，也不做生硬字数重叠（因父块已保留完整章节上下文）。
    """
    parts = re.split(r"(?m)^##\s+", body)
    sections: list[tuple[str, str]] = []

    if parts[0].strip():
        intro = re.sub(r"(?m)^#\s+.*$", "", parts[0]).strip()
        if intro:
            sections.append(("概述与声明", intro))

    for part in parts[1:]:
        lines = part.splitlines()
        sec_title = lines[0].strip() if lines else "正文"
        sec_body = "\n".join(lines[1:]).strip()
        if sec_body:
            sections.append((sec_title, sec_body))

    results: list[ChunkPiece] = []
    for sec_title, sec_body in sections:
        parent_text = f"【{doc_title} §{sec_title}】\n{sec_body}"
        blocks = [b.strip() for b in re.split(r"\n\s*\n", sec_body) if b.strip()]
        current_buf: list[str] = []
        current_len = 0

        def flush_buf() -> None:
            nonlocal current_buf, current_len
            if current_buf:
                rule = "paragraph_merge" if len(current_buf) > 1 else "paragraph_single"
                child_body = "\n\n".join(current_buf)
                child_text = f"{doc_title} - {sec_title}\n{child_body}"
                results.append(
                    ChunkPiece(
                        section=sec_title,
                        content=child_text,
                        parent_content=parent_text,
                        chunk_rule=rule,
                        overlap_chars=0,
                    )
                )
                current_buf = []
                current_len = 0

        for block in blocks:
            is_table = block.lstrip().startswith("|")
            if is_table:
                flush_buf()
                t_lines = [ln for ln in block.splitlines() if ln.strip()]
                if len(block) <= child_max_chars * 2 or len(t_lines) <= 4:
                    results.append(
                        ChunkPiece(
                            section=sec_title,
                            content=f"{doc_title} - {sec_title}\n{block}",
                            parent_content=parent_text,
                            chunk_rule="table_intact",
                            overlap_chars=0,
                        )
                    )
                else:
                    header = "\n".join(t_lines[:2])
                    group: list[str] = []
                    piece_idx = 0
                    for row in t_lines[2:]:
                        group.append(row)
                        if len(header) + sum(len(x) for x in group) >= child_max_chars:
                            tbl_chunk = header + "\n" + "\n".join(group)
                            results.append(
                                ChunkPiece(
                                    section=sec_title,
                                    content=f"{doc_title} - {sec_title}\n{tbl_chunk}",
                                    parent_content=parent_text,
                                    chunk_rule="table_split_with_header",
                                    overlap_chars=0 if piece_idx == 0 else len(header),
                                )
                            )
                            piece_idx += 1
                            group = []
                    if group:
                        tbl_chunk = header + "\n" + "\n".join(group)
                        results.append(
                            ChunkPiece(
                                section=sec_title,
                                content=f"{doc_title} - {sec_title}\n{tbl_chunk}",
                                parent_content=parent_text,
                                chunk_rule="table_split_with_header",
                                overlap_chars=0 if piece_idx == 0 else len(header),
                            )
                        )
                continue

            if current_len + len(block) > child_max_chars and current_buf:
                flush_buf()
            current_buf.append(block)
            current_len += len(block)

        flush_buf()

    return results


class KBIngestionPipeline:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        gateway: Optional[ModelGateway] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.gateway = gateway or get_model_gateway()
        self.qdrant = get_qdrant_client(self.settings)
        self.bm25_path = self.settings.storage_dir / "bm25_index.json"
        self.traces_dir = self.settings.traces_dir

    def ensure_collection(self, vector_dim: int, recreate: bool = False) -> None:
        name = self.settings.qdrant_collection
        exists = self.qdrant.collection_exists(name)
        if exists and recreate:
            self.qdrant.delete_collection(name)
            exists = False

        if not exists:
            self.qdrant.create_collection(
                collection_name=name,
                vectors_config=qmodels.VectorParams(
                    size=vector_dim,
                    distance=qmodels.Distance.COSINE,
                ),
            )
            # 为高频过滤与排序字段建 Payload 索引
            for field_name, schema in [
                ("access_level", qmodels.PayloadSchemaType.KEYWORD),
                ("doc_id", qmodels.PayloadSchemaType.KEYWORD),
                ("version", qmodels.PayloadSchemaType.KEYWORD),
                ("chunk_rule", qmodels.PayloadSchemaType.KEYWORD),
                ("chunk_index", qmodels.PayloadSchemaType.INTEGER),
                ("is_latest", qmodels.PayloadSchemaType.BOOL),
            ]:
                self.qdrant.create_payload_index(
                    collection_name=name,
                    field_name=field_name,
                    field_schema=schema,
                )

    def _load_bm25_records(self) -> list[dict[str, Any]]:
        if not self.bm25_path.exists():
            return []
        return json.loads(self.bm25_path.read_text(encoding="utf-8"))

    def _save_bm25_records(self, records: list[dict[str, Any]]) -> None:
        self.bm25_path.write_text(
            json.dumps(records, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _archive_older_versions(self, doc_id: str, new_version: str) -> int:
        """同 doc_id 新版入库时，将 Qdrant 和 BM25 中的其他旧版本标记为 is_latest=False。"""
        name = self.settings.qdrant_collection
        if self.qdrant.collection_exists(name):
            flt = qmodels.Filter(
                must=[
                    qmodels.FieldCondition(
                        key="doc_id", match=qmodels.MatchValue(value=doc_id)
                    ),
                    qmodels.FieldCondition(
                        key="is_latest", match=qmodels.MatchValue(value=True)
                    ),
                ],
                must_not=[
                    qmodels.FieldCondition(
                        key="version", match=qmodels.MatchValue(value=new_version)
                    )
                ],
            )
            self.qdrant.set_payload(
                collection_name=name,
                payload={"is_latest": False},
                points=flt,
            )

        records = self._load_bm25_records()
        archived_count = 0
        for rec in records:
            if rec["doc_id"] == doc_id and rec["version"] != new_version and rec["is_latest"]:
                rec["is_latest"] = False
                archived_count += 1
        if archived_count:
            self._save_bm25_records(records)
        return archived_count

    def ingest_file(
        self,
        file_path: Path,
        override_meta: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """解析、切割并入库单个 Markdown 或 PDF 文件，返回含切割明细的 Trace 数据。"""
        t_start = time.perf_counter()
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            body = extract_text_from_pdf(file_path)
            meta, _ = parse_markdown_frontmatter("", file_path.name)
        else:
            raw = file_path.read_text(encoding="utf-8")
            meta, body = parse_markdown_frontmatter(raw, file_path.name)

        if override_meta:
            meta.update({k: v for k, v in override_meta.items() if v is not None})

        pieces = split_sections_parent_child(
            body=body,
            doc_title=str(meta["title"]),
            child_max_chars=self.settings.rag_chunk_max_chars,
        )
        if not pieces:
            return {
                "file": file_path.name,
                "chunks": 0,
                "archived_old_chunks": 0,
                "chunk_details": [],
            }

        t_embed = time.perf_counter()
        vectors = self.gateway.embed_texts([p.content for p in pieces])
        embed_ms = int((time.perf_counter() - t_embed) * 1000)

        self.ensure_collection(vector_dim=len(vectors[0]), recreate=False)

        archived_old = 0
        if meta["is_latest"]:
            archived_old = self._archive_older_versions(
                doc_id=str(meta["doc_id"]), new_version=str(meta["version"])
            )

        points: list[qmodels.PointStruct] = []
        new_records: list[KBChunkRecord] = []
        chunk_details: list[dict[str, Any]] = []
        warnings: list[str] = []

        for idx, (piece, vec) in enumerate(zip(pieces, vectors)):
            chunk_uuid = str(
                uuid.uuid5(
                    uuid.NAMESPACE_DNS,
                    f"{meta['doc_id']}:{meta['version']}:{idx}",
                )
            )
            c_len = len(piece.content)
            p_len = len(piece.parent_content)
            if c_len < self.settings.rag_chunk_min_warn_chars:
                warnings.append(f"chunk#{idx} 偏短({c_len}字 < {self.settings.rag_chunk_min_warn_chars})")
            elif c_len > self.settings.rag_chunk_max_warn_chars:
                warnings.append(f"chunk#{idx} 偏长({c_len}字 > {self.settings.rag_chunk_max_warn_chars})")

            record = KBChunkRecord(
                chunk_id=chunk_uuid,
                chunk_index=idx,
                chunk_rule=piece.chunk_rule,
                child_chars=c_len,
                parent_chars=p_len,
                overlap_chars=piece.overlap_chars,
                doc_id=str(meta["doc_id"]),
                doc_title=str(meta["title"]),
                section=piece.section,
                version=str(meta["version"]),
                effective_date=str(meta["effective_date"]),
                is_latest=bool(meta["is_latest"]),
                access_level=str(meta["access_level"]),
                department=str(meta["department"]),
                source_file=file_path.name,
                content=piece.content,
                parent_content=piece.parent_content,
                tokens=tokenize_zh_en(piece.content),
            )
            new_records.append(record)

            payload = asdict(record)
            payload.pop("tokens", None)
            points.append(
                qmodels.PointStruct(id=chunk_uuid, vector=vec, payload=payload)
            )

            chunk_details.append(
                {
                    "chunk_index": idx,
                    "chunk_id": chunk_uuid,
                    "section": piece.section,
                    "chunk_rule": piece.chunk_rule,
                    "child_chars": c_len,
                    "parent_chars": p_len,
                    "overlap_chars": piece.overlap_chars,
                    "preview": piece.content.replace("\n", " ")[:90],
                }
            )

        self.qdrant.upsert(
            collection_name=self.settings.qdrant_collection,
            points=points,
            wait=True,
        )

        # 同步幂等更新本地 BM25 索引
        existing = self._load_bm25_records()
        new_ids = {r.chunk_id for r in new_records}
        merged = [r for r in existing if r["chunk_id"] not in new_ids]
        merged.extend(asdict(r) for r in new_records)
        self._save_bm25_records(merged)

        return {
            "file": file_path.name,
            "doc_id": meta["doc_id"],
            "title": meta["title"],
            "version": meta["version"],
            "access_level": meta["access_level"],
            "is_latest": meta["is_latest"],
            "chunks": len(new_records),
            "archived_old_chunks": archived_old,
            "embed_ms": embed_ms,
            "total_ms": int((time.perf_counter() - t_start) * 1000),
            "warnings": warnings,
            "chunk_details": chunk_details,
        }

    def ingest_directory(
        self,
        docs_dir: Optional[Path] = None,
        recreate: bool = True,
    ) -> list[dict[str, Any]]:
        """批量重建知识库目录，并自动输出落盘版「入库切割 Trace 报告」。"""
        t_all = time.perf_counter()
        target_dir = docs_dir or self.settings.kb_docs_dir
        files = sorted(
            [p for p in target_dir.iterdir() if p.suffix.lower() in {".md", ".pdf"}]
        )
        if recreate:
            if self.qdrant.collection_exists(self.settings.qdrant_collection):
                self.qdrant.delete_collection(self.settings.qdrant_collection)
            if self.bm25_path.exists():
                self.bm25_path.unlink()

        summary: list[dict[str, Any]] = []
        for path in files:
            summary.append(self.ingest_file(path))

        # 聚合统计并保存 Ingestion Trace 报告
        all_details = [c for item in summary for c in item.get("chunk_details", [])]
        char_lens = [c["child_chars"] for c in all_details]
        rule_counts: dict[str, int] = {}
        for c in all_details:
            rule_counts[c["chunk_rule"]] = rule_counts.get(c["chunk_rule"], 0) + 1
        all_warnings = [
            f"{item['file']}: {w}"
            for item in summary
            for w in item.get("warnings", [])
        ]

        now = datetime.now()
        trace_report = {
            "trace_id": f"ingest_{now.strftime('%Y%m%d_%H%M%S')}",
            "timestamp": now.isoformat(timespec="seconds"),
            "config": {
                "docs_dir": str(target_dir),
                "qdrant_url": self.settings.qdrant_url,
                "qdrant_collection": self.settings.qdrant_collection,
                "embedding_model": self.settings.embedding_model,
                "rag_chunk_max_chars": self.settings.rag_chunk_max_chars,
                "rag_chunk_min_warn_chars": self.settings.rag_chunk_min_warn_chars,
                "rag_chunk_max_warn_chars": self.settings.rag_chunk_max_warn_chars,
            },
            "stats": {
                "total_files": len(summary),
                "total_chunks": len(all_details),
                "min_child_chars": min(char_lens) if char_lens else 0,
                "avg_child_chars": round(sum(char_lens) / len(char_lens), 1) if char_lens else 0,
                "max_child_chars": max(char_lens) if char_lens else 0,
                "rule_counts": rule_counts,
                "warnings": all_warnings,
                "total_duration_ms": int((time.perf_counter() - t_all) * 1000),
            },
            "documents": summary,
        }

        ts_file = self.traces_dir / f"{trace_report['trace_id']}.json"
        latest_file = self.traces_dir / "ingest_latest.json"
        payload_text = json.dumps(trace_report, ensure_ascii=False, indent=2)
        ts_file.write_text(payload_text, encoding="utf-8")
        latest_file.write_text(payload_text, encoding="utf-8")
        return summary

    def list_documents(self) -> list[dict[str, Any]]:
        records = self._load_bm25_records()
        grouped: dict[tuple[str, str], dict[str, Any]] = {}
        for rec in records:
            key = (rec["doc_id"], rec["version"])
            if key not in grouped:
                grouped[key] = {
                    "doc_id": rec["doc_id"],
                    "title": rec["doc_title"],
                    "version": rec["version"],
                    "effective_date": rec["effective_date"],
                    "is_latest": rec["is_latest"],
                    "access_level": rec["access_level"],
                    "department": rec["department"],
                    "source_file": rec["source_file"],
                    "chunk_count": 0,
                }
            grouped[key]["chunk_count"] += 1
        return sorted(
            grouped.values(),
            key=lambda d: (d["access_level"], d["doc_id"], not d["is_latest"]),
        )

    def list_chunks(
        self,
        doc_id: Optional[str] = None,
        version: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """按文档顺序（chunk_index 升序）返回切片明细，解决 Qdrant 随机 UUID 乱序查看痛点。"""
        records = self._load_bm25_records()
        items = []
        for rec in records:
            if doc_id and rec["doc_id"] != doc_id:
                continue
            if version and rec["version"] != version:
                continue
            clean = {k: v for k, v in rec.items() if k != "tokens"}
            items.append(clean)
        items.sort(key=lambda x: (x["source_file"], x["version"], x.get("chunk_index", 0)))
        return items

    def get_latest_ingest_trace(self) -> Optional[dict[str, Any]]:
        latest_file = self.traces_dir / "ingest_latest.json"
        if not latest_file.exists():
            return None
        return json.loads(latest_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    pipeline = KBIngestionPipeline()
    results = pipeline.ingest_directory(recreate=True)
    trace = pipeline.get_latest_ingest_trace() or {}
    stats = trace.get("stats", {})

    print("知识库全量入库完成（已生成切割 Trace 报告：storage/traces/ingest_latest.json）：")
    for item in results:
        print(
            f"\n  [{item['access_level']}] {item['file']} | v={item['version']} "
            f"is_latest={item['is_latest']} | chunks={item['chunks']} | {item['total_ms']}ms"
        )
        for ch in item["chunk_details"]:
            print(
                f"    #{ch['chunk_index']:02d} [{ch['chunk_rule']:<23}] "
                f"child={ch['child_chars']:>3}字 parent={ch['parent_chars']:>3}字 "
                f"overlap={ch['overlap_chars']} | §{ch['section']}"
            )

    print(
        f"\n汇总统计：文件={stats.get('total_files')} 切片={stats.get('total_chunks')} | "
        f"字数分布 min={stats.get('min_child_chars')} avg={stats.get('avg_child_chars')} "
        f"max={stats.get('max_child_chars')} | 规则分布={stats.get('rule_counts')}"
    )
    if stats.get("warnings"):
        print("健康度告警：", stats["warnings"])
    else:
        print("健康度告警：无（全部切片均在健康字数区间内）")
