"""知识库文档解析、结构化父子分块、版本治理与 Qdrant + BM25 双索引入库。

核心工程亮点：
1. YAML Frontmatter 元数据提取（doc_id / version / effective_date / is_latest / access_level）。
2. 结构化父子分块（Parent-Child）：按二级标题保留完整章节与 Markdown 表格作为 Parent，
   再切分细粒度 Child 用于高精度检索，命中后把完整 Parent 喂给大模型。
3. 版本治理：同 doc_id 新版本入库时，自动将旧版切片的 is_latest 置为 False（防新旧文档打架）。
4. 同步维护 Qdrant 向量索引（带 Payload 索引加速前置过滤）+ 本地 BM25 中文分词索引。
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass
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
    # 过滤纯标点
    clean_words = [w for w in words if re.search(r"[\u4e00-\u9fffA-Za-z0-9]", w)]
    return clean_words + codes


@dataclass
class KBChunkRecord:
    chunk_id: str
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
) -> list[tuple[str, str, str]]:
    """结构化父子分块：返回 [(section_title, child_text, parent_text), ...]。

    关键保护：Markdown 表格块（连续以 `|` 开头的行）绝不被拦腰截断，确保行列对齐。
    """
    # 按二级标题 `## ` 切分父章节
    parts = re.split(r"(?m)^##\s+", body)
    sections: list[tuple[str, str]] = []

    if parts[0].strip():
        # 去除一级标题重复行
        intro = re.sub(r"(?m)^#\s+.*$", "", parts[0]).strip()
        if intro:
            sections.append(("概述与声明", intro))

    for part in parts[1:]:
        lines = part.splitlines()
        sec_title = lines[0].strip() if lines else "正文"
        sec_body = "\n".join(lines[1:]).strip()
        if sec_body:
            sections.append((sec_title, sec_body))

    results: list[tuple[str, str, str]] = []
    for sec_title, sec_body in sections:
        parent_text = f"【{doc_title} §{sec_title}】\n{sec_body}"

        # 将章节按空行拆成语义块（段落或完整表格）
        blocks = [b.strip() for b in re.split(r"\n\s*\n", sec_body) if b.strip()]
        current_buf: list[str] = []
        current_len = 0

        def flush_buf() -> None:
            nonlocal current_buf, current_len
            if current_buf:
                child_body = "\n\n".join(current_buf)
                child_text = f"{doc_title} - {sec_title}\n{child_body}"
                results.append((sec_title, child_text, parent_text))
                current_buf = []
                current_len = 0

        for block in blocks:
            is_table = block.lstrip().startswith("|")
            if is_table:
                # 表格尽量保持独立完整子块；若表格过长则按行分组并始终携带表头
                flush_buf()
                t_lines = [ln for ln in block.splitlines() if ln.strip()]
                if len(block) <= child_max_chars * 2 or len(t_lines) <= 4:
                    results.append((sec_title, f"{doc_title} - {sec_title}\n{block}", parent_text))
                else:
                    header = "\n".join(t_lines[:2])
                    group: list[str] = []
                    for row in t_lines[2:]:
                        group.append(row)
                        if len(header) + sum(len(x) for x in group) >= child_max_chars:
                            tbl_chunk = header + "\n" + "\n".join(group)
                            results.append(
                                (sec_title, f"{doc_title} - {sec_title}\n{tbl_chunk}", parent_text)
                            )
                            group = []
                    if group:
                        tbl_chunk = header + "\n" + "\n".join(group)
                        results.append(
                            (sec_title, f"{doc_title} - {sec_title}\n{tbl_chunk}", parent_text)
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
            # 为高频过滤字段建 Payload 索引，提升 RBAC 与版本前置过滤速度
            for field_name, schema in [
                ("access_level", qmodels.PayloadSchemaType.KEYWORD),
                ("doc_id", qmodels.PayloadSchemaType.KEYWORD),
                ("version", qmodels.PayloadSchemaType.KEYWORD),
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
        """解析并入库单个 Markdown 或 PDF 文件，返回入库统计。"""
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            body = extract_text_from_pdf(file_path)
            meta, _ = parse_markdown_frontmatter("", file_path.name)
        else:
            raw = file_path.read_text(encoding="utf-8")
            meta, body = parse_markdown_frontmatter(raw, file_path.name)

        if override_meta:
            meta.update({k: v for k, v in override_meta.items() if v is not None})

        chunks_raw = split_sections_parent_child(body, doc_title=str(meta["title"]))
        if not chunks_raw:
            return {"file": file_path.name, "chunks": 0, "archived_old_chunks": 0}

        child_texts = [c[1] for c in chunks_raw]
        vectors = self.gateway.embed_texts(child_texts)
        self.ensure_collection(vector_dim=len(vectors[0]), recreate=False)

        archived_old = 0
        if meta["is_latest"]:
            archived_old = self._archive_older_versions(
                doc_id=str(meta["doc_id"]), new_version=str(meta["version"])
            )

        points: list[qmodels.PointStruct] = []
        new_records: list[KBChunkRecord] = []

        for idx, ((section, child_text, parent_text), vec) in enumerate(
            zip(chunks_raw, vectors)
        ):
            chunk_uuid = str(
                uuid.uuid5(
                    uuid.NAMESPACE_DNS,
                    f"{meta['doc_id']}:{meta['version']}:{idx}",
                )
            )
            record = KBChunkRecord(
                chunk_id=chunk_uuid,
                doc_id=str(meta["doc_id"]),
                doc_title=str(meta["title"]),
                section=section,
                version=str(meta["version"]),
                effective_date=str(meta["effective_date"]),
                is_latest=bool(meta["is_latest"]),
                access_level=str(meta["access_level"]),
                department=str(meta["department"]),
                source_file=file_path.name,
                content=child_text,
                parent_content=parent_text,
                tokens=tokenize_zh_en(child_text),
            )
            new_records.append(record)

            payload = asdict(record)
            payload.pop("tokens", None)  # Qdrant 不需要存 BM25 分词列表
            points.append(
                qmodels.PointStruct(id=chunk_uuid, vector=vec, payload=payload)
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
        }

    def ingest_directory(
        self,
        docs_dir: Optional[Path] = None,
        recreate: bool = True,
    ) -> list[dict[str, Any]]:
        """批量重建整个知识库目录（先入旧版再入新版，验证版本治理）。"""
        target_dir = docs_dir or self.settings.kb_docs_dir
        files = sorted(
            [p for p in target_dir.iterdir() if p.suffix.lower() in {".md", ".pdf"}]
        )
        if recreate:
            if self.qdrant.collection_exists(self.settings.qdrant_collection):
                self.qdrant.delete_collection(self.settings.qdrant_collection)
            if self.bm25_path.exists():
                self.bm25_path.unlink()

        summary = []
        for path in files:
            summary.append(self.ingest_file(path))
        return summary

    def list_documents(self) -> list[dict[str, Any]]:
        """聚合返回已入库文档的元数据清单（版本、密级、切片数、是否最新）。"""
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


if __name__ == "__main__":
    pipeline = KBIngestionPipeline()
    results = pipeline.ingest_directory(recreate=True)
    print("知识库全量入库完成：")
    total_chunks = 0
    for item in results:
        total_chunks += item["chunks"]
        print(
            f"  - [{item['access_level']}] {item['file']} | "
            f"version={item['version']} is_latest={item['is_latest']} | "
            f"chunks={item['chunks']} archived_old={item['archived_old_chunks']}"
        )
    print(f"合计入库切片数：{total_chunks}")
