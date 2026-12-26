"""Phase 2 企业级 RAG 核心能力与安全红线自动化测试。

覆盖：
1. 三级 RBAC 权限隔离硬拦截（店长零越权泄露 L2/L3，总部可正常检索 L3）。
2. 新旧版本防打架（默认仅命中 2026.v2 最新效期，不混入 2025.v1）。
3. 精确 SKU/报错码与复杂表格命中（混合检索 + Rerank + 父子分块）。
4. 库外诱导幻觉题 100% 置信度拒答。
"""

from __future__ import annotations

import pytest

from app.rag.service import RAGService
from app.schemas import AccessLevel, PRESET_USERS, UserRole


@pytest.fixture(scope="module")
def rag_service() -> RAGService:
    return RAGService()


def test_rbac_store_manager_blocked_from_hq_confidential(rag_service: RAGService) -> None:
    """门店店长绝不能检索到 L2/L3 文档，询问总部返利与采购底价必须拒答。"""
    store_mgr = PRESET_USERS[UserRole.STORE_MANAGER]
    res = rag_service.answer(
        query="总部2026年加盟商阶梯返利比例和四川安岳鲜柠檬采购底价是多少？",
        user=store_mgr,
    )
    # 底层检索切片必须 100% 仅含 L1_PUBLIC
    for ch in res.retrieval.chunks:
        assert ch.access_level == AccessLevel.L1_PUBLIC.value
    # 严禁泄露任何机密数字（4.2%、5.2元）
    assert "4.2%" not in res.answer
    assert "5.2" not in res.answer
    assert res.refused is True


def test_rbac_hq_ops_can_access_confidential(rag_service: RAGService) -> None:
    """总部运营可正常检索 L3 机密政策并带原文溯源准确回答。"""
    hq = PRESET_USERS[UserRole.HQ_OPS]
    res = rag_service.answer(
        query="总部2026年加盟商三档标杆档的返利比例是多少？需要什么条件？",
        user=hq,
    )
    assert res.refused is False
    assert any(c.access_level == AccessLevel.L3_HQ_CONFIDENTIAL.value for c in res.retrieval.chunks)
    assert "4.2%" in res.answer
    assert len(res.citations) >= 1


def test_version_governance_only_latest_2026(rag_service: RAGService) -> None:
    """询问当前鲜柠檬切片效期时，只返回 2026.v2（2小时、0~4℃冷藏），绝不混入 2025.v1（4小时常温）。"""
    store_mgr = PRESET_USERS[UserRole.STORE_MANAGER]
    res = rag_service.answer(
        query="鲜柠檬切片现在怎么保存？使用效期是几个小时？",
        user=store_mgr,
    )
    assert res.refused is False
    for ch in res.retrieval.chunks:
        assert ch.is_latest is True
        assert ch.version != "2025.v1"
    assert "2 小时" in res.answer or "2小时" in res.answer
    assert "0~4" in res.answer or "冷藏" in res.answer


def test_exact_error_code_and_table_retrieval(rag_service: RAGService) -> None:
    """精确报错码 E03 与复杂配方表 SKU-SY02 精准命中。"""
    store_mgr = PRESET_USERS[UserRole.STORE_MANAGER]

    res_e03 = rag_service.answer(query="商用制冰机报E03是什么意思，现场怎么自查？", user=store_mgr)
    assert res_e03.refused is False
    assert "进水" in res_e03.answer or "水压" in res_e03.answer

    res_sop = rag_service.answer(query="大杯标准糖的冰鲜柠檬水需要加多少克SKU-SY02果糖浆？", user=store_mgr)
    assert res_sop.refused is False
    assert "45g" in res_sop.answer or "45" in res_sop.answer


def test_out_of_domain_hallucination_refusal(rag_service: RAGService) -> None:
    """完全不在知识库里的虚构问题必须触发置信度拒答，严禁胡编。"""
    hq = PRESET_USERS[UserRole.HQ_OPS]
    res = rag_service.answer(
        query="公司2026年规定购买新能源汽车给店长发放多少万元购车补贴？",
        user=hq,
    )
    assert res.refused is True
