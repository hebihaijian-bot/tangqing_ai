"""核心数据模型：三级 RBAC 角色上下文、RAG 检索结果、Trace 追踪与工单草案。"""

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class UserRole(str, Enum):
    STORE_MANAGER = "store_manager"
    REGIONAL_SUPERVISOR = "regional_supervisor"
    HQ_OPS = "hq_ops"


class AccessLevel(str, Enum):
    L1_PUBLIC = "L1_PUBLIC"
    L2_SUPERVISOR = "L2_SUPERVISOR"
    L3_HQ_CONFIDENTIAL = "L3_HQ_CONFIDENTIAL"


ROLE_ALLOWED_LEVELS: dict[UserRole, list[str]] = {
    UserRole.STORE_MANAGER: [AccessLevel.L1_PUBLIC.value],
    UserRole.REGIONAL_SUPERVISOR: [
        AccessLevel.L1_PUBLIC.value,
        AccessLevel.L2_SUPERVISOR.value,
    ],
    UserRole.HQ_OPS: [
        AccessLevel.L1_PUBLIC.value,
        AccessLevel.L2_SUPERVISOR.value,
        AccessLevel.L3_HQ_CONFIDENTIAL.value,
    ],
}


class UserContext(BaseModel):
    """当前会话用户的权限上下文（模拟企业登录态，严禁由 LLM 自行篡改）。"""

    user_id: str = "u_zz001"
    display_name: str = "张伟（郑州正弘城店长）"
    role: UserRole = UserRole.STORE_MANAGER
    store_id: Optional[str] = "ZZ-001"
    region_id: Optional[str] = "HN-ZZ"

    @property
    def allowed_access_levels(self) -> list[str]:
        return ROLE_ALLOWED_LEVELS[self.role]


PRESET_USERS: dict[UserRole, UserContext] = {
    UserRole.STORE_MANAGER: UserContext(
        user_id="u_zz001",
        display_name="张伟（门店店长 · 郑州正弘城店 ZZ-001）",
        role=UserRole.STORE_MANAGER,
        store_id="ZZ-001",
        region_id="HN-ZZ",
    ),
    UserRole.REGIONAL_SUPERVISOR: UserContext(
        user_id="u_sup_hnzz",
        display_name="李敏（区域督导 · 郑州大区 HN-ZZ）",
        role=UserRole.REGIONAL_SUPERVISOR,
        store_id=None,
        region_id="HN-ZZ",
    ),
    UserRole.HQ_OPS: UserContext(
        user_id="u_hq_ops",
        display_name="王强（总部运营 · 全量权限）",
        role=UserRole.HQ_OPS,
        store_id=None,
        region_id=None,
    ),
}


class RetrievedChunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    section: str
    version: str
    access_level: str
    is_latest: bool = True
    content: str
    parent_content: str = ""
    dense_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: Optional[float] = None


class TraceEvent(BaseModel):
    node: str
    status: str = "ok"
    duration_ms: int = 0
    detail: dict[str, Any] = Field(default_factory=dict)


class WorkOrderDraft(BaseModel):
    store_id: str
    region_id: str
    order_type: str = Field(..., description="紧急调拨 / 设备报障 / 督导整改")
    priority: str = Field("高", description="高 / 中 / 低")
    title: str
    detail: str


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    thread_id: str = Field(default="default-thread")
    role: UserRole = Field(default=UserRole.STORE_MANAGER)
    include_history_versions: bool = Field(
        default=False, description="是否显式允许查询历史归档文档版本"
    )


class ApprovalRequest(BaseModel):
    thread_id: str
    role: UserRole
    approved: bool
    comment: Optional[str] = None
