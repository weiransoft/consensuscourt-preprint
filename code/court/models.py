"""
虚拟实验室 ORM 模型定义

对应 migrations/002_virtual_lab_phase1.sql 中的表结构，
包含研究项目、阶段、子任务、Agent 执行、工具调用、上下文快照、审计日志、预算、群聊等实体。
所有 JSON 字段均配对 schema_version 字段，用于 schema 演化时做版本兼容。
"""
import uuid

from sqlalchemy import (
    Column, String, Text, Integer, BigInteger, Boolean, ForeignKey,
    Index, UniqueConstraint, DECIMAL, func
)
from sqlalchemy.dialects.mysql import JSON, TIMESTAMP
from sqlalchemy.orm import relationship

from court.db import Base


def generate_uuid() -> str:
    """生成标准 UUID 字符串（36 字符，含连字符）"""
    return str(uuid.uuid4())


class ResearchProject(Base):
    """
    虚拟实验室研究项目表

    长程任务状态机主表，记录从目标输入到候选分子报告的完整生命周期。
    状态包括：DRAFT、PLANNING、REVIEW、RUNNING、ITERATING、PAUSED、COMPLETED、FAILED、ARCHIVED。
    """
    __tablename__ = "research_projects"
    __table_args__ = (
        Index("idx_research_projects_user_status", "user_id", "status"),
        Index("idx_research_projects_status_drug", "status", "drug_type"),
        Index("idx_research_projects_created_at", "created_at"),
        Index("idx_research_projects_archived", "archived_at"),
        UniqueConstraint("temporal_workflow_id", name="idx_research_projects_temporal_wf"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid, comment="项目 UUID")
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False, comment="项目所有者")
    title = Column(String(500), nullable=False, comment="项目标题")
    goal = Column(Text, nullable=False, comment="高层研究目标")
    status = Column(String(50), nullable=False, comment="项目状态")
    drug_type = Column(String(50), nullable=False, comment="药物类型")
    current_stage_id = Column(String(36), ForeignKey("research_stages.id", ondelete="SET NULL"), nullable=True, comment="当前阶段 ID")
    temporal_workflow_id = Column(String(128), nullable=True, unique=True, comment="Temporal Workflow ID")
    pause_reason = Column(String(100), nullable=True, comment="暂停原因")
    tactical_plan = Column(JSON, nullable=True, comment="研究方案")
    tactical_plan_schema_version = Column(String(20), nullable=True)
    success_criteria = Column(JSON, nullable=False, comment="成功标准")
    success_criteria_schema_version = Column(String(20), nullable=False, default="1.0")
    constraints = Column(JSON, nullable=True, comment="约束条件")
    constraints_schema_version = Column(String(20), nullable=True)
    hypotheses = Column(JSON, nullable=True, comment="研究假设列表")
    hypotheses_schema_version = Column(String(20), nullable=True)
    long_term_memory = Column(JSON, nullable=True, comment="项目长程记忆（关键决策、上下文摘要、假设验证状态）")
    memory_schema_version = Column(String(20), nullable=True, comment="长程记忆 schema 版本")
    max_iterations = Column(Integer, nullable=False, default=10, comment="最大迭代次数")
    current_iteration = Column(Integer, nullable=False, default=0, comment="当前迭代次数")
    budget_limit = Column(DECIMAL(18, 4), nullable=False, default=0.0000, comment="预算上限")
    budget_used = Column(DECIMAL(18, 4), nullable=False, default=0.0000, comment="已用预算")
    currency = Column(String(10), nullable=False, default="CNY", comment="货币")
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)
    updated_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), onupdate=func.current_timestamp(3), nullable=False)
    completed_at = Column(TIMESTAMP(3), nullable=True)
    archived_at = Column(TIMESTAMP(3), nullable=True)

    owner = relationship("User", back_populates="research_projects")
    stages = relationship(
        "ResearchStage",
        foreign_keys="ResearchStage.project_id",
        back_populates="project",
        order_by="ResearchStage.stage_order",
    )
    subtasks = relationship("ResearchSubtask", back_populates="project")
    executions = relationship("AgentExecution", back_populates="project")
    snapshots = relationship("ProjectContextSnapshot", back_populates="project")
    audit_logs = relationship("ProjectAuditLog", back_populates="project")
    budget_records = relationship("ProjectBudgetUsage", back_populates="project")
    chat_sessions = relationship("AgentChatSession", back_populates="project")
    approvals = relationship("ApprovalRequest", back_populates="project")
    events = relationship("ProjectEvent", back_populates="project")
    hypothesis_records = relationship("ProjectHypothesis", back_populates="project")
    feedback_records = relationship("ResearchProjectFeedback", back_populates="project")
    deterministic_snapshots = relationship("DeterministicSnapshot", back_populates="project")


class ResearchProjectMember(Base):
    """虚拟实验室项目成员表"""
    __tablename__ = "research_project_members"
    __table_args__ = (
        UniqueConstraint("project_id", "user_id", name="idx_project_members_project_user"),
        Index("idx_project_members_project_role", "project_id", "role"),
        Index("idx_project_members_user", "user_id"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=False)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    role = Column(String(50), nullable=False, comment="owner/collaborator/viewer")
    permissions = Column(JSON, nullable=True)
    permissions_schema_version = Column(String(20), nullable=True)
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)
    updated_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), onupdate=func.current_timestamp(3), nullable=False)


class ResearchProjectFeedback(Base):
    """项目反馈表，支持人类反馈闭环"""
    __tablename__ = "research_project_feedback"
    __table_args__ = (
        Index("idx_feedback_project_target", "project_id", "target_type", "target_id"),
        Index("idx_feedback_created_by", "created_by"),
        Index("idx_feedback_status", "status"),
        Index("idx_feedback_created_at", "created_at"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=False)
    target_type = Column(String(50), nullable=False, comment="project/stage/subtask/execution")
    target_id = Column(String(36), nullable=False)
    feedback_type = Column(String(50), nullable=False, comment="human_review/auto_evaluation/regulatory/user_comment")
    action = Column(String(50), nullable=False, comment="revise/continue/pause")
    feedback_text = Column(Text, nullable=True)
    status = Column(String(50), nullable=False, default="PENDING")
    created_by = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    processed_by = Column(String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    processed_at = Column(TIMESTAMP(3), nullable=True)
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)

    project = relationship("ResearchProject", back_populates="feedback_records")


class StageTemplate(Base):
    """阶段模板库"""
    __tablename__ = "stage_templates"
    __table_args__ = (
        Index("idx_stage_templates_drug_type", "drug_type"),
    )

    template_id = Column(String(100), primary_key=True, comment="模板唯一标识")
    drug_type = Column(String(50), nullable=False, comment="适用药物类型")
    stage_name = Column(String(100), nullable=False, comment="阶段名称")
    stage_order = Column(Integer, nullable=False, comment="阶段顺序")
    description = Column(Text, nullable=True)
    required_roles = Column(JSON, nullable=True)
    required_roles_schema_version = Column(String(20), default="1.0")
    default_config = Column(JSON, nullable=True)
    default_config_schema_version = Column(String(20), default="1.0")
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)
    updated_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), onupdate=func.current_timestamp(3), nullable=False)

    stage = relationship("ResearchStage", foreign_keys="ResearchStage.template_id", back_populates="template")


class ResearchStage(Base):
    """研究阶段表"""
    __tablename__ = "research_stages"
    __table_args__ = (
        UniqueConstraint("project_id", "stage_order", name="idx_research_stages_project_order"),
        Index("idx_research_stages_project_status", "project_id", "status"),
        Index("idx_research_stages_status", "status"),
        Index("idx_research_stages_template", "template_id"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=False)
    template_id = Column(String(100), ForeignKey("stage_templates.template_id", ondelete="SET NULL"), nullable=True)
    stage_name = Column(String(100), nullable=False)
    stage_order = Column(Integer, nullable=False)
    status = Column(String(50), nullable=False)
    inputs = Column(JSON, nullable=True)
    inputs_schema_version = Column(String(20), nullable=True)
    outputs = Column(JSON, nullable=True)
    outputs_schema_version = Column(String(20), nullable=True)
    started_at = Column(TIMESTAMP(3), nullable=True)
    completed_at = Column(TIMESTAMP(3), nullable=True)
    failed_at = Column(TIMESTAMP(3), nullable=True)
    retry_count = Column(Integer, nullable=False, default=0)
    error = Column(JSON, nullable=True)
    error_schema_version = Column(String(20), nullable=True)
    confidence = Column(DECIMAL(5, 4), nullable=True, comment="阶段置信度 0-1")
    quality_score = Column(DECIMAL(5, 4), nullable=True, comment="阶段质量评分 0-1")
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)
    updated_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), onupdate=func.current_timestamp(3), nullable=False)

    project = relationship("ResearchProject", foreign_keys=[project_id], back_populates="stages")
    template = relationship("StageTemplate")
    subtasks = relationship("ResearchSubtask", back_populates="stage")
    executions = relationship("AgentExecution", back_populates="stage")
    budget_records = relationship("ProjectBudgetUsage", back_populates="stage")


class ResearchSubtask(Base):
    """研究子任务表"""
    __tablename__ = "research_subtasks"
    __table_args__ = (
        Index("idx_subtasks_project_status", "project_id", "status"),
        Index("idx_subtasks_stage_status", "stage_id", "status"),
        Index("idx_subtasks_agent_type", "agent_type"),
        Index("idx_subtasks_parent", "parent_subtask_id"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=False)
    stage_id = Column(String(36), ForeignKey("research_stages.id", ondelete="CASCADE"), nullable=False)
    parent_subtask_id = Column(String(36), ForeignKey("research_subtasks.id", ondelete="SET NULL"), nullable=True)
    title = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    agent_type = Column(String(100), nullable=False)
    orchestrator_type = Column(String(50), nullable=False, comment="decision/swarm/multi")
    status = Column(String(50), nullable=False)
    priority = Column(Integer, nullable=False, default=5)
    dependencies = Column(JSON, nullable=True)
    dependencies_schema_version = Column(String(20), nullable=True)
    input_data = Column(JSON, nullable=True)
    input_data_schema_version = Column(String(20), nullable=True)
    result_summary = Column(Text, nullable=True)
    result_data = Column(JSON, nullable=True)
    result_data_schema_version = Column(String(20), nullable=True)
    retry_count = Column(Integer, nullable=False, default=0)
    started_at = Column(TIMESTAMP(3), nullable=True)
    completed_at = Column(TIMESTAMP(3), nullable=True)
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)
    updated_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), onupdate=func.current_timestamp(3), nullable=False)

    project = relationship("ResearchProject", back_populates="subtasks")
    stage = relationship("ResearchStage", back_populates="subtasks")
    executions = relationship("AgentExecution", back_populates="subtask")


class AgentExecution(Base):
    """Agent 执行记录表"""
    __tablename__ = "agent_executions"
    __table_args__ = (
        UniqueConstraint("execution_id", name="idx_agent_executions_execution_id"),
        Index("idx_agent_executions_project_status", "project_id", "status"),
        Index("idx_agent_executions_subtask", "subtask_id"),
        Index("idx_agent_executions_status_start", "status", "started_at"),
        Index("idx_agent_executions_chat_session", "chat_session_id"),
        Index("idx_agent_executions_temporal_run", "temporal_run_id"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    execution_id = Column(String(36), nullable=False, unique=True, comment="VLO 全局执行 ID")
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=False)
    stage_id = Column(String(36), ForeignKey("research_stages.id", ondelete="SET NULL"), nullable=True)
    subtask_id = Column(String(36), ForeignKey("research_subtasks.id", ondelete="SET NULL"), nullable=True)
    parent_execution_id = Column(String(36), nullable=True)
    temporal_run_id = Column(String(128), nullable=True)
    temporal_activity_id = Column(String(128), nullable=True)
    task_type = Column(String(50), nullable=False)
    orchestrator_type = Column(String(50), nullable=False)
    status = Column(String(50), nullable=False)
    task_description = Column(Text, nullable=False)
    context = Column(JSON, nullable=True)
    context_schema_version = Column(String(20), nullable=True)
    output = Column(JSON, nullable=True)
    output_schema_version = Column(String(20), nullable=True)
    summary = Column(Text, nullable=True)
    confidence = Column(DECIMAL(5, 4), nullable=True)
    quality_score = Column(DECIMAL(5, 4), nullable=True)
    quality_report = Column(JSON, nullable=True)
    quality_report_schema_version = Column(String(20), nullable=True)
    role_executions = Column(JSON, nullable=True)
    role_executions_schema_version = Column(String(20), nullable=True)
    error = Column(JSON, nullable=True)
    error_schema_version = Column(String(20), nullable=True)
    degraded = Column(Boolean, nullable=False, default=False)
    degradation_reason = Column(String(255), nullable=True)
    approval_request_id = Column(String(36), nullable=True)
    chat_session_id = Column(String(36), nullable=True)
    started_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)
    completed_at = Column(TIMESTAMP(3), nullable=True)
    latency_ms = Column(BigInteger, nullable=True)

    project = relationship("ResearchProject", back_populates="executions")
    stage = relationship("ResearchStage", back_populates="executions")
    subtask = relationship("ResearchSubtask", back_populates="executions")
    tools = relationship("ToolInvocation", back_populates="execution")


class IdempotencyKey(Base):
    """幂等键表"""
    __tablename__ = "idempotency_keys"
    __table_args__ = (
        UniqueConstraint("execution_id", name="idx_idempotency_keys_execution_id"),
        Index("idx_idempotency_keys_client_key", "client_id", "idempotency_key"),
        Index("idx_idempotency_keys_expires_at", "expires_at"),
    )

    idempotency_key = Column(String(128), primary_key=True)
    client_id = Column(String(100), nullable=False)
    execution_id = Column(String(36), ForeignKey("agent_executions.execution_id", ondelete="CASCADE"), nullable=False, unique=True)
    request_method = Column(String(10), nullable=False)
    request_path = Column(String(500), nullable=False)
    response_status = Column(Integer, nullable=False)
    response_body_hash = Column(String(64), nullable=False)
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)
    expires_at = Column(TIMESTAMP(3), nullable=False)


class ToolInvocation(Base):
    """工具调用记录表"""
    __tablename__ = "tool_invocations"
    __table_args__ = (
        Index("idx_tool_invocations_execution", "execution_id"),
        Index("idx_tool_invocations_project", "project_id"),
        Index("idx_tool_invocations_tool_name", "tool_name"),
        Index("idx_tool_invocations_status_start", "status", "started_at"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    execution_id = Column(String(36), ForeignKey("agent_executions.execution_id", ondelete="CASCADE"), nullable=False)
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=False)
    tool_name = Column(String(200), nullable=False)
    tool_category = Column(String(100), nullable=False)
    input_params = Column(JSON, nullable=True)
    input_params_schema_version = Column(String(20), nullable=True)
    output_summary = Column(Text, nullable=True)
    output_data = Column(JSON, nullable=True)
    output_data_schema_version = Column(String(20), nullable=True)
    status = Column(String(50), nullable=False)
    error = Column(JSON, nullable=True)
    error_schema_version = Column(String(20), nullable=True)
    cost_units = Column(DECIMAL(18, 8), nullable=False, default=0.00000000)
    cost_currency = Column(String(10), nullable=False, default="CNY")
    token_count = Column(BigInteger, nullable=False, default=0)
    compute_seconds = Column(DECIMAL(10, 3), nullable=False, default=0.000)
    started_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)
    completed_at = Column(TIMESTAMP(3), nullable=True)
    latency_ms = Column(BigInteger, nullable=True)

    execution = relationship("AgentExecution", back_populates="tools")
    project = relationship("ResearchProject")


class ProjectContextSnapshot(Base):
    """项目上下文快照表"""
    __tablename__ = "project_context_snapshots"
    __table_args__ = (
        Index("idx_snapshots_project", "project_id"),
        Index("idx_snapshots_stage", "stage_id"),
        Index("idx_snapshots_run", "recover_from_run_id"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=False)
    stage_id = Column(String(36), ForeignKey("research_stages.id", ondelete="SET NULL"), nullable=True)
    execution_id = Column(String(36), nullable=True)
    recover_from_run_id = Column(String(128), nullable=True)
    snapshot_type = Column(String(50), nullable=False, comment="manual/auto/recovery")
    context_data = Column(JSON, nullable=False)
    context_data_schema_version = Column(String(20), nullable=False, default="1.0")
    lineage_hash = Column(String(64), nullable=False)
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)

    project = relationship("ResearchProject", back_populates="snapshots")
    stage = relationship("ResearchStage")


class ProjectAuditLog(Base):
    """项目审计日志表"""
    __tablename__ = "project_audit_logs"
    __table_args__ = (
        Index("idx_audit_project", "project_id"),
        Index("idx_audit_target", "target_type", "target_id"),
        Index("idx_audit_created_at", "created_at"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=False)
    actor_type = Column(String(50), nullable=False, comment="user/agent/system")
    actor_id = Column(String(100), nullable=False)
    action = Column(String(100), nullable=False)
    target_type = Column(String(50), nullable=False, comment="project/stage/subtask/execution/approval/chat")
    target_id = Column(String(36), nullable=False)
    details = Column(JSON, nullable=True)
    details_schema_version = Column(String(20), nullable=True)
    ip_address = Column(String(100), nullable=True)
    session_id = Column(String(100), nullable=True)
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)

    project = relationship("ResearchProject", back_populates="audit_logs")


class ProjectBudgetUsage(Base):
    """项目预算使用表"""
    __tablename__ = "project_budget_usage"
    __table_args__ = (
        Index("idx_budget_project", "project_id"),
        Index("idx_budget_user", "user_id"),
        Index("idx_budget_created_at", "created_at"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=False)
    stage_id = Column(String(36), ForeignKey("research_stages.id", ondelete="SET NULL"), nullable=True, comment="关联阶段 ID，用于按阶段成本聚合")
    execution_id = Column(String(36), nullable=True)
    tool_invocation_id = Column(String(36), nullable=True)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    cost_type = Column(String(50), nullable=False, comment="llm/api/compute/storage")
    cost_units = Column(DECIMAL(18, 8), nullable=False, default=0.00000000)
    cost_currency = Column(String(10), nullable=False, default="CNY")
    token_count = Column(BigInteger, nullable=False, default=0)
    compute_seconds = Column(DECIMAL(10, 3), nullable=False, default=0.000)
    description = Column(String(500), nullable=True)
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)

    project = relationship("ResearchProject", back_populates="budget_records")
    stage = relationship("ResearchStage", back_populates="budget_records")


class AgentChatSession(Base):
    """Agent 群聊会话表（兼顾虚拟实验室群聊 & 前端智能助手抽屉）"""
    __tablename__ = "agent_chat_sessions"
    __table_args__ = (
        Index("idx_chat_sessions_project", "project_id"),
        Index("idx_chat_sessions_status", "status"),
        Index("idx_chat_sessions_owner", "owner_user_id"),
        Index("idx_chat_sessions_owner_status", "owner_user_id", "status"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)

    # ---- 虚拟实验室群聊字段 ----
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=True, comment="虚拟实验室：所属项目")
    topic = Column(String(500), nullable=True, comment="虚拟实验室：讨论主题")
    mode = Column(String(50), nullable=True, comment="discussion/decision/review")
    consensus_reached = Column(Boolean, nullable=True)
    verdict = Column(Text, nullable=True)

    # ---- 前端智能助手抽屉字段 ----
    owner_user_id = Column(String(36), nullable=False, comment="智能助手：所属用户")
    title = Column(String(500), nullable=True, default="新会话", comment="智能助手：会话标题")
    industry = Column(String(50), nullable=True, comment="智能助手：行业标签")
    route_key = Column(String(200), nullable=True, comment="智能助手：初始路由键")
    entity_id = Column(String(36), nullable=True, comment="智能助手：初始实体 ID")
    message_count = Column(Integer, nullable=True, default=0, comment="智能助手：消息数量")
    last_message_at = Column(TIMESTAMP(3), nullable=True, comment="智能助手：最后消息时间")
    last_client_id = Column(String(64), nullable=True, comment="智能助手：最后客户端消息 ID")
    # ---- 会话级扩展元信息（2026-07-12 P0-5 新增） ----
    # 用于承载 is_starred / starred_at 等扩展字段，
    # 避免反复 migration 加列。应用层用 json.dumps/loads 序列化/反序列化。
    # alembic 版本：20260712_0001_add_agent_chat_session_metadata
    metadata_json = Column(
        Text,
        nullable=True,
        comment="会话元信息 JSON 字符串：is_starred / starred_at 等扩展字段",
    )
    # ---- 分支树字段（P2-6，2026-07-13） ----
    # 父会话 ID（用于建立会话分支树）
    # - parent_session_id = NULL → 根会话
    # - parent_session_id 指向另一 session → 该 session 是分支
    # - 父会话删除时通过 ON DELETE SET NULL 保留子会话（孤儿处理）
    parent_session_id = Column(
        String(36),
        ForeignKey("agent_chat_sessions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
        comment="父会话 ID（分支功能用）",
    )
    # ---- 客户端版本标识（P2-2 修复，2026-07-13） ----
    # 用于前端数据迁移的版本探测：v1 表示 2026-07-12 之前的客户端协议
    # alembic 不需要新增列（应用层负责），新数据默认 v1
    client_version = Column(
        String(20),
        nullable=True,
        default="v1",
        comment="客户端协议版本（前端数据迁移探测用）",
    )

    # ---- 通用字段 ----
    status = Column(String(50), nullable=False, default="active", comment="active/archived/deleted/PENDING")
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)
    updated_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), onupdate=func.current_timestamp(3), nullable=False)

    project = relationship("ResearchProject", back_populates="chat_sessions")
    # P2-2 修复（2026-07-13）：passive_deletes=True 与 FK CASCADE 配合
    messages = relationship(
        "AgentChatMessage",
        back_populates="session",
        order_by="AgentChatMessage.round, AgentChatMessage.created_at",
        passive_deletes=True,
    )
    # P2-6（2026-07-13）：分支树自引用
    # - parent: 反向指向父会话
    # - children: backref 自动建立，列出所有 children
    # - remote_side 标识远端侧（"祖先"方向），避免自引用死循环
    parent = relationship(
        "AgentChatSession",
        remote_side="AgentChatSession.id",
        backref="children",
    )

    def __repr__(self) -> str:
        """P2-2 修复（2026-07-13）：__repr__ 应包含 id、owner、title 便于调试。
        返回格式：<AgentChatSession id=xxx owner=xxx title=xxx>
        """
        return (
            f"<AgentChatSession "
            f"id={self.id} "
            f"owner={self.owner_user_id} "
            f"title={self.title!r}>"
        )


class AgentChatMessage(Base):
    """Agent 群聊消息表（兼顾虚拟实验室群聊 & 前端智能助手抽屉）"""
    __tablename__ = "agent_chat_messages"
    __table_args__ = (
        Index("idx_chat_messages_session", "session_id"),
        Index("idx_chat_messages_round", "session_id", "round"),
        Index("idx_chat_messages_created_at", "created_at"),
        Index("idx_chat_messages_client_msg_id", "session_id", "client_msg_id"),
        # P2-2 修复（2026-07-13）：UNIQUE 约束让重复 (session_id, client_msg_id) 在 DB 层抛 IntegrityError
        # 与 service.append_message_idempotent 的应用层去重形成双重防御
        UniqueConstraint("session_id", "client_msg_id", name="uq_chat_messages_session_client_msg"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    session_id = Column(String(36), ForeignKey("agent_chat_sessions.id", ondelete="CASCADE"), nullable=False)

    # ---- 虚拟实验室群聊字段 ----
    sender_role = Column(String(100), nullable=True, comment="虚拟实验室：发送者角色")
    sender_name = Column(String(200), nullable=True, comment="虚拟实验室：发送者名称")
    message_type = Column(String(50), nullable=True, comment="discussion/opinion/question/suggestion/verdict")
    round = Column(Integer, nullable=True, default=1)
    mentioned_roles = Column(JSON, nullable=True)
    mentioned_roles_schema_version = Column(String(20), nullable=True)
    attachments = Column(JSON, nullable=True)
    attachments_schema_version = Column(String(20), nullable=True)
    confidence = Column(DECIMAL(5, 4), nullable=True)

    # ---- 前端智能助手抽屉字段 ----
    role = Column(String(20), nullable=False, comment="智能助手：user/assistant/system")
    client_msg_id = Column(String(64), nullable=True, comment="智能助手：客户端消息唯一 ID")
    page_context = Column(JSON, nullable=True, comment="智能助手：页面上下文快照")
    llm_metadata = Column(JSON, nullable=True, comment="智能助手：LLM 响应元数据")
    is_error = Column(Boolean, nullable=True, default=False, comment="智能助手：是否错误降级")

    # ---- 通用字段 ----
    content = Column(Text, nullable=True, default=None)
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)

    # P2-2 修复（2026-07-13）：passive_deletes=True 让 SQLAlchemy 信任 DB 层 ON DELETE CASCADE
    # SQLite 默认不级联删除，必须用此配置才能让 db_session.delete(session) 触发
    session = relationship(
        "AgentChatSession",
        back_populates="messages",
        passive_deletes=True,
    )

    def __repr__(self) -> str:
        """P2-2 修复（2026-07-13）：__repr__ 应截取前 30 字符预览，避免长内容刷屏。
        返回格式：<AgentChatMessage id=xxx role=user content_preview=xxx>
        """
        # 截断 content 预览（避免长内容影响日志可读性）
        preview = ""
        if self.content:
            preview = self.content[:30] + ("..." if len(self.content) > 30 else "")
        return (
            f"<AgentChatMessage "
            f"id={self.id} "
            f"role={self.role!r} "
            f"content={preview!r}>"
        )


class AgentChatMessageVersion(Base):
    """智能体聊天消息历史版本表（V26 P0-5 / 阶段 3 UI 增强，2026-07-12）

    设计要点：
    1. 严格只追加，不物理删除（符合"保留所有历史版本"的产品需求）
    2. 每次 edit/regenerate 触发一次 INSERT，content 字段保存"被替换前的旧内容"
    3. 通过 source 字段记录版本产生原因：
       - 'user-edit'：用户手动编辑
       - 'regenerate'：assistant 消息因重新生成而被替换
       - 'rollback'：用户切换到旧版本（当前内容变成历史版本）
       - 'initial'：消息首次创建时的快照（用于回溯起源）
    4. 索引：(message_id, created_at DESC) 便于按时间倒序拉取
    5. msg_metadata 是 JSON，保存该版本的 LLM 元数据快照
    """
    __tablename__ = "agent_chat_message_versions"
    __table_args__ = (
        Index("idx_chat_message_versions_message", "message_id"),
        Index("idx_chat_message_versions_created_at", "created_at"),
        Index("idx_chat_message_versions_msg_created", "message_id", "created_at"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid, comment="UUID 主键")
    message_id = Column(
        String(36),
        ForeignKey("agent_chat_messages.id", ondelete="CASCADE"),
        nullable=False,
        comment="所属消息 ID",
    )
    # 该版本的内容（被替换前的旧内容；首条 initial 版本是消息创建时的初始内容）
    content = Column(Text, nullable=False, default="", comment="该版本的内容")
    # 该版本的元数据快照（message.llm_metadata 在该版本的值）
    msg_metadata = Column(JSON, nullable=True, comment="该版本的 LLM 元数据快照")
    # 版本来源
    # 'user-edit' | 'regenerate' | 'rollback' | 'initial'
    source = Column(
        String(20),
        nullable=False,
        default="user-edit",
        comment="版本来源：user-edit / regenerate / rollback / initial",
    )
    # 简短备注（用户视角的"为什么有这个版本"）
    note = Column(String(200), nullable=True, comment="简短备注（用户视角）")
    # 该版本的编辑时间（毫秒时间戳，对应 ChatMessage.editedAt）
    edited_at = Column(BigInteger, nullable=True, comment="该版本的编辑时间（毫秒）")
    # 触发编辑的用户 ID（系统自动 regenerate 时为 NULL）
    edited_by = Column(
        String(36),
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        comment="触发编辑的用户 ID",
    )
    created_at = Column(
        TIMESTAMP(3),
        server_default=func.current_timestamp(3),
        nullable=False,
        comment="入库时间（服务端时间）",
    )

    # 关系
    message = relationship("AgentChatMessage", foreign_keys=[message_id])
    editor = relationship("User", foreign_keys=[edited_by])


class ApprovalRequest(Base):
    """审批请求表"""
    __tablename__ = "approval_requests"
    __table_args__ = (
        Index("idx_approval_requests_project", "project_id"),
        Index("idx_approval_requests_execution", "execution_id"),
        Index("idx_approval_requests_status", "status"),
        Index("idx_approval_requests_risk", "project_id", "risk_level"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=False)
    execution_id = Column(String(36), nullable=True)
    stage_id = Column(String(36), nullable=True)
    request_type = Column(String(100), nullable=False)
    risk_level = Column(String(20), nullable=False, default="medium")
    status = Column(String(50), nullable=False, default="PENDING")
    title = Column(String(500), nullable=False)
    description = Column(Text, nullable=True)
    evidence = Column(JSON, nullable=True)
    evidence_schema_version = Column(String(20), nullable=True)
    requester_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    # [R17 电子签名合规] 指定责任人：该审批单仅此人可签批（NULL=未指定，
    # 任何通过项目级写权限校验者均可签）。委托成功后改派为被委托人，
    # 支撑 21 CFR Part 11 §11.50/§11.100 签名唯一性主张。
    assigned_approver = Column(String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    signer_id = Column(String(36), ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    e_signature = Column(String(128), nullable=True)
    # [R17 电子签名合规] 签名时间（UTC，秒精度截断）：既满足 Part 11
    # §11.50 签名 manifestation 的时间要求，又是 HMAC 签名输入的组成
    # 字段——签名输入全部可持久化复现，事后可逐字节重算校验。
    signed_at = Column(TIMESTAMP(3), nullable=True)
    delegation_chain = Column(JSON, nullable=True)
    delegation_chain_schema_version = Column(String(20), nullable=True)
    due_at = Column(TIMESTAMP(3), nullable=True)
    resolved_at = Column(TIMESTAMP(3), nullable=True)
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)
    updated_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), onupdate=func.current_timestamp(3), nullable=False)

    project = relationship("ResearchProject", back_populates="approvals")


class ProjectEvent(Base):
    """项目事件表"""
    __tablename__ = "project_events"
    __table_args__ = (
        Index("idx_project_events_project", "project_id"),
        Index("idx_project_events_type", "project_id", "event_type"),
        Index("idx_project_events_correlation", "correlation_id"),
        Index("idx_project_events_created_at", "created_at"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=False)
    event_type = Column(String(100), nullable=False)
    actor_type = Column(String(50), nullable=False)
    actor_id = Column(String(100), nullable=False)
    payload = Column(JSON, nullable=False)
    payload_schema_version = Column(String(20), nullable=False, default="1.0")
    correlation_id = Column(String(100), nullable=True)
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)

    project = relationship("ResearchProject", back_populates="events")


class ProjectHypothesis(Base):
    """研究假设表（假设板）"""
    __tablename__ = "project_hypotheses"
    __table_args__ = (
        Index("idx_project_hypotheses_project", "project_id"),
        Index("idx_project_hypotheses_status", "status"),
        UniqueConstraint("project_id", "hypothesis_id", name="idx_project_hypotheses_project_hid"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=False)
    hypothesis_id = Column(String(50), nullable=False)
    statement = Column(Text, nullable=False)
    evidence = Column(JSON, nullable=True)
    evidence_schema_version = Column(String(20), nullable=True)
    status = Column(String(50), nullable=False, default="PENDING")
    validation_result = Column(JSON, nullable=True)
    validation_result_schema_version = Column(String(20), nullable=True)
    confidence = Column(DECIMAL(5, 4), nullable=True)
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)
    updated_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), onupdate=func.current_timestamp(3), nullable=False)

    project = relationship("ResearchProject", back_populates="hypothesis_records")


class DeterministicSnapshot(Base):
    """确定性快照表"""
    __tablename__ = "deterministic_snapshots"
    __table_args__ = (
        Index("idx_deterministic_snapshots_project", "project_id"),
        Index("idx_deterministic_snapshots_run", "recover_from_run_id"),
        Index("idx_deterministic_snapshots_type", "snapshot_type"),
    )

    id = Column(String(36), primary_key=True, default=generate_uuid)
    project_id = Column(String(36), ForeignKey("research_projects.id", ondelete="CASCADE"), nullable=False)
    stage_id = Column(String(36), nullable=True)
    execution_id = Column(String(36), nullable=True)
    recover_from_run_id = Column(String(128), nullable=True)
    snapshot_type = Column(String(50), nullable=False, comment="manual/auto/recovery/event")
    context_data = Column(JSON, nullable=False)
    context_data_schema_version = Column(String(20), nullable=False, default="1.0")
    event_sequence = Column(BigInteger, nullable=True, comment="事件序列号")
    lineage_hash = Column(String(64), nullable=False)
    created_at = Column(TIMESTAMP(3), server_default=func.current_timestamp(3), nullable=False)

    project = relationship("ResearchProject", back_populates="deterministic_snapshots")
