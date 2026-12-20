"""
DeterministicHub - 确定性中心

职责：
1. 捕获项目执行快照（deterministic_snapshots）。
2. 记录项目事件（project_events）。
3. 维护事件序列号，支持基于事件链的状态重构。
4. 与 ProjectManager 审计日志互补，提供可复现追踪能力。
"""
import hashlib
import json
import logging
from datetime import datetime
from typing import Optional

from sqlalchemy.orm import Session

from court.models import DeterministicSnapshot, ProjectEvent, ResearchProject
from court.services_base import BaseService

logger = logging.getLogger(__name__)


class DeterministicHubError(Exception):
    """确定性中心异常基类"""
    pass


class DeterministicHub(BaseService):
    """
    确定性中心

    以事件溯源方式记录虚拟实验室项目执行过程，
    确保关键状态变更可追溯、可回放、可复现。
    """

    def __init__(self, db: Session):
        super().__init__(db)

    def capture_snapshot(
        self,
        project_id: str,
        context_data: dict,
        snapshot_type: str = "auto",
        stage_id: Optional[str] = None,
        execution_id: Optional[str] = None,
        recover_from_run_id: Optional[str] = None,
    ) -> DeterministicSnapshot:
        """
        捕获确定性快照

        Args:
            project_id: 项目 ID
            context_data: 快照上下文数据
            snapshot_type: 快照类型（manual/auto/recovery/event）
            stage_id: 阶段 ID
            execution_id: 执行 ID
            recover_from_run_id: 恢复源运行 ID

        Returns:
            创建的快照
        """
        payload = json.dumps(context_data, sort_keys=True, ensure_ascii=False, default=str)
        lineage_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        sequence = self._next_event_sequence(project_id)

        snapshot = DeterministicSnapshot(
            project_id=project_id,
            stage_id=stage_id,
            execution_id=execution_id,
            recover_from_run_id=recover_from_run_id,
            snapshot_type=snapshot_type,
            context_data=context_data,
            context_data_schema_version="1.0",
            event_sequence=sequence,
            lineage_hash=lineage_hash,
        )
        self.db.add(snapshot)
        self.db.commit()
        self.db.refresh(snapshot)
        logger.info(
            "捕获确定性快照: project=%s snapshot=%s type=%s seq=%s",
            project_id, snapshot.id, snapshot_type, sequence,
        )
        return snapshot

    def record_event(
        self,
        project_id: str,
        event_type: str,
        actor_type: str,
        actor_id: str,
        payload: dict,
        correlation_id: Optional[str] = None,
    ) -> ProjectEvent:
        """
        记录项目事件

        Args:
            project_id: 项目 ID
            event_type: 事件类型
            actor_type: 参与者类型（user/agent/system）
            actor_id: 参与者 ID
            payload: 事件负载
            correlation_id: 关联 ID

        Returns:
            创建的事件
        """
        event = ProjectEvent(
            project_id=project_id,
            event_type=event_type,
            actor_type=actor_type,
            actor_id=actor_id,
            payload=payload,
            payload_schema_version="1.0",
            correlation_id=correlation_id,
            # 显式设置 created_at，避免 SQLite server_default 秒级精度导致事件排序不稳定
            created_at=datetime.utcnow(),
        )
        self.db.add(event)
        self.db.commit()
        self.db.refresh(event)
        logger.info(
            "记录项目事件: project=%s event=%s actor=%s/%s",
            project_id, event_type, actor_type, actor_id,
        )
        return event

    def record_state_transition(
        self,
        project: ResearchProject,
        from_status: str,
        to_status: str,
        actor_type: str = "system",
        actor_id: str = "virtual_lab",
        reason: str = "",
    ) -> ProjectEvent:
        """
        记录项目状态转换事件

        Args:
            project: 研究项目
            from_status: 原状态
            to_status: 新状态
            actor_type: 参与者类型
            actor_id: 参与者 ID
            reason: 转换原因

        Returns:
            创建的事件
        """
        return self.record_event(
            project_id=project.id,
            event_type="PROJECT_STATUS_TRANSITION",
            actor_type=actor_type,
            actor_id=actor_id,
            payload={
                "from_status": from_status,
                "to_status": to_status,
                "reason": reason,
                "project_status": project.status,
            },
        )

    def record_execution_event(
        self,
        project_id: str,
        execution_id: str,
        stage_id: Optional[str],
        status: str,
        summary: str,
    ) -> ProjectEvent:
        """
        记录 Agent 执行事件

        Args:
            project_id: 项目 ID
            execution_id: 执行 ID
            stage_id: 阶段 ID
            status: 执行状态
            summary: 摘要

        Returns:
            创建的事件
        """
        return self.record_event(
            project_id=project_id,
            event_type="AGENT_EXECUTION",
            actor_type="agent",
            actor_id=execution_id,
            payload={
                "execution_id": execution_id,
                "stage_id": stage_id,
                "status": status,
                "summary": summary,
            },
            correlation_id=execution_id,
        )

    def get_event_log(
        self,
        project_id: str,
        event_type: Optional[str] = None,
        limit: int = 100,
    ) -> list[ProjectEvent]:
        """
        查询项目事件日志

        Args:
            project_id: 项目 ID
            event_type: 可选事件类型过滤
            limit: 最大返回条数

        Returns:
            事件列表
        """
        query = self.db.query(ProjectEvent).filter(ProjectEvent.project_id == project_id)
        if event_type:
            query = query.filter(ProjectEvent.event_type == event_type)
        # 按创建时间降序，时间相同时按 id 降序作为稳定兜底
        return query.order_by(ProjectEvent.created_at.desc(), ProjectEvent.id.desc()).limit(limit).all()

    def reconstruct_context(
        self,
        project_id: str,
        up_to_event_id: Optional[str] = None,
    ) -> dict:
        """
        基于快照与事件链重构项目上下文

        Args:
            project_id: 项目 ID
            up_to_event_id: 可选事件 ID，重构到该事件为止

        Returns:
            重构后的上下文字典
        """
        # 找到最近一个快照作为基础
        snapshot = (
            self.db.query(DeterministicSnapshot)
            .filter(DeterministicSnapshot.project_id == project_id)
            .order_by(DeterministicSnapshot.event_sequence.desc())
            .first()
        )
        context = dict(snapshot.context_data) if snapshot else {"project_id": project_id}

        # 重放快照之后的事件
        query = self.db.query(ProjectEvent).filter(ProjectEvent.project_id == project_id)
        if snapshot and snapshot.event_sequence is not None:
            # 通过 created_at 近似过滤，避免 event_sequence 字段缺失
            query = query.filter(ProjectEvent.created_at >= snapshot.created_at)
        if up_to_event_id:
            target = self.db.query(ProjectEvent).filter(ProjectEvent.id == up_to_event_id).first()
            if target:
                query = query.filter(ProjectEvent.created_at <= target.created_at)

        events = query.order_by(ProjectEvent.created_at.asc()).all()
        context["replayed_events"] = [
            {
                "event_type": e.event_type,
                "actor_type": e.actor_type,
                "actor_id": e.actor_id,
                "payload": e.payload,
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
            for e in events
        ]
        context["reconstructed_at"] = datetime.utcnow().isoformat()
        return context

    def _next_event_sequence(self, project_id: str) -> int:
        """生成下一个事件序列号"""
        from sqlalchemy import func
        result = (
            self.db.query(func.max(DeterministicSnapshot.event_sequence))
            .filter(DeterministicSnapshot.project_id == project_id)
            .scalar()
        )
        return (result or 0) + 1
