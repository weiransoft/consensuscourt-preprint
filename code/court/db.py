"""
论文复现包的 SQLAlchemy 声明基类与 users 表 ORM 闭包。

为什么需要这个文件
------------------
``court.models`` 是从平台 ``app/core/virtual_lab/models.py`` 原样迁移的真实
ORM 模型，其中 ResearchProject 等模型通过 ``ForeignKey("users.id")`` 引用
平台用户表，并通过字符串关系 ``relationship("User", ...)`` 引用完整平台的
User 聚合。论文离线测试不连接 MySQL、也不使用认证/权限/用户资料业务，但
SQLAlchemy 在 ``configure_mappers()`` 和 ``Base.metadata.create_all()`` 时
必须能解析这些外键目标和字符串关系。

因此本文件提供一个**真实映射到 users 表的最小 User ORM 闭包**：它不是
mock、不是内存假对象，也不会改变测试会话；它承接 court.models 中无法删除
的真实外键与 relationship 元数据。完整平台 User 聚合仍保留在源仓库
``backend/app/models`` 与认证/用户服务中，论文包不复制那些与实验无关的字段、
密码哈希、权限和审计逻辑。

循环导入约束
------------
本模块只定义 Base 与 User，不在顶层导入 ``court.models``。``"ResearchProject"``
字符串关系会在 ``court.models`` 被测试夹具或业务模块导入并注册到同一个
``Base.metadata`` 后，由 SQLAlchemy 在 mapper 配置阶段解析。
"""

from __future__ import annotations

from sqlalchemy import Column, String
from sqlalchemy.orm import declarative_base, relationship

# 与源 backend/app/database.py 第 120 行保持同一类声明式基类构造方式。
Base = declarative_base()


class User(Base):
    """
    平台 ``users`` 表在论文离线 ORM 闭包中的最小真实映射。

    仅声明 court.models 的外键和双向关系解析所必需的 id 主键与
    research_projects 关系。字段类型与源平台用户 id 的 VARCHAR(36) 约定一致；
    论文 SQLite 内存库会真实创建这张表，MySQL 生产语义仍以源仓库完整迁移为准。
    """

    __tablename__ = "users"

    # 平台用户主键为字符串 UUID；ResearchProject.user_id 等 9 处外键均指向它。
    id = Column(String(36), primary_key=True, comment="用户 UUID（论文 ORM 闭包主键）")

    # 与 ResearchProject.owner 的 back_populates="owner" 成对配置。
    # 其余模型中不带 back_populates 的 User 关系只要求 User 类存在，无需在此重复。
    research_projects = relationship(
        "ResearchProject",
        back_populates="owner",
        doc="该用户作为所有者的研究项目；用于解析 ResearchProject.owner 双向关系。",
    )

    def __repr__(self) -> str:
        """返回稳定、无敏感字段的调试表示。"""
        return f"<CourtClosureUser id={self.id!r}>"
