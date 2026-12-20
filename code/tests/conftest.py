"""
ConsensusCourt 论文复现包的 pytest 全局夹具。

本文件由源 ``backend/tests/conftest.py`` 中论文测试实际使用的部分忠实迁移：
- 把代码根目录加入 sys.path，保证 ``import court`` 与 ``import tests.ddb`` 可用；
- 迁移 SQLite 对 ``CURRENT_TIMESTAMP(3)`` 的编译兼容；
- 提供 StaticPool 共享的内存 SQLite engine；
- 在 create_all 前导入 court.models，注册全部真实 ORM 表和 User 闭包；
- 提供与源 SessionLocal 参数一致的 test_session_factory。

源文件中的平台登录限流自动夹具、线程安全临时库夹具和完整平台模型扫描逻辑
服务于认证/并发等被排除测试，不属于论文复现链，因此不在此迁移。
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from sqlalchemy.sql import functions

# code/ 目录是本包根：tests/conftest.py 的上一级。
CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

# 独立 court 包本身不导入 app.config；保留公开占位环境是为了逐字兼容部分
# 实验脚本顶部既有的 os.environ.setdefault 引导，且不覆盖调用方真实环境变量。
os.environ.setdefault("ENVIRONMENT", "development")
os.environ.setdefault("DB_PASSWORD", "v03-unit-placeholder")
os.environ.setdefault(
    "JWT_SECRET_KEY",
    "release-local-unit-test-placeholder-not-a-real-secret-key-0001",
)


@compiles(functions.current_timestamp, "sqlite")
def _compile_current_timestamp_sqlite(element, compiler, **kw):
    """将 MySQL 风格 CURRENT_TIMESTAMP(3) 在 SQLite 方言中渲染为 CURRENT_TIMESTAMP。"""
    return "CURRENT_TIMESTAMP"


@pytest.fixture(scope="session")
def event_loop():
    """提供会话级 asyncio event loop，保持源测试中 pytest-asyncio 运行方式。"""
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


def _install_sqlite_mysql_type_compat(engine) -> None:
    """
    安装 MySQL 专有列类型到 SQLite 类型编译器的兼容映射。

    这段逻辑迁移自源 tests/conftest.py 的 ``_create_all_tables``：court.models
    保留了平台真实 MySQL DDL 类型注释和类型类；SQLite 仅用于离线 ORM 建表与
    会话测试，不改变生产 MySQL 模型定义。
    """
    type_compiler = engine.dialect.type_compiler

    def _make_visit_method(sqlite_type: str):
        """生成返回指定 SQLite 列类型的 visit_* 编译方法。"""

        def _visit(self, *args, **kwargs):
            return sqlite_type

        return _visit

    # MySQL 二进制类型 -> SQLite BLOB。
    type_compiler.visit_LONGBLOB = _make_visit_method("BLOB")
    type_compiler.visit_MEDIUMBLOB = _make_visit_method("BLOB")
    type_compiler.visit_TINYBLOB = _make_visit_method("BLOB")
    # MySQL 文本类型 -> SQLite TEXT。
    type_compiler.visit_LONGTEXT = _make_visit_method("TEXT")
    type_compiler.visit_MEDIUMTEXT = _make_visit_method("TEXT")
    type_compiler.visit_TINYTEXT = _make_visit_method("TEXT")
    # MySQL ENUM/SET -> 可容纳测试值的 VARCHAR。
    type_compiler.visit_ENUM = _make_visit_method("VARCHAR(255)")
    type_compiler.visit_SET = _make_visit_method("VARCHAR(255)")
    # MySQL YEAR -> INTEGER。
    type_compiler.visit_YEAR = _make_visit_method("INTEGER")


@pytest.fixture
def sqlite_in_memory_engine():
    """
    创建函数级共享内存 SQLite 引擎并真实创建全部 court ORM 表。

    StaticPool 保证同一测试内多个 Session/连接访问同一个内存数据库；
    checkfirst=True 与源夹具一致，避免重复建表错误。测试结束 dispose 回收。
    """
    # 导入 court.models 会注册 ResearchProject 等全部表；court.db 中的 User
    # 也会随模型导入链注册到同一个 Base.metadata。
    import court.models  # noqa: F401
    from court.db import Base

    engine = create_engine(
        "sqlite:///:memory:",
        echo=False,
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    _install_sqlite_mysql_type_compat(engine)
    Base.metadata.create_all(bind=engine, checkfirst=True)
    yield engine
    engine.dispose()


@pytest.fixture
def test_session_factory(sqlite_in_memory_engine):
    """
    返回与源 backend/app/database.py SessionLocal 参数一致的 sessionmaker。

    保留 autoflush=True、expire_on_commit=False 等行为，避免测试因迁移而改变
    ORM flush 时机或 commit 后属性过期语义。
    """
    return sessionmaker(
        autocommit=False,
        autoflush=True,
        bind=sqlite_in_memory_engine,
        expire_on_commit=False,
    )
