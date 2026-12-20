"""
智能体协作平台 - Service 基础类
提供数据库会话管理和通用工具方法
"""
from sqlalchemy.orm import Session


class BaseService:
    """
    Service 基类。

    所有 Service 类继承此类，自动获得 db 会话访问能力。
    """

    def __init__(self, db: Session):
        """
        初始化 Service。

        Args:
            db: SQLAlchemy 数据库会话
        """
        self.db = db
