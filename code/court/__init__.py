"""
ConsensusCourt 论文复现核心包。

本包由论文实验实际使用的虚拟实验室规则核、评分器、消融管线、基线仲裁器、
确定性枢纽、ORM 模型和角色画像加载器机械迁移而来。它刻意不复制完整平台的
FastAPI、Celery、Docker、工具注册、安全认证等外围聚合；这些外围不属于论文
离线复现链。

公共模块按测试与脚本的真实导入路径显式导入，例如::

    from court.consensus_court import ConsensusCourt
    from court.rubric_engine import AsymmetricRubric

包初始化阶段不做急切 re-export，以避免 models/db/consensus_court 之间出现
循环导入，也保证 ``import court`` 本身没有副作用。
"""
