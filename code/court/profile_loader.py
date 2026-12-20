"""
角色文档加载器 - RoleProfileLoader

负责:
1. 扫描 profiles/ 目录加载所有角色YAML
2. 提供单例访问: get_profile(role_key)
3. 验证YAML格式完整性
4. 支持热重载(开发模式)
5. 提供角色选择和推荐API

兼容结构:
- v3.0 统一结构: identity.display_name / identity.icon / identity.tier
- v1.0 既有结构: meta.display_name / meta.icon / meta.tier + identity.{title,background,experience_years,specializations,personality,education}

加载器会自动识别并归一化到统一的 RoleProfile 数据模型。
"""

import logging
import re
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
from threading import RLock

import yaml

logger = logging.getLogger(__name__)


# ============================================================================
# 数据类
# ============================================================================

@dataclass
class RoleProfile:
    """
    角色配置数据类 - 完整描述一个角色的所有元信息

    Attributes:
        role_key: 角色唯一标识，如 drug-researcher
        display_name: 中文显示名，如 药物研究员
        icon: Emoji 图标
        tier: 层级（1=核心，2=支撑，3=协调/专家）
        meta: 来自 YAML 的 meta 段
        identity: 来自 YAML 的 identity 段（已归一化）
        responsibilities: 来自 YAML 的 responsibilities 段
        system_prompt: 系统提示词（向后兼容字段，未切分时等于原值）
        identity_prompt: P1-1 身份描述段（"你是一个药物研究员..."）
        working_style_prompt: P1-1 工作风格描述段（"严谨第一/不确定性透明..."）
        skills: 技能字典
        tools: 工具字典
        llm_strategy: LLM 调用策略
        contracts: 输入输出契约
        collaboration: 协作关系
        trigger_intents: 触发意图列表
        applicable_validations: 适用校验器
        performance_metrics: 性能指标
        examples: 使用示例
        hooks: 生命周期钩子
        raw_yaml: 原始 YAML 字典（用于高级查询）
        source_path: 源 YAML 文件路径
    """
    role_key: str
    display_name: str
    icon: str
    tier: int
    meta: dict
    identity: dict
    responsibilities: dict
    system_prompt: str
    skills: dict
    tools: dict
    llm_strategy: dict
    contracts: dict
    collaboration: dict
    trigger_intents: list
    applicable_validations: list
    performance_metrics: dict
    examples: list
    hooks: dict
    raw_yaml: dict = field(default_factory=dict)
    source_path: str = ""
    # Claude Science 风格裁剪字段（来自 YAML 顶层 capabilities_config 段）
    enable_thinking: bool = True
    skills_locked: list = field(default_factory=list)
    excluded_tools: list = field(default_factory=list)
    internal: bool = False
    # P0-4：反幻觉行为层硬约束（来自 YAML 顶层 working_style 段）
    # 工作风格配置，包含 anti_confabulation（反幻觉文本）、compute_first（工具优先）、
    # require_evidence_for（需要工具证据的字段列表）
    working_style: dict = field(default_factory=dict)
    # ------------------------------------------------------------------
    # P1-1：身份/工作风格切分字段
    # 设计哲学（来自 Claude Science "Identity vs Working Style"）：
    #   system_prompt = identity_prompt + working_style_prompt
    #   - identity_prompt: 角色身份描述（"你是一个药物研究员，专注于..."）
    #     用户可通过 UserAgentProfile 替换为自定义身份
    #   - working_style_prompt: 工作风格描述（"严谨第一/不确定性透明/引用文献标注 PMID"）
    #     始终继承角色默认，不允许用户替换
    # 向后兼容策略：
    #   - 未切分的 YAML（无 identity_prompt/working_style_prompt）：
    #     identity_prompt = system_prompt，working_style_prompt = ""
    #   - 切分后的 YAML：identity_prompt + working_style_prompt 优先级高于 system_prompt
    #   - system_prompt 字段保留，便于回滚和未切分 profile 兼容
    # ------------------------------------------------------------------
    identity_prompt: str = ""
    working_style_prompt: str = ""


# ============================================================================
# 加载器
# ============================================================================

class RoleProfileLoader:
    """
    角色配置加载器 - 单例模式 + 线程安全

    职责：
    1. 扫描 profiles/ 目录加载所有角色 YAML
    2. 缓存到内存（线程安全）
    3. 提供单点访问入口（get / get_by_intent / get_collaboration_partners）
    4. 支持热重载（开发模式修改 YAML 后立即生效）
    5. YAML 完整性校验（同时支持 v1.0 与 v3.0 结构）
    """

    # 单例：使用 RLock 保证线程安全
    _instance: Optional["RoleProfileLoader"] = None
    _lock: RLock = RLock()

    # 角色 YAML 默认目录（与本文件同级的 profiles/）
    PROFILES_DIR: Path = Path(__file__).parent / "profiles"

    # YAML 必填字段（v3.0/v1.0 共有的最小子集）
    REQUIRED_TOP_KEYS: list[str] = [
        "meta", "responsibilities", "system_prompt",
        "skills", "tools", "llm_strategy",
        "collaboration", "trigger_intents",
    ]

    # meta 段必填子字段
    REQUIRED_META_KEYS: list[str] = ["role_key"]

    def __new__(cls) -> "RoleProfileLoader":
        """
        单例模式：确保全局只有一个 RoleProfileLoader 实例。
        使用 RLock + 双重检查锁保证线程安全。
        """
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._profiles: dict[str, RoleProfile] = {}
                    instance._loaded: bool = False
                    instance._file_mtime: dict[str, float] = {}
                    cls._instance = instance
                    logger.info(
                        "RoleProfileLoader 单例已创建，profiles 目录: %s",
                        instance.PROFILES_DIR,
                    )
        return cls._instance

    # ------------------------------------------------------------------
    # 公开 API
    # ------------------------------------------------------------------

    def load_all(self, force: bool = False) -> dict[str, RoleProfile]:
        """
        加载所有角色配置

        Args:
            force: 是否强制重新加载（默认 False，仅首次加载）

        Returns:
            dict[role_key, RoleProfile] 角色映射

        Raises:
            FileNotFoundError: profiles 目录不存在
        """
        with self._lock:
            if self._loaded and not force:
                return dict(self._profiles)

            # 目录存在性检查
            if not self.PROFILES_DIR.exists():
                raise FileNotFoundError(
                    f"角色配置目录不存在: {self.PROFILES_DIR}"
                )

            # 扫描所有 .yaml / .yml 文件
            yaml_files = sorted(
                list(self.PROFILES_DIR.glob("*.yaml"))
                + list(self.PROFILES_DIR.glob("*.yml"))
            )

            if not yaml_files:
                logger.warning("profiles 目录下未发现任何 YAML 文件: %s", self.PROFILES_DIR)
                self._loaded = True
                return dict(self._profiles)

            loaded_count = 0
            failed_count = 0
            failed_files: list[str] = []
            new_profiles: dict[str, RoleProfile] = {}

            for yaml_path in yaml_files:
                try:
                    profile = self._load_single_file(yaml_path)
                    if profile is not None:
                        new_profiles[profile.role_key] = profile
                        loaded_count += 1
                except Exception as e:
                    failed_count += 1
                    failed_files.append(yaml_path.name)
                    logger.error(
                        "加载角色配置文件失败: %s, 错误: %s",
                        yaml_path.name, str(e),
                    )

            # 用新加载的内容替换缓存（支持删除已下线的角色）
            self._profiles = new_profiles
            self._loaded = True

            if failed_files:
                logger.warning(
                    "以下角色文件加载失败: %s", ", ".join(failed_files)
                )

            logger.info(
                "角色配置加载完成: 成功 %d, 失败 %d, 共 %d 个角色",
                loaded_count, failed_count, len(self._profiles),
            )
            return dict(self._profiles)

    def get(self, role_key: str) -> Optional[RoleProfile]:
        """
        获取指定角色

        Args:
            role_key: 角色标识，如 drug-researcher

        Returns:
            RoleProfile 或 None（如果角色不存在）
        """
        with self._lock:
            if not self._loaded:
                self.load_all()
            return self._profiles.get(role_key)

    def get_by_intent(self, intent: str, top_k: int = 3) -> list[RoleProfile]:
        """
        根据意图推荐角色

        算法：基于 trigger_intents 列表的关键词匹配 + 关键词子串匹配。
        计分规则：
            - 完整包含 +3 分
            - 子串匹配 +1 分
            - 反向（意图包含角色关键词） +2 分
        返回按分数降序排列的角色列表。

        Args:
            intent: 用户意图字符串，如 "设计EGFR抑制剂"
            top_k: 返回角色数量上限

        Returns:
            推荐的 RoleProfile 列表
        """
        with self._lock:
            if not self._loaded:
                self.load_all()

        intent_lower = intent.lower().strip()
        if not intent_lower:
            return []

        # 计分
        scored: list[tuple[RoleProfile, int]] = []
        for profile in self._profiles.values():
            score = self._score_intent(profile, intent_lower)
            if score > 0:
                scored.append((profile, score))

        # 排序：分数降序 -> tier 升序 -> 名称稳定排序
        scored.sort(key=lambda x: (-x[1], x[0].tier, x[0].display_name))

        return [p for p, _ in scored[:top_k]]

    def get_collaboration_partners(self, role_key: str) -> dict[str, list[str]]:
        """
        获取某角色的协作者

        返回字典结构：
        {
            "can_initiate": [partner_role_key, ...],   # 我能发起的协作
            "can_receive_from": [partner_role_key, ...]  # 谁能派任务给我
        }

        Args:
            role_key: 角色标识

        Returns:
            协作者字典；如果 role_key 不存在则返回空字典
        """
        with self._lock:
            if not self._loaded:
                self.load_all()

        profile = self._profiles.get(role_key)
        if profile is None:
            return {"can_initiate": [], "can_receive_from": []}

        # can_initiate 列表
        # 兼容三种角色键命名：role_key (v3.0) / target_role (project-coordinator v1.0) / role (其他 v1.0)
        can_initiate: list[str] = []
        for entry in profile.collaboration.get("can_initiate", []):
            if isinstance(entry, dict):
                partner = (
                    entry.get("role_key")
                    or entry.get("target_role")
                    or entry.get("role")
                )
                if partner:
                    can_initiate.append(partner)
            elif isinstance(entry, str):
                can_initiate.append(entry)

        # can_receive_from 列表（兼容 v1.0 的 responds_to，字段名 role_key / from / role / target_role）
        can_receive_from: list[str] = []
        receive_key = (
            "can_receive_from"
            if "can_receive_from" in profile.collaboration
            else "responds_to"
        )
        for entry in profile.collaboration.get(receive_key, []):
            if isinstance(entry, dict):
                partner = (
                    entry.get("role_key")
                    or entry.get("from")
                    or entry.get("target_role")
                    or entry.get("role")
                )
                if partner:
                    can_receive_from.append(partner)
            elif isinstance(entry, str):
                can_receive_from.append(entry)

        return {
            "can_initiate": can_initiate,
            "can_receive_from": can_receive_from,
        }

    def list_all(self) -> list[RoleProfile]:
        """
        列出所有角色（按 tier 升序、display_name 升序）

        Returns:
            RoleProfile 列表
        """
        with self._lock:
            if not self._loaded:
                self.load_all()
            return sorted(
                self._profiles.values(),
                key=lambda p: (p.tier, p.display_name),
            )

    def reload(self, role_key: Optional[str] = None) -> dict[str, RoleProfile]:
        """
        热重载 - 重新读取 YAML 文件

        使用场景：
        - 开发模式下修改了 YAML，希望立即生效
        - 单个角色配置出错后修复，重新加载

        Args:
            role_key: 指定重载某个角色；None 表示重载全部

        Returns:
            最新的角色映射
        """
        with self._lock:
            if role_key is None:
                logger.info("热重载全部角色配置")
                self._loaded = False
                return self.load_all(force=True)

            # 单角色重载
            yaml_path = self.PROFILES_DIR / f"{role_key}.yaml"
            if not yaml_path.exists():
                yaml_path = self.PROFILES_DIR / f"{role_key}.yml"
            if not yaml_path.exists():
                logger.error("单角色重载失败，文件不存在: %s", role_key)
                return dict(self._profiles)

            try:
                profile = self._load_single_file(yaml_path)
                if profile is not None:
                    self._profiles[profile.role_key] = profile
                    logger.info("已热重载角色: %s", profile.role_key)
            except Exception as e:
                logger.error("热重载角色失败: %s, 错误: %s", role_key, str(e))

            return dict(self._profiles)

    def get_profiles_dir(self) -> Path:
        """获取 profiles 目录路径"""
        return self.PROFILES_DIR

    def stats(self) -> dict:
        """
        统计信息 - 用于监控/调试

        Returns:
            包含总数、Tier 分布、文件路径等信息的字典
        """
        with self._lock:
            if not self._loaded:
                self.load_all()

            tier_dist: dict[int, int] = {}
            for p in self._profiles.values():
                tier_dist[p.tier] = tier_dist.get(p.tier, 0) + 1

            return {
                "total": len(self._profiles),
                "tier_distribution": tier_dist,
                "profiles_dir": str(self.PROFILES_DIR),
                "loaded": self._loaded,
                "role_keys": sorted(self._profiles.keys()),
            }

    # ------------------------------------------------------------------
    # 内部方法
    # ------------------------------------------------------------------

    def _load_single_file(self, yaml_path: Path) -> Optional[RoleProfile]:
        """
        加载单个 YAML 文件并解析为 RoleProfile

        Args:
            yaml_path: YAML 文件路径

        Returns:
            解析后的 RoleProfile；如果 role_key 缺失则返回 None

        Raises:
            yaml.YAMLError: YAML 语法错误
            ValueError: 必填字段缺失
        """
        # 1. 文件读取（使用 utf-8 支持中文）
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if data is None:
            logger.warning("YAML 文件内容为空: %s", yaml_path.name)
            return None

        # 2. 完整性校验
        if not self._validate_profile(data):
            raise ValueError(
                f"YAML 必填字段缺失或不合法: {yaml_path.name}"
            )

        # 3. 解析为 RoleProfile
        profile = self._parse_profile(data, yaml_path)

        # 4. 记录文件 mtime（用于将来的增量更新）
        try:
            self._file_mtime[yaml_path.name] = yaml_path.stat().st_mtime
        except OSError:
            pass

        return profile

    def _validate_profile(self, data: dict) -> bool:
        """
        验证 YAML 必填字段完整性

        同时兼容两种结构：
        - v3.0: identity.display_name
        - v1.0: meta.display_name + identity.title/background/...

        Args:
            data: 已加载的 YAML 字典

        Returns:
            True 表示通过校验
        """
        if not isinstance(data, dict):
            return False

        # 检查顶层必填字段
        for key in self.REQUIRED_TOP_KEYS:
            if key not in data:
                logger.error("YAML 缺少必填字段: %s", key)
                return False

        # meta.role_key 必填
        meta = data.get("meta", {})
        if not isinstance(meta, dict):
            return False
        for key in self.REQUIRED_META_KEYS:
            if key not in meta:
                logger.error("meta 段缺少必填字段: %s", key)
                return False

        return True

    def _parse_profile(self, data: dict, source_path: Path) -> RoleProfile:
        """
        解析 YAML 字典为 RoleProfile dataclass

        自动识别 v1.0 与 v3.0 结构，归一化字段。

        v3.0 / v1.0 字段映射：
            display_name: identity.display_name (v3.0) > meta.display_name (v1.0)
            icon: identity.icon (v3.0) > meta.icon (v1.0)
            tier: identity.tier (v3.0) > meta.tier (v1.0)
            collaboration.can_receive_from (v3.0) > collaboration.responds_to (v1.0)
            hooks.pre_execute (v3.0) > hooks.pre_task (v1.0)
            hooks.post_execute (v3.0) > hooks.post_task (v1.0)
            performance_metrics.target_first_response_seconds (v3.0)
                > performance_metrics.target_response_time_seconds (v1.0)

        Args:
            data: 已加载的 YAML 字典
            source_path: 源文件路径

        Returns:
            RoleProfile 实例
        """
        meta = data.get("meta", {}) or {}
        identity_raw = data.get("identity", {}) or {}
        responsibilities = data.get("responsibilities", {}) or {}
        skills = data.get("skills", {}) or {}
        tools = data.get("tools", {}) or {}
        llm_strategy = data.get("llm_strategy", {}) or {}
        contracts = data.get("contracts", {}) or {}
        collaboration = data.get("collaboration", {}) or {}
        trigger_intents = data.get("trigger_intents", []) or []
        applicable_validations = data.get("applicable_validations", []) or []
        performance_metrics = data.get("performance_metrics", {}) or {}
        examples = data.get("examples", []) or []
        hooks = data.get("hooks", {}) or {}
        system_prompt = data.get("system_prompt", "") or ""

        # 兼容 display_name 字段位置
        display_name = (
            identity_raw.get("display_name")
            or meta.get("display_name")
            or meta.get("role_key", "未知角色")
        )

        # 兼容 icon / color / tier
        icon = (
            identity_raw.get("icon")
            or meta.get("icon")
            or "🤖"
        )
        (
            identity_raw.get("color")
            or meta.get("color")
            or "#4A90D9"
        )
        try:
            tier = int(identity_raw.get("tier", meta.get("tier", 1)))
        except (TypeError, ValueError):
            tier = 1

        # 归一化 identity 段：v1.0 结构下，将 title/background/specializations
        # 等字段包装为 v3.0 期望的 display_name/description 形态，
        # 同时保留原始字段以备高级查询
        identity_normalized = dict(identity_raw)
        if "display_name" not in identity_normalized:
            identity_normalized["display_name"] = display_name
        if "icon" not in identity_normalized:
            identity_normalized["icon"] = icon
        if "tier" not in identity_normalized:
            identity_normalized["tier"] = tier
        # v1.0 描述兜底：使用 specializations 拼接
        if "description" not in identity_normalized:
            specs = identity_raw.get("specializations") or []
            if isinstance(specs, list) and specs:
                identity_normalized["description"] = "、".join(
                    str(s) for s in specs[:5]
                )
            else:
                identity_normalized["description"] = (
                    f"{display_name} - 一人实验室角色"
                )

        # 归一化 collaboration：v1.0 uses responds_to, v3.0 uses can_receive_from
        collab_normalized = dict(collaboration)
        if "can_receive_from" not in collab_normalized and "responds_to" in collab_normalized:
            collab_normalized["can_receive_from"] = collab_normalized["responds_to"]

        # 归一化 hooks：v1.0 uses pre_task/post_task, v3.0 uses pre_execute/post_execute
        hooks_normalized = dict(hooks)
        if "pre_execute" not in hooks_normalized and "pre_task" in hooks_normalized:
            hooks_normalized["pre_execute"] = hooks_normalized["pre_task"]
        if "post_execute" not in hooks_normalized and "post_task" in hooks_normalized:
            hooks_normalized["post_execute"] = hooks_normalized["post_task"]

        # 归一化 performance_metrics：
        # - v3.0 / 部分 v1.0: dict 结构
        # - 部分 YAML (biologics-designer / project-coordinator / synthetic-chemist / knowledge-engineer)：
        #   list 结构 [{name, target, description}, ...]
        # 自动统一为 dict，并兼容 target_response_time_seconds -> target_first_response_seconds
        perf_normalized: dict = {}
        if isinstance(performance_metrics, dict):
            perf_normalized = dict(performance_metrics)
        elif isinstance(performance_metrics, list):
            # list[dict(name, target, description, ...)] -> dict[name -> {...}]
            for item in performance_metrics:
                if isinstance(item, dict):
                    key = item.get("name") or item.get("metric") or item.get("key")
                    if key:
                        perf_normalized[str(key)] = item
        if "target_first_response_seconds" not in perf_normalized:
            t = perf_normalized.get("target_response_time_seconds")
            if t is not None:
                perf_normalized["target_first_response_seconds"] = t

        # 解析 Claude Science 风格裁剪字段（来自 YAML 顶层 capabilities_config 段）
        # 字段说明：
        #   enable_thinking: 是否启用 Claude thinking 模式（默认 True）
        #   skills_locked: 锁定的 skill_id 列表（不允许动态调整）
        #   excluded_tools: 排除的 tool_id 列表（不允许调用）
        #   internal: 是否为内部角色（不暴露给前端）
        capabilities_config = data.get("capabilities_config", {}) or {}
        if not isinstance(capabilities_config, dict):
            capabilities_config = {}
        enable_thinking = bool(capabilities_config.get("enable_thinking", True))
        skills_locked = capabilities_config.get("skills_locked", []) or []
        if not isinstance(skills_locked, list):
            skills_locked = []
        excluded_tools = capabilities_config.get("excluded_tools", []) or []
        if not isinstance(excluded_tools, list):
            excluded_tools = []
        internal = bool(capabilities_config.get("internal", False))

        # ------------------------------------------------------------------
        # P0-4：解析反幻觉行为层硬约束（来自 YAML 顶层 working_style 段）
        # 字段说明：
        #   anti_confabulation: 反幻觉硬约束文本（注入到 system_prompt 后）
        #   compute_first: 是否启用"先调用工具再回答"模式（默认 True）
        #   require_evidence_for: 需要工具证据的字段列表（如 pLDDT/logP/MW/IC50）
        # 未配置 working_style 时使用空字典，BaseAgent 会注入默认硬约束。
        # ------------------------------------------------------------------
        working_style = data.get("working_style", {}) or {}
        if not isinstance(working_style, dict):
            working_style = {}

        # ------------------------------------------------------------------
        # P1-1：解析身份/工作风格切分字段
        # YAML schema 扩展：
        #   identity_prompt: 身份描述段（"你是一个药物研究员，专注于..."）
        #   working_style_prompt: 工作风格描述段（"严谨第一/不确定性透明..."）
        # 向后兼容策略：
        #   - 未切分 YAML（无 identity_prompt）：identity_prompt = system_prompt，
        #     working_style_prompt = ""，base.py 走原逻辑
        #   - 切分后 YAML：identity_prompt + working_style_prompt 优先级高于 system_prompt
        # 字段类型校验：非字符串时归一化为空字符串，避免 YAML 误配置导致类型错误
        # ------------------------------------------------------------------
        identity_prompt = data.get("identity_prompt", "") or ""
        if not isinstance(identity_prompt, str):
            identity_prompt = ""
        working_style_prompt = data.get("working_style_prompt", "") or ""
        if not isinstance(working_style_prompt, str):
            working_style_prompt = ""

        # 未切分时，identity_prompt 回退为 system_prompt（保持向后兼容）
        # 这样 base.py 可统一通过 identity_prompt + working_style_prompt 组装
        if not identity_prompt:
            identity_prompt = system_prompt

        return RoleProfile(
            role_key=meta.get("role_key"),
            display_name=display_name,
            icon=icon,
            tier=tier,
            meta=meta,
            identity=identity_normalized,
            responsibilities=responsibilities,
            system_prompt=system_prompt,
            skills=skills,
            tools=tools,
            llm_strategy=llm_strategy,
            contracts=contracts,
            collaboration=collab_normalized,
            trigger_intents=trigger_intents,
            applicable_validations=applicable_validations,
            performance_metrics=perf_normalized,
            examples=examples,
            hooks=hooks_normalized,
            raw_yaml=data,
            source_path=str(source_path),
            enable_thinking=enable_thinking,
            skills_locked=skills_locked,
            excluded_tools=excluded_tools,
            internal=internal,
            working_style=working_style,
            identity_prompt=identity_prompt,
            working_style_prompt=working_style_prompt,
        )

    def _score_intent(self, profile: RoleProfile, intent_lower: str) -> int:
        """
        计算意图与角色的匹配分数

        匹配规则：
            - intent 完全等于 trigger_intents 中的某项: +5
            - intent 包含 trigger_intents 中的某项: +3
            - trigger_intents 中的某项包含 intent: +2
            - intent 匹配 display_name/identity.description 的关键词: +1

        Args:
            profile: 角色配置
            intent_lower: 小写化的意图字符串

        Returns:
            匹配分数（0 表示不匹配）
        """
        score = 0
        triggers = profile.trigger_intents or []

        for trigger in triggers:
            trigger_lower = str(trigger).lower().strip()
            if not trigger_lower:
                continue
            # 完全相等
            if trigger_lower == intent_lower:
                score += 5
            # intent 包含 trigger
            elif trigger_lower in intent_lower:
                score += 3
            # trigger 包含 intent（短意图是 trigger 的子串）
            elif intent_lower in trigger_lower and len(intent_lower) >= 2:
                score += 2

        # 描述/名称关键词匹配（兜底）
        identity = profile.identity or {}
        display_name = (identity.get("display_name") or "").lower()
        description = (identity.get("description") or "").lower()

        # 从描述中抽取关键词（中文 2-gram + 英文单词）
        keywords = self._extract_keywords(description)
        for kw in keywords:
            if kw in intent_lower and len(kw) >= 2:
                score += 1

        # 显示名匹配
        if display_name and display_name in intent_lower:
            score += 1

        return score

    def _extract_keywords(self, text: str) -> list[str]:
        """
        抽取描述文本中的关键词

        中文按 2-gram 切分，英文按单词切分。用于意图匹配的兜底。

        Args:
            text: 输入文本

        Returns:
            关键词列表（去重）
        """
        if not text:
            return []
        keywords: set[str] = set()

        # 英文单词
        english_words = re.findall(r"[a-zA-Z][a-zA-Z\-]+", text.lower())
        for w in english_words:
            if len(w) >= 3:
                keywords.add(w)

        # 中文 2-gram（覆盖常见术语长度）
        chinese_text = re.sub(
            r"[a-zA-Z0-9\s\.,;:()\[\]/\\\"\'!?@#$%^&*+=\-_{}|`~<>]",
            "",
            text,
        )
        for i in range(len(chinese_text) - 1):
            gram = chinese_text[i:i + 2]
            if gram.strip():
                keywords.add(gram)

        return list(keywords)

    @classmethod
    def reset_instance(cls) -> None:
        """
        重置单例（仅用于测试）

        警告：调用后下次访问 RoleProfileLoader() 会重新创建实例。
        """
        with cls._lock:
            cls._instance = None
            logger.info("RoleProfileLoader 单例已重置")


# ============================================================================
# 全局便捷函数
# ============================================================================

def get_profile(role_key: str) -> Optional[RoleProfile]:
    """
    获取角色配置 - 全局便捷函数

    Args:
        role_key: 角色标识

    Returns:
        RoleProfile 或 None
    """
    return RoleProfileLoader().get(role_key)


def list_profiles() -> list[str]:
    """
    列出所有角色键

    Returns:
        已加载的角色 key 列表
    """
    return sorted(RoleProfileLoader()._profiles.keys())


def list_all_profiles() -> list[RoleProfile]:
    """
    列出所有 RoleProfile 对象（按 tier 排序）

    Returns:
        RoleProfile 列表
    """
    return RoleProfileLoader().list_all()


def get_profiles_by_intent(intent: str, top_k: int = 3) -> list[RoleProfile]:
    """
    根据意图获取推荐角色 - 全局便捷函数

    Args:
        intent: 用户意图字符串
        top_k: 返回数量上限

    Returns:
        推荐的 RoleProfile 列表
    """
    return RoleProfileLoader().get_by_intent(intent, top_k)


def get_collaborators(role_key: str) -> dict[str, list[str]]:
    """
    获取角色协作者 - 全局便捷函数

    Args:
        role_key: 角色标识

    Returns:
        协作者字典
    """
    return RoleProfileLoader().get_collaboration_partners(role_key)
