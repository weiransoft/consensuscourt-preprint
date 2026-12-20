"""
AutoValidator - 自动验证器

职责：
1. 异常检测：检测工具输出中的异常值、缺失值、矛盾值。
2. 先验知识库验证：校验结果是否符合已知的物理/化学/生物学约束。
3. 幻觉检测：校验文献引用是否存在、格式是否合法、是否被真实来源支持。
4. 引用可验证性：检查 PMID / ChEMBL ID 格式与可访问性。
"""
import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)


class AutoValidationError(Exception):
    """自动验证异常基类"""
    pass


@dataclass
class ValidationIssue:
    """验证问题条目"""
    category: str  # anomaly / prior_knowledge / hallucination / citation
    severity: str  # CRITICAL / WARNING / INFO
    message: str
    field: Optional[str] = None
    suggestion: Optional[str] = None


@dataclass
class ValidationReport:
    """验证报告"""
    is_valid: bool
    issues: list[ValidationIssue]
    citation_accuracy: float
    anomaly_count: int
    hallucination_count: int


class AnomalyDetector:
    """
    异常检测器

    检测工具输出中的数值异常、缺失值、逻辑矛盾。
    """

    def detect(self, output: Any, schema: Optional[dict] = None) -> list[ValidationIssue]:
        """
        检测输出异常

        Args:
            output: 工具输出
            schema: 可选预期 schema

        Returns:
            问题列表
        """
        issues = []
        if output is None:
            issues.append(ValidationIssue("anomaly", "CRITICAL", "工具输出为空", field="output"))
            return issues

        normalized = self._normalize(output)

        # 检查关键字段缺失
        if schema and schema.get("required_fields"):
            for field_name in schema["required_fields"]:
                if field_name not in normalized or normalized[field_name] is None:
                    issues.append(ValidationIssue(
                        "anomaly", "CRITICAL", f"缺少关键字段: {field_name}", field=field_name,
                    ))

        # 数值范围检查
        ranges = schema.get("ranges") if schema else None
        if ranges:
            for field_name, (low, high) in ranges.items():
                value = normalized.get(field_name)
                if value is not None:
                    try:
                        fv = float(value)
                        if fv < low or fv > high:
                            issues.append(ValidationIssue(
                                "anomaly", "WARNING",
                                f"字段 {field_name} 值 {fv} 超出范围 [{low}, {high}]",
                                field=field_name,
                                suggestion="检查输入数据或工具参数",
                            ))
                    except (TypeError, ValueError):
                        issues.append(ValidationIssue(
                            "anomaly", "WARNING", f"字段 {field_name} 不是有效数值", field=field_name,
                        ))

        # 列表为空检查
        for field_name in ["hits", "poses", "candidates", "references"]:
            value = normalized.get(field_name)
            if isinstance(value, list) and len(value) == 0:
                issues.append(ValidationIssue(
                    "anomaly", "WARNING", f"列表字段 {field_name} 为空", field=field_name,
                ))

        return issues

    def _normalize(self, output: Any) -> dict:
        """将输出归一化为字典"""
        if isinstance(output, dict):
            return output
        return {"raw": str(output)}


class PriorKnowledgeValidator:
    """
    先验知识验证器

    基于已知的物理/化学/生物学规则校验结果。
    """

    def validate(self, output: Any, context: Optional[dict] = None) -> list[ValidationIssue]:
        """
        校验结果是否符合先验知识

        Args:
            output: 工具输出
            context: 上下文

        Returns:
            问题列表
        """
        issues = []
        normalized = self._normalize(output)
        context = context or {}

        # pLDDT 范围
        plddt = normalized.get("plddt") or normalized.get("pLDDT") or normalized.get("mean_plddt")
        if plddt is not None:
            try:
                p = float(plddt)
                if p < 0 or p > 100:
                    issues.append(ValidationIssue(
                        "prior_knowledge", "CRITICAL",
                        f"pLDDT {p} 超出合法范围 [0, 100]",
                        field="plddt",
                    ))
            except (TypeError, ValueError):
                pass

        # 分子量约束（小分子药物）
        mw = normalized.get("mw") or normalized.get("molecular_weight")
        if mw is not None:
            try:
                m = float(mw)
                if m <= 0 or m > 2000:
                    issues.append(ValidationIssue(
                        "prior_knowledge", "WARNING",
                        f"分子量 {m} 超出常规小分子药物范围",
                        field="mw",
                        suggestion="确认化合物类型或输入单位",
                    ))
            except (TypeError, ValueError):
                pass

        # logP 范围
        logp = normalized.get("logP") or normalized.get("logp")
        if logp is not None:
            try:
                lp = float(logp)
                if lp < -5 or lp > 10:
                    issues.append(ValidationIssue(
                        "prior_knowledge", "WARNING",
                        f"logP {lp} 超出合理范围 [-5, 10]",
                        field="logP",
                    ))
            except (TypeError, ValueError):
                pass

        # 对接分数（越低越好，但不应为正无穷）
        affinity = normalized.get("top_affinity") or normalized.get("affinity")
        if affinity is not None:
            try:
                a = float(affinity)
                if a > 0:
                    issues.append(ValidationIssue(
                        "prior_knowledge", "WARNING",
                        f"对接分数 {a} 为正值，结合可能较弱",
                        field="affinity",
                    ))
            except (TypeError, ValueError):
                pass

        # 约束：若项目要求口服，TPSA 应在合理范围
        if context.get("oral"):
            tpsa = normalized.get("tpsa")
            if tpsa is not None:
                try:
                    t = float(tpsa)
                    if t < 20 or t > 200:
                        issues.append(ValidationIssue(
                            "prior_knowledge", "WARNING",
                            f"口服约束下 TPSA {t} 超出推荐范围 [20, 200]",
                            field="tpsa",
                        ))
                except (TypeError, ValueError):
                    pass

        return issues

    def _normalize(self, output: Any) -> dict:
        if isinstance(output, dict):
            return output
        return {"raw": str(output)}


class CitationVerifier:
    """
    引用验证器

    验证 PMID / ChEMBL ID 格式与可访问性。

    P0-2 改造：
    1. 网络失败时返回 status="network_failed"（区分"引用不存在"和"网络失败"）
    2. 添加重试机制（默认 3 次失败才降级为 network_failed）
    3. 添加缓存机制（同一 PMID/DOI 24 小时内不重复查询）
    """

    PMID_PATTERN = re.compile(r"^\d{1,10}$")
    CHEMBL_PATTERN = re.compile(r"^CHEMBL\d+$")

    # 缓存有效期（秒）：24 小时
    CACHE_TTL_SECONDS = 24 * 60 * 60

    # 默认最大重试次数
    DEFAULT_MAX_RETRIES = 3

    def __init__(
        self,
        http_client: Optional[httpx.AsyncClient] = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ):
        """
        初始化引用验证器

        Args:
            http_client: HTTP 客户端（可选，默认创建 httpx.AsyncClient）
            max_retries: 最大重试次数（网络失败时重试，默认 3 次）
        """
        self._http = http_client or httpx.AsyncClient(timeout=10.0)
        self._max_retries = max_retries
        # 缓存：reference_id -> (result_dict, cached_timestamp)
        self._cache: dict[str, tuple[dict, float]] = {}

    async def verify(self, reference_ids: list[str]) -> dict[str, dict]:
        """
        批量验证引用

        优先从缓存读取，缓存未命中时发起网络请求。
        网络请求结果（含 network_failed）会被缓存，避免短时间内重复请求失败。

        Args:
            reference_ids: 引用 ID 列表

        Returns:
            每个 ID 的验证结果映射，结果含 status 字段：
            - "valid"：引用存在且可访问
            - "invalid"：引用格式合法但来源确认不存在
            - "network_failed"：网络失败，无法确认（不等于不存在）
            - "format_invalid"：格式不合法
        """
        import time

        results = {}
        for rid in reference_ids:
            # 检查缓存是否命中
            cached = self._cache.get(rid)
            if cached:
                cached_result, cached_ts = cached
                if time.time() - cached_ts < self.CACHE_TTL_SECONDS:
                    results[rid] = cached_result
                    continue
                # 缓存过期，删除
                del self._cache[rid]

            # 缓存未命中，发起验证
            result = await self._verify_one(rid)
            # 写入缓存（含 network_failed 结果也缓存，避免短时间重复失败）
            self._cache[rid] = (result, time.time())
            results[rid] = result
        return results

    async def _verify_one(self, reference_id: str) -> dict:
        """
        验证单个引用

        Args:
            reference_id: 引用 ID

        Returns:
            验证结果字典，含字段：
            - reference_id: 引用 ID
            - valid: 是否有效（True=引用存在）
            - status: 状态（valid/invalid/network_failed/format_invalid）
            - source: 来源（pubmed/chembl/None）
            - error: 错误信息（可选）
            - attempts: 尝试次数
        """
        result = {
            "reference_id": reference_id,
            "valid": False,
            "status": "format_invalid",
            "source": None,
            "error": None,
            "attempts": 0,
        }

        if self.PMID_PATTERN.match(reference_id):
            result["source"] = "pubmed"
            is_valid, status, attempts = await self._check_pubmed_with_retry(reference_id)
            result["valid"] = is_valid
            result["status"] = status
            result["attempts"] = attempts
        elif self.CHEMBL_PATTERN.match(reference_id):
            result["source"] = "chembl"
            is_valid, status, attempts = await self._check_chembl_with_retry(reference_id)
            result["valid"] = is_valid
            result["status"] = status
            result["attempts"] = attempts
        else:
            result["error"] = "格式不合法"
            result["status"] = "format_invalid"

        return result

    async def _check_pubmed_with_retry(self, pmid: str) -> tuple[bool, str, int]:
        """
        检查 PubMed 引用是否存在（带重试）

        Args:
            pmid: PubMed ID

        Returns:
            (is_valid, status, attempts) 元组：
            - is_valid: True=引用存在，False=引用不存在或网络失败
            - status: "valid" / "invalid" / "network_failed"
            - attempts: 实际尝试次数
        """
        for attempt in range(1, self._max_retries + 1):
            try:
                is_valid = await self._check_pubmed(pmid)
                # 请求成功（无论引用是否存在），返回明确结果
                status = "valid" if is_valid else "invalid"
                return is_valid, status, attempt
            except _NetworkError as exc:
                # 网络错误，重试
                logger.warning(
                    "PubMed 引用验证网络失败（尝试 %d/%d）: %s - %s",
                    attempt, self._max_retries, pmid, exc,
                )
                continue
            except Exception as exc:
                # 非网络错误（如解析失败），不重试
                logger.warning("PubMed 引用验证异常: %s - %s", pmid, exc)
                return False, "invalid", attempt

        # 所有重试都失败，返回 network_failed
        logger.warning(
            "PubMed 引用验证 %d 次网络失败，降级为 network_failed: %s",
            self._max_retries, pmid,
        )
        return False, "network_failed", self._max_retries

    async def _check_chembl_with_retry(self, chembl_id: str) -> tuple[bool, str, int]:
        """
        检查 ChEMBL 引用是否存在（带重试）

        Args:
            chembl_id: ChEMBL ID

        Returns:
            (is_valid, status, attempts) 元组
        """
        for attempt in range(1, self._max_retries + 1):
            try:
                is_valid = await self._check_chembl(chembl_id)
                status = "valid" if is_valid else "invalid"
                return is_valid, status, attempt
            except _NetworkError as exc:
                logger.warning(
                    "ChEMBL 引用验证网络失败（尝试 %d/%d）: %s - %s",
                    attempt, self._max_retries, chembl_id, exc,
                )
                continue
            except Exception as exc:
                logger.warning("ChEMBL 引用验证异常: %s - %s", chembl_id, exc)
                return False, "invalid", attempt

        logger.warning(
            "ChEMBL 引用验证 %d 次网络失败，降级为 network_failed: %s",
            self._max_retries, chembl_id,
        )
        return False, "network_failed", self._max_retries

    async def _check_pubmed(self, pmid: str) -> bool:
        """
        检查 PubMed 引用是否存在

        Args:
            pmid: PubMed ID

        Returns:
            True=引用存在，False=引用不存在

        Raises:
            _NetworkError: 网络失败时抛出（区分"引用不存在"和"网络失败"）
        """
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
        try:
            resp = await self._http.get(url, params={"db": "pubmed", "id": pmid, "retmode": "json"})
        except Exception as exc:
            # 网络层异常（连接超时、DNS 失败等）
            raise _NetworkError(f"PubMed 网络请求失败: {exc}") from exc

        # HTTP 状态码检查
        if resp.status_code >= 500:
            raise _NetworkError(f"PubMed 服务端错误: HTTP {resp.status_code}")
        if resp.status_code == 429:
            raise _NetworkError("PubMed 请求频率限制: HTTP 429")

        resp.raise_for_status()
        data = resp.json()
        result = data.get("result", {})
        return pmid in result and "error" not in result.get(pmid, {})

    async def _check_chembl(self, chembl_id: str) -> bool:
        """
        检查 ChEMBL 引用是否存在

        Args:
            chembl_id: ChEMBL ID

        Returns:
            True=引用存在，False=引用不存在

        Raises:
            _NetworkError: 网络失败时抛出
        """
        url = f"https://www.ebi.ac.uk/chembl/api/data/{chembl_id.lower()}.json"
        try:
            resp = await self._http.get(url)
        except Exception as exc:
            raise _NetworkError(f"ChEMBL 网络请求失败: {exc}") from exc

        if resp.status_code >= 500:
            raise _NetworkError(f"ChEMBL 服务端错误: HTTP {resp.status_code}")
        if resp.status_code == 429:
            raise _NetworkError("ChEMBL 请求频率限制: HTTP 429")

        # 404 表示引用不存在（不是网络错误）
        if resp.status_code == 404:
            return False

        resp.raise_for_status()
        return True

    def clear_cache(self) -> None:
        """清空缓存"""
        self._cache.clear()

    def get_cache_size(self) -> int:
        """获取当前缓存条目数"""
        return len(self._cache)


class _NetworkError(Exception):
    """网络错误（区分"引用不存在"和"网络失败"）"""
    pass


class HallucinationDetector:
    """
    幻觉检测器

    检测 Agent 输出中是否存在编造引用、无法验证的声明。
    """

    def __init__(self, citation_verifier: Optional[CitationVerifier] = None):
        self._verifier = citation_verifier

    async def detect(self, text: str, declared_references: list[str]) -> list[ValidationIssue]:
        """
        检测文本中的幻觉

        Args:
            text: 待检测文本
            declared_references: 声明的引用 ID 列表

        Returns:
            问题列表
        """
        issues = []

        # 检查是否有声明引用但未提供
        if not declared_references and ("研究表明" in text or "文献显示" in text or "据报道" in text):
            issues.append(ValidationIssue(
                "hallucination", "WARNING",
                "文本声称有研究/文献支持，但未提供引用",
                suggestion="补充 PMID 或 ChEMBL ID",
            ))

        # 验证每个声明引用
        if self._verifier and declared_references:
            verify_results = await self._verifier.verify(declared_references)
            for rid, info in verify_results.items():
                # P0-2 改造：根据 status 区分严重等级
                # - invalid（确认引用不存在）→ CRITICAL（可能是幻觉）
                # - network_failed（网络失败）→ WARNING（不等于不存在，降级处理）
                # - format_invalid（格式不合法）→ WARNING（可能是格式问题，不是幻觉）
                status = info.get("status", "invalid")
                if info.get("valid"):
                    # 引用有效，不产生问题
                    continue
                elif status == "network_failed":
                    # 网络失败：降级为 WARNING，避免假阳性
                    issues.append(ValidationIssue(
                        "hallucination", "WARNING",
                        f"引用 {rid} 网络验证失败（不等于不存在）: {info.get('error') or '来源暂时不可访问'}",
                        field=rid,
                        suggestion="稍后重试验证或手动确认引用",
                    ))
                elif status == "format_invalid":
                    # 格式不合法：WARNING（可能是格式问题，不是幻觉）
                    issues.append(ValidationIssue(
                        "hallucination", "WARNING",
                        f"引用 {rid} 格式不合法: {info.get('error') or '格式不符合 PMID/ChEMBL 规范'}",
                        field=rid,
                        suggestion="修正引用格式为合法的 PMID（纯数字）或 ChEMBL ID（CHEMBL+数字）",
                    ))
                else:
                    # invalid：确认引用不存在 → CRITICAL（可能是幻觉）
                    issues.append(ValidationIssue(
                        "hallucination", "CRITICAL",
                        f"引用 {rid} 无法验证: {info.get('error') or '来源确认不存在'}",
                        field=rid,
                        suggestion="移除或替换为可验证引用",
                    ))

        # 检查空泛声明
        vague_phrases = ["众所周知", "普遍认为", "大量研究表明"]
        for phrase in vague_phrases:
            if phrase in text:
                issues.append(ValidationIssue(
                    "hallucination", "WARNING",
                    f"文本包含空泛声明: {phrase}",
                    suggestion="替换为具体引用或数据",
                ))

        return issues


class AutoValidator:
    """
    自动验证器入口

    整合异常检测、先验知识验证、幻觉检测与引用验证。
    """

    def __init__(self, citation_verifier: Optional[CitationVerifier] = None):
        self.anomaly_detector = AnomalyDetector()
        self.prior_validator = PriorKnowledgeValidator()
        self.citation_verifier = citation_verifier or CitationVerifier()
        self.hallucination_detector = HallucinationDetector(self.citation_verifier)

    async def validate(
        self,
        output: Any,
        context: Optional[dict] = None,
        schema: Optional[dict] = None,
        text: Optional[str] = None,
        declared_references: Optional[list[str]] = None,
    ) -> ValidationReport:
        """
        执行完整自动验证

        Args:
            output: 工具输出（用于异常/先验知识检测）
            context: 上下文
            schema: 输出 schema
            text: 文本输出（用于幻觉检测）
            declared_references: 声明引用

        Returns:
            ValidationReport
        """
        issues: list[ValidationIssue] = []

        # 异常检测
        issues.extend(self.anomaly_detector.detect(output, schema))

        # 先验知识验证
        issues.extend(self.prior_validator.validate(output, context))

        # 幻觉检测
        refs = declared_references or []
        if text:
            issues.extend(await self.hallucination_detector.detect(text, refs))

        # 计算引用准确率
        citation_accuracy = self._citation_accuracy(refs)

        anomaly_count = sum(1 for i in issues if i.category == "anomaly")
        hallucination_count = sum(1 for i in issues if i.category == "hallucination")

        # 存在 CRITICAL 问题时视为不通过
        is_valid = not any(i.severity == "CRITICAL" for i in issues)

        return ValidationReport(
            is_valid=is_valid,
            issues=issues,
            citation_accuracy=citation_accuracy,
            anomaly_count=anomaly_count,
            hallucination_count=hallucination_count,
        )

    def _citation_accuracy(self, declared_references: list[str]) -> float:
        """基于格式校验计算引用准确率（不访问网络）"""
        if not declared_references:
            return 1.0
        valid_count = 0
        for rid in declared_references:
            if CitationVerifier.PMID_PATTERN.match(rid) or CitationVerifier.CHEMBL_PATTERN.match(rid):
                valid_count += 1
        return round(valid_count / len(declared_references), 3)
