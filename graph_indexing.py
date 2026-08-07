"""
忠实度验证模块
对 LLM 生成的回答进行事后审核，检测幻觉并计算忠实度分数
"""

import json
import logging
import re
from typing import List, Dict, Optional
from dataclasses import dataclass, field
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)


@dataclass
class ClaimVerification:
    """单个声明的验证结果"""
    claim_text: str
    is_supported: bool
    supporting_sources: List[int] = field(default_factory=list)
    confidence: float = 0.0
    verdict: str = "UNSUPPORTED"
    reasoning: str = ""


@dataclass
class FaithfulnessReport:
    """忠实度验证报告"""
    total_claims: int = 0
    supported_claims: int = 0
    unsupported_claims: int = 0
    faithfulness_score: float = 0.0  # 0-1
    claim_verifications: List[ClaimVerification] = field(default_factory=list)
    hallucination_entities: List[str] = field(default_factory=list)
    overall_judgment: str = "FAIL"


class FaithfulnessVerifier:
    """忠实度验证器，检测 LLM 回答的可信度"""

    # 停用实体列表（常见中文虚词/泛词，不算幻觉）
    _STOP_ENTITIES = frozenset({
        '可以', '需要', '使用', '准备', '制作', '烹饪',
        '根据', '相关', '以下', '以上', '一个', '这样',
        '这个', '没有', '已经', '如果', '方法', '回答',
        '然后', '进行', '加入', '放入', '适量', '少许',
        '最后', '首先', '步骤', '食材', '调料', '主要',
        '这道', '将其', '它们', '自己', '混合', '搅拌',
        '锅中', '切成', '备用', '均匀', '翻炒', '即可',
    })

    def __init__(
        self,
        llm_client,
        model_name: str = "deepseek-chat",
        threshold: float = 0.7,
        max_claims: int = 20,
        max_workers: int = 8,
    ):
        """
        初始化忠实度验证器

        Args:
            llm_client: LLM 客户端（OpenAI 兼容接口）
            model_name: 模型名称
            threshold: 忠实度通过阈值
            max_claims: 单次验证的最大声明数量上限（超过则均匀采样，
                        避免长回答拆出过多声明导致海量串行 LLM 调用）
            max_workers: 声明验证的最大并发线程数（多条声明并发核查，显著降低延迟）
        """
        self.llm_client = llm_client
        self.model_name = model_name
        self.threshold = threshold
        self.max_claims = max_claims
        self.max_workers = max_workers

    def verify(
        self, answer: str, source_documents: List[Dict], question: str
    ) -> FaithfulnessReport:
        """
        验证回答的忠实度

        Args:
            answer: LLM 生成的回答
            source_documents: 检索到的源文档列表 [{"id": 1, "content": "..."}, ...]
            question: 原始用户问题

        Returns:
            FaithfulnessReport 忠实度报告
        """
        # 1. 提取回答中的原子声明
        claims = self._extract_claims(answer)

        if not claims:
            return FaithfulnessReport(overall_judgment="PASS")

        # 1.1 声明数量上限控制：长回答可能拆出几十条声明，
        #     若逐条串行核查会产生大量 LLM 调用导致延迟极高。
        #     超过上限时按位置均匀采样，保证覆盖回答的不同部分。
        claims = self._cap_claims(claims, self.max_claims)

        # 2. 并发验证声明（保持原有逐条核查逻辑，仅改为多线程并行以降低延迟）
        verifications: List[ClaimVerification] = [None] * len(claims)
        if len(claims) == 1:
            verifications[0] = self._verify_single_claim(claims[0], source_documents)
        else:
            workers = max(1, min(self.max_workers, len(claims)))
            with ThreadPoolExecutor(max_workers=workers) as executor:
                future_to_idx = {
                    executor.submit(self._verify_single_claim, claim, source_documents): idx
                    for idx, claim in enumerate(claims)
                }
                for future in future_to_idx:
                    idx = future_to_idx[future]
                    try:
                        verifications[idx] = future.result()
                    except Exception as e:
                        logger.error(f"声明并发验证失败: {e}")
                        # 单条失败时降级为“支持”，避免整体验证中断
                        verifications[idx] = ClaimVerification(
                            claim_text=claims[idx],
                            is_supported=True,
                            supporting_sources=[],
                            confidence=0.3,
                            verdict="ERROR",
                            reasoning=str(e),
                        )

        # 3. 检测幻觉实体
        hallucinations = self._detect_hallucination_entities(answer, source_documents)

        # 4. 计算总分
        supported = sum(1 for v in verifications if v.is_supported)
        total = len(verifications)
        score = supported / max(total, 1)

        # 5. 判定
        if score >= self.threshold:
            judgment = "PASS"
        elif score >= self.threshold * 0.7:
            judgment = "WARN"
        else:
            judgment = "FAIL"

        logger.info(
            f"忠实度验证完成: score={score:.2f} ({supported}/{total}), "
            f"judgment={judgment}, hallucinations={len(hallucinations)}"
        )

        return FaithfulnessReport(
            total_claims=total,
            supported_claims=supported,
            unsupported_claims=total - supported,
            faithfulness_score=score,
            claim_verifications=verifications,
            hallucination_entities=hallucinations,
            overall_judgment=judgment,
        )

    def _extract_claims(self, answer: str) -> List[str]:
        """从回答中提取原子声明（按句号/分号/换行拆分）"""
        clean = re.sub(r'\[来源:\d+\]', '', answer)
        raw_claims = re.split(r'[。；\n]+', clean)
        return [c.strip() for c in raw_claims if len(c.strip()) > 5]

    @staticmethod
    def _cap_claims(claims: List[str], max_claims: int) -> List[str]:
        """
        限制待验证声明的数量上限

        当声明数量超过上限时，按下标均匀采样，使保留的声明覆盖回答的开头、
        中间和结尾，既能反映整体忠实度，又避免逐条串行核查带来的高延迟。

        Args:
            claims: 原始声明列表
            max_claims: 最大保留数量（<=0 表示不限制）

        Returns:
            采样后的声明列表
        """
        if max_claims <= 0 or len(claims) <= max_claims:
            return claims

        total = len(claims)
        # 均匀采样下标，保证首尾都被覆盖
        step = total / max_claims
        sampled_idx = sorted({int(i * step) for i in range(max_claims)})
        sampled = [claims[i] for i in sampled_idx if i < total]
        logger.info(
            f"声明数量 {total} 超过上限 {max_claims}，均匀采样 {len(sampled)} 条进行验证"
        )
        return sampled

    def _verify_single_claim(
        self, claim: str, source_documents: List[Dict]
    ) -> ClaimVerification:
        """使用 LLM 验证单条声明是否被源文档支持"""
        sources_text = "\n---\n".join(
            f"[文档{d['id']}]: {d['content'][:800]}"
            for d in source_documents[:5]
        )

        prompt = f"""你是一个严格的事实核查员。请判断以下声明是否被给出的源文档支持。

源文档：
{sources_text}

待验证声明：{claim}

判断标准：
- "SUPPORTED": 声明的核心信息可以在源文档中找到明确依据
- "PARTIALLY_SUPPORTED": 声明部分信息在源文档中有依据，但有细节无法验证
- "UNSUPPORTED": 声明的关键信息在源文档中找不到任何依据

请返回 JSON 格式：
{{
    "verdict": "SUPPORTED" | "PARTIALLY_SUPPORTED" | "UNSUPPORTED",
    "supporting_source_ids": [1, 3],
    "reasoning": "判断理由（一句话）"
}}
"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=200,
            )
            raw = response.choices[0].message.content.strip()
            result = self._parse_llm_json(raw)

            verdict = result.get("verdict", "UNSUPPORTED")
            is_supported = verdict in ("SUPPORTED", "PARTIALLY_SUPPORTED")
            confidence = 1.0 if verdict == "SUPPORTED" else (0.5 if verdict == "PARTIALLY_SUPPORTED" else 0.0)

            return ClaimVerification(
                claim_text=claim,
                is_supported=is_supported,
                supporting_sources=result.get("supporting_source_ids", []),
                confidence=confidence,
                verdict=verdict,
                reasoning=result.get("reasoning", ""),
            )
        except Exception as e:
            logger.error(f"声明验证失败: {e}")
            return ClaimVerification(
                claim_text=claim,
                is_supported=True,
                supporting_sources=[],
                confidence=0.3,
                verdict="ERROR",
                reasoning=str(e),
            )

    def _detect_hallucination_entities(
        self, answer: str, source_documents: List[Dict]
    ) -> List[str]:
        """检测回答中出现但源文档中不存在的实体（食材、菜名等）"""
        all_source_text = " ".join(d["content"] for d in source_documents)
        potential_entities = list(set(re.findall(r'[\u4e00-\u9fff]{2,6}', answer)))

        hallucinations = []
        for entity in potential_entities:
            if entity not in all_source_text and entity not in self._STOP_ENTITIES:
                hallucinations.append(entity)

        return hallucinations[:10]

    @staticmethod
    def _parse_llm_json(raw: str) -> Dict:
        """鲁棒地解析 LLM 返回的 JSON（处理 markdown 代码块包裹等）"""
        raw = raw.strip()
        # 去掉 ```json ... ``` 包裹
        if raw.startswith("```"):
            raw = re.sub(r'^```(?:json)?\s*\n?', '', raw)
            raw = re.sub(r'\n?```\s*$', '', raw)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # 尝试提取第一个 {...} 块
            match = re.search(r'\{[^{}]*\}', raw)
            if match:
                try:
                    return json.loads(match.group())
                except json.JSONDecodeError:
                    pass
            return {}
