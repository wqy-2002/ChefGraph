"""
对话记忆模块
维护多轮对话上下文，支持指代消解和上下文压缩
"""

import json
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from collections import deque

logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """单轮对话记录"""

    role: str  # user / assistant
    content: str
    timestamp: float
    entities: List[str] = field(default_factory=list)  # 本轮涉及的实体


class ConversationMemory:
    """对话记忆管理器"""

    def __init__(
        self,
        max_turns: int = 10,
        compression_threshold: int = 6,
        llm_client=None,
        model_name: str = "deepseek-chat",
    ):
        """
        初始化对话记忆

        Args:
            max_turns: 最大保留轮数
            compression_threshold: 超过此轮数触发上下文压缩
            llm_client: LLM 客户端（用于压缩和指代消解）
            model_name: 压缩模型名称
        """
        self.max_turns = max_turns
        self.compression_threshold = compression_threshold
        self.llm_client = llm_client
        self.model_name = model_name
        self.history: deque = deque(maxlen=max_turns)
        self.compressed_summary: str = ""

    def add_turn(self, role: str, content: str, entities: List[str] = None):
        """添加一轮对话"""
        import time
        turn = ConversationTurn(
            role=role,
            content=content,
            timestamp=time.time(),
            entities=entities or [],
        )
        self.history.append(turn)

        # 触发压缩
        if len(self.history) >= self.compression_threshold:
            self._compress()

    def resolve_reference(self, current_query: str) -> str:
        """
        使用 LLM 基于对话历史重写查询，消解指代并补全上下文

        例如:
            用户: "帮我推荐一下川菜" → 助手: "推荐了水煮牛肉、鱼香茄子..."
            用户: "再推荐3个" → 改写为: "再帮我推荐3个川菜，需要不同于水煮牛肉、鱼香茄子、蒜蓉空心菜、酸辣土豆丝、小龙虾的其他菜品"

        Returns:
            重写后的完整查询字符串，若无需改写则返回原查询
        """
        if not self.history or not self.llm_client:
            return current_query

        # 指代词 / 上下文依赖词列表
        references = [
            "这个", "那个", "它", "刚才", "类似的", "另一个", "再",
            "除了", "之外", "上述", "前面", "以上", "其他",
            "还有", "还有哪些", "还有别的", "另外",
        ]
        need_resolve = any(ref in current_query for ref in references)
        if not need_resolve:
            return current_query

        # 构建对话上下文（最近几轮）
        recent = list(self.history)[-6:]
        dialogue = "\n".join(
            f"{'用户' if t.role == 'user' else '助手'}: {t.content[:300]}"
            for t in recent
        )

        if self.compressed_summary:
            dialogue = f"对话历史摘要: {self.compressed_summary}\n\n{dialogue}"

        prompt = f"""你是一个对话上下文理解专家。请基于对话历史，将用户的指代性查询改写为完整、独立的查询。

对话历史:
{dialogue}

当前用户查询（可能含有指代词或依赖上文）:
{current_query}

改写规则:
- 将"再"、"另一个"、"上述"、"之外"等词对应的内容明确写出
- 消解"它"、"这个"等指代词
- 保留用户的原始意图
- 如果查询已经是完整的独立问题，直接返回原查询

只返回改写后的查询，不要加任何解释:"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=150,
            )
            resolved = response.choices[0].message.content.strip()
            if resolved and resolved != current_query:
                logger.info(f"查询改写: '{current_query}' -> '{resolved}'")
                return resolved
        except Exception as e:
            logger.error(f"查询改写失败: {e}")

        return current_query

    def _extract_entities_from_summary(self, current_query: str) -> List[str]:
        """从压缩摘要中提取实体（菜品、食材、菜系）"""
        if not self.llm_client:
            return []

        prompt = f"""从以下对话摘要中，提取与当前查询相关的实体名称（菜品、食材、菜系）。

对话摘要: {self.compressed_summary[:500]}
当前查询: {current_query}

返回 JSON: {{"entities": ["实体1", ...]}}"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=100,
            )
            result = json.loads(response.choices[0].message.content.strip())
            return result.get("entities", [])
        except Exception as e:
            logger.warning(f"从摘要提取实体失败: {e}")
            return []

    def get_context_for_prompt(self, max_chars: int = 1500) -> str:
        """获取用于 LLM prompt 的对话上下文"""
        parts = []

        if self.compressed_summary:
            parts.append(f"对话历史摘要: {self.compressed_summary}")

        # 最近几轮
        recent = list(self.history)[-4:]
        for turn in recent:
            prefix = "用户" if turn.role == "user" else "助手"
            parts.append(f"{prefix}: {turn.content[:300]}")

        result = "\n".join(parts)
        return result[:max_chars]

    def _compress(self):
        """压缩早期对话为摘要"""
        if not self.llm_client or len(self.history) < self.compression_threshold:
            return

        early_turns = list(self.history)[: -2]  # 保留最近2轮不压缩
        if not early_turns:
            return

        dialogue = "\n".join(
            f"{'用户' if t.role == 'user' else '助手'}: {t.content[:200]}"
            for t in early_turns
        )

        prompt = f"""请将以下对话历史压缩为一句话摘要，保留关键的菜品、食材、菜系等实体信息。

对话:
{dialogue}

摘要（一句话）:"""

        try:
            response = self.llm_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=150,
            )
            self.compressed_summary = response.choices[0].message.content.strip()
            logger.info(f"对话压缩完成: {self.compressed_summary[:100]}")
        except Exception as e:
            logger.error(f"对话压缩失败: {e}")

    def clear(self):
        """清空记忆"""
        self.history.clear()
        self.compressed_summary = ""
