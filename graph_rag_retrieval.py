"""
生成集成模块
支持引用增强生成（Citation-Enhanced Generation）与忠实度验证
"""

import logging
import os
import time
from typing import List, Dict, Tuple

from openai import OpenAI
from langchain_core.documents import Document

logger = logging.getLogger(__name__)

# ── 通用上下文构建 ──────────────────────────────────────────────
def _build_context(
    documents: List[Document], enable_citation: bool = False, top_n: int = 5
) -> str:
    """
    构建带编号的上下文字符串

    Args:
        documents: 检索到的文档列表
        enable_citation: 是否启用引文标记
        top_n: 最多使用的文档数

    Returns:
        格式化的上下文字符串
    """
    context_parts = []
    for i, doc in enumerate(documents[:top_n], 1):
        content = doc.page_content.strip()
        if not content:
            continue
        recipe_name = doc.metadata.get('recipe_name', '未知')
        if enable_citation:
            source_tag = f"[文档{i}] {recipe_name}:\n{content}"
        else:
            level = doc.metadata.get('retrieval_level', '')
            source_tag = f"[{level.upper()}] {content}" if level else content
        context_parts.append(source_tag)

    return "\n\n---\n\n".join(context_parts)


class GenerationIntegrationModule:
    """生成集成模块 - 负责答案生成，支持引文标注与忠实度验证"""

    def __init__(self, model_name: str = "deepseek-chat", temperature: float = 0.1, max_tokens: int = 2048):
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

        api_key = os.getenv("DEEPSEEK_API_KEY")
        if not api_key:
            import json
            keys_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                "Keys.json",
            )
            if os.path.exists(keys_path):
                try:
                    with open(keys_path, 'r', encoding='utf-8') as f:
                        keys = json.load(f)
                    api_key = keys.get("DEEPSEEK_API_KEY")
                except Exception as e:
                    logger.warning(f"从 Keys.json 读取密钥失败: {e}")
        if not api_key:
            raise ValueError("请设置 DEEPSEEK_API_KEY 环境变量或在 Keys.json 中配置")

        self.client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        logger.info(f"生成模块初始化完成，模型: {model_name}")

    # ── 方法一：标准生成（保留向后兼容） ─────────────────────────
    def generate_adaptive_answer(
        self, question: str, documents: List[Document], enable_citation: bool = False
    ) -> str:
        """智能统一答案生成，可选引文标注"""
        context = _build_context(documents, enable_citation=enable_citation)

        if enable_citation:
            prompt = f"""作为一位专业的烹饪助手，请基于以下编号文档回答问题。

检索到的相关知识（请严格依据以下内容回答）：
{context}

用户问题：{question}

重要要求：
1. 每句涉及具体事实的陈述后，必须标注使用的文档编号，格式为[来源:N]
2. 如果某个信息在多个文档中都出现，标注所有相关编号
3. 如果没有足够信息回答问题，请明确说明，不要编造
4. 不要混淆不同文档的信息

回答："""
        else:
            prompt = f"""作为一位专业的烹饪助手，请基于以下信息回答用户的问题。

检索到的相关信息：
{context}

用户问题：{question}

请提供准确、实用的回答。根据问题的性质：
- 如果是询问多个菜品，请提供清晰的列表
- 如果是询问具体制作方法，请提供详细步骤
- 如果是一般性咨询，请提供综合性回答

回答："""

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            logger.error(f"答案生成失败: {e}")
            return f"抱歉，生成回答时出现错误：{str(e)}"

    # ── 方法二：流式生成 ─────────────────────────────────────────
    def generate_adaptive_answer_stream(
        self, question: str, documents: List[Document], max_retries: int = 3
    ):
        """带重试机制的流式答案生成"""
        context = _build_context(documents)
        prompt = f"""作为一位专业的烹饪助手，请基于以下信息回答用户的问题。

检索到的相关信息：
{context}

用户问题：{question}

请提供准确、实用的回答。根据问题的性质：
- 如果是询问多个菜品，请提供清晰的列表
- 如果是询问具体制作方法，请提供详细步骤
- 如果是一般性咨询，请提供综合性回答

回答："""

        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    stream=True,
                    timeout=60,
                )

                if attempt == 0:
                    print("开始流式生成回答...\n")
                else:
                    print(f"第{attempt + 1}次尝试流式生成...\n")

                for chunk in response:
                    if chunk.choices[0].delta.content:
                        yield chunk.choices[0].delta.content

                return

            except Exception as e:
                logger.warning(f"流式生成第{attempt + 1}次尝试失败: {e}")
                if attempt < max_retries - 1:
                    wait_time = (attempt + 1) * 2
                    print(f"⚠️ 连接中断，{wait_time}秒后重试...")
                    time.sleep(wait_time)
                    continue

                logger.error("流式生成完全失败，尝试非流式后备方案")
                print("⚠️ 流式生成失败，切换到标准模式...")
                try:
                    yield self.generate_adaptive_answer(question, documents)
                    return
                except Exception as fallback_error:
                    logger.error(f"后备生成也失败: {fallback_error}")
                    yield f"抱歉，生成回答时出现网络错误，请稍后重试。错误信息：{str(e)}"
                    return

    # ── 方法三：引用增强 + 忠实度检查 ────────────────────────────
    def generate_with_faithfulness_check(
        self,
        question: str,
        documents: List[Document],
        max_retries: int = 2,
        max_claims: int = 20,
        max_workers: int = 8,
        retry_only_on_fail: bool = True,
    ) -> Tuple[str, Dict]:
        """
        带忠实度检查的答案生成

        流程：
        1. 生成带引文标注的答案
        2. 逐声明与源文档交叉验证（并发执行）
        3. 不通过则重试（最多 max_retries 次）

        Args:
            question: 用户问题
            documents: 检索到的文档
            max_retries: 最大重试次数
            max_claims: 单次验证的最大声明数量（控制 LLM 调用量，降低延迟）
            max_workers: 声明验证的并发线程数
            retry_only_on_fail: 是否仅在判定为 FAIL 时才重试。
                WARN（轻微不达标）直接接受当前答案返回，避免对菜谱类
                回答（天然含较多无法逐字匹配的措辞）反复整体重跑，
                这是降低延迟的关键开关。

        Returns:
            (answer, report_dict) 元组
        """
        for attempt in range(max_retries + 1):
            answer = self.generate_adaptive_answer(
                question, documents, enable_citation=True
            )

            try:
                from .faithfulness_verifier import FaithfulnessVerifier

                verifier = FaithfulnessVerifier(
                    self.client,
                    self.model_name,
                    max_claims=max_claims,
                    max_workers=max_workers,
                )
                source_docs = [
                    {"id": i + 1, "content": d.page_content}
                    for i, d in enumerate(documents)
                ]
                report = verifier.verify(answer, source_docs, question)

                if report.overall_judgment == "PASS":
                    logger.info(
                        f"忠实度检查通过 (得分: {report.faithfulness_score:.2f})"
                    )
                    return answer, {
                        "faithfulness_score": report.faithfulness_score,
                        "supported_claims": report.supported_claims,
                        "total_claims": report.total_claims,
                        "hallucinations": report.hallucination_entities,
                        "retries": attempt,
                        "judgment": report.overall_judgment,
                    }

                # WARN（接近阈值）视为可接受：直接返回当前答案，不再整体重跑。
                # 仅当判定为 FAIL（严重不达标）且仍有重试机会时才重试，
                # 从而避免对借边答案进行成本高昂的多轮重复生成与验证。
                if retry_only_on_fail and report.overall_judgment == "WARN":
                    logger.info(
                        f"忠实度为 WARN (得分: {report.faithfulness_score:.2f})，"
                        f"达到可接受水平，直接返回当前答案"
                    )
                    return answer, {
                        "faithfulness_score": report.faithfulness_score,
                        "supported_claims": report.supported_claims,
                        "total_claims": report.total_claims,
                        "hallucinations": report.hallucination_entities,
                        "retries": attempt,
                        "judgment": report.overall_judgment,
                    }

                if attempt < max_retries:
                    logger.warning(
                        f"忠实度检查未通过 (得分: {report.faithfulness_score:.2f})，"
                        f"进行第 {attempt + 1} 次重试"
                    )
                    continue

                logger.warning(
                    f"达到最大重试次数，返回当前答案 "
                    f"(得分: {report.faithfulness_score:.2f})"
                )
                return answer, {
                    "faithfulness_score": report.faithfulness_score,
                    "supported_claims": report.supported_claims,
                    "total_claims": report.total_claims,
                    "hallucinations": report.hallucination_entities,
                    "retries": attempt,
                    "judgment": report.overall_judgment,
                    "max_retries_reached": True,
                }

            except ImportError:
                return answer, {"faithfulness_check": "unavailable"}
            except Exception as e:
                logger.error(f"忠实度验证异常: {e}")
                if attempt < max_retries:
                    continue
                return answer, {"faithfulness_check_error": str(e)} 