"""
语义分块模块
实现基于句子边界的 Small-to-Big 检索分块策略
小粒度 chunk 用于精确检索，大粒度 parent document 提供完整上下文
"""

import re
import hashlib
import logging
from typing import List, Dict, Tuple, Optional, Set

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class SemanticChunker:
    """语义分块器，按句子边界切分并维护 parent-child 关系"""

    def __init__(self, sentences_per_chunk: int = 3, chunk_overlap_sentences: int = 1):
        """
        初始化分块器

        Args:
            sentences_per_chunk: 每个子块包含的句子数
            chunk_overlap_sentences: 相邻子块重叠的句子数
        """
        self.sentences_per_chunk = max(1, sentences_per_chunk)
        self.chunk_overlap_sentences = max(0, min(chunk_overlap_sentences, sentences_per_chunk - 1))

    def split_document(self, doc: Document) -> Tuple[List[Document], str]:
        """
        将单个文档按句子切分为子块

        Args:
            doc: 完整菜谱文档

        Returns:
            (child_chunks, parent_doc_id) 元组
        """
        parent_id = doc.metadata.get(
            "node_id",
            hashlib.md5(doc.page_content[:200].encode()).hexdigest()[:16]
        )

        sentences = self._split_sentences(doc.page_content)
        if not sentences:
            return [], parent_id

        children = []
        step = max(1, self.sentences_per_chunk - self.chunk_overlap_sentences)

        for i in range(0, len(sentences), step):
            chunk_sentences = sentences[i : i + self.sentences_per_chunk]
            if not chunk_sentences:
                continue

            chunk_text = "".join(chunk_sentences)
            chunk_id = f"{parent_id}_s{i}"

            child_meta = dict(doc.metadata)
            child_meta.update({
                "chunk_id": chunk_id,
                "parent_id": parent_id,
                "chunk_index": len(children),
                "chunk_type": "sentence_window",
                "sentence_range": f"{i}-{i + len(chunk_sentences) - 1}",
                "doc_type": "chunk_small",
                "total_chunks": (len(sentences) + step - 1) // step,
            })

            children.append(Document(page_content=chunk_text, metadata=child_meta))

        logger.debug(
            f"文档 {parent_id}: 切分为 {len(children)} 个子块 ({len(sentences)} 个句子)"
        )
        return children, parent_id

    def split_documents(
        self, documents: List[Document]
    ) -> Tuple[List[Document], Dict[str, Document]]:
        """
        批量分块

        Args:
            documents: 完整文档列表

        Returns:
            (child_chunks, parent_docs_map) 元组
            - child_chunks: 小粒度子块列表（用于向量索引）
            - parent_docs_map: parent_id -> 完整父文档（用于检索时还原）
        """
        all_children = []
        parent_map: Dict[str, Document] = {}

        for doc in documents:
            children, parent_id = self.split_document(doc)
            all_children.extend(children)

            parent_map[parent_id] = Document(
                page_content=doc.page_content,
                metadata={
                    **doc.metadata,
                    "parent_id": parent_id,
                    "child_count": len(children),
                },
            )

        avg = len(all_children) / max(1, len(documents))
        logger.info(
            f"语义分块完成: {len(documents)} 个文档 -> "
            f"{len(all_children)} 个子块，平均 {avg:.1f} 子块/文档"
        )
        return all_children, parent_map

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """按中文标点切分句子"""
        sentences = re.split(r'(?<=[。！？；\n])(?=[^\n])', text)
        result = []
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            if not s.endswith(("。", "！", "？", "；", "\n")):
                s += "。"
            result.append(s)
        return result

    @staticmethod
    def expand_to_parent_documents(
        child_docs: List[Document],
        parent_map: Dict[str, Document],
        top_k: int = 5,
    ) -> List[Document]:
        """
        将检索到的小 chunk 展开为完整父文档

        Args:
            child_docs: Milvus 向量检索返回的子块列表
            parent_map: parent_id -> 完整父文档的映射
            top_k: 返回的父文档数量

        Returns:
            去重后的完整父文档列表
        """
        seen_parents: Set[str] = set()
        expanded_docs = []

        for child in child_docs:
            parent_id = child.metadata.get("parent_id", "")
            if parent_id and parent_id not in seen_parents:
                seen_parents.add(parent_id)
                if parent_id in parent_map:
                    parent_doc = parent_map[parent_id]
                    merged_meta = dict(parent_doc.metadata)
                    merged_meta["matched_child_chunk_id"] = child.metadata.get("chunk_id", "")
                    merged_meta["child_score"] = child.metadata.get("score", 0)
                    merged_meta["search_type"] = "small_to_big"
                    expanded_docs.append(
                        Document(page_content=parent_doc.page_content, metadata=merged_meta)
                    )

        logger.info(
            f"Small-to-Big 展开: {len(child_docs)} 子块 -> "
            f"{len(expanded_docs)} 个完整父文档"
        )
        return expanded_docs[:top_k]
