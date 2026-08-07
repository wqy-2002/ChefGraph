"""
基于图数据库的RAG系统配置文件
"""

import os
from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class GraphRAGConfig:
    """基于图数据库的RAG系统配置类"""

    # Neo4j数据库配置
    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "")
    neo4j_database: str = os.getenv("NEO4J_DATABASE", "neo4j")

    # Milvus配置
    milvus_host: str = os.getenv("MILVUS_HOST", "localhost")
    milvus_port: int = int(os.getenv("MILVUS_PORT", "19530"))
    milvus_collection_name: str = "cooking_knowledge"
    milvus_dimension: int = 512  # BGE-small-zh-v1.5的向量维度

    # 模型配置
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    llm_model: str = os.getenv("LLM_MODEL", "deepseek-chat")

    # 检索配置（LightRAG Round-robin策略）
    top_k: int = 5

    # 生成配置
    temperature: float = 0.1
    max_tokens: int = 2048

    # 图数据处理配置
    chunk_size: int = 500
    chunk_overlap: int = 50
    max_graph_depth: int = 2

    # Cross-Encoder 重排序配置
    enable_reranking: bool = True
    rerank_top_n: int = 20
    rerank_model: str = "BAAI/bge-reranker-base"
    rerank_device: str = "cpu"
    rerank_batch_size: int = 8

    # 忠实度验证配置
    enable_faithfulness_check: bool = True
    faithfulness_threshold: float = 0.7
    faithfulness_max_retries: int = 2
    # 性能相关：单次验证的最大声明数量上限（超出则均匀采样），
    # 以及声明核查的并发线程数，避免逐条串行调用 LLM 造成高延迟
    faithfulness_max_claims: int = 15
    faithfulness_max_workers: int = 8
    # 仅在判定为 FAIL 时才重试；WARN 直接接受，显著降低平均延迟
    faithfulness_retry_only_on_fail: bool = True

    # Small-to-Big 语义分块配置
    use_semantic_chunking: bool = True
    sentences_per_chunk: int = 3
    chunk_overlap_sentences: int = 1

    # 查询分解配置
    enable_query_decomposition: bool = True

    # 对话记忆配置
    enable_conversation_memory: bool = True
    max_conversation_turns: int = 10

    # 可观测性配置
    enable_tracing: bool = True
    trace_log_dir: str = "logs/traces"

    def __post_init__(self):
        pass

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'GraphRAGConfig':
        return cls(**config_dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'neo4j_uri': self.neo4j_uri,
            'neo4j_user': self.neo4j_user,
            'neo4j_password': self.neo4j_password,
            'neo4j_database': self.neo4j_database,
            'milvus_host': self.milvus_host,
            'milvus_port': self.milvus_port,
            'milvus_collection_name': self.milvus_collection_name,
            'milvus_dimension': self.milvus_dimension,
            'embedding_model': self.embedding_model,
            'llm_model': self.llm_model,
            'top_k': self.top_k,
            'temperature': self.temperature,
            'max_tokens': self.max_tokens,
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
            'max_graph_depth': self.max_graph_depth,
            'enable_reranking': self.enable_reranking,
            'rerank_top_n': self.rerank_top_n,
            'rerank_model': self.rerank_model,
            'rerank_device': self.rerank_device,
            'rerank_batch_size': self.rerank_batch_size,
            'enable_faithfulness_check': self.enable_faithfulness_check,
            'faithfulness_threshold': self.faithfulness_threshold,
            'faithfulness_max_retries': self.faithfulness_max_retries,
            'faithfulness_max_claims': self.faithfulness_max_claims,
            'faithfulness_max_workers': self.faithfulness_max_workers,
            'faithfulness_retry_only_on_fail': self.faithfulness_retry_only_on_fail,
            'use_semantic_chunking': self.use_semantic_chunking,
            'sentences_per_chunk': self.sentences_per_chunk,
            'chunk_overlap_sentences': self.chunk_overlap_sentences,
            'enable_query_decomposition': self.enable_query_decomposition,
            'enable_conversation_memory': self.enable_conversation_memory,
            'max_conversation_turns': self.max_conversation_turns,
            'enable_tracing': self.enable_tracing,
            'trace_log_dir': self.trace_log_dir,
        }

# 默认配置实例
DEFAULT_CONFIG = GraphRAGConfig()
