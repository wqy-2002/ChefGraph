"""
全链路可观测性模块
提供结构化 Trace、性能监控和质量追踪能力
"""

import json
import time
import uuid
import logging
import os
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class StageResult:
    """单个阶段的执行结果"""

    stage_name: str           # 阶段名称: router / retrieval / reranking / generation
    duration_ms: float        # 耗时（毫秒）
    input_summary: str        # 输入摘要
    output_summary: str       # 输出摘要
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryTrace:
    """一次完整查询的结构化 Trace"""

    trace_id: str
    query: str
    timestamp: float
    stages: List[StageResult] = field(default_factory=list)
    total_latency_ms: float = 0.0
    cache_hit: bool = False
    final_strategy: str = ""
    retrieval_docs: List[Dict] = field(default_factory=list)
    answer_quality: str = "unknown"  # good / warn / bad


class ObservabilityManager:
    """可观测性管理器"""

    def __init__(self, log_dir: str = "logs/traces", enable_tracing: bool = True):
        """
        初始化管理器

        Args:
            log_dir: Trace 日志存储目录
            enable_tracing: 是否启用追踪
        """
        self.log_dir = log_dir
        self.enable_tracing = enable_tracing
        self.traces: List[QueryTrace] = []

        if enable_tracing:
            os.makedirs(log_dir, exist_ok=True)

    def start_trace(self, query: str, cache_hit: bool = False) -> str:
        """开始一次查询追踪，返回 trace_id"""
        if not self.enable_tracing:
            return ""

        trace_id = str(uuid.uuid4())[:8]
        trace = QueryTrace(
            trace_id=trace_id,
            query=query,
            timestamp=time.time(),
            cache_hit=cache_hit,
        )
        self.traces.append(trace)
        return trace_id

    def add_stage(
        self,
        trace_id: str,
        stage_name: str,
        duration_ms: float,
        input_summary: str = "",
        output_summary: str = "",
        metadata: Dict[str, Any] = None,
    ):
        """添加一个阶段记录"""
        if not self.enable_tracing or not trace_id:
            return

        for trace in self.traces:
            if trace.trace_id == trace_id:
                trace.stages.append(StageResult(
                    stage_name=stage_name,
                    duration_ms=duration_ms,
                    input_summary=input_summary,
                    output_summary=output_summary,
                    metadata=metadata or {},
                ))
                return

    def finish_trace(
        self,
        trace_id: str,
        total_latency_ms: float,
        strategy: str = "",
        retrieval_docs: List[Dict] = None,
        answer_quality: str = "unknown",
    ):
        """完成一次查询追踪"""
        if not self.enable_tracing or not trace_id:
            return

        for trace in self.traces:
            if trace.trace_id == trace_id:
                trace.total_latency_ms = total_latency_ms
                trace.final_strategy = strategy
                trace.retrieval_docs = (retrieval_docs or [])[:10]  # 最多存10个
                trace.answer_quality = answer_quality
                # 持久化到文件
                self._persist_trace(trace)
                return

    def _persist_trace(self, trace: QueryTrace):
        """持久化 Trace 到 JSONL 文件"""
        try:
            date_str = datetime.fromtimestamp(trace.timestamp).strftime("%Y%m%d")
            filepath = os.path.join(self.log_dir, f"trace_{date_str}.jsonl")
            with open(filepath, "a", encoding="utf-8") as f:
                f.write(json.dumps(asdict(trace), ensure_ascii=False) + "\n")
        except Exception as e:
            logger.error(f"持久化 Trace 失败: {e}")

    def get_recent_traces(self, limit: int = 50) -> List[Dict]:
        """获取最近的 Trace 记录"""
        return [asdict(t) for t in self.traces[-limit:]]

    @staticmethod
    def has_low_quality_signal(answer: str) -> bool:
        """检测回答中的低质量信号"""
        low_quality_patterns = [
            "抱歉", "没有找到", "无法回答", "不确定",
            "没有相关信息", "无法提供", "找不到",
        ]
        return any(p in answer for p in low_quality_patterns)

    def get_stats(self) -> Dict[str, Any]:
        """获取统计摘要"""
        if not self.traces:
            return {"total_queries": 0}

        latencies = [t.total_latency_ms for t in self.traces if t.total_latency_ms > 0]
        cache_hits = sum(1 for t in self.traces if t.cache_hit)
        strategies = {}
        for t in self.traces:
            s = t.final_strategy
            strategies[s] = strategies.get(s, 0) + 1

        return {
            "total_queries": len(self.traces),
            "avg_latency_ms": sum(latencies) / max(len(latencies), 1),
            "min_latency_ms": min(latencies) if latencies else 0,
            "max_latency_ms": max(latencies) if latencies else 0,
            "cache_hit_rate": cache_hits / max(len(self.traces), 1),
            "strategy_distribution": strategies,
        }
