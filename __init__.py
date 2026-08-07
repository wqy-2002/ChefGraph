"""
RAG 系统检索可视化 Dashboard
使用 Streamlit 展示检索过程和性能指标
启动方式: streamlit run dashboard.py
"""

import json
import os
import glob
import streamlit as st
import pandas as pd
from datetime import datetime, timedelta


def load_traces(log_dir: str = "logs/traces", days: int = 7) -> list:
    """加载最近 N 天的 Trace 数据"""
    traces = []
    today = datetime.now()
    for i in range(days):
        date_str = (today - timedelta(days=i)).strftime("%Y%m%d")
        filepath = os.path.join(log_dir, f"trace_{date_str}.jsonl")
        if os.path.exists(filepath):
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        traces.append(json.loads(line))
    return traces


def main():
    st.set_page_config(page_title="RAG 检索可视化", layout="wide")
    st.title("烹饪 RAG 系统 - 全链路可观测 Dashboard")

    traces = load_traces()

    # 指标概览
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("总查询数", len(traces))
    with col2:
        avg_latency = (
            sum(t.get("total_latency_ms", 0) for t in traces) / len(traces)
            if traces else 0
        )
        st.metric("平均延迟", f"{avg_latency:.0f}ms")
    with col3:
        cache_hits = sum(1 for t in traces if t.get("cache_hit"))
        st.metric("缓存命中率", f"{cache_hits / max(len(traces), 1):.1%}")
    with col4:
        bad_answers = sum(
            1 for t in traces if t.get("answer_quality") == "bad"
        )
        st.metric("低质量回答", bad_answers)

    # 最近查询列表
    st.subheader("最近查询")
    if traces:
        df = pd.DataFrame([
            {
                "时间": datetime.fromtimestamp(t["timestamp"]).strftime("%H:%M:%S"),
                "查询": t["query"][:50],
                "策略": t.get("final_strategy", "-"),
                "延迟(ms)": f"{t.get('total_latency_ms', 0):.0f}",
                "缓存": "hit" if t.get("cache_hit") else "miss",
                "结果数": len(t.get("retrieval_docs", [])),
                "质量": t.get("answer_quality", "-"),
            }
            for t in reversed(traces[-20:])
        ])
        st.dataframe(df, use_container_width=True)

    # 单次查询详情
    st.subheader("查询详情回放")
    trace_ids = [t["trace_id"] for t in reversed(traces[-50:])]
    selected_id = st.selectbox("选择查询 Trace", trace_ids)

    if selected_id:
        selected = next(t for t in traces if t["trace_id"] == selected_id)
        st.markdown(f"**查询**: {selected['query']}")
        st.markdown(f"**策略**: {selected.get('final_strategy', '-')}")
        st.markdown(
            f"**总延迟**: {selected.get('total_latency_ms', 0):.0f}ms"
        )

        # 阶段耗时
        st.markdown("### 各阶段耗时")
        stage_data = []
        for stage in selected.get("stages", []):
            stage_data.append({
                "阶段": stage["stage_name"],
                "耗时(ms)": f"{stage['duration_ms']:.1f}",
                "输入": stage["input_summary"][:80],
                "输出": stage["output_summary"][:80],
            })
        if stage_data:
            st.dataframe(pd.DataFrame(stage_data), use_container_width=True)

        # 检索结果
        st.markdown("### 检索到的文档")
        for i, doc in enumerate(selected.get("retrieval_docs", [])[:5]):
            with st.expander(
                f"文档 {i + 1}: {doc.get('recipe_name', '未知')}"
            ):
                st.json(doc)


if __name__ == "__main__":
    main()
