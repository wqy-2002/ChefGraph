# ChefGraph

Neo4j 图数据库 + Milvus 向量库双引擎 RAG，面向中式菜谱垂直领域的智能烹饪问答系统。覆盖 300+ 道菜谱知识图谱，支持混合检索、图推理、忠实度验证与多轮对话。

## 核心能力

- **三路混合检索**：Milvus 向量 + BM25 关键词 + Neo4j 图遍历，RRF 融合
- **智能路由**：按查询复杂度自动选混合检索 / 图 RAG / 查询分解
- **Cross-Encoder 重排序**：BGE-Reranker 精排候选文档
- **Small-to-Big 分块**：小粒度召回，父文档补全上下文
- **查询分解**：复合问题拆分子查询，并行检索后聚合
- **忠实度验证**：回答拆声明，与源文档交叉校验，降幻觉
- **多轮对话**：指代消解 + 上下文压缩
- **全链路 Trace**：结构化日志 + Streamlit Dashboard
- **菜谱抽取 Agent**：Kimi 解析 Markdown 菜谱，导出 Neo4j 图谱数据

## 架构

```text
Markdown 菜谱 → Kimi Agent → Neo4j 图谱
                              ↓
                    文档分块 → Milvus + BM25 + 图索引
                              ↓
用户提问 → 路由 / 分解 → 混合检索 → RRF → 重排序
                              ↓
                    DeepSeek 生成 → 忠实度验证 → 返回答案
```

## 快速开始

### 环境要求

- Python 3.10+
- Neo4j、Milvus（本地或远程）
- DeepSeek API Key（问答）；Kimi API Key（图谱构建，可选）

### 安装

```bash
pip install -r requirements.txt
```

### 配置

创建 `.env`，填入必要变量：

```env
DEEPSEEK_API_KEY=your_key
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
MILVUS_HOST=localhost
MILVUS_PORT=19530
```

### 启动

```bash
# Web 问答（http://localhost:8000）
python web_app.py

# 命令行交互
python main.py

# 可观测性看板
streamlit run dashboard.py
```

## 主要模块

| 文件 | 说明 |
| --- | --- |
| `main.py` | RAG 主流程：初始化、建库、交互问答 |
| `web_app.py` | FastAPI Web 服务 |
| `config.py` | Neo4j / Milvus / 模型 / 重排序等配置 |
| `hybrid_retrieval.py` | 向量 + BM25 + RRF 混合检索 |
| `graph_rag_retrieval.py` | 图多跳遍历、子图推理 |
| `intelligent_query_router.py` | 查询分析与策略路由 |
| `query_decomposer.py` | 复合查询分解与并行检索 |
| `reranker.py` | Cross-Encoder 重排序 |
| `generation_integration.py` | LLM 生成与引文标注 |
| `semantic_chunker.py` | Small-to-Big 语义分块 |
| `observability.py` | Trace 记录与质量监控 |
| `conversation_memory.py` | 多轮对话记忆 |
| `recipe_ai_agent.py` | Kimi 菜谱解析 Agent |
| `run_ai_agent.py` | Agent 批量运行入口 |
| `dashboard.py` | Streamlit 可视化看板 |

## API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/health` | 健康检查 |
| `POST` | `/api/ask` | 提交问题，返回答案与检索详情 |
| `GET` | `/api/stats` | 系统统计 |
| `POST` | `/api/clear` | 清空对话记忆 |
| `GET` | `/api/traces` | 最近查询 Trace |

```bash
curl -X POST http://localhost:8000/api/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"宫保鸡丁怎么做？\"}"
```

## 知识图谱构建

从 Markdown 菜谱批量生成 Neo4j 数据：

```bash
# 配置 config.json 中的 Kimi API Key
python run_ai_agent.py /path/to/recipes

# 批处理管理
python batch_manager.py status
python batch_manager.py merge
```

详见 [AI_AGENT_README.md](./AI_AGENT_README.md)。

## 更多文档

- [AI_AGENT_README.md](./AI_AGENT_README.md) — 菜谱抽取 Agent 详细说明
- [recipe_ontology_design.md](./recipe_ontology_design.md) — 烹饪本体设计

## 安全提示

- 勿将真实 API Key 提交到仓库
- 密钥放 `.env` 或环境变量
- `logs/`、`ai_output/` 等运行产物已在 `.gitignore` 中排除
