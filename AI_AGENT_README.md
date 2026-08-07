# 基于 Graph RAG 的智能烹饪问答助手

这是一个面向菜谱垂直领域的智能问答系统。项目将大模型、知识图谱、向量检索、BM25 稀疏检索和自动化菜谱抽取 Agent 结合起来，用于解决传统单路向量 RAG 在菜谱问答中容易出现的召回不完整、关系推理弱、多意图问题处理差和答案幻觉等问题。

系统分为两条核心链路：

- **知识构建链路**：通过 Kimi 菜谱解析 Agent 自动读取 Markdown 菜谱，抽取菜谱名称、食材、用量、步骤、工具、时间、分类等结构化信息，并导出 Neo4j 可导入的知识图谱数据。
- **智能问答链路**：基于 Neo4j 图谱检索、Milvus 向量检索、BM25 关键词检索、智能查询路由、Cross-Encoder 重排序、忠实度验证和对话记忆，为用户提供可追溯的烹饪问答。

## 项目能力

- **自动菜谱信息抽取**：从 Markdown 菜谱中自动解析菜谱基础信息、食材、用量、烹饪步骤、工具、方法和标签。
- **知识图谱构建**：将菜谱、食材、步骤、分类、难度等实体和关系转换为 Neo4j 图谱数据。
- **三路混合检索**：融合 Milvus 稠密向量检索、BM25 稀疏关键词检索和 Neo4j 图谱多跳检索。
- **智能查询路由**：根据查询复杂度、关系密集度和意图类型，自动选择传统混合检索、图 RAG 检索、组合检索或查询分解策略。
- **查询分解与并行检索**：对多意图复合问题进行拆分，并发检索多个子问题后再聚合结果。
- **Cross-Encoder 重排序**：使用 BGE-Reranker 对候选文档进行精排，提升最终上下文质量。
- **答案忠实度验证**：将回答拆解为原子声明，与召回文档逐条校验，降低大模型幻觉风险。
- **多轮对话记忆**：支持指代消解和上下文压缩，例如“刚才那个菜怎么做”“再推荐一个类似的”。
- **可观测性追踪**：记录路由、检索、生成等阶段耗时和质量信号，便于定位性能瓶颈。
- **Web 可视化交互**：提供 FastAPI 后端接口和静态前端页面，也支持 Streamlit Dashboard 查看运行状态。

## 技术栈

- **后端服务**：Python、FastAPI、Uvicorn、Pydantic
- **RAG 框架与数据结构**：LangChain Core、LangChain HuggingFace、LangChain Community
- **大模型调用**：DeepSeek Chat（OpenAI 兼容接口）、Kimi API（OpenAI 兼容接口）
- **向量检索**：Milvus、pymilvus、BGE-small-zh-v1.5、HuggingFace Embeddings
- **稀疏检索**：rank-bm25、jieba 中文分词
- **图数据库**：Neo4j、Cypher、多跳图遍历
- **重排序**：BGE-Reranker、Transformers、PyTorch
- **数据处理与分析**：NumPy、Pandas、scikit-learn、SciPy
- **可视化与观测**：Streamlit、自研 Trace 日志
- **并发与性能优化**：ThreadPoolExecutor、批量推理、声明采样、模型延迟加载、图结构缓存

## 系统架构

```text
Markdown 菜谱
    │
    ▼
Kimi 菜谱解析 Agent
    │  抽取菜谱、食材、步骤、工具、分类、难度等结构化信息
    ▼
Neo4j 图谱数据 / CSV / Cypher
    │
    ├──────────────► Neo4j 图数据库
    │
    ▼
GraphDataPreparation
    │  图数据读取、文档构建、Small-to-Big 语义分块
    ▼
Milvus 向量索引 + BM25 索引 + 图结构索引
    │
    ▼
IntelligentQueryRouter
    │  查询分析、智能路由、查询分解
    ▼
Hybrid Retrieval / Graph RAG Retrieval
    │
    ▼
RRF 融合 + Cross-Encoder 重排序
    │
    ▼
DeepSeek Chat 生成回答
    │
    ▼
忠实度验证 + Trace 记录 + Web 返回
```

## 核心模块

| 模块 | 说明 |
| --- | --- |
| `web_app.py` | FastAPI Web 服务入口，提供问答、健康检查、统计、Trace 查询等接口。 |
| `main.py` | RAG 系统主流程，负责初始化、知识库构建、智能问答和 API 封装。 |
| `config.py` | 系统配置，包括 Neo4j、Milvus、模型、重排序、忠实度验证和追踪配置。 |
| `rag_modules/graph_data_preparation.py` | 从 Neo4j 加载图数据，构建 LangChain `Document`，并执行文档分块。 |
| `rag_modules/milvus_index_construction.py` | 构建和加载 Milvus 向量索引。 |
| `rag_modules/hybrid_retrieval.py` | 实现向量检索、BM25 检索、RRF 融合和重排序前的候选召回。 |
| `rag_modules/graph_rag_retrieval.py` | 实现图结构索引、多跳遍历、子图抽取和关系推理检索。 |
| `rag_modules/intelligent_query_router.py` | 分析查询复杂度与关系强度，自动选择检索策略。 |
| `rag_modules/query_decomposer.py` | 将复合查询拆解为多个原子子查询，并发检索后聚合。 |
| `rag_modules/reranker.py` | 使用 Cross-Encoder 对候选文档进行精排。 |
| `rag_modules/generation_integration.py` | 调用 DeepSeek Chat 生成回答，支持流式输出和忠实度验证。 |
| `rag_modules/faithfulness_verifier.py` | 将回答拆成声明并与源文档交叉验证，降低幻觉。 |
| `rag_modules/conversation_memory.py` | 维护多轮对话历史，支持指代消解和上下文压缩。 |
| `rag_modules/observability.py` | 记录 Trace、阶段耗时和质量信号。 |
| `dashboard.py` | Streamlit 可观测性看板。 |
| `agent/` | 自动菜谱信息抽取 Agent，用于从原始菜谱生成知识图谱数据。 |

## 自动提取菜谱信息的 Agent

`agent/` 目录提供了一个基于 Kimi 大模型的菜谱解析 Agent，主要用于把原始 Markdown 菜谱批量转换为结构化知识图谱数据。

### Agent 解决的问题

人工维护菜谱知识图谱成本高，且菜谱文本通常存在格式不统一、步骤描述自然语言化、用量缺失或单位不一致等问题。该 Agent 使用大模型做信息抽取，同时结合目录规则、预定义分类和批处理机制，降低人工标注成本，并提高图谱数据构建效率。

### Agent 核心能力

- **菜谱基础信息抽取**：菜谱名、难度、分类、菜系、准备时间、烹饪时间、份量等。
- **食材结构化抽取**：食材名称、用量、单位、食材类别、是否主料。
- **步骤解析**：烹饪步骤序号、步骤描述、烹饪方法、使用工具、时间估计。
- **目录智能分类**：针对 HowToCook 这类项目，自动扫描 `dishes/` 目录，并根据子目录推断分类。
- **批量处理**：支持对大规模菜谱目录进行批处理。
- **断点续传与批次合并**：中断后可基于进度文件继续处理，也可合并多个批次输出。
- **多格式导出**：支持 Neo4j 导入所需的节点 CSV、关系 CSV 和 Cypher 脚本。
- **用量标准化**：通过 `amount_normalizer.py` 对食材用量进行规范化处理。

### Agent 目录分类规则

```text
vegetable_dish  -> 素菜
meat_dish       -> 荤菜
aquatic         -> 水产
breakfast       -> 早餐
staple          -> 主食
soup            -> 汤类
dessert         -> 甜品
drink           -> 饮料
condiment       -> 调料
semi-finished   -> 半成品
```

### Agent 输出示例

```json
{
  "name": "红烧茄子",
  "difficulty": 4,
  "category": "素菜",
  "ingredients": [
    {
      "name": "青茄子",
      "amount": "",
      "unit": "",
      "category": "蔬菜",
      "is_main": true
    }
  ],
  "steps": [
    {
      "step_number": 1,
      "description": "茄子切块并裹粉。",
      "methods": ["切", "裹"],
      "tools": ["刀", "案板"]
    }
  ]
}
```

### Agent 使用方式

进入 `agent/` 目录后安装依赖：

```bash
pip install -r requirements.txt
```

配置 Kimi API Key，推荐使用环境变量：

```bash
set KIMI_API_KEY=your_api_key_here
```

也可以复制并修改 `agent/config.json`，但不要提交真实密钥：

```json
{
  "kimi": {
    "api_key": "YOUR_KIMI_API_KEY_HERE",
    "base_url": "https://api.moonshot.cn/v1"
  }
}
```

测试单条菜谱解析：

```bash
python run_ai_agent.py test
```

批量处理菜谱目录：

```bash
python run_ai_agent.py /path/to/HowToCook-master
```

查看或管理批处理进度：

```bash
python batch_manager.py status
python batch_manager.py merge
python batch_manager.py clean-progress
```

## RAG 问答流程

1. 用户通过 Web 页面或 API 提交问题。
2. 对话记忆模块先判断是否需要指代消解，例如“这个菜”“刚才那个”。
3. 智能路由器分析查询复杂度、关系密集度和多意图特征。
4. 简单事实类问题优先使用向量 + BM25 混合检索。
5. 需要关系推理的问题使用图 RAG 检索，例如“哪些菜既包含鸡蛋又适合早餐”。
6. 多意图问题会被拆解为多个子查询，并发召回后去重聚合。
7. 候选文档经过 RRF 融合和 Cross-Encoder 重排序。
8. DeepSeek Chat 基于检索上下文生成答案。
9. 忠实度验证模块对答案声明进行核查，必要时触发重试。
10. 系统记录完整 Trace，包括路由策略、阶段耗时、召回文档和回答质量。

## 延迟优化设计

- **并发验证**：忠实度声明核查使用 `ThreadPoolExecutor` 并发执行，避免逐条串行调用 LLM。
- **并行子查询检索**：复合问题拆解后并发检索多个子问题。
- **声明采样上限**：长回答只抽样验证有限数量声明，控制额外 LLM 调用成本。
- **仅失败重试**：忠实度结果为 `FAIL` 时才重试，`WARN` 场景直接接受，降低平均延迟。
- **流式输出**：交互模式支持边生成边输出，降低首字等待时间。
- **图结构缓存**：实体、关系和子图索引在初始化阶段构建，查询时复用缓存。
- **模型延迟加载**：Cross-Encoder 重排序模型按需加载，减少启动阻塞。
- **批量推理**：重排序阶段按 batch 执行模型推理，提高吞吐。

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

复制示例配置：

```bash
copy .env.example .env
```

编辑 `.env`，填入真实配置：

```env
DEEPSEEK_API_KEY=your_deepseek_api_key
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j
MILVUS_HOST=localhost
MILVUS_PORT=19530
```

### 3. 启动 Web 服务

```bash
python web_app.py
```

启动后访问：

```text
http://localhost:8000
```

### 4. 启动可观测性看板

```bash
streamlit run dashboard.py
```

## API 接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/api/health` | 健康检查，返回系统是否就绪。 |
| `POST` | `/api/ask` | 提交问题并返回答案、路由策略、召回文档、忠实度和耗时。 |
| `GET` | `/api/stats` | 查看系统统计信息。 |
| `POST` | `/api/clear` | 清空多轮对话记忆。 |
| `GET` | `/api/traces` | 查看最近的查询 Trace。 |

请求示例：

```bash
curl -X POST http://localhost:8000/api/ask ^
  -H "Content-Type: application/json" ^
  -d "{\"question\":\"有哪些适合早餐的鸡蛋菜谱？\"}"
```

## 项目结构

```text
.
├── README.md
├── requirements.txt
├── .env.example
├── config.py
├── main.py
├── web_app.py
├── dashboard.py
├── static/
│   └── index.html
├── rag_modules/
│   ├── graph_data_preparation.py
│   ├── milvus_index_construction.py
│   ├── hybrid_retrieval.py
│   ├── graph_rag_retrieval.py
│   ├── intelligent_query_router.py
│   ├── query_decomposer.py
│   ├── reranker.py
│   ├── generation_integration.py
│   ├── faithfulness_verifier.py
│   ├── conversation_memory.py
│   └── observability.py
└── agent/
    ├── recipe_ai_agent.py
    ├── run_ai_agent.py
    ├── batch_manager.py
    ├── amount_normalizer.py
    ├── config.json
    ├── requirements.txt
    └── AI_AGENT_README.md
```

## 安全说明

- 仓库只保留 `.env.example` 占位配置，不包含真实 API Key。
- 请将真实密钥放在本地 `.env` 或环境变量中。
- `logs/`、`volumes/`、`ai_output/`、本地数据库卷和运行产物已通过 `.gitignore` 排除。
- 如果曾经把真实密钥写入本地示例文件，建议立即在对应平台轮换密钥。

## 适用场景

- 垂直领域知识问答系统
- 菜谱知识图谱构建
- 多路检索融合 RAG 实验
- 图数据库 + 向量数据库联合检索
- 大模型信息抽取与结构化数据生成
- RAG 幻觉检测、忠实度验证和可观测性实践
