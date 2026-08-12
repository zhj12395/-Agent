# 通信设备运维排障 Agent

基于 RAG + ReAct Agent 的通信设备智能排障系统。用户描述故障现象，Agent 自动检索设备手册、解析日志、校验参数、生成排障命令，端到端输出可执行的处置方案。

## 技术栈

| 模块 | 技术选型 |
|------|---------|
| LLM | Qwen2.5-14B-Instruct（vLLM 推理） |
| Embedding | BAAI/bge-large-zh-v1.5 |
| Agent 框架 | LangGraph（ReAct）+ LangChain |
| 向量库 | ChromaDB |
| 稀疏检索 | BM25（rank-bm25 + jieba 分词） |
| 后端 | FastAPI |
| 前端 | Streamlit |
| PDF 解析 | pypdf |

## 系统架构

```
用户故障描述
    │
    ▼
┌─────────────────────────────────┐
│         ReAct Agent             │
│  (LangGraph create_react_agent) │
│                                 │
│  决策循环：                      │
│  思考 → 行动 → 观察 → 思考      │
└──┬──────┬──────┬──────┬─────────┘
   │      │      │      │
   ▼      ▼      ▼      ▼
检索知识库  解析日志  校验参数  生成命令
   │
   ▼
┌─────────────────────────────────┐
│      Hybrid Retriever           │
│                                 │
│  BM25 (稀疏)  ──┐               │
│                 ├── RRF 融合     │
│  向量检索 (稠密) ──┘  k=60       │
│                                 │
│  元数据过滤（设备型号）           │
│  动态权重（命中实体 BM25↑）      │
│  父子块 + Context Expansion     │
└─────────────────────────────────┘
```

## 核心特性

### 1. 混合检索 + RRF 融合

- **双路召回**：BM25 稀疏检索 + BGE-Large-ZH 稠密向量检索，串行执行
- **RRF 融合**：Reciprocal Rank Fusion（k=60），合并两路排序
- **动态权重**：query 中识别出设备型号时，BM25 权重提升至 0.6（默认 0.3），精确匹配优先
- **元数据过滤**：从 query 中正则提取设备型号，Chroma `where` 精确过滤 + BM25 同步过滤，消除跨设备串扰
- **通用手册兼容**：特定型号查询同时包含品牌通用手册（如 ZXR10 命令手册）和完全通用手册

### 2. 父子块分块策略

- pypdf 元素级切分，标题栈维护层级结构
- 表格整体保留，故障案例按"现象-根因-方案"三元组切分
- 超过 450 字符的块做父子切分：子块用于 embedding 检索，父块完整内容在命中后提供给 LLM
- related_ids 关联块做 Context Expansion（Top2）

### 3. ReAct Agent

- Agent 自主决策工具调用顺序，非固定 pipeline
- 四个工具：
  - `search_knowledge_base`：知识库检索
  - `parse_log`：日志解析（正则提取设备型号/告警码/时间戳/症状）
  - `validate_params`：方案完整性校验打分
  - `generate_command`：根据设备型号生成华为 VRP / 中兴 ZXROS 命令
- 信息不足时主动追问（最多一次），检索结果差时换词重搜（最多 2 次）
- ConversationBufferWindowMemory（k=5）支持多轮追问
- 上下文自动截断，防止超过模型 max-model-len

### 4. 工程化

- FastAPI 后端 + Streamlit 前端，支持 CORS
- vLLM 部署 Qwen2.5-14B，OpenAI 兼容 API
- BGE Embedding 跑 CPU，避免与 vLLM 争抢显存
- 全量评测体系：检索层（Recall@3/Precision@3/MRR/NDCG）、生成层（Faithfulness/Answer Relevance/Context Utilization）、端到端（正确率/响应时间/满意度代理）

## 项目结构

```
troubleshoot_agent/
├── config.py          # 全局配置（路径/模型/分块/检索/Agent参数）
├── chunker.py         # PDF解析 + 语义分块 + 父子切分
├── indexer.py         # 建索引：Chroma向量库 + BM25稀疏索引
├── retriever.py       # 混合检索：BM25+向量+RRF+元数据过滤
├── tools.py           # Agent工具集（日志解析/参数校验/命令生成）
├── agent.py           # ReAct Agent（LangGraph）
├── api.py             # FastAPI后端
├── app.py             # Streamlit前端
├── eval.py            # 基础评测（12组场景）
├── eval_full.py       # 部分评测（30个用例，三层指标）
├── requirements.txt   # Python依赖
├── setup.sh           # AutoDL一键部署脚本
└── data/
    ├── manuals/       # PDF手册目录（需自行下载）
    ├── chroma/        # ChromaDB持久化索引
    └── bm25_index.pkl # BM25索引
```

## 快速开始

### 环境要求

- Python 3.10+
- GPU（推荐 24GB+ 显存，用于 Qwen2.5-14B vLLM 推理）
- 或使用 CPU（仅 Embedding，LLM 需另行部署）

### 安装

```bash
git clone https://github.com/zhj12395/-Agent.git
cd -Agent
pip install -r requirements.txt
```

### 准备手册

将通信设备 PDF 手册放入 `data/manuals/` 目录，文件名建议格式：
- `华为_Quidway_S3900_操作手册_ACL.pdf`
- `中兴_ZXR10_3900E_用户手册.pdf`

程序会从文件名自动提取设备型号用于元数据过滤。

### 建索引

```bash
# 设置Embedding模型路径（本地路径或HuggingFace模型名）
export EMBED_MODEL=BAAI/bge-large-zh-v1.5
python indexer.py
```

### 启动服务

```bash
# 1. 启动 vLLM（需GPU）
python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-14B-Instruct \
  --served-model-name Qwen2.5-14B \
  --dtype bfloat16 --max-model-len 4096 \
  --gpu-memory-utilization 0.95 --enforce-eager \
  --enable-auto-tool-choice --tool-call-parser hermes \
  --port 8000

# 2. 启动 FastAPI 后端
python api.py

# 3. 启动 Streamlit 前端
streamlit run app.py
```

访问 `http://localhost:8501` 使用 Web 界面。

### AutoDL 一键部署

```bash
bash setup.sh
```

## 评测结果

300个测试用例（普通 210+ 边界 60 + 超坏 30）：

| 指标 | 普通问题 | 边界问题 | 超坏问题 | 总体 |
|------|---------|---------|---------|------|
| Precision@3 | 0.921 | 0.278 | - | 0.700 |
| MRR | 0.976 | 0.500 | - | 0.783 |
| Faithfulness | 0.857 | 0.975 | 1.000 | 0.895 |
| Answer Relevance | 0.978 | 1.000 | 1.000 | 0.984 |
| Context Utilization | 0.881 | 0.808 | 0.383 | 0.817 |
| **端到端正确率** | **0.930** | **0.990** | **1.000** | **0.949** |
| 平均响应时间 | 11.1s | 12.5s | 1.9s | 10.5s |
| P95 响应时间 | 18.6s | 18.2s | 1.6s | 19.8s |

## 配置说明

主要配置项见 `config.py`，支持环境变量覆盖：

| 配置 | 默认值 | 说明 |
|------|--------|------|
| `EMBED_MODEL` | BAAI/bge-large-zh-v1.5 | Embedding 模型 |
| `EMBED_DEVICE` | cpu | Embedding 运行设备 |
| `LLM_BASE` | http://localhost:8000/v1 | vLLM API 地址 |
| `LLM_MODEL` | Qwen2.5-14B | LLM 模型名 |
| `TOP_K` | 3 | 最终返回块数 |
| `RETRIEVE_CANDIDATES` | 9 | 每路检索候选数 |
| `RRF_K` | 60 | RRF 融合参数 |
| `MAX_CHUNK_CHARS` | 450 | 子块最大字符数 |
| `MEMORY_K` | 5 | Agent 记忆窗口 |
| `MAX_ITERATIONS` | 6 | Agent 最大迭代次数 |

## License

MIT
