# Lab3 RAG Agent · 实验三

**AIOT 智能体系系统设计** 课程实验三：用 Trae IDE + llama.cpp + ChromaDB 构建本地 RAG 问答系统，并延伸对比三种知识增强方案。

作者：范可（24S039060，24 工业设计）· 指导教师：曾国坤

---

## 📁 项目结构

```
lab3-rag/              # 基础实验：向量 RAG
├── main.py              # build / query / chat 三子命令
├── prompts/
│   └── rag_prompt.txt   # v2 严格防幻觉模板
├── data/
│   └── knowledge_base.txt   # 11 节 / 12KB 知识库
├── chroma_db/           # ⭐ 已预构建的向量库（16 条），clone 完直接用
└── requirements.txt

lab3-rag-ext/          # 延伸实验：三方案对比
├── main_ext.py          # wiki / graph-build / graph / graph-global / compare
├── build_graph_llm.py   # 方案 A：LLM Wiki 知识抽取
├── build_graph_rules.py # 方案 B：GraphRAG 三元组规则抽取
├── prompts/             # 6 个专用提示模板
├── data/                # 测试题 + 知识库（同基础实验）
└── results/             # 三方案对比结果
```

---

## 🚀 快速开始

### 0. 启动 llama-server

```bash
# 需要先下载 Qwen3.5-2B-Q4_K_M.gguf（约 1.2GB）
# ModelScope: https://modelscope.cn/models/qwen/Qwen3.5-2B

llama-server -m /path/to/Qwen3.5-2B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  -c 16384 --jinja --reasoning off

# 验证
curl http://127.0.0.1:8080/health  # → {"status":"ok"}
```

### 1. 基础实验

```bash
cd lab3-rag
pip install -r requirements.txt

# 向量库已随仓库提供，跳过 build 直接 query
python3 main.py query "GraphRAG 离线步骤是什么？"
python3 main.py query "量子纠缠是什么？"  # → 应该拒答

# 如果修改了知识库，重新 build
python3 main.py build
```

### 2. 延伸实验

```bash
cd lab3-rag-ext
pip install -r requirements.txt

# 方案 A：LLM Wiki
python3 main_ext.py wiki "GraphRAG 做了什么？"

# 方案 B：GraphRAG（首次需 build 图谱，约 5-20min）
python3 main_ext.py graph-build --force
python3 main_ext.py graph "llama.cpp 常用启动参数"        # 局部
python3 main_ext.py graph-global "知识库覆盖哪些主题？"   # 全局

# 一键对比题集（三方案跑同一组题）
python3 main_ext.py compare
```

---

## 🧪 测试用例（基础实验）

| # | 问题 | 类型 | v2 模板预期 |
|---|------|------|------------|
| Q1 | llama.cpp 常用启动参数 | local | 诚实拒答（检索片段未列具体参数） |
| Q2 | 2B vs 0.8B 差异 | local | 回答 ≥ 3 点 |
| Q3 | 知识库覆盖哪些主题 | global | 诚实拒答（TOP_K=3 不足） |
| Q4 | GraphRAG 离线步骤 | global | 回答 5-6 步 |
| Q5 | 量子纠缠是什么 | oob | 拒答 |

---

## 🏗️ RAG 六步流水线

```
知识库 TXT → 分块(512+50) → all-MiniLM-L6-v2 嵌入(384维)
  → ChromaDB 索引 → 用户问题嵌入 → 余弦相似度 top-K=3
  → 拼接 v2 提示模板 → llama-server → 回答
```

---

## 🔧 防幻觉设计（v2 模板核心规则）

1. **严格禁止**上下文外知识（包括预训练知识）
2. 检索不足时直接输出：`抱歉，知识库中未找到该问题的相关答案`
3. 末尾标注来源，可追溯

---

## 📊 三方案对比（延伸实验实测）

| 方案 | 平均耗时 | local | global | OOB 拒答 | 特点 |
|------|---------|-------|--------|---------|------|
| A · LLM Wiki | ~115s | ✅ | ✅ 最准 | ✅ | 全局最强，最慢 |
| B · GraphRAG | ~75s | ⚠️ | ⚠️ | ✅ 最快 | 图谱抽取质量敏感 |
| C · 向量 RAG | ~48s | ✅ | ⚠️ | ✅ | 最快，global 天然短板 |

---

## 🧩 依赖

| 组件 | 版本 | 说明 |
|------|------|------|
| llama-server | latest | GGUF 推理后端，OpenAI 兼容 API |
| ChromaDB | 0.5.x | 向量数据库，内置 all-MiniLM-L6-v2 |
| Python | 3.11+ | 运行实验代码 |

---

## 📝 License

MIT
