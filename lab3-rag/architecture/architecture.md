# Lab3 向量 RAG 系统架构图

```mermaid
flowchart TB
    subgraph 索引阶段["📚 索引阶段（离线，仅需跑一次 build）"]
        A[knowledge_base.txt<br/>18节 / 7.6KB / 16处来源标注] --> B[load_documents<br/>读取纯文本]
        B --> C[split_text<br/>chunk_size=500字符<br/>chunk_overlap=80字符]
        C --> D[ChromaDB<br/>内置 all-MiniLM-L6-v2 ONNX 嵌入模型]
        D --> E[chroma_db/<br/>21个向量块<br/>持久化存储]
    end

    subgraph 查询阶段["🔍 查询阶段（每次 query 实时执行）"]
        Q[用户提问<br/>query] --> QE[问题向量化<br/>同嵌入模型]
        QE --> S[余弦相似度检索<br/>top_k=3]
        E -- "21个候选块" --> S
        S --> P[提示模板组装<br/>rag_prompt.txt v4<br/>含拒答逻辑]
        P --> LLM[llama-server<br/>Qwen3.5-0.8B-Q4_K_M<br/>localhost:8080]
        LLM --> R[回答 + 来源标注]
        S -- "距离超阈值" --> J[直接拒答<br/>「知识库中未找到相关答案」]
    end

    style 索引阶段 fill:#E8F4FD,stroke:#2b6cb0,stroke-width:2px
    style 查询阶段 fill:#FFF9C4,stroke:#f0a500,stroke-width:2px
    style J fill:#FFCDD2,stroke:#c62828,stroke-width:2px
    style R fill:#C8E6C9,stroke:#2e7d32,stroke-width:2px
```

## 数据流详解

| 步骤 | 代码函数 | 输入 → 输出 |
|------|---------|------------|
| 文档加载 | `load_documents()` | TXT → 纯文本 |
| 文本分块 | `split_text()` | 全文 → 21 个块（~371 字符/块） |
| 嵌入向量化 | ChromaDB 内置 | 每个块 → 384 维向量 |
| 向量库入库 | `build_vector_db()` | 向量 + 原文 + 元数据 → SQLite + HNSW 索引 |
| 语义检索 | `retrieve()` | 问题 → 余弦距离排序 → top-3 |
| 提示词组装 | `render_prompt()` | top-3 上下文 + 问题 → rag_prompt.txt 模板 |
| 生成 | `generate()` | 完整提示 → llama-server → 回答 |

## 关键参数

| 参数 | 值 | 作用 |
|------|---|------|
| CHUNK_SIZE | 500 | 分块大小（字符） |
| CHUNK_OVERLAP | 80 | 块间重叠 |
| TOP_K | 3 | 检索块数 |
| TEMPERATURE | 0.3 | 生成温度（越低越忠实） |
| MAX_TOKENS | 512 | 单次生成上限 |

## 已知限制（可写进报告）

| 问题 | 原因 | 影响 | 解决方向 |
|------|------|------|---------|
| 中文检索精度一般 | all-MiniLM-L6-v2 英文为主嵌入模型 | "安全特性"问题召回到非安全块 | 换 bge-m3 中文嵌入 |
| 拒答距离阈值敏感 | Chroma 内置模型距离分布不稳定 | 边界问题可能误判 | 调优阈值 + 多轮验证 |
