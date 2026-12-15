#!/usr/bin/env python3
"""
Lab3 RAG Agent - 检索增强生成问答系统
复用 Lab2 的 llama-server（OpenAI 兼容接口），
ChromaDB 向量库持久化到移动硬盘 /Volumes/T7/lab3-rag/chroma_db
"""

import os
import sys
import json
import argparse
from pathlib import Path

# ========== 存储路径配置 ==========
# 注意：ChromaDB 的 SQLite 需要 POSIX 文件锁，exFAT 移动硬盘不支持 → 向量库放本机
# 大文件（GGUF 模型、ONNX 嵌入模型）仍然放移动硬盘
# 基于脚本位置的绝对路径，cwd 无关
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_DB_PATH = os.path.join(BASE_DIR, "chroma_db")

# Chroma ONNX 嵌入模型缓存：优先用移动硬盘，沙箱没权限时回退到本机
_CHROMA_CACHE = "/Volumes/T7/chroma-cache"
try:
    os.makedirs(_CHROMA_CACHE, exist_ok=True)
    CHROMA_CACHE_PATH = _CHROMA_CACHE
except PermissionError:
    CHROMA_CACHE_PATH = os.path.join(BASE_DIR, "chroma-cache-local")
    os.makedirs(CHROMA_CACHE_PATH, exist_ok=True)
    print(f"[警告] 移动硬盘无权限，Chroma 缓存改用本机: {CHROMA_CACHE_PATH}")
DATA_DIR = os.path.join(BASE_DIR, "data")
PROMPT_FILE = os.path.join(BASE_DIR, "prompts", "rag_prompt.txt")

# 模型 + 服务配置
MODEL_NAME = "qwen3.5-2b"
LLM_BASE_URL = "http://localhost:8080/v1"
LLM_API_KEY = "not-needed"
LLM_TIMEOUT = 1800  # CPU 推理慢，放宽到 1800 秒

# RAG 参数
CHUNK_SIZE = 500
CHUNK_OVERLAP = 80
TOP_K = 3  # 参数对比实验：k=3 精准但可能漏召回，k=5 召回全但引入噪声
TEMPERATURE = 0.1
MAX_TOKENS = 1024

# ========== 设置 Chroma 缓存到移动硬盘 ==========
os.environ["HF_HOME"] = CHROMA_CACHE_PATH
os.environ["TRANSFORMERS_CACHE"] = CHROMA_CACHE_PATH

import chromadb
from chromadb.config import Settings
from chromadb.utils.embedding_functions.onnx_mini_lm_l6_v2 import ONNXMiniLM_L6_V2
# Monkey patch: 把 Chroma ONNX 嵌入模型下载路径指向移动硬盘
EXTERNAL_ONNX_DIR = os.path.join(CHROMA_CACHE_PATH, "onnx_models", "all-MiniLM-L6-v2")
ONNXMiniLM_L6_V2.DOWNLOAD_PATH = EXTERNAL_ONNX_DIR

from openai import OpenAI


# ============================================================
# 文档加载
# ============================================================
def load_documents(data_dir=DATA_DIR):
    """读取 data 目录下的所有 TXT 和 PDF 文件"""
    docs = []
    data_path = Path(data_dir)
    if not data_path.exists():
        print(f"[错误] 数据目录不存在: {data_dir}")
        return docs

    for f in sorted(data_path.iterdir()):
        if f.suffix.lower() == ".txt":
            text = f.read_text(encoding="utf-8")
            docs.append({"text": text, "source": f.name})
        elif f.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader
                reader = PdfReader(str(f))
                text = "\n".join(page.extract_text() or "" for page in reader.pages)
                docs.append({"text": text, "source": f.name})
            except Exception as e:
                print(f"[警告] PDF 解析失败 {f.name}: {e}")
    print(f"[文档] 共加载 {len(docs)} 个文件: {[d['source'] for d in docs]}")
    return docs


# ============================================================
# 文本分块（滑动窗口 + 段落边界切断）
# ============================================================
def split_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """滑动窗口分块，优先在段落边界切断以保持语义完整"""
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # 尝试回退到最近的换行（段落边界）
            boundary = text.rfind("\n", start + size // 2, end)
            if boundary > start:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap if end < len(text) else end
    return chunks


# ============================================================
# 向量化入库
# ============================================================
def get_chroma_client():
    """获取或创建 Chroma 持久化客户端"""
    os.makedirs(CHROMA_DB_PATH, exist_ok=True)
    os.makedirs(CHROMA_CACHE_PATH, exist_ok=True)
    client = chromadb.PersistentClient(
        path=CHROMA_DB_PATH,
        settings=Settings(anonymized_telemetry=False),
    )
    return client


def build_vector_db():
    """构建/重建向量库：加载文档 → 分块 → 向量化 → 入库"""
    docs = load_documents()
    if not docs:
        print("[错误] 没有可入库的文档")
        return

    all_chunks, all_metadatas = [], []
    for doc in docs:
        chunks = split_text(doc["text"])
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadatas.append({
                "source": doc["source"],
                "chunk_id": i,
            })

    ids = [f"{m['source']}#{m['chunk_id']}" for m in all_metadatas]

    client = get_chroma_client()
    # 删除旧 collection 重建
    try:
        client.delete_collection("rag_kb")
    except Exception:
        pass
    collection = client.create_collection("rag_kb")
    collection.add(ids=ids, documents=all_chunks, metadatas=all_metadatas)

    print(f"[入库] 共 {len(all_chunks)} 个文本块已写入向量库 → {CHROMA_DB_PATH}")


# ============================================================
# 语义检索
# ============================================================
def retrieve(query, top_k=TOP_K):
    """从向量库中检索与 query 最相似的 top_k 个片段"""
    client = get_chroma_client()
    collection = client.get_collection("rag_kb")

    results = collection.query(query_texts=[query], n_results=top_k)
    contexts = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    print(f"\n[检索] top-{top_k} 片段 (距离越小越相似):")
    for i, (ctx, meta, dist) in enumerate(zip(contexts, metadatas, distances)):
        src = meta["source"]
        chunk_id = meta["chunk_id"]
        print(f"  [{i+1}] 来源={src}#{chunk_id} 距离={dist:.4f}")
        print(f"      {ctx[:80]}...")
    print()

    return contexts, metadatas


# ============================================================
# 提示模板渲染
# ============================================================
def render_prompt(contexts, query, template_file=PROMPT_FILE):
    """加载提示模板，填充 context 和 query"""
    template = Path(template_file).read_text(encoding="utf-8")
    context_str = "\n\n---\n\n".join(contexts)
    return template.replace("{context}", context_str).replace("{query}", query)


# ============================================================
# 调用 llama-server 生成回答
# ============================================================
def generate(prompt):
    """通过 OpenAI 兼容接口调用 llama-server"""
    try:
        client = OpenAI(
            base_url=LLM_BASE_URL,
            api_key=LLM_API_KEY,
            timeout=LLM_TIMEOUT,
        )
        resp = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"[生成失败: {e}]"


# ============================================================
# 端到端问答
# ============================================================
def answer(query):
    """完整 RAG 链路：检索 → 组装提示 → 生成"""
    contexts, metadatas = retrieve(query)
    prompt = render_prompt(contexts, query)
    response = generate(prompt)
    return response, metadatas


# ============================================================
# 命令行入口
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="RAG Agent 实验")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("build", help="构建/重建向量库")

    qp = sub.add_parser("query", help="单次问答")
    qp.add_argument("text", help="你的问题")

    sub.add_parser("chat", help="交互式多轮问答")

    args = parser.parse_args()

    if args.command == "build":
        build_vector_db()
    elif args.command == "query":
        response, metadatas = answer(args.text)
        print("=" * 50)
        print("[回答]")
        print(response)
        print("=" * 50)
    elif args.command == "chat":
        print("=== RAG Agent 交互模式 (exit 退出) ===")
        while True:
            try:
                q = input("\n问题> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\n再见！")
                break
            if not q:
                continue
            if q.lower() in ("exit", "quit"):
                print("再见！")
                break
            response, metadatas = answer(q)
            print("[回答]")
            print(response)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
