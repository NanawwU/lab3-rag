"""
不依赖 LLM 的 GraphRAG 图谱构建器
====================================
用规则/关键词从知识库自动提取三元组 + networkx 做社区检测
社区摘要用规则生成（取社区内高频实体和关系的描述性文本）
"""
import re
import json
import os
from pathlib import Path
from collections import Counter

BASE = Path(__file__).parent
KB = BASE / "data" / "knowledge_base.txt"
GRAPH_DIR = BASE / "graph"
GRAPH_DIR.mkdir(exist_ok=True)
GRAPH_JSON = GRAPH_DIR / "graph.json"

# === 关键词模式（主谓宾三元组抽取）===
TRIPLE_PATTERNS = [
    # "X 支持 Y"
    r'([\w\u4e00-\u9fff\-\+]+?)\s*(?:支持|具备|包含|包括|提供|拥有)\s*([\w\u4e00-\u9fff\-\+]+)',
    # "X 用于 Y"
    r'([\w\u4e00-\u9fff\-\+]+?)\s*(?:用于|适用|适用于|可用于|主要用于)\s*([\w\u4e00-\u9fff\-\+]+)',
    # "X 是 Y" 或 "X 是一种 Y"
    r'([\w\u4e00-\u9fff\-\+]+?)\s*(?:是|属于|全称是|简称是|被称为|又称)\s*(?:一种|一个)?\s*([\w\u4e00-\u9fff\-\+]+)',
    # "X 有 Y"
    r'([\w\u4e00-\u9fff\-\+]+?)\s*(?:有|包含|内置|集成)\s*([\w\u4e00-\u9fff\-\+]+)',
    # "X 通过/采用 Y"
    r'([\w\u4e00-\u9fff\-\+]+?)\s*(?:通过|采用|使用|利用|依赖)\s*([\w\u4e00-\u9fff\-\+]+)',
    # "X 对比 Y"
    r'([\w\u4e00-\u9fff\-\+]+?)\s*(?:相比|对比|不同于|与.*?不同)\s*([\w\u4e00-\u9fff\-\+]+)',
    # "X 优势/优点是 Y"
    r'([\w\u4e00-\u9fff\-\+]+?)\s*(?:优势是|优点是|特点是|特性是|能力是)\s*([\w\u4e00-\u9fff\-\+]+)',
    # "X 由 Y 推出/提出"
    r'([\w\u4e00-\u9fff\-\+]+?)\s*(?:由|是由)\s*([\w\u4e00-\u9fff\-\+]+)\s*(?:推出|提出|发布|开发|设计)',
    # "X 替代方案是 Y"
    r'([\w\u4e00-\u9fff\-\+]+?)\s*(?:替代方案|备选方案)是\s*([\w\u4e00-\u9fff\-\+]+)',
]

# 常见技术术语（从知识库硬编码）——提升实体抽取质量
KNOWN_TERMS = [
    "nRF52840", "nRF52832", "ESP32-C6", "ESP32-S3", "STM32WB55",
    "CryptoCell-310", "FIDO2", "NFC", "BLE", "USB", "Thread", "Zigbee",
    "AES-128", "AES-128-GCM", "ECDSA", "SHA-256", "HMAC",
    "RAG", "LoRA", "ChromaDB", "FAISS", "Milvus", "Pinecone",
    "HNSW", "IVF", "PQ", "BM25", "RRF",
    "all-MiniLM-L6-v2", "bge-m3", "nomic-embed-text", "text-embedding-3-small",
    "llama.cpp", "llama-server", "GGUF", "GGML", "ONNX",
    "nRF Connect SDK", "Zephyr RTOS", "Android", "iOS",
    "NetworkX", "matplotlib", "pyvis",
    "CR2032", "Mifare Classic", "ISO14443A", "ISO14443A", "FeliCa",
    "Arm Cortex-M4F", "Cortex-M4F", "Cortex-M4",
]

def extract_triples_from_text(text, source="unknown"):
    """从文本中自动提取三元组"""
    triples = []
    seen = set()

    for pattern in TRIPLE_PATTERNS:
        for m in re.finditer(pattern, text):
            s, o = m.group(1).strip(), m.group(2).strip()
            # 过滤太短/太长的实体
            if len(s) < 2 or len(o) < 2 or len(s) > 40 or len(o) > 40:
                continue
            # 过滤纯数字/标点
            if not re.search(r'[\u4e00-\u9fff\w]', s) or not re.search(r'[\u4e00-\u9fff\w]', o):
                continue
            # 去掉尾部标点
            s = re.sub(r'[，。、！？：；""''（）()\[\]【】《》\s]+$', '', s)
            o = re.sub(r'[，。、！？：；""''（）()\[\]【】《》\s]+$', '', o)
            if len(s) < 2 or len(o) < 2:
                continue

            # 根据 pattern 判断关系
            if '支持' in pattern or '具备' in pattern:
                r = "支持"
            elif '用于' in pattern or '适用' in pattern:
                r = "用于"
            elif '全称' in pattern or '简称' in pattern or '又称' in pattern:
                r = "全称是"
            elif '是' in pattern or '属于' in pattern:
                r = "属于"
            elif '有' in pattern or '内置' in pattern or '集成' in pattern:
                r = "包含"
            elif '通过' in pattern or '采用' in pattern or '使用' in pattern:
                r = "采用"
            elif '相比' in pattern or '对比' in pattern or '不同于' in pattern:
                r = "对比"
            elif '优势' in pattern or '优点' in pattern or '特点' in pattern:
                r = "优势是"
            elif '推出' in pattern or '提出' in pattern or '发布' in pattern:
                r = "由...推出"
            elif '替代方案' in pattern:
                r = "替代方案是"
            else:
                r = "相关"

            key = (s, r, o)
            if key not in seen:
                seen.add(key)
                triples.append({"s": s, "r": r, "o": o, "source": source})

    # 额外：已知术语出现在同一句子中也抽三元组
    lines = text.split('\n')
    for line in lines:
        line_lower = line.lower()
        line_terms = [t for t in KNOWN_TERMS if t.lower() in line_lower]
        if len(line_terms) >= 2:
            # 取前两个术语，中间动词当关系
            for i in range(len(line_terms) - 1):
                for j in range(i+1, min(i+3, len(line_terms))):
                    s, o = line_terms[i], line_terms[j]
                    # 简单关系推断
                    r = "关联"
                    if '支持' in line:
                        r = "支持"
                    elif '使用' in line_lower or '使用' in line:
                        r = "使用"
                    elif '包含' in line:
                        r = "包含"
                    elif '通过' in line:
                        r = "通过"
                    elif '对比' in line or '相比' in line:
                        r = "对比"
                    elif '用于' in line:
                        r = "用于"

                    key = (s, r, o)
                    if key not in seen:
                        seen.add(key)
                        triples.append({"s": s, "r": r, "o": o, "source": source})

    return triples


def split_sections(text):
    """按数字编号 1. 2. ... 切分"""
    text = re.sub(r'^=== .+? ===\n', '', text, flags=re.MULTILINE)
    sections = []
    nums = list(re.finditer(r'^(\d+)\.\s', text, re.MULTILINE))
    for i, m in enumerate(nums):
        start = m.end()
        end = nums[i+1].start() if i + 1 < len(nums) else len(text)
        content = text[start:end].strip()
        if content:
            lines = content.split('\n')
            title = lines[0][:40] if lines else f"第{m.group(1)}节"
            sections.append({"num": m.group(1), "title": title, "content": content})
    return sections


def build_graph(force=False):
    """规则版 GraphRAG 构建"""
    import networkx as nx

    print("=== 规则版 GraphRAG 构建 ===")
    kb = KB.read_text(encoding="utf-8")
    sections = split_sections(kb)
    print(f"知识库 {len(sections)} 节")

    # 1. 逐节抽取三元组
    all_triples = []
    for sec in sections:
        triples = extract_triples_from_text(sec["content"], source=f"section#{sec['num']}")
        all_triples.extend(triples)
        print(f"  节{sec['num']}: {sec['title'][:25]} → {len(triples)} 条")

    # 去重
    seen = set()
    unique = []
    for t in all_triples:
        key = (t["s"], t["r"], t["o"])
        if key not in seen:
            seen.add(key)
            unique.append(t)
    all_triples = unique
    print(f"\n三元组去重后: {len(all_triples)} 条")

    # 2. 建图
    G = nx.Graph()
    for t in all_triples:
        G.add_edge(t["s"], t["o"])
    entities = sorted(G.nodes())
    print(f"实体: {len(entities)} 个")

    # 3. 社区检测
    print("\n社区检测 greedy modularity...")
    try:
        communities_raw = list(nx.community.greedy_modularity_communities(G))
    except Exception as e:
        print(f"  ⚠️ 失败: {e}, 每节点单独成社区")
        communities_raw = [{n} for n in entities]
    print(f"检测到 {len(communities_raw)} 个社区")

    # 4. 社区摘要（规则版）
    communities = []
    for i, comm in enumerate(communities_raw):
        comm_entities = sorted(comm)
        comm_triples = [t for t in all_triples if t["s"] in comm or t["o"] in comm]

        # 生成规则版摘要
        # 1. 最常见的关系
        relations = Counter(t["r"] for t in comm_triples).most_common(3)
        # 2. 每个实体出现次数
        ent_counts = Counter()
        for t in comm_triples:
            if t["s"] in comm:
                ent_counts[t["s"]] += 1
            if t["o"] in comm:
                ent_counts[t["o"]] += 1
        top_ents = [e for e, _ in ent_counts.most_common(5)]

        summary_parts = []
        if top_ents:
            summary_parts.append(f"主题涉及 {', '.join(top_ents[:5])} 等技术")
        if relations:
            summary_parts.append(f"主要关系: {', '.join(f'{r}({c})' for r,c in relations)}")
        # 加几个具体三元组
        sample = comm_triples[:3]
        if sample:
            samples = "; ".join(f"{t['s']}[{t['r']}]{t['o']}" for t in sample)
            summary_parts.append(f"示例: {samples}")

        summary = "。".join(summary_parts) + "。"

        communities.append({
            "id": i,
            "entities": comm_entities,
            "n_triples": len(comm_triples),
            "summary": summary,
        })

    # 5. 持久化
    graph_data = {
        "entities": entities,
        "triples": all_triples,
        "communities": communities,
    }
    GRAPH_JSON.write_text(json.dumps(graph_data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n✅ 图谱已保存到 {GRAPH_JSON}")
    print(f"   实体 {len(entities)} 个")
    print(f"   三元组 {len(all_triples)} 条")
    print(f"   社区 {len(communities)} 个")

    # 抽查
    print("\n=== 抽查三元组 ===")
    for t in all_triples[:15]:
        print(f"  ✅ {t['s']} —[{t['r']}]→ {t['o']} ({t['source']})")

    return graph_data


if __name__ == "__main__":
    build_graph()
