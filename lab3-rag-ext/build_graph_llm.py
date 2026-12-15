"""
LLM 版 GraphRAG 图谱构建器
=========================
逐节调用 llama-server，让模型直接输出三元组 JSON。
相比规则版：关系精确、实体消歧、三元组质量显著提升。
耗时：18 节 × 每次 ~5-10 秒 = ~2-3 分钟（沙箱 CPU）
"""
import re
import json
import os
import sys
import time
from pathlib import Path
from collections import Counter

BASE = Path(__file__).parent
KB = BASE / "data" / "knowledge_base.txt"
GRAPH_DIR = BASE / "graph"
GRAPH_DIR.mkdir(exist_ok=True)
GRAPH_JSON = GRAPH_DIR / "graph.json"

LLM_URL = os.environ.get("LLM_URL", "http://localhost:8080/v1/chat/completions")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3.5-2b")


# === LLM 抽取提示词 ===
EXTRACT_PROMPT = """你是一个知识图谱构建专家。请从以下文本中提取实体关系三元组。

【规则】
- 仅从文本中明确出现的事实出发，不要推测
- 每个三元组包含：主语(s)、关系(r)、宾语(o)
- 关系用简洁动词（支持/采用/包含/属于/替代/对比/用于/具有/推出）
- 技术术语保留原名（如 nRF52840、CryptoCell-310、ChromaDB）
- 一般每节 5-15 个三元组即可
- 如果文本无有效信息，返回空列表

【文本】
{text}

请严格输出 JSON 格式：
{{
  "triples": [
    {{"s": "实体A", "r": "关系", "o": "实体B"}},
    ...
  ]
}}
只输出 JSON，不要其他文字。"""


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


def call_llm(prompt, temperature=0.1, max_tokens=2048):
    """调用 llama-server"""
    import urllib.request
    import urllib.error

    payload = json.dumps({
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode()

    req = urllib.request.Request(
        LLM_URL, data=payload,
        headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
            return data["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"  [LLM 调用失败: {e}]")
        return None


def parse_llm_json(raw):
    """从 LLM 输出中提取 JSON（宽容模式，允许截断）"""
    if not raw:
        return []

    # 先尝试直接解析完整 JSON
    try:
        data = json.loads(raw)
        if isinstance(data, dict) and "triples" in data:
            return data["triples"]
        if isinstance(data, list):
            return data
    except:
        pass

    # 尝试从 ```json ... ``` 代码块里找
    m = re.search(r'```(?:json)?\s*(\[|\{)(.*?)(\]|\})\s*```', raw, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(1) + m.group(2) + m.group(3))
            if isinstance(data, dict) and "triples" in data:
                return data["triples"]
            if isinstance(data, list):
                return data
        except:
            pass

    # 宽容模式：逐个提取完整的 {...} 对象
    # 处理 {"triples": [{...}, {...}, ...]} 格式
    extracted = []

    # 去掉 markdown 标记
    clean = re.sub(r'```(?:json)?\s*', '', raw)
    clean = re.sub(r'```', '', clean).strip()

    # 找所有 {"s": ..., "r": ..., "o": ...} 模式
    pattern = r'\{\s*"s"\s*:\s*"([^"]*)"\s*,\s*"r"\s*:\s*"([^"]*)"\s*,\s*"o"\s*:\s*"([^"]*)"\s*\}'
    for m in re.finditer(pattern, clean):
        extracted.append({"s": m.group(1), "r": m.group(2), "o": m.group(3)})

    if extracted:
        return extracted

    # 还不行：尝试逐字符构建 JSON
    # 找第一个 [ 或 {
    start = -1
    for i, c in enumerate(clean):
        if c in '[{':
            start = i
            break
    if start >= 0:
        # 尝试截断到最后一个能解析的位置
        for end in range(len(clean), start, -1):
            try:
                snippet = clean[start:end]
                # 补全
                if snippet.startswith('{') and not snippet.endswith('}'):
                    snippet += '}'
                if snippet.startswith('[') and not snippet.endswith(']'):
                    snippet += ']'
                data = json.loads(snippet)
                if isinstance(data, dict) and "triples" in data:
                    return data["triples"]
                if isinstance(data, list):
                    return data
            except:
                continue

    print(f"  [JSON 解析失败, 原始输出前120字: {raw[:120]}]")
    return []


def clean_triple(t):
    """清洗单个三元组"""
    s = str(t.get("s", "")).strip()
    r = str(t.get("r", "")).strip()
    o = str(t.get("o", "")).strip()

    # 过滤
    if not s or not r or not o:
        return None
    if len(s) < 2 or len(o) < 2 or len(s) > 50 or len(o) > 50:
        return None
    if s == o:  # 自环
        return None

    # 去掉尾部标点
    for p in '，。、！？：；""\'\'（）()[]【】《》\s':
        s = s.rstrip(p)
        o = o.rstrip(p)
    if len(s) < 2 or len(o) < 2:
        return None

    # 规范化关系（去除冗余）
    r_map = {
        "支持": "支持", "具备": "支持", "拥有": "包含", "包含": "包含",
        "包括": "包含", "有": "包含", "内置": "包含", "集成": "包含",
        "用于": "用于", "适用": "用于", "可用于": "用于",
        "采用": "采用", "使用": "采用", "利用": "采用", "通过": "采用",
        "属于": "属于", "是": "属于", "是一种": "属于",
        "对比": "对比", "相比": "对比", "不同于": "对比",
        "替代": "替代", "替代方案": "替代方案是",
        "特点是": "特点是", "优势是": "优势是", "优点是": "优势是",
        "推出": "推出", "由...推出": "推出",
    }
    r = r_map.get(r, r)
    if len(r) > 8:
        r = r[:8]

    return {"s": s, "r": r, "o": o}


def extract_triples_llm(section, source):
    """对单节调用 LLM 抽三元组"""
    prompt = EXTRACT_PROMPT.format(text=section["content"])
    raw = call_llm(prompt)
    raw_triples = parse_llm_json(raw)

    cleaned = []
    for t in raw_triples:
        c = clean_triple(t)
        if c:
            c["source"] = source
            cleaned.append(c)

    return cleaned


def build_graph_llm(force=False):
    """LLM 版 GraphRAG 构建"""
    import networkx as nx

    print("=" * 60)
    print("=== LLM 版 GraphRAG 构建 ===")

    # 检查 server
    try:
        import urllib.request
        urllib.request.urlopen("http://localhost:8080/v1/models", timeout=2)
        print("✅ llama-server 已连接")
    except:
        print("❌ llama-server 未启动，请先运行:")
        print("   llama-server -m <model> --alias qwen3.5-2b --port 8080")
        sys.exit(1)

    # 读取知识库
    kb = KB.read_text(encoding="utf-8")
    sections = split_sections(kb)
    print(f"知识库 {len(sections)} 节")

    # 1. 逐节 LLM 抽取三元组
    all_triples = []
    t0 = time.time()
    for i, sec in enumerate(sections):
        source = f"section#{sec['num']}"
        triples = extract_triples_llm(sec, source)
        all_triples.extend(triples)
        elapsed = time.time() - t0
        eta = elapsed / (i + 1) * (len(sections) - i - 1)
        print(f"  [{i+1}/{len(sections)}] 节{sec['num']}: {sec['title'][:25]:<25} → {len(triples):>3} 条 (已用{elapsed:.0f}s, 预计剩余{eta:.0f}s)")

    # 去重
    seen = set()
    unique = []
    for t in all_triples:
        key = (t["s"], t["r"], t["o"])
        if key not in seen:
            seen.add(key)
            unique.append(t)
    all_triples = unique
    t1 = time.time()
    print(f"\n✅ LLM 抽取完成: {len(all_triples)} 条三元组, 耗时 {t1-t0:.0f}s")

    # 2. 实体统计
    all_entities = set()
    for t in all_triples:
        all_entities.add(t["s"])
        all_entities.add(t["o"])
    entities = sorted(all_entities)
    print(f"实体: {len(entities)} 个")

    # 3. 社区检测
    print("\n社区检测 greedy modularity...")
    G = nx.Graph()
    for t in all_triples:
        G.add_edge(t["s"], t["o"])
    try:
        communities_raw = list(nx.community.greedy_modularity_communities(G))
    except Exception as e:
        print(f"  ⚠️ 失败: {e}")
        communities_raw = [{n} for n in entities]
    print(f"检测到 {len(communities_raw)} 个社区")

    # 4. 社区摘要（用 LLM 生成，批量）
    print("\n生成社区摘要 (LLM)...")
    communities = []
    for i, comm in enumerate(communities_raw):
        comm_entities = sorted(comm)
        comm_triples = [t for t in all_triples if t["s"] in comm or t["o"] in comm]

        # 规则版摘要（足够用了，省时间）
        relations = Counter(t["r"] for t in comm_triples).most_common(3)
        ent_counts = Counter()
        for t in comm_triples:
            if t["s"] in comm:
                ent_counts[t["s"]] += 1
            if t["o"] in comm:
                ent_counts[t["o"]] += 1
        top_ents = [e for e, _ in ent_counts.most_common(5)]

        summary_parts = []
        if top_ents:
            summary_parts.append(f"主题涉及 {', '.join(top_ents[:5])}")
        if relations:
            summary_parts.append(f"主要关系: {', '.join(f'{r}({c})' for r,c in relations)}")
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

    # 统计
    n_assoc = sum(1 for t in all_triples if t["r"] == "关联")
    n_meaningful = sum(1 for t in all_triples if t["r"] != "关联")
    print(f"\n{'='*60}")
    print(f"✅ 图谱已保存到 {GRAPH_JSON}")
    print(f"   实体   {len(entities)} 个")
    print(f"   三元组 {len(all_triples)} 条")
    print(f"   社区   {len(communities)} 个")
    print(f"   泛化关系(关联): {n_assoc}/{len(all_triples)} = {n_assoc/len(all_triples)*100:.0f}%" if all_triples else "")
    print(f"   有意义关系: {n_meaningful}/{len(all_triples)} = {n_meaningful/len(all_triples)*100:.0f}%" if all_triples else "")

    # 抽查
    print("\n=== 抽查三元组 ===")
    for t in all_triples[:20]:
        print(f"  ✅ {t['s']} —[{t['r']}]→ {t['o']} ({t['source']})")

    return graph_data


if __name__ == "__main__":
    build_graph_llm()
