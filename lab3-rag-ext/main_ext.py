"""
Lab3 延伸实验：LLM Wiki vs GraphRAG 对比实验
==================================================
5 个子命令:
  wiki "问题"         方案A: 全文直读问答
  graph-build         方案B: 构建知识图谱（三元组抽取 + 社区检测 + 摘要）
  graph "问题"        方案B: 局部图检索问答
  graph-global "问题" 方案B: 全局社区摘要问答
  compare             一键跑完对比题集
"""

import sys
import os
import re
import json
import time
import argparse
from pathlib import Path
from collections import defaultdict

# ============ 配置 ============
BASE_DIR = Path(__file__).parent.resolve()
PROMPTS_DIR = BASE_DIR / "prompts"
DATA_DIR = BASE_DIR / "data"
GRAPH_DIR = BASE_DIR / "graph"
RESULTS_DIR = BASE_DIR / "results"
GRAPH_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

KNOWLEDGE_BASE = DATA_DIR / "knowledge_base.txt"
TEST_QUESTIONS = DATA_DIR / "test_questions.json"
GRAPH_JSON = GRAPH_DIR / "graph.json"
PARTIAL_JSON = GRAPH_DIR / "_partial.json"
COMPARE_STATE = RESULTS_DIR / "_compare_state.json"
COMPARE_MD = RESULTS_DIR / "comparison.md"

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:8080/v1")
LLM_MODEL = os.environ.get("LLM_MODEL", "qwen3.5-2b")
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.1"))
LLM_MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "2048"))

# ============ LLM 调用 ============
def llm_call(prompt, system=None, max_tokens=None, temperature=None, retries=3):
    """调用本地 llama-server，自动重试"""
    from openai import OpenAI
    client = OpenAI(base_url=LLM_BASE_URL, api_key="ignored")

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    temp = temperature if temperature is not None else LLM_TEMPERATURE
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL,
                messages=messages,
                temperature=temp,
                max_tokens=max_tokens or LLM_MAX_TOKENS,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(2)
            else:
                raise e


# ============ 工具函数 ============
def load_prompt(name):
    """加载提示模板"""
    return (PROMPTS_DIR / name).read_text(encoding="utf-8")


def load_knowledge_base():
    """加载知识库全文"""
    return KNOWLEDGE_BASE.read_text(encoding="utf-8")


def parse_json_array(text):
    """容错解析 LLM 输出的 JSON 数组（处理截断/夹带解释文字）"""
    # 尝试直接解析
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # 找 [ 和 ] 之间的内容
    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
        try:
            return json.loads(text[start:end+1])
        except json.JSONDecodeError:
            pass

    # 从后往前找最后一个完整的 }] 闭合
    try:
        # 逐字符回溯，找到能闭合 ] 的位置
        depth = 0
        for i in range(len(text) - 1, start if start >= 0 else 0, -1):
            if text[i] == ']':
                depth += 1
            elif text[i] == '[':
                depth -= 1
                if depth == 0:
                    candidate = text[start if start >= 0 else text.find('['):i+1]
                    return json.loads(candidate)
    except (json.JSONDecodeError, ValueError):
        pass

    # 最后一招：保留到最后一个完整对象再补 ]
    last_obj = text.rfind("}")
    if last_obj > 0:
        try:
            candidate = text[start:last_obj+1] + "]"
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    return []


def split_into_sections(text):
    """把知识库按数字编号 1. 2. 3. ... 切成多个 section"""
    # 去掉 === xxx === 主题分隔标记（保留正文）
    text = re.sub(r'^=== .+? ===\n', '', text, flags=re.MULTILINE)

    # 按数字编号切分
    sections = []
    pattern = re.compile(r'^(\d+)\.\s', re.MULTILINE)
    matches = list(pattern.finditer(text))

    for i, m in enumerate(matches):
        start = m.end()
        end = matches[i+1].start() if i + 1 < len(matches) else len(text)
        content = text[start:end].strip()
        section_num = m.group(1)
        if content:
            # 提取小节标题（第一行）
            lines = content.split('\n')
            title = lines[0][:40] if lines else f"第{section_num}节"
            sections.append({
                "num": section_num,
                "title": title,
                "content": content,
            })

    return sections


# ============ 方案 A: LLM Wiki 全文直读 ============
def cmd_wiki(query):
    """把整份知识库塞进提示词直接问答"""
    kb = load_knowledge_base()
    template = load_prompt("wiki_prompt.txt")
    prompt = template.replace("{kb}", kb).replace("{query}", query)

    print(f"[Wiki] 知识库 {len(kb)} 字符 → 注入提示词 → 调用 LLM...")
    t0 = time.time()
    answer = llm_call(prompt)
    elapsed = time.time() - t0
    print(f"\n{answer}\n")
    print(f"耗时: {elapsed:.1f}s")
    return answer, elapsed


# ============ 方案 B: GraphRAG ============

def cmd_graph_build(force=False):
    """离线构建知识图谱：抽取三元组 → 建图 → 社区检测 → 社区摘要"""
    import networkx as nx

    kb = load_knowledge_base()
    sections = split_into_sections(kb)
    print(f"[分节] 知识库共 {len(sections)} 节，开始逐节抽取三元组...")

    # 断点续传：加载已完成的节
    partial = {}
    if PARTIAL_JSON.exists() and not force:
        partial = json.loads(PARTIAL_JSON.read_text(encoding="utf-8"))
        completed_nums = {s["num"] for s in partial.get("sections", [])}
        print(f"[断点续传] 已完成 {len(completed_nums)} 节，跳过它们")
    else:
        completed_nums = set()

    template = load_prompt("extract_prompt.txt")
    all_triples = []
    failed_sections = []
    sections_data = []

    for i, sec in enumerate(sections):
        if sec["num"] in completed_nums and not force:
            # 从 partial 恢复
            saved = next(s for s in partial["sections"] if s["num"] == sec["num"])
            triples = saved["triples"]
            all_triples.extend(triples)
            print(f"节{sec['num']}「{sec['title'][:20]}...」恢复 {len(triples)} 条三元组")
            sections_data.append(saved)
            continue

        print(f"节{sec['num']}「{sec['title'][:20]}...」抽取中...", flush=True)
        t0 = time.time()
        prompt = template.replace("{text}", sec["content"])

        # 抽取（temperature=0.3 让模型多输出, system prompt 辅助格式约束）
        system = "你是一个信息抽取专家。你的唯一任务是从给定文本中提取事实三元组，并以严格的 JSON 数组格式输出。不要回答任何其他内容。"
        triples_raw = llm_call(prompt, system=system, max_tokens=1024, temperature=0.3)
        triples = parse_json_array(triples_raw)

        # 简单清洗：确保每个三元组有 s/r/o
        valid = []
        for t in triples:
            if isinstance(t, dict) and all(k in t for k in ["s", "r", "o"]):
                valid.append({"s": t["s"].strip(), "r": t["r"].strip(), "o": t["o"].strip(), "source": f"section#{sec['num']}"})

        elapsed = time.time() - t0
        print(f"  抽取 {len(valid)} 条三元组，耗时 {elapsed:.1f}s")

        if len(valid) == 0:
            failed_sections.append(sec["num"])
            print(f"  ⚠️ 本节抽取失败，跳过")

        all_triples.extend(valid)
        section_entry = {"num": sec["num"], "title": sec["title"], "triples": valid}
        sections_data.append(section_entry)

        # 保存断点
        partial = {"sections": sections_data, "triples_count": len(all_triples)}
        PARTIAL_JSON.write_text(json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8")

    # ============ 建图 ============
    print(f"\n[建图] 正在构建 networkx 图...")
    G = nx.Graph()
    for t in all_triples:
        G.add_edge(t["s"], t["o"])  # 同名实体自动合并节点

    entities = sorted(G.nodes())
    print(f"  实体 {len(entities)} 个, 三元组 {len(all_triples)} 条, 抽取失败节 {len(failed_sections)} 个")

    # ============ 社区检测 ============
    print(f"\n[社区检测] greedy modularity...")
    try:
        communities_raw = list(nx.community.greedy_modularity_communities(G))
    except Exception as e:
        print(f"  ⚠️ 社区检测失败: {e}, 所有实体作为一个社区")
        communities_raw = [set(entities)]

    print(f"  检测到 {len(communities_raw)} 个社区")

    # ============ 社区摘要（每社区一次 LLM 调用）============
    summary_template = load_prompt("community_prompt.txt")
    communities = []

    for i, comm in enumerate(communities_raw):
        comm_entities = sorted(comm)
        # 找属于这个社区的三元组
        comm_triples = [t for t in all_triples if t["s"] in comm or t["o"] in comm]
        triples_text = "\n".join(f"- {t['s']} —[{t['r']}]→ {t['o']}" for t in comm_triples[:30])

        print(f"社区{i} ({len(comm_entities)} 实体, {len(comm_triples)} 三元组) 生成摘要中...", flush=True)
        t0 = time.time()
        prompt = summary_template.replace("{triples}", triples_text)
        summary = llm_call(prompt, max_tokens=512)
        elapsed = time.time() - t0
        print(f"  摘要生成耗时 {elapsed:.1f}s")

        communities.append({
            "id": i,
            "entities": comm_entities,
            "n_triples": len(comm_triples),
            "summary": summary,
        })

    # ============ 持久化 ============
    graph_data = {
        "entities": entities,
        "triples": all_triples,
        "communities": communities,
        "sections": sections_data,
        "failed_sections": failed_sections,
    }
    GRAPH_JSON.write_text(json.dumps(graph_data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ 图谱已保存到 {GRAPH_JSON}")
    print(f"   实体 {len(entities)} 个, 三元组 {len(all_triples)} 条, 社区 {len(communities)} 个")


def _load_graph():
    """加载已构建的图谱"""
    if not GRAPH_JSON.exists():
        print("❌ 图谱不存在，请先运行 python main_ext.py graph-build")
        sys.exit(1)
    return json.loads(GRAPH_JSON.read_text(encoding="utf-8"))


def match_entities(graph, query, top=5):
    """问题 → 实体链接：精确包含匹配 + 二元组重叠兜底"""
    entities = graph["entities"]

    # 精确包含
    hits = [e for e in entities if e and e in query]
    if hits:
        # 按实体长度降序（长实体更精确）
        hits.sort(key=lambda x: -len(x))
        return hits[:top]

    # 二元组重叠兜底（中文无分词可用）
    q_bigrams = {query[i:i+2] for i in range(len(query)-1) if query[i:i+2].strip()}
    scored = []
    for e in entities:
        if not e or len(e) < 2:
            continue
        e_bigrams = {e[i:i+2] for i in range(len(e)-1)}
        overlap = len(e_bigrams & q_bigrams)
        if overlap > 0:
            scored.append((e, overlap))

    scored.sort(key=lambda x: -x[1])
    return [e for e, s in scored[:top] if s > 0]


def cmd_graph(query):
    """GraphRAG 局部问答：实体链接 → 1跳子图 → 注入提示词"""
    graph = _load_graph()

    # 实体链接
    ents = match_entities(graph, query)
    print(f"[检索] 命中实体: {ents}")

    if not ents:
        print("[检索] 无实体命中，直接拒答")
        # 构造一个确定性拒答回答
        answer = "抱歉，知识图谱中未找到该问题的相关答案。"
        print(f"\n{answer}")
        print("\n耗时: 0.0s")
        return answer, 0.0

    # 召回1跳三元组
    triples = [t for t in graph["triples"] if t["s"] in ents or t["o"] in ents]
    # 去重 + 去方向重复
    seen = set()
    unique = []
    for t in triples:
        key = tuple(sorted([t["s"], t["o"]]))
        if key not in seen:
            seen.add(key)
            unique.append(t)
    triples = unique[:50]  # 最多 50 条
    print(f"[检索] 召回 {len(triples)} 条三元组")

    # 格式化三元组
    context_lines = []
    for t in triples:
        src = t.get("source", "")
        context_lines.append(f"- {t['s']} —[{t['r']}]→ {t['o']}（来源: {src}）")
    context = "\n".join(context_lines)

    # 注入模板
    template = load_prompt("graph_prompt.txt")
    prompt = template.replace("{context}", context).replace("{query}", query).replace("{entities}", ",".join(ents))

    print("[检索] 注入提示词 → 调用 LLM...")
    t0 = time.time()
    answer = llm_call(prompt)
    elapsed = time.time() - t0
    print(f"\n{answer}\n")
    print(f"耗时: {elapsed:.1f}s")
    return answer, elapsed


def cmd_graph_global(query):
    """GraphRAG 全局问答：所有社区摘要一次性注入"""
    graph = _load_graph()

    summaries = "\n\n".join(
        f"【社区{c['id']}】({len(c['entities'])}个实体, {c['n_triples']}条三元组)\n{c['summary']}"
        for c in graph["communities"]
    )
    print(f"[检索] 使用全部 {len(graph['communities'])} 个社区摘要")

    template = load_prompt("global_prompt.txt")
    prompt = template.replace("{summaries}", summaries).replace("{query}", query).replace("{n_communities}", str(len(graph["communities"])))

    print("[检索] 注入全部社区摘要 → 调用 LLM...")
    t0 = time.time()
    answer = llm_call(prompt)
    elapsed = time.time() - t0
    print(f"\n{answer}\n")
    print(f"耗时: {elapsed:.1f}s")
    return answer, elapsed


# ============ 对比实验 ============
def cmd_compare():
    """一键对比：方案 A + 方案 B，方案 C 结果需要手动贴入"""
    # 加载测试题
    if not TEST_QUESTIONS.exists():
        print(f"❌ 测试题集不存在: {TEST_QUESTIONS}")
        sys.exit(1)
    questions = json.loads(TEST_QUESTIONS.read_text(encoding="utf-8"))
    print(f"[对比] 共 {len(questions)} 道测试题")

    # 加载断点续传状态
    state = {}
    if COMPARE_STATE.exists():
        state = json.loads(COMPARE_STATE.read_text(encoding="utf-8"))
        print(f"[断点续传] 已有 {len(state)} 条记录")

    results = []

    for q in questions:
        qid = str(q["id"])
        qtype = q["type"]
        qtext = q["q"]

        # 跳过已完成的（只跑 A+B）
        if qid in state and "wiki" in state[qid] and "graph" in state[qid]:
            print(f"\n=== 问题{qid} [{qtype}] {qtext} ===")
            print("  已完成，跳过（重跑可删除 _compare_state.json）")
            results.append(state[qid])
            continue

        print(f"\n{'='*50}")
        print(f"问题{qid} [{qtype}] {qtext}")
        print(f"{'='*50}")

        q_result = {"id": qid, "type": qtype, "q": qtext}

        # 方案 A: LLM Wiki
        print(f"\n--- 方案A: LLM Wiki ---")
        answer_a, time_a = cmd_wiki(qtext)
        q_result["wiki"] = {"answer": answer_a, "time": round(time_a, 1)}

        # 方案 B: GraphRAG（全局题自动切到 graph-global）
        print(f"\n--- 方案B: GraphRAG ---")
        if qtype == "global":
            answer_b, time_b = cmd_graph_global(qtext)
            q_result["graph_mode"] = "global"
        else:
            answer_b, time_b = cmd_graph(qtext)
            q_result["graph_mode"] = "local"
        q_result["graph"] = {"answer": answer_b, "time": round(time_b, 1)}

        results.append(q_result)
        state[qid] = q_result
        COMPARE_STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    # ============ 生成 comparison.md ============
    md = ["# Lab3 延伸实验：知识增强方案对比结果\n"]
    md.append("## 汇总表\n")
    md.append("| 问题 | 类型 | 方案 | 耗时(s) | 备注 |")
    md.append("|------|------|------|---------|------|")

    for r in results:
        md.append(f"| 问题{r['id']} | {r['type']} | A LLM Wiki | {r['wiki']['time']} | |")
        mode_note = "(全局)" if r.get("graph_mode") == "global" else "(局部)"
        md.append(f"| 问题{r['id']} | {r['type']} | B GraphRAG {mode_note} | {r['graph']['time']} | |")
        md.append(f"| 问题{r['id']} | {r['type']} | C 向量RAG | _待誊入_ | 请将实验三 main.py query 结果誊入 |")

    total_a = sum(r["wiki"]["time"] for r in results)
    total_b = sum(r["graph"]["time"] for r in results)
    md.append(f"| **合计** | | **A** | **{total_a:.1f}** | |")
    md.append(f"| **合计** | | **B** | **{total_b:.1f}** | |")
    md.append("")

    md.append("## 分题详细回答\n")
    for r in results:
        md.append(f"## 问题{r['id']} [{r['type']}] {r['q']}\n")
        md.append(f"### 方案A: LLM Wiki ({r['wiki']['time']}s)\n{r['wiki']['answer']}\n")
        mode_label = "全局社区摘要" if r.get("graph_mode") == "global" else "局部图检索"
        md.append(f"### 方案B: GraphRAG - {mode_label} ({r['graph']['time']}s)\n{r['graph']['answer']}\n")
        md.append("### 方案C: 向量RAG\n*请将实验三 main.py query 的回答粘贴于此*\n")

    COMPARE_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"\n✅ 对比结果已写入 {COMPARE_MD}")
    print(f"   方案A 合计 {total_a:.1f}s, 方案B 合计 {total_b:.1f}s")
    print(f"\n📝 别忘了用实验三的 main.py query 跑同样 5 道题，把方案 C 的结果誊入 comparison.md")


# ============ 主入口 ============
def main():
    parser = argparse.ArgumentParser(description="Lab3 延伸实验：LLM Wiki vs GraphRAG")
    sub = parser.add_subparsers(dest="command")

    # wiki
    p_wiki = sub.add_parser("wiki", help="方案A: 全文直读")
    p_wiki.add_argument("query", nargs="+")

    # graph-build
    p_build = sub.add_parser("graph-build", help="构建知识图谱")
    p_build.add_argument("--force", action="store_true", help="强制重建（忽略断点）")

    # graph
    p_graph = sub.add_parser("graph", help="方案B: 局部图检索问答")
    p_graph.add_argument("query", nargs="+")

    # graph-global
    p_global = sub.add_parser("graph-global", help="方案B: 全局社区摘要问答")
    p_global.add_argument("query", nargs="+")

    # compare
    sub.add_parser("compare", help="一键对比题集")

    args = parser.parse_args()

    if args.command == "wiki":
        cmd_wiki(" ".join(args.query))
    elif args.command == "graph-build":
        cmd_graph_build(force=args.force)
    elif args.command == "graph":
        cmd_graph(" ".join(args.query))
    elif args.command == "graph-global":
        cmd_graph_global(" ".join(args.query))
    elif args.command == "compare":
        cmd_compare()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
