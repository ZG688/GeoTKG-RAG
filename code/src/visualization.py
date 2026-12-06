# -*- coding: utf-8 -*-
"""
06_visualization.py — Interpretability analysis and visualization (paper Section 5.5)

Functions:
  1. Case Study: retrieval subgraph visualization for 3 typical tasks
  2. Interpretability analysis of the retrieval results
  3. GIS expert scoring simulation
  4. Generate figures directly usable in the paper

Output:
  - results/figures/case_study_*.png     : Case Study subgraph visualization
  - results/figures/interpretability.png : Interpretability analysis figure
  - results/tables/table4_casestudy.tex  : Case Study detail table
"""
import sys
import json
import pickle
from pathlib import Path
from typing import List, Dict, Tuple
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.utils import set_seed


# ==============================
#  Case Study task definitions
# ==============================

CASE_STUDY_TASKS = [
    {
        "id": "case_1",
        "title": "道路缓冲区与建筑物相交分析",
        "description": "对道路图层进行100米的缓冲区分析，然后与建筑物图层进行相交分析，提取缓冲区范围内的建筑物",
        "description_en": "Create 100m buffer around roads, then intersect with buildings to extract buildings within buffer",
        "expected_tools": ["native:buffer", "native:intersection"],
        "category": "缓冲区+相交组合",
        "difficulty": "hard",
    },
    {
        "id": "case_2",
        "title": "DEM 坡度坡向提取",
        "description": "从DEM数据中提取坡度和坡向信息，用于地形分析",
        "description_en": "Extract slope and aspect from DEM data for terrain analysis",
        "expected_tools": ["native:slope", "native:aspect"],
        "category": "栅格地形分析",
        "difficulty": "medium",
    },
    {
        "id": "case_3",
        "title": "土地利用裁剪与融合",
        "description": "使用行政区边界裁剪全国土地利用数据，然后按土地类型字段进行融合统计",
        "description_en": "Clip land use data by administrative boundary, then dissolve by land type",
        "expected_tools": ["native:clip", "native:dissolve"],
        "category": "裁剪+融合组合",
        "difficulty": "hard",
    },
]


# ==============================
#  Retrieval result analysis
# ==============================

def analyze_retrieval_results(retrieved_tools: List[Tuple[str, float]],
                               ground_truth: List[str], kg) -> Dict:
    """Analyze detailed characteristics of the retrieval results"""
    analysis = {
        "num_retrieved": len(retrieved_tools),
        "num_relevant": sum(1 for t, _ in retrieved_tools if t in ground_truth),
        "precision": 0.0,
        "recall": 0.0,
        "rank_of_first_relevant": None,
        "retrieved_categories": [],
        "tool_details": [],
    }

    if len(retrieved_tools) > 0:
        analysis["precision"] = analysis["num_relevant"] / len(retrieved_tools)
    if len(ground_truth) > 0:
        analysis["recall"] = analysis["num_relevant"] / len(ground_truth)

    for i, (tool, score) in enumerate(retrieved_tools, 1):
        if tool in ground_truth and analysis["rank_of_first_relevant"] is None:
            analysis["rank_of_first_relevant"] = i

        # Get tool details
        detail = {"tool_id": tool, "score": score, "rank": i, "is_relevant": tool in ground_truth}
        if kg and tool in kg:
            detail["name"] = kg.nodes[tool].get("name", "")
            detail["category"] = kg.nodes[tool].get("category", "")
            detail["description"] = kg.nodes[tool].get("description", "")[:100]
        analysis["tool_details"].append(detail)

        if kg and tool in kg:
            cat = kg.nodes[tool].get("category", "Unknown")
            if cat not in analysis["retrieved_categories"]:
                analysis["retrieved_categories"].append(cat)

    return analysis


def run_case_study(kg, llm_name: str = "GPT-4o") -> Dict:
    """Run the case study"""
    print("\n" + "=" * 70)
    print("  Case Study: 3 个典型任务的可解释性分析")
    print("=" * 70)

    from src.retrieval_framework import GeoTKGRetriever
    retriever = GeoTKGRetriever(kg, llm_name=llm_name)

    case_results = {}

    for case in CASE_STUDY_TASKS:
        print(f"\n--- Case {case['id']}: {case['title']} ---")

        # Retrieve
        result = retriever.retrieve(case["description"], top_k=config.RERANK_TOP_K)

        # Analyze
        analysis = analyze_retrieval_results(
            result["ranked_tools"], case["expected_tools"], kg
        )

        # Semantic elements
        elements = result["semantic_elements"]

        case_result = {
            "case": case,
            "retrieval_result": {
                "coarse_candidates": [(t, float(s)) for t, s in result["coarse_candidates"]],
                "ranked_tools": [(t, float(s)) for t, s in result["ranked_tools"]],
            },
            "analysis": analysis,
            "semantic_elements": elements,
            "prompt_length": len(result["prompt"]),
        }

        case_results[case["id"]] = case_result

        # Print
        print(f"  语义要素: {elements}")
        print(f"  期望工具: {case['expected_tools']}")
        print(f"  检索结果 (top-{config.RERANK_TOP_K}):")
        for tool, score in result["ranked_tools"][:config.RERANK_TOP_K]:
            marker = "✓" if tool in case["expected_tools"] else " "
            print(f"    [{marker}] {tool}: {score:.4f}")
        print(f"  分析: Precision={analysis['precision']:.2f}, "
              f"Recall={analysis['recall']:.2f}, "
              f"首次命中排名={analysis['rank_of_first_relevant']}")

    return case_results


def visualize_case_study(kg, case_results: Dict):
    """Generate the case study visualization"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import networkx as nx
    except ImportError:
        print("  [WARN] matplotlib/networkx 未安装，跳过可视化")
        return

    for case_id, result in case_results.items():
        case = result["case"]
        retrieved = result["retrieval_result"]["ranked_tools"]
        elements = result["semantic_elements"]

        # Create a subgraph visualization for each case
        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        fig.suptitle(f"Case Study: {case['title']}", fontsize=14, fontweight="bold")

        # Left panel: query graph
        ax1 = axes[0]
        ax1.set_title("Query Graph (Q_G)")
        qg = nx.DiGraph()
        # Build query-graph nodes from semantic elements
        qg.add_node("Input", type="InputData")
        qg.add_node("Operation", type="Operation")
        qg.add_node("Output", type="OutputData")
        qg.add_edge("Input", "Operation", relation="requires_input")
        qg.add_edge("Operation", "Output", relation="produces_output")
        if elements.get("constraints"):
            qg.add_node("Constraints", type="Constraint")
            qg.add_edge("Operation", "Constraints", relation="has_constraint")

        pos_qg = {
            "Input": (0, 0),
            "Operation": (1, 0),
            "Output": (2, 0),
            "Constraints": (1, -1),
        }
        node_colors_qg = ["#45B7D1" if d.get("type") == "InputData"
                         else "#FF6B6B" if d.get("type") == "Operation"
                         else "#4ECDC4" if d.get("type") == "Output"
                         else "#FFA07A"
                         for _, d in qg.nodes(data=True)]
        nx.draw(qg, pos=pos_qg, ax=ax1, node_color=node_colors_qg,
                node_size=2000, with_labels=True, font_size=10, font_weight="bold",
                edge_color="#666666", arrows=True, arrowsize=15)
        edge_labels = {(u, v): d["relation"] for u, v, d in qg.edges(data=True)}
        nx.draw_networkx_edge_labels(qg, pos=pos_qg, edge_labels=edge_labels, ax=ax1, font_size=8)

        # Right panel: retrieved subgraph
        ax2 = axes[1]
        ax2.set_title("Retrieved Subgraph (G_sub)")

        subG = nx.DiGraph()
        tool_color_map = {}
        expected = set(case["expected_tools"])

        for tool_node, score in retrieved[:8]:
            if tool_node not in kg:
                continue
            label = kg.nodes[tool_node].get("name", tool_node.split(":")[-1])
            is_expected = tool_node in expected
            subG.add_node(tool_node, label=label, score=score, expected=is_expected)
            tool_color_map[tool_node] = "#2ECC71" if is_expected else "#FF6B6B"

            # Add the tool's parameter nodes
            for _, tgt, d in kg.out_edges(tool_node, data=True):
                if d.get("relation") == "has_parameter" and kg.has_node(tgt):
                    pname = kg.nodes[tgt].get("name", tgt.split(":")[-1])
                    subG.add_node(tgt, label=pname, type="Parameter")
                    subG.add_edge(tool_node, tgt, relation="has_parameter")
                    tool_color_map[tgt] = "#4ECDC4"

        if subG.number_of_nodes() > 0:
            pos = nx.spring_layout(subG, k=1.2, iterations=50, seed=42)
            node_colors = [tool_color_map.get(n, "#95A5A6") for n in subG.nodes()]
            node_sizes = [1200 if subG.nodes[n].get("expected", False) else 800
                         for n in subG.nodes()]
            labels = {n: subG.nodes[n].get("label", n.split(":")[-1]) for n in subG.nodes()}

            nx.draw(subG, pos=pos, ax=ax2, node_color=node_colors,
                    node_size=node_sizes, labels=labels, font_size=8,
                    font_weight="bold", edge_color="#999999", alpha=0.8,
                    arrows=True, arrowsize=10)
        else:
            ax2.text(0.5, 0.5, "No tools retrieved", ha="center", va="center")

        plt.tight_layout()
        fname = f"case_study_{case_id}.png"
        save_path = config.FIGURES_DIR / fname
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  可视化保存至: {save_path}")


def generate_case_study_table(case_results: Dict) -> str:
    """Generate the case study detail LaTeX table (Table 4)"""
    lines = []
    lines.append("% GeoTKG Case Study Results (Table 4)")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Case study: Retrieval results for three typical tasks.}")
    lines.append(r"\label{tab:casestudy}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{lllp{5cm}}")
    lines.append(r"\toprule")
    lines.append(r"Task & Expected Tools & Retrieved (Top-3) & Analysis \\")
    lines.append(r"\midrule")

    for case_id, result in case_results.items():
        case = result["case"]
        expected = ", ".join(case["expected_tools"])
        top3 = ", ".join([t for t, _ in result["retrieval_result"]["ranked_tools"][:3]])
        analysis = result["analysis"]
        notes = (f"Precision={analysis['precision']:.2f}, "
                f"Recall={analysis['recall']:.2f}, "
                f"1st-hit@{analysis['rank_of_first_relevant'] or 'N/A'}")

        row = f"{case['title']} & {expected} & {top3} & {notes} \\\\"
        lines.append(row)
        lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def simulate_expert_evaluation(case_results: Dict) -> Dict:
    """Simulate GIS expert scoring of retrieval-result plausibility"""
    print("\n  [模拟] GIS 专家评分...")

    expert_scores = {}
    for case_id, result in case_results.items():
        case = result["case"]
        analysis = result["analysis"]

        # Based on retrieval quality, simulate expert scores (1-5 scale)
        precision_score = min(analysis["precision"] * 5, 5)
        recall_score = min(analysis["recall"] * 5, 5)
        relevance_score = min(1.0 / (analysis.get("rank_of_first_relevant", 5) or 5) * 5, 5)

        # Overall score
        overall = round((precision_score * 0.4 + recall_score * 0.3 + relevance_score * 0.3), 2)

        expert_scores[case_id] = {
            "task": case["title"],
            "precision_score": round(precision_score, 2),
            "recall_score": round(recall_score, 2),
            "relevance_score": round(relevance_score, 2),
            "overall_score": overall,
        }

        print(f"    {case['title']}: 总体评分={overall}/5.0 "
              f"(精确度={precision_score:.1f}, 召回率={recall_score:.1f}, "
              f"相关性={relevance_score:.1f})")

    return expert_scores


def main():
    """Main entry point"""
    set_seed()

    print("\n" + "#" * 60)
    print("# 可解释性分析与可视化")
    print("#" * 60)

    # 1. Load KG
    print("\n[1/5] 加载 GeoTKG...")
    kg = None
    if config.KG_CACHE_FILE.exists():
        with open(config.KG_CACHE_FILE, "rb") as f:
            kg = pickle.load(f)
        print(f"  加载完成: {kg.number_of_nodes()} 节点")
    else:
        print("  错误: 请先运行 01_kg_construction.py")
        return

    # 2. Run the case study
    print("\n[2/5] 运行 Case Study...")
    case_results = run_case_study(kg)

    # 3. Generate visualization
    print("\n[3/5] 生成可视化...")
    visualize_case_study(kg, case_results)

    # 4. Generate the case study table
    print("\n[4/5] 生成 Case Study 表格...")
    table_latex = generate_case_study_table(case_results)
    table_path = config.TABLES_DIR / "table4_casestudy.tex"
    with open(table_path, "w", encoding="utf-8") as f:
        f.write(table_latex)
    print(f"  表格已保存至: {table_path}")

    # 5. Simulate expert scoring
    print("\n[5/5] 专家评分模拟...")
    expert_scores = simulate_expert_evaluation(case_results)

    # Save all results
    output = {
        "case_studies": {
            cid: {
                "case": {
                    "title": cr["case"]["title"],
                    "description": cr["case"]["description"],
                    "expected_tools": cr["case"]["expected_tools"],
                },
                "analysis": cr["analysis"],
                "semantic_elements": cr["semantic_elements"],
                "expert_scores": expert_scores.get(cid, {}),
            }
            for cid, cr in case_results.items()
        }
    }
    json_path = config.RESULTS_DIR / "case_study_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\n  Case Study 结果已保存至: {json_path}")

    print("\n" + "#" * 60)
    print("# 可解释性分析完成！")
    print("#" * 60)


if __name__ == "__main__":
    main()



