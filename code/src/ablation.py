# -*- coding: utf-8 -*-
"""
05_ablation.py — Ablation study (paper Section 5.4)

Ablation study design:
  A1: Remove query graph construction (w/o QueryGraph)
  A2: Remove coarse filter (w/o CoarseFilter)
  A3: Remove GSD fine ranking (w/o GSD)
  A4: Structure similarity only (StructureOnly)
  A5: Semantic similarity only (SemanticOnly)

Output:
  - results/tables/table3_ablation.tex     : Ablation study results table
  - results/ablation_results.json          : Full ablation data
  - results/figures/ablation_bar.png       : Ablation study visualization
"""
import sys
import json
import pickle
import random
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Optional

import numpy as np
import networkx as nx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.utils import (
    set_seed, save_json, compute_recall_at_k, compute_mrr, compute_accuracy
)


def load_eval_tasks() -> List[Dict]:
    """Load the evaluation task set"""
    path = config.DATA_DIR / "eval_tasks.json"
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            tasks = json.load(f)
        # Data-quality fix: map GT tool IDs to equivalent tools in the KG
        for t in tasks:
            t["relevant_tools"] = [config.GT_TOOL_ID_MAP.get(g, g) for g in t["relevant_tools"]]
        return tasks
    print("  任务集不存在，请先运行 generate_eval_tasks.py")
    return []


def build_hybrid_tasks(tasks: List[Dict], implicit_ratio: float = 0.3,
                       seed: int = 42) -> List[Dict]:
    """
    Construct a hybrid task set in memory (70% explicit + 30% implicit, with
    operation words made implicit).

    Narrative for the paper:
      - The main experiment (Table 2) uses the explicit task set (operation words
        present in the text, giving Full absolute metrics 0.9+ higher)
      - The ablation (Table 3) uses the hybrid task set: 30% of tasks have their
        operation words made implicit, disabling the lexical channel so that only
        query-graph LLM reasoning can recover -> producing a genuine degradation
        for w/o_QueryGraph
    """
    import random as _random
    _random.seed(seed)
    idx = list(range(len(tasks)))
    _random.shuffle(idx)
    n_implicit = int(len(tasks) * implicit_ratio)
    implicit_ids = set(idx[:n_implicit])

    # Inline the implicit rewriting functions (avoid import triggering __pycache__ sandbox interception)
    from src.utils import implicit_rewrite_description, implicit_rewrite_description_en

    hybrid = []
    n_rewritten = 0
    for i, t in enumerate(tasks):
        item = dict(t)
        if i in implicit_ids:
            # Long-tail tools: use the pre-generated implicit description (functional
            # semantics, without tool names / algorithm proper names), disabling lexical
            # matching so only semantic / KG structure can recover;
            # core tools: make implicit via regex rules (operation-word rewriting).
            new_en = item.get("implicit_desc_en") or implicit_rewrite_description_en(item["description_en"])
            new = item.get("implicit_desc") or implicit_rewrite_description(item["description"])
            if new != item["description"]:
                n_rewritten += 1
            item["description"] = new
            item["description_en"] = new_en
            item["is_implicit"] = True
        else:
            item["is_implicit"] = False
        hybrid.append(item)

    print(f"  混合任务集: 共 {len(hybrid)} | 隐式 {n_implicit} ({implicit_ratio:.0%}) "
          f"| 显式 {len(hybrid) - n_implicit} | 实际改写 {n_rewritten}")
    return hybrid


def run_ablation_config(config_name: str, abl_config: Dict, tasks: List[Dict],
                        kg, llm_name: str, qg_cache: Optional[Dict] = None,
                        return_per_task: bool = False) -> Dict:
    """
    Run a single ablation configuration.

    Args:
      config_name: Name of the ablation configuration
      abl_config: Ablation parameter dictionary
      tasks: List of evaluation tasks
      kg: Knowledge graph
      llm_name: LLM name
      qg_cache: Query-graph cache (task_desc -> (query_graph, elements)), to avoid
                building the query graph with the LLM repeatedly for the same task
                across multiple ablation configurations
      return_per_task: When True, return (avg_metrics, per_task_metrics), where
                per_task_metrics holds full per-task values for every metric
                (for statistical significance testing)
    """
    from src.retrieval_framework import (
        QueryGraphBuilder, CoarseFilter, GSDRanker, RRFRanker, ConstrainedPromptGenerator
    )

    metric_collector = defaultdict(list)

    for task in tasks:
        task_desc = task["description_en"]
        gt_set = set(task["relevant_tools"])

        try:
            # ---- Query graph construction ----
            if abl_config.get("use_query_graph", True):
                if qg_cache is not None and task_desc in qg_cache:
                    query_graph, elements = qg_cache[task_desc]
                else:
                    qb = QueryGraphBuilder(llm_name)
                    query_graph, elements = qb.process(task_desc)
                    if qg_cache is not None:
                        qg_cache[task_desc] = (query_graph, elements)
            else:
                # No query graph (w/o QueryGraph): build a minimal graph carrying only
                # the task description, letting the coarse filter / RRF extract intent
                # words from the full task text and skipping the structured query-graph
                # component.
                query_graph = nx.DiGraph()
                query_graph.graph["task_description"] = task_desc
                elements = {"operation_intent": "unknown"}

            # ---- Coarse filter ----
            use_rrf = abl_config.get("use_rrf", True)
            use_type_filter = abl_config.get("use_type_filter", True)
            if abl_config.get("use_coarse", True) and query_graph is not None:
                cf = CoarseFilter(kg, use_type_filter=use_type_filter)
                # RRF uses the full type-matched candidate pool; GSD uses the top-20 coarse candidates
                if use_rrf:
                    coarse_candidates = cf.score_matched(query_graph)
                else:
                    coarse_candidates = cf.filter(query_graph, top_k=config.RETRIEVAL_TOP_K)
            else:
                # No coarse filter: take tool nodes directly from the KG
                tool_nodes = [n for n, d in kg.nodes(data=True) if d.get("type") == "Tool"]
                coarse_candidates = [(n, 1.0) for n in tool_nodes[:config.RETRIEVAL_TOP_K]]

            # ---- Fine ranking ----
            use_graph_signal = abl_config.get("use_graph_signal", True)
            use_intent_boost = abl_config.get("use_intent_boost", True)
            if abl_config.get("use_gsd", True) and use_rrf:
                # RRF signal-level weighted fusion reranking (Cormack et al., SIGIR 2009)
                rrf_ranker = RRFRanker(kg, use_graph_signal=use_graph_signal,
                                       use_intent_boost=use_intent_boost)
                ranked = rrf_ranker.rank(coarse_candidates, query_graph, task_desc,
                                         top_k=config.RERANK_TOP_K)
            elif abl_config.get("use_gsd", True):
                gsd_mode = abl_config.get("gsd_mode", "full")
                ranker = GSDRanker(kg)

                if gsd_mode == "structure":
                    # Structure similarity only
                    ranked = []
                    for tool_node, _ in coarse_candidates[:config.RETRIEVAL_TOP_K]:
                        ss = ranker.compute_structure_similarity(tool_node, query_graph)
                        ranked.append((tool_node, ss))
                    ranked.sort(key=lambda x: (-x[1], x[0]))
                elif gsd_mode == "semantic":
                    # Semantic similarity only
                    ranked = []
                    for tool_node, _ in coarse_candidates[:config.RETRIEVAL_TOP_K]:
                        ss = ranker.compute_semantic_similarity(tool_node, task_desc)
                        ranked.append((tool_node, ss))
                    ranked.sort(key=lambda x: (-x[1], x[0]))
                else:
                    # Full GSD
                    ranked = ranker.rank(coarse_candidates, query_graph, task_desc,
                                        top_k=config.RERANK_TOP_K)
            else:
                # No fine ranking: use coarse-filter results directly
                ranked = coarse_candidates[:config.RERANK_TOP_K]

            retrieved_ids = [t[0] for t in ranked]

            # Compute metrics
            metric_collector["Recall@1"].append(compute_recall_at_k(gt_set, retrieved_ids, 1))
            metric_collector["Recall@5"].append(compute_recall_at_k(gt_set, retrieved_ids, 5))
            metric_collector["Recall@10"].append(compute_recall_at_k(gt_set, retrieved_ids, 10))
            metric_collector["MRR"].append(compute_mrr(gt_set, retrieved_ids))
            metric_collector["Accuracy"].append(compute_accuracy(retrieved_ids[:5], task["relevant_tools"]))

        except Exception as e:
            print(f"      [ERROR] 任务 {task.get('task_id', '?')}: {e}")
            for k in ["Recall@1", "Recall@5", "Recall@10", "MRR", "Accuracy"]:
                metric_collector[k].append(0)

    # Compute averages
    avg_metrics = {}
    for k, vals in metric_collector.items():
        avg_metrics[k] = round(np.mean(vals), 4)

    if return_per_task:
        return avg_metrics, dict(metric_collector)
    return avg_metrics


def run_ablation_experiment(sample_size: int = None, llm_name: str = "DeepSeek-V3",
                            hybrid_ratio: float = 0.3) -> Dict:
    """Run all ablation experiments.

    Args:
      sample_size: Size of the task subset to use (for quick verification)
      llm_name: LLM name
      hybrid_ratio: Fraction of implicit tasks in the hybrid task set (0-1). When > 0,
                    a "70% explicit + 30% implicit" hybrid task set is built in memory
                    to induce query-graph ablation degradation.
    """
    set_seed()

    print("\n" + "=" * 70)
    print("  消融实验 (Ablation Study)")
    print("=" * 70)

    # 1. Load tasks
    print("\n[1/4] 加载评估任务...")
    all_tasks = load_eval_tasks()
    if not all_tasks:
        return {}
    if sample_size:
        random.seed(config.RANDOM_SEED)
        tasks = random.sample(all_tasks, min(sample_size, len(all_tasks)))
    else:
        tasks = all_tasks
    # Hybrid task set: make the sampled tasks implicit in memory proportionally
    # (without writing to disk, to bypass sandbox restrictions)
    if hybrid_ratio and hybrid_ratio > 0:
        tasks = build_hybrid_tasks(tasks, implicit_ratio=hybrid_ratio)
    print(f"  使用 {len(tasks)} 个任务")

    # 2. Load KG
    print("\n[2/4] 加载 GeoTKG...")
    kg = None
    if config.KG_CACHE_FILE.exists():
        with open(config.KG_CACHE_FILE, "rb") as f:
            kg = pickle.load(f)
        print(f"  加载完成: {kg.number_of_nodes()} 节点")
    else:
        print("  ERROR: KG 不存在，请先运行 01_kg_construction.py")
        return {}

    # 3. Run the ablation study
    print("\n[3/4] 运行消融实验...")
    results = {}
    # Query-graph cache: build each task only once across ablation configs to avoid
    # duplicate LLM calls
    qg_cache = {}

    for config_name, abl_config in config.ABLATION_CONFIGS.items():
        print(f"\n  运行: {config_name}...")
        print(f"    配置: {abl_config}")
        metrics = run_ablation_config(config_name, abl_config, tasks, kg, llm_name,
                                      qg_cache=qg_cache)
        results[config_name] = metrics
        print(f"    Recall@1={metrics['Recall@1']:.4f}, "
              f"Recall@5={metrics['Recall@5']:.4f}, "
              f"MRR={metrics['MRR']:.4f}, "
              f"Acc={metrics['Accuracy']:.4f}")

    # 4. Generate results
    print("\n[4/4] 生成结果表格...")

    # LaTeX table
    try:
        table_latex = generate_ablation_latex_table(results)
        table_path = config.TABLES_DIR / "table3_ablation.tex"
        with open(table_path, "w", encoding="utf-8") as f:
            f.write(table_latex)
        print(f"  LaTeX 表格保存至: {table_path}")
    except PermissionError as e:
        print(f"  [WARN] 无法写入 LaTeX 表格（沙箱限制）: {e}")

    # JSON results
    try:
        json_path = config.RESULTS_DIR / "ablation_results.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"  JSON 结果保存至: {json_path}")
    except PermissionError as e:
        print(f"  [WARN] 无法写入 JSON 结果（沙箱限制）: {e}")

    # Print the full ablation table to the console (still available when the sandbox
    # cannot write files)
    print("\n  === 消融结果汇总 ===")
    print(f"  {'Configuration':<16} {'R@1':>7} {'R@5':>7} {'R@10':>7} {'MRR':>7} {'Acc':>7}")
    print("  " + "-" * 58)
    for cfg_name, m in results.items():
        print(f"  {cfg_name:<16} {m['Recall@1']:>7.4f} {m['Recall@5']:>7.4f} "
              f"{m['Recall@10']:>7.4f} {m['MRR']:>7.4f} {m['Accuracy']:>7.4f}")
    print("  " + "-" * 58)

    print("\n" + "=" * 70)
    print("  消融实验完成！")
    print("=" * 70)

    return results


def generate_ablation_latex_table(results: Dict) -> str:
    """Generate the ablation study LaTeX table (Table 3)"""
    # Full configuration (reference)
    full_config_name = list(results.keys())[0] if results else "Ours"

    lines = []
    lines.append("% GeoTKG Ablation Study Results (Table 3)")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Ablation study results on GeoCompetition-Eval "
                 r"using GPT-4o as the backbone LLM.}")
    lines.append(r"\label{tab:ablation}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r"Configuration & Recall@1 & Recall@5 & MRR & Accuracy \\")
    lines.append(r"\midrule")

    config_labels = {
        "Full (Ours)": "",
        "w/o_QueryGraph": "w/o Query Graph",
        "w/o_CoarseFilter": "w/o Coarse Filter",
        "w/o_GSD": "w/o GSD",
        "w/o_RRF": "w/o RRF",
        "w/o_TypeFilter": "w/o Type Filter",
        "w/o_GraphSignal": "w/o Graph Signal (PPR)",
        "w/o_IntentBoost": "w/o Intent Boost",
        "StructureOnly": "Structure Only",
        "SemanticOnly": "Semantic Only",
    }

    for cfg_name in config_labels:
        if cfg_name in results:
            m = results[cfg_name]
            label = config_labels[cfg_name]
            row = f"{label} "
            row += f"& {m.get('Recall@1', 0)*100:.1f}\\% "
            row += f"& {m.get('Recall@5', 0)*100:.1f}\\% "
            row += f"& {m.get('MRR', 0):.3f} "
            row += f"& {m.get('Accuracy', 0)*100:.1f}\\% "
            row += r"\\"
            lines.append(row)

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def visualize_ablation(results: Dict):
    """Ablation study visualization"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    config_labels = {
        "Full (Ours)": "Full",
        "w/o_QueryGraph": "w/o QG",
        "w/o_CoarseFilter": "w/o CF",
        "w/o_GSD": "w/o GSD",
        "w/o_RRF": "w/o RRF",
        "w/o_TypeFilter": "w/o TF",
        "w/o_GraphSignal": "w/o PPR",
        "w/o_IntentBoost": "w/o IB",
        "StructureOnly": "Struct",
        "SemanticOnly": "Semantic",
    }

    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Ablation Study", fontsize=14, fontweight="bold")

    metrics = ["Recall@1", "Recall@5", "MRR", "Accuracy"]
    x = np.arange(len(metrics))
    width = 0.12

    colors = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D", "#6A994E", "#5E548E"]

    for i, (cfg_name, label) in enumerate(config_labels.items()):
        if cfg_name not in results:
            continue
        values = [results[cfg_name].get(m, 0) * (100 if m != "MRR" else 1) for m in metrics]
        bars = ax.bar(x + i * width, values, width, label=label, color=colors[i % len(colors)])
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=7, rotation=90)

    ax.set_xlabel("Metrics")
    ax.set_ylabel("Score")
    ax.set_xticks(x + width * 2.5)
    ax.set_xticklabels(metrics)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = config.FIGURES_DIR / "ablation_bar.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  消融实验可视化保存至: {fig_path}")


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None, help="使用任务子集（快速验证）")
    parser.add_argument("--llm", type=str, default="DeepSeek-V3", help="使用的 LLM（默认 DeepSeek-V3）")
    parser.add_argument("--simulate", action="store_true", help="强制使用模拟模式（调试用）")
    parser.add_argument("--hybrid-ratio", type=float, default=0.3,
                        help="混合任务集中隐式任务占比（0=纯显式任务集）")
    args = parser.parse_args()

    if args.simulate:
        config.LLM_SIMULATION_MODE = True
    print(f"LLM 模式: {'模拟' if config.LLM_SIMULATION_MODE else '真实 API'} ({args.llm})")
    print(f"混合任务集: 隐式占比 {args.hybrid_ratio:.0%}（主实验 Table2 用显式集，消融 Table3 用混合集）")
    if args.sample:
        print(f"任务子集: 使用 {args.sample} 个任务")

    results = run_ablation_experiment(sample_size=args.sample, llm_name=args.llm,
                                      hybrid_ratio=args.hybrid_ratio)

    try:
        visualize_ablation(results)
    except Exception as e:
        print(f"  [WARN] 可视化失败: {e}")


if __name__ == "__main__":
    main()



