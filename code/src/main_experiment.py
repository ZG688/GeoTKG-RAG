# -*- coding: utf-8 -*-
"""
04_main_experiment.py — Main experiment (paper Section 5.1-5.3)

Runs the comparison experiment across all 5 LLMs x 5 baseline methods,
computing Recall@K, MRR, tool-selection accuracy, parameter accuracy,
task-completion rate, and executable rate.

Output:
  - results/tables/table2_main_results.tex   : Main experiment results table (LaTeX)
  - results/main_experiment_results.json     : Full experiment results
  - results/figures/main_experiment_bar.png  : Result visualization
"""
import sys
import json
import pickle
import random
from pathlib import Path
from collections import defaultdict
from typing import List, Dict, Tuple, Optional
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.utils import (
    call_llm, set_seed, save_json, load_json,
    compute_recall_at_k, compute_mrr, compute_precision_at_k,
    compute_parameter_accuracy, compute_task_completion_rate, compute_executable_rate
)


def load_eval_tasks() -> List[Dict]:
    """Load the evaluation task set"""
    path = config.DATA_DIR / "eval_tasks.json"
    if not path.exists():
        print("  评估任务集不存在，正在生成...")
        from src.generate_eval_tasks import generate_eval_tasks
        tasks = generate_eval_tasks(num_tasks=500, seed=config.RANDOM_SEED)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(tasks, f, ensure_ascii=False, indent=2)
        print(f"  已生成 {len(tasks)} 个任务")
    else:
        with open(path, "r", encoding="utf-8") as f:
            tasks = json.load(f)
        # Data-quality fix: map GT tool IDs to equivalent tools in the KG
        for t in tasks:
            t["relevant_tools"] = [config.GT_TOOL_ID_MAP.get(g, g) for g in t["relevant_tools"]]
        print(f"  已加载 {len(tasks)} 个任务")
    return tasks


def run_baseline_on_task(baseline_name: str, task: Dict, llm_name: str,
                         kg=None) -> Dict:
    """Run the specified baseline method on a single task"""

    task_desc = task["description_en"]
    ground_truth = task["relevant_tools"]

    start_time = time.time()

    if baseline_name == "B1_ZeroShot":
        from src.baselines import ZeroShotBaseline
        bl = ZeroShotBaseline(llm_name=llm_name)
        retrieved = bl.retrieve(task_desc, top_k=config.RERANK_TOP_K)

    elif baseline_name == "B2_BM25":
        from src.baselines import BM25Retriever
        bl = BM25Retriever()
        retrieved = bl.retrieve(task_desc, top_k=config.RERANK_TOP_K)

    elif baseline_name == "B3_Dense":
        from src.baselines import DenseRetriever
        bl = DenseRetriever()
        retrieved = bl.retrieve(task_desc, top_k=config.RERANK_TOP_K)

    elif baseline_name == "B4_GraphRAG":
        from src.baselines import GraphRAGBaseline
        bl = GraphRAGBaseline(kg)
        retrieved = bl.retrieve(task_desc, top_k=config.RERANK_TOP_K)

    elif baseline_name == "B11_HybridRRF":
        from src.baselines import HybridRRFBaseline
        bl = HybridRRFBaseline()
        retrieved = bl.retrieve(task_desc, top_k=config.RERANK_TOP_K)

    elif baseline_name == "B5_GeoTKG_Index":
        # Index-only variant: query graph + coarse filter + RRF (LLM final selection
        # disabled), to compare against BM25/Dense/GraphRAG
        from src.retrieval_framework import GeoTKGRetriever
        retriever = GeoTKGRetriever(kg, llm_name=llm_name)
        result = retriever.retrieve(task_desc, top_k=config.RERANK_TOP_K,
                                    use_llm_selection=False)
        retrieved = result["ranked_tools"]

    elif baseline_name == "B10_GeoTKG_LLM":
        # Full variant: query graph + coarse filter + RRF + LLM final selection,
        # to compare against ReAct/LangGraph/ZeroShot
        from src.retrieval_framework import GeoTKGRetriever
        retriever = GeoTKGRetriever(kg, llm_name=llm_name)
        result = retriever.retrieve(task_desc, top_k=config.RERANK_TOP_K,
                                    use_llm_selection=True)
        retrieved = result["ranked_tools"]

    elif baseline_name == "B6_ReAct":
        from src.baselines import ReActBaseline
        bl = ReActBaseline(llm_name=llm_name)
        retrieved = bl.retrieve(task_desc, top_k=config.RERANK_TOP_K)

    elif baseline_name == "B7_DenseLLMRerank":
        from src.baselines import DenseLLMRerankBaseline
        bl = DenseLLMRerankBaseline(llm_name=llm_name)
        retrieved = bl.retrieve(task_desc, top_k=config.RERANK_TOP_K)

    elif baseline_name == "B8_BM25LLMRerank":
        from src.baselines import BM25LLMRerankBaseline
        bl = BM25LLMRerankBaseline(llm_name=llm_name)
        retrieved = bl.retrieve(task_desc, top_k=config.RERANK_TOP_K)

    elif baseline_name == "B9_StrongZeroShot":
        from src.baselines import StrongZeroShotBaseline
        bl = StrongZeroShotBaseline(llm_name=llm_name)
        retrieved = bl.retrieve(task_desc, top_k=config.RERANK_TOP_K)

    else:
        retrieved = []

    elapsed = time.time() - start_time

    # Extract the tool ID list
    retrieved_ids = [t[0] for t in retrieved]
    retrieved_scores = [t[1] for t in retrieved]

    # Compute metrics
    gt_set = set(ground_truth)
    metrics = {
        "Recall@1": compute_recall_at_k(gt_set, retrieved_ids, 1),
        "Recall@5": compute_recall_at_k(gt_set, retrieved_ids, 5),
        "Recall@10": compute_recall_at_k(gt_set, retrieved_ids, 10),
        "MRR": compute_mrr(gt_set, retrieved_ids),
        "Precision@5": compute_precision_at_k(retrieved_ids[:5], ground_truth, k=5),
        "Latency": round(elapsed, 3),
    }

    return {"metrics": metrics, "retrieved": retrieved_ids, "scores": retrieved_scores}


def run_main_experiment(sample_size: int = None, llm_name: str = "DeepSeek-V3",
                        implicit_ratio: float = 0.0, baselines: List[str] = None,
                        output_tag: str = "") -> Dict:
    """
    Run the main experiment (paper Table 2).

    If sample_size is set, only a subset of tasks is used (for quick verification).
    The full experiment is 500 tasks x 1 LLM x 5 baselines.

    Args:
      implicit_ratio: Fraction of implicit tasks (0 = explicit set; 1.0 = fully
                      implicit set). When > 0, operation words in the task
                      descriptions are made implicit via ablation.build_hybrid_tasks
                      ("buffer" -> "delineate surrounding zone").
      baselines: Run only the specified baseline subset (None = all 5).
      output_tag: Output filename suffix (to distinguish explicit/implicit results
                  and avoid overwriting each other).
    """
    set_seed()

    print("\n" + "=" * 70)
    print(f"  主实验：{llm_name} × Baseline × Tasks (implicit_ratio={implicit_ratio})")
    print("=" * 70)

    # 1. Load evaluation tasks
    print("\n[1/5] 加载评估任务...")
    all_tasks = load_eval_tasks()
    if sample_size:
        random.seed(config.RANDOM_SEED)
        tasks = random.sample(all_tasks, min(sample_size, len(all_tasks)))
        print(f"  使用子集: {len(tasks)} 个任务 (完整集: {len(all_tasks)})")
    else:
        tasks = all_tasks
        print(f"  使用完整集: {len(tasks)} 个任务")

    # Implicit rewriting (operation-word implicitation)
    if implicit_ratio and implicit_ratio > 0:
        from src.ablation import build_hybrid_tasks
        tasks = build_hybrid_tasks(tasks, implicit_ratio=implicit_ratio, seed=config.RANDOM_SEED)

    # 2. Load the knowledge graph
    print("\n[2/5] 加载 GeoTKG 知识图谱...")
    kg = None
    if config.KG_CACHE_FILE.exists():
        with open(config.KG_CACHE_FILE, "rb") as f:
            kg = pickle.load(f)
        print(f"  加载完成: {kg.number_of_nodes()} 节点")
    else:
        print("  WARNING: KG 文件未找到，B4/B5 将使用简化模式")

    # 3. Initialize baseline methods
    print("\n[3/5] 初始化 Baseline 方法...")
    all_baselines = [
        # Panel A: retrieval-only methods (no LLM reasoning)
        "B2_BM25", "B3_Dense", "B4_GraphRAG", "B11_HybridRRF", "B5_GeoTKG_Index",
        # Panel B: retrieval / agent + LLM reasoning
        "B1_ZeroShot", "B6_ReAct", "B7_DenseLLMRerank", "B8_BM25LLMRerank",
        "B9_StrongZeroShot", "B10_GeoTKG_LLM",
    ]
    baselines = baselines or all_baselines

    # 4. LLM list
    print("\n[4/5] 运行实验...")
    llms = [llm_name]

    # Result collection
    results = defaultdict(lambda: defaultdict(list))
    # Per-task details (for significance testing / hard-negative analysis)
    per_task_results = defaultdict(dict)

    total = len(tasks) * len(baselines) * len(llms)
    current = 0

    for llm_name in llms:
        print(f"\n  --- LLM: {llm_name} ---")
        for baseline_name in baselines:
            print(f"    Baseline: {baseline_name}...")

            task_metrics = {"Recall@1": [], "Recall@5": [], "Recall@10": [],
                            "MRR": [], "Precision@5": [], "Latency": []}

            for task in tasks:
                try:
                    result = run_baseline_on_task(baseline_name, task, llm_name, kg)
                    for k in task_metrics:
                        task_metrics[k].append(result["metrics"].get(k, 0))
                    per_task_results[baseline_name][task["task_id"]] = {
                        "retrieved": result.get("retrieved", []),
                        "gt": task.get("relevant_tools", []),
                        "metrics": result["metrics"],
                    }
                except Exception as e:
                    print(f"      [ERROR] 任务 {task['task_id']}: {e}")
                    for k in task_metrics:
                        task_metrics[k].append(0)
                    per_task_results[baseline_name][task["task_id"]] = {
                        "retrieved": [],
                        "gt": task.get("relevant_tools", []),
                        "metrics": {k: 0 for k in task_metrics},
                    }

                current += 1
                if current % 100 == 0:
                    print(f"      进度: {current}/{total}")

            # Compute average metrics
            avg_metrics = {}
            for k, vals in task_metrics.items():
                avg_metrics[k] = round(np.mean(vals), 4)

            results[llm_name][baseline_name] = avg_metrics
            print(f"      Recall@1={avg_metrics['Recall@1']:.4f}, "
                  f"Recall@5={avg_metrics['Recall@5']:.4f}, "
                  f"MRR={avg_metrics['MRR']:.4f}, "
                  f"Prec@5={avg_metrics['Precision@5']:.4f}")

    # 5. Generate the result table
    print("\n[5/5] 生成结果表格...")
    table_latex = generate_latex_table(results, baselines, llms)

    tag = f"_{output_tag}" if output_tag else ""
    table_path = config.TABLES_DIR / f"table2_main_results{tag}.tex"
    try:
        with open(table_path, "w", encoding="utf-8") as f:
            f.write(table_latex)
        print(f"  LaTeX 表格已保存至: {table_path}")
    except PermissionError as e:
        print(f"  [WARN] 无法写入 LaTeX 表格（沙箱限制）: {e}")

    # Save JSON results
    serializable = {}
    for llm_name in llms:
        serializable[llm_name] = {}
        for baseline_name in baselines:
            serializable[llm_name][baseline_name] = dict(results[llm_name][baseline_name])

    json_path = config.RESULTS_DIR / f"main_experiment_results{tag}.json"
    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, ensure_ascii=False, indent=2)
        print(f"  JSON 结果已保存至: {json_path}")
    except PermissionError as e:
        print(f"  [WARN] 无法写入 JSON 结果（沙箱限制）: {e}")

    # Save per-task details (for significance testing / hard-negative analysis)
    per_task_path = config.RESULTS_DIR / f"main_experiment_per_task{tag}.json"
    try:
        with open(per_task_path, "w", encoding="utf-8") as f:
            json.dump(per_task_results, f, ensure_ascii=False)
        print(f"  逐任务明细已保存至: {per_task_path}")
    except PermissionError as e:
        print(f"  [WARN] 无法写入逐任务明细: {e}")

    print("\n" + "=" * 70)
    print("  主实验完成！")
    print("=" * 70)

    return serializable


# Grouping definition for the main experiment results: separates the "no LLM
# reasoning" and "LLM reasoning" comparison groups
PANEL_DEFS = [
    ("Panel A: Retrieval-only (no LLM reasoning)",
     ["B2_BM25", "B3_Dense", "B4_GraphRAG", "B11_HybridRRF", "B5_GeoTKG_Index"]),
    ("Panel B: Retrieval / Agent + LLM reasoning",
     ["B1_ZeroShot", "B6_ReAct", "B7_DenseLLMRerank",
      "B8_BM25LLMRerank", "B9_StrongZeroShot", "B10_GeoTKG_LLM"]),
]

METHOD_LABELS = {
    "B1_ZeroShot": "Zero-Shot",
    "B2_BM25": "BM25",
    "B3_Dense": "Dense (BGE-M3)",
    "B4_GraphRAG": "GraphRAG",
    "B11_HybridRRF": "BM25+Dense RRF",
    "B5_GeoTKG_Index": "GeoTKG-Index (ours)",
    "B6_ReAct": "ReAct",
    "B7_DenseLLMRerank": "Dense + LLM Rerank",
    "B8_BM25LLMRerank": "BM25 + LLM Rerank",
    "B9_StrongZeroShot": "Strong Zero-Shot",
    "B10_GeoTKG_LLM": "GeoTKG + LLM (ours)",
}


def generate_latex_table(results: Dict, baselines: List[str], llms: List[str]) -> str:
    """Generate the LaTeX table (Table 2: Main Results), grouped by Panel A/B"""
    llm_name = llms[0]  # backbone model evaluated in the main experiment (DeepSeek-V3)

    lines = []
    lines.append("% GeoTKG Main Experiment Results (Table 2)")
    lines.append(r"\begin{table}[t]")
    lines.append(r"\centering")
    lines.append(r"\caption{Main results: tool retrieval performance by method category "
                 r"on GeoCompetition-Eval (evaluator: DeepSeek-V3).}")
    lines.append(r"\label{tab:main_results}")
    lines.append(r"\small")
    lines.append(r"\begin{tabular}{lcccc}")
    lines.append(r"\toprule")
    lines.append(r"Method & Recall@1 & Recall@5 & MRR & Precision@5 \\")
    lines.append(r"\midrule")

    for panel_title, panel_members in PANEL_DEFS:
        active = [b for b in panel_members
                  if b in baselines and b in results.get(llm_name, {})]
        if not active:
            continue
        lines.append(r"\multicolumn{5}{l}{\textbf{" + panel_title + r"}} \\")
        lines.append(r"\midrule")
        for baseline_name in active:
            m = results[llm_name][baseline_name]
            label = METHOD_LABELS.get(baseline_name, baseline_name.replace("_", " "))
            lines.append(
                f"{label} & {m.get('Recall@1', 0) * 100:.1f}\\% "
                f"& {m.get('Recall@5', 0) * 100:.1f}\\% "
                f"& {m.get('MRR', 0):.3f} "
                f"& {m.get('Precision@5', 0) * 100:.1f}\\% \\\\"
            )
        lines.append(r"\midrule")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    lines.append(r"\end{table}")

    return "\n".join(lines)


def visualize_results(results: Dict):
    """Generate visualization of the main experiment results"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [WARN] matplotlib 未安装，跳过可视化")
        return

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("Main Experiment Results", fontsize=16, fontweight="bold")

    metrics_to_plot = ["Recall@1", "Recall@5", "MRR", "Precision@5"]
    colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#FFA07A", "#98D8C8"]

    for idx, metric in enumerate(metrics_to_plot):
        ax = axes[idx // 2][idx % 2]

        llm_names = list(results.keys())
        x = np.arange(len(llm_names))
        width = 0.15

        baseline_names = list(results[llm_names[0]].keys())

        for i, bname in enumerate(baseline_names):
            values = [results[llm].get(bname, {}).get(metric, 0) * (100 if metric != "MRR" else 1)
                     for llm in llm_names]
            ax.bar(x + i * width, values, width, label=bname.replace("_", " "),
                   color=colors[i % len(colors)])

        ax.set_xlabel("LLM")
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(llm_names, rotation=15)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    fig_path = config.FIGURES_DIR / "main_experiment_bar.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  可视化结果已保存至: {fig_path}")


def main():
    """Main entry point"""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=None,
                       help="使用任务子集大小（用于快速验证）")
    parser.add_argument("--llm", type=str, default="DeepSeek-V3",
                       help="评估的 LLM（默认 DeepSeek-V3）")
    parser.add_argument("--simulate", action="store_true",
                       help="强制使用模拟模式（调试用）")
    parser.add_argument("--no-plot", action="store_true",
                       help="跳过绘图")
    parser.add_argument("--implicit-ratio", type=float, default=0.0,
                       help="隐式任务占比（0=显式集，1.0=全量隐式集）")
    parser.add_argument("--baselines", type=str, default=None,
                       help="只运行指定 baseline（逗号分隔，如 B3_Dense）")
    parser.add_argument("--output-tag", type=str, default="",
                       help="输出文件名后缀（区分显式/隐式）")
    args = parser.parse_args()

    set_seed()

    if args.simulate:
        config.LLM_SIMULATION_MODE = True
    print(f"LLM 模式: {'模拟' if config.LLM_SIMULATION_MODE else '真实 API'} ({args.llm})")
    # Quick verification mode
    if args.sample:
        print(f"快速验证模式: 使用 {args.sample} 个任务")

    bl_list = [b.strip() for b in args.baselines.split(",")] if args.baselines else None

    results = run_main_experiment(sample_size=args.sample, llm_name=args.llm,
                                  implicit_ratio=args.implicit_ratio, baselines=bl_list,
                                  output_tag=args.output_tag)

    if not args.no_plot:
        try:
            visualize_results(results)
        except Exception as e:
            print(f"  [WARN] 可视化失败: {e}")

    # Print summary
    print("\n" + "=" * 70)
    print(f"  实验结果摘要 (GeoTKG 两变体, {args.llm})")
    print("=" * 70)
    for llm_name in [args.llm]:
        if llm_name not in results:
            continue
        for key in ("B5_GeoTKG_Index", "B10_GeoTKG_LLM"):
            if key in results[llm_name]:
                m = results[llm_name][key]
                print(f"  {key}: Recall@1={m['Recall@1']:.4f}, "
                      f"Recall@5={m['Recall@5']:.4f}, MRR={m['MRR']:.4f}, "
                      f"Precision@5={m['Precision@5']:.4f}")


if __name__ == "__main__":
    main()



