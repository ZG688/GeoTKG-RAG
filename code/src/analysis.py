# -*- coding: utf-8 -*-
"""
07_analysis.py — Experiment result analysis and discussion (paper Section 6)

Functions:
  1. Comprehensive analysis of all experiment results
  2. Generate figures for the discussion section
  3. Generate supplementary material

Output:
  - results/analysis_summary.json
  - results/figures/analysis_*.png
"""
import sys
import json
import pickle
from pathlib import Path
from collections import defaultdict

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.utils import set_seed


def load_all_results() -> Dict:
    """Load all experiment results"""
    results = {}

    # Main experiment results
    main_path = config.RESULTS_DIR / "main_experiment_results.json"
    if main_path.exists():
        with open(main_path, "r", encoding="utf-8") as f:
            results["main"] = json.load(f)
        print(f"  已加载主实验结果")

    # Ablation study results
    ablation_path = config.RESULTS_DIR / "ablation_results.json"
    if ablation_path.exists():
        with open(ablation_path, "r", encoding="utf-8") as f:
            results["ablation"] = json.load(f)
        print(f"  已加载消融实验结果")

    # KG statistics
    kg_stats_path = config.KG_STATS_FILE
    if kg_stats_path.exists():
        with open(kg_stats_path, "r", encoding="utf-8") as f:
            results["kg_stats"] = json.load(f)
        print(f"  已加载 KG 统计信息")

    return results


def compute_improvement_over_baselines(main_results: Dict) -> Dict:
    """Compute GeoTKG's improvement over each baseline"""
    improvements = {}

    for llm_name, baselines in main_results.items():
        if "B5_GeoTKG" not in baselines:
            continue
        our_results = baselines["B5_GeoTKG"]

        imp = {}
        for baseline_name in ["B1_ZeroShot", "B2_BM25", "B3_Dense", "B4_GraphRAG"]:
            if baseline_name not in baselines:
                continue
            bl_results = baselines[baseline_name]

            metric_imp = {}
            for metric in ["Recall@1", "Recall@5", "MRR", "Accuracy"]:
                our_val = our_results.get(metric, 0)
                bl_val = bl_results.get(metric, 0)
                if bl_val > 0:
                    rel_imp = (our_val - bl_val) / bl_val * 100
                else:
                    rel_imp = 0 if our_val == 0 else float("inf")
                metric_imp[metric] = round(rel_imp, 2)
            imp[baseline_name] = metric_imp

        improvements[llm_name] = imp

    return improvements


def analyze_by_difficulty(main_results: Dict, eval_tasks: List[Dict]) -> Dict:
    """Analyze experiment results by difficulty level"""
    return {"note": "Fine-grained difficulty analysis requires per-task logging."}


def generate_discussion_insights(all_results: Dict) -> List[str]:
    """Generate insights for the discussion section"""
    insights = []

    main_results = all_results.get("main", {})

    if main_results:
        # Analyze GeoTKG's average performance
        our_recall1 = []
        our_accuracy = []
        for llm_name, baselines in main_results.items():
            if "B5_GeoTKG" in baselines:
                our_recall1.append(baselines["B5_GeoTKG"].get("Recall@1", 0))
                our_accuracy.append(baselines["B5_GeoTKG"].get("Accuracy", 0))

        if our_recall1:
            avg_recall1 = np.mean(our_recall1)
            avg_accuracy = np.mean(our_accuracy)
            insights.append(
                f"GeoTKG achieves average Recall@1 of {avg_recall1*100:.1f}% "
                f"and Accuracy of {avg_accuracy*100:.1f}% across all LLMs."
            )

        # Analyze relative improvement
        improvements = compute_improvement_over_baselines(main_results)
        for llm_name, imp in improvements.items():
            if "B2_BM25" in imp:
                bm25_imp = imp["B2_BM25"].get("Recall@1", 0)
                insights.append(
                    f"For {llm_name}, GeoTKG improves Recall@1 by {bm25_imp:.1f}% "
                    f"over BM25 baseline."
                )

        # Analyze performance differences across LLMs
        llm_performance = []
        for llm_name, baselines in main_results.items():
            if "B5_GeoTKG" in baselines:
                llm_performance.append((llm_name, baselines["B5_GeoTKG"].get("Recall@1", 0)))
        llm_performance.sort(key=lambda x: -x[1])
        if llm_performance:
            insights.append(
                f"LLM ranking on GeoTKG (Recall@1): "
                + " > ".join([f"{name}({val*100:.1f}%)" for name, val in llm_performance])
            )

    # Ablation study insights
    ablation_results = all_results.get("ablation", {})
    if ablation_results:
        if "w/o_QueryGraph" in ablation_results and "Full (Ours)" in ablation_results:
            diff = (ablation_results["Full (Ours)"].get("Recall@1", 0) -
                    ablation_results["w/o_QueryGraph"].get("Recall@1", 0))
            insights.append(
                f"Query Graph construction contributes {diff*100:.1f}% absolute "
                f"improvement in Recall@1."
            )

        if "w/o_GSD" in ablation_results and "Full (Ours)" in ablation_results:
            diff = (ablation_results["Full (Ours)"].get("Recall@1", 0) -
                    ablation_results["w/o_GSD"].get("Recall@1", 0))
            insights.append(
                f"GSD fine ranking contributes {diff*100:.1f}% absolute improvement "
                f"in Recall@1."
            )

        if "StructureOnly" in ablation_results and "SemanticOnly" in ablation_results:
            struct_r1 = ablation_results["StructureOnly"].get("Recall@1", 0)
            semi_r1 = ablation_results["SemanticOnly"].get("Recall@1", 0)
            insights.append(
                f"Structure similarity (d_struct) alone achieves {struct_r1*100:.1f}% "
                f"while semantic similarity (d_semantic) achieves {semi_r1*100:.1f}% "
                f"Recall@1, showing their complementary nature."
            )

    # KG statistics insights
    kg_stats = all_results.get("kg_stats", {})
    if kg_stats:
        insights.append(
            f"GeoTKG contains {kg_stats.get('num_tools', 0)} tools, "
            f"{kg_stats.get('num_nodes', 0)} nodes, "
            f"{kg_stats.get('num_edges', 0)} edges, "
            f"with average degree of {kg_stats.get('avg_degree', 'N/A')}."
        )

    return insights


def visualize_analysis(all_results: Dict):
    """Analysis visualization"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [WARN] matplotlib 未安装，跳过可视化")
        return

    insights = generate_discussion_insights(all_results)

    # Create the analysis summary figure
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis("off")
    ax.set_title("GeoTKG: Analysis & Discussion Summary", fontsize=14, fontweight="bold")

    y = 0.95
    for i, insight in enumerate(insights):
        ax.text(0.05, y, f"{i+1}. {insight}", fontsize=10,
                transform=ax.transAxes, verticalalignment="top",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8))
        y -= 0.12

    fig_path = config.FIGURES_DIR / "analysis_summary.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  分析总结图保存至: {fig_path}")


def main():
    """Main entry point"""
    set_seed()

    print("\n" + "#" * 60)
    print("# 实验结果分析与讨论")
    print("#" * 60)

    # 1. Load all results
    print("\n[1/4] 加载所有实验结果...")
    all_results = load_all_results()

    # 2. Compute improvements
    print("\n[2/4] 计算提升幅度...")
    if "main" in all_results:
        improvements = compute_improvement_over_baselines(all_results["main"])
        print("\n  GeoTKG vs Baselines (Recall@1 提升率):")
        for llm_name, imp in improvements.items():
            print(f"    {llm_name}:")
            for baseline_name, metric_imp in imp.items():
                print(f"      vs {baseline_name}: {metric_imp['Recall@1']:+.1f}% "
                      f"(Recall@1), {metric_imp['Accuracy']:+.1f}% (Accuracy)")

    # 3. Generate insights
    print("\n[3/4] 生成讨论洞察...")
    insights = generate_discussion_insights(all_results)
    for i, insight in enumerate(insights, 1):
        print(f"  [{i}] {insight}")

    # 4. Save analysis results
    print("\n[4/4] 保存分析结果...")
    analysis_output = {
        "insights": insights,
    }
    if "main" in all_results:
        analysis_output["improvements"] = improvements

    json_path = config.RESULTS_DIR / "analysis_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(analysis_output, f, ensure_ascii=False, indent=2)
    print(f"  分析结果已保存至: {json_path}")

    # Visualization
    try:
        visualize_analysis(all_results)
    except Exception as e:
        print(f"  [WARN] 可视化失败: {e}")

    print("\n" + "#" * 60)
    print("# 分析完成！")
    print("#" * 60)


if __name__ == "__main__":
    main()

