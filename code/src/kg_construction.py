# -*- coding: utf-8 -*-
"""
01_kg_construction.py — GeoTKG knowledge graph construction (paper Section 3)

Functions:
  1. Load 607 QGIS tools from TOML files
  2. Build the ontological knowledge graph (entities + relations)
  3. Quality assurance and statistical analysis
  4. Graph serialization and visualization

Outputs:
  - data/processed/geotkg_graph.pkl      : serialized NetworkX graph
  - results/kg_statistics.json           : graph statistics
  - results/figures/kg_statistics.png    : statistics figure
  - results/figures/kg_subgraph_*.png    : local subgraph visualizations
"""
import sys
import json
import pickle
import random
from pathlib import Path
from collections import Counter, defaultdict
from typing import List, Dict, Optional, Tuple, Set

import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Add the project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.utils import (
    load_all_tools, extract_params_from_text, parse_code_example,
    classify_tool_category, set_seed, save_json, ensure_dir
)


# ==============================
#  Section 3.1: Ontology design
# ==============================

# Entity types
ENTITY_TYPES = [
    "Tool",
    "Parameter",
    "DataType",
    "Category",
    "GeometryType",
]

# Relation types
RELATION_TYPES = [
    "requires_input",
    "produces_output",
    "belongs_to_category",
    "depends_on",
    "alternative_to",
    "parameter_of",
    "has_parameter",
    "has_data_type",
]

# Geometry type set
GEOMETRY_TYPES = {"Point", "Line", "Polygon", "MultiPoint", "MultiLine",
                   "MultiPolygon", "GeometryCollection", "Raster", "Mesh", "PointCloud"}

# Data type set
DATA_TYPES = {"vector", "raster", "table", "file", "directory",
              "boolean", "integer", "float", "string", "enum",
              "crs", "extent", "field", "expression", "coordinate"}


def build_ontology_graph() -> nx.DiGraph:
    """Build the ontology layer (TBox)."""
    G = nx.DiGraph()
    # Add entity type nodes
    for etype in ENTITY_TYPES:
        G.add_node(f"Entity:{etype}", type="EntityType", label=etype)
    # Add relation type edges
    for rtype in RELATION_TYPES:
        G.add_edge(f"Entity:Tool", f"Entity:Parameter", relation=rtype)
    return G


# ==============================
#  Section 3.2: Automatic extraction pipeline
# ==============================

def extract_tool_node(tool_data: Dict) -> Dict:
    """Extract tool node information from tool data."""
    tool_id = tool_data.get("tool_ID", "")
    tool_name = tool_data.get("tool_name", "")
    description = tool_data.get("brief_description", "") or tool_data.get("full_description", "")
    category = classify_tool_category(tool_id)

    return {
        "id": tool_id,
        "name": tool_name,
        "type": "Tool",
        "description": description,
        "category": category,
        "provider": tool_id.split(":")[0] if ":" in tool_id else "unknown",
    }


def extract_parameter_nodes(tool_data: Dict) -> List[Dict]:
    """Extract parameter nodes from tool data."""
    params = []
    param_text = tool_data.get("parameters", "")
    extracted = extract_params_from_text(param_text)

    for p in extracted:
        params.append({
            "id": f"{tool_data.get('tool_ID', '')}:param:{p['name']}",
            "name": p["name"],
            "type": "Parameter",
            "data_type": p["type"],
            "description": p["description"],
            "optional": p["optional"],
        })

    return params


def infer_data_types(param_type: str) -> List[str]:
    """Infer data types from a parameter type."""
    type_lower = param_type.lower()
    for dt in DATA_TYPES:
        if dt in type_lower:
            return [dt]
    if "vector" in type_lower:
        return ["vector"]
    if "raster" in type_lower:
        return ["raster"]
    if "number" in type_lower or "int" in type_lower or "float" in type_lower:
        return ["float"]
    if "string" in type_lower or "text" in type_lower:
        return ["string"]
    if "bool" in type_lower:
        return ["boolean"]
    if "field" in type_lower or "tablefield" in type_lower:
        return ["field"]
    return ["unknown"]


def infer_dependencies(tools: List[Dict]) -> List[Tuple[str, str, str]]:
    """
    Infer dependency relations between tools from their descriptions and parameters.
    For example, a depends_on relation is added when tool A's output types match tool B's input types.
    """
    dependencies = []

    # Build tool input/output profiles
    tool_profiles = {}
    for t in tools:
        tid = t.get("tool_ID", "")
        desc = (t.get("brief_description", "") + " " + t.get("full_description", "")).lower()
        params_text = t.get("parameters", "").lower()

        # Detect input types
        inputs = set()
        if "vector" in params_text or "layer" in params_text:
            inputs.add("vector")
        if "raster" in params_text:
            inputs.add("raster")
        if "point" in params_text:
            inputs.add("point")
        if "line" in params_text:
            inputs.add("line")
        if "polygon" in params_text:
            inputs.add("polygon")

        # Detect output types
        outputs = set()
        if "buffer" in desc or "clip" in desc or "intersection" in desc or "union" in desc or "dissolve" in desc:
            outputs.add("vector")
        if "slope" in desc or "aspect" in desc or "hillshade" in desc or "raster" in desc:
            outputs.add("raster")

        tool_profiles[tid] = {"inputs": inputs, "outputs": outputs}

    # If A's output types match B's input types, add a dependency edge
    for t1 in tools:
        tid1 = t1.get("tool_ID", "")
        for t2 in tools:
            tid2 = t2.get("tool_ID", "")
            if tid1 == tid2:
                continue
            overlap = tool_profiles[tid1]["outputs"] & tool_profiles[tid2]["inputs"]
            if overlap:
                dependencies.append((tid1, tid2, "depends_on"))

    # Detect alternative tools (same provider and similar function descriptions)
    tool_groups = defaultdict(list)
    for t in tools:
        tid = t.get("tool_ID", "")
        provider = tid.split(":")[0] if ":" in tid else "unknown"
        tool_groups[provider].append(t)

    # Add alternative relations (similar function names within the same provider)
    providers_checked = set()
    for t1 in tools:
        tid1 = t1.get("tool_ID", "")
        n1 = t1.get("tool_name", "").lower()
        for t2 in tools:
            tid2 = t2.get("tool_ID", "")
            if tid1 >= tid2:
                continue
            n2 = t2.get("tool_name", "").lower()
            # If names are similar and not the same tool
            if n1 and n2 and (n1 in n2 or n2 in n1) and tid1.split(":")[0] != tid2.split(":")[0]:
                dependencies.append((tid1, tid2, "alternative_to"))

    return dependencies


def build_geotkg(tools: List[Dict]) -> nx.DiGraph:
    """
    Build the GeoTKG knowledge graph (ABox + TBox).

    Entity nodes:
      - Tool: QGIS processing tool
      - Parameter: input/output parameter of a tool
      - DataType: data type
      - Category: tool category
      - GeometryType: geometry type

    Relation edges:
      - has_parameter: Tool -> Parameter
      - requires_input: Tool -> DataType
      - produces_output: Tool -> DataType
      - belongs_to_category: Tool -> Category
      - depends_on: Tool -> Tool
      - alternative_to: Tool -> Tool
    """
    G = nx.DiGraph()
    print("=" * 60)
    print("构建 GeoTKG 知识图谱")
    print("=" * 60)

    # Step 1: Add tool nodes
    print(f"\n[Step 1] 添加 {len(tools)} 个工具节点...")
    categories = set()
    for t in tools:
        node = extract_tool_node(t)
        G.add_node(
            node["id"],
            **node,
        )
        categories.add(node["category"])

    # Step 2: Add category nodes
    print(f"[Step 2] 添加 {len(categories)} 个类别节点...")
    for cat in sorted(categories):
        G.add_node(f"Category:{cat}", type="Category", label=cat, name=cat)

    # Step 3: Add parameter nodes and relations
    print("[Step 3] 添加参数节点和关系...")
    param_count = 0
    for t in tools:
        tid = t.get("tool_ID", "")
        params = extract_parameter_nodes(t)
        for p in params:
            G.add_node(p["id"], **p)
            G.add_edge(tid, p["id"], relation="has_parameter")
            param_count += 1

            # Link data types to the parameter
            data_types = infer_data_types(p.get("data_type", ""))
            for dt in data_types:
                dt_node = f"DataType:{dt}"
                if not G.has_node(dt_node):
                    G.add_node(dt_node, type="DataType", label=dt, name=dt)
                G.add_edge(p["id"], dt_node, relation="has_data_type")

    print(f"  添加 {param_count} 个参数节点")

    # Step 4: Add belongs_to_category relations
    print("[Step 4] 添加类别归属关系...")
    for t in tools:
        tid = t.get("tool_ID", "")
        cat = classify_tool_category(tid)
        cat_node = f"Category:{cat}"
        if G.has_node(cat_node):
            G.add_edge(tid, cat_node, relation="belongs_to_category")

    # Step 5: Infer inter-tool dependency relations
    print("[Step 5] 推断工具间依赖关系...")
    deps = infer_dependencies(tools)
    dep_edge_count = Counter()
    for src, tgt, rel in deps:
        if G.has_node(src) and G.has_node(tgt):
            G.add_edge(src, tgt, relation=rel)
            dep_edge_count[rel] += 1
    for rel, cnt in dep_edge_count.items():
        print(f"  添加 {cnt} 条 {rel} 关系")

    print(f"\n{'='*60}")
    print(f"知识图谱构建完成！")
    print(f"  节点数: {G.number_of_nodes()}")
    print(f"  边数: {G.number_of_edges()}")
    print(f"{'='*60}")

    return G


# ==============================
#  Section 3.3: Quality assurance
# ==============================

def compute_kg_statistics(G: nx.DiGraph) -> Dict:
    """Compute knowledge graph statistics."""
    stats = {}

    # Basic statistics
    stats["num_nodes"] = G.number_of_nodes()
    stats["num_edges"] = G.number_of_edges()

    # Node counts by type
    node_types = Counter()
    for _, data in G.nodes(data=True):
        t = data.get("type", "Unknown")
        node_types[t] += 1
    stats["node_types"] = dict(node_types)

    # Edge counts by relation type
    edge_types = Counter()
    for _, _, data in G.edges(data=True):
        r = data.get("relation", "Unknown")
        edge_types[r] += 1
    stats["edge_types"] = dict(edge_types)

    # Tool node statistics
    tool_nodes = [n for n, d in G.nodes(data=True) if d.get("type") == "Tool"]
    stats["num_tools"] = len(tool_nodes)

    if len(tool_nodes) > 0:
        # Average degree
        degrees = [G.degree(n) for n in tool_nodes]
        stats["avg_degree"] = round(np.mean(degrees), 2)
        stats["max_degree"] = max(degrees)
        stats["min_degree"] = min(degrees)

        # Clustering coefficient (computed on the undirected version)
        G_undirected = G.to_undirected()
        clustering_coeffs = list(nx.clustering(G_undirected, nodes=tool_nodes).values())
        stats["avg_clustering_coefficient"] = round(np.mean(clustering_coeffs), 4)

        # Graph diameter estimate (on the largest weakly connected component)
        if nx.is_weakly_connected(G):
            try:
                stats["diameter"] = nx.diameter(G.to_undirected())
            except:
                stats["diameter"] = None
        else:
            wcc = max(nx.weakly_connected_components(G), key=len)
            subG = G.subgraph(wcc).to_undirected()
            stats["diameter"] = nx.diameter(subG) if nx.is_connected(subG) else None
            stats["num_weak_components"] = nx.number_weakly_connected_components(G)

        # Density
        stats["graph_density"] = round(nx.density(G), 6)

        # Average number of parameters per tool
        params_per_tool = []
        for n in tool_nodes:
            param_count = sum(1 for _, _, d in G.out_edges(n, data=True)
                            if d.get("relation") == "has_parameter")
            params_per_tool.append(param_count)
        stats["avg_params_per_tool"] = round(np.mean(params_per_tool), 2)

    return stats


def print_kg_statistics(stats: Dict):
    """Print knowledge graph statistics."""
    print("\n" + "=" * 60)
    print("GeoTKG 知识图谱统计")
    print("=" * 60)
    print(f"总节点数:          {stats['num_nodes']}")
    print(f"总边数:            {stats['num_edges']}")
    print(f"工具节点数:        {stats['num_tools']}")
    print(f"平均度:            {stats.get('avg_degree', 'N/A')}")
    print(f"图密度:            {stats.get('graph_density', 'N/A')}")
    print(f"平均聚类系数:      {stats.get('avg_clustering_coefficient', 'N/A')}")
    print(f"平均参数量/工具:   {stats.get('avg_params_per_tool', 'N/A')}")
    print(f"\n节点类型分布:")
    for t, c in sorted(stats.get("node_types", {}).items()):
        print(f"  {t}: {c}")
    print(f"\n关系类型分布:")
    for r, c in sorted(stats.get("edge_types", {}).items()):
        print(f"  {r}: {c}")
    print("=" * 60)


def save_kg_stats(stats: Dict):
    """Save KG statistics to JSON."""
    save_json(stats, config.KG_STATS_FILE)
    print(f"\nKG 统计已保存至: {config.KG_STATS_FILE}")


# ==============================
#  Section 3.4: Visualization
# ==============================

def visualize_kg_statistics(stats: Dict):
    """Generate knowledge graph statistics visualizations."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("GeoTKG Knowledge Graph Statistics", fontsize=16, fontweight="bold")

    # 1. Node type distribution
    ax1 = axes[0, 0]
    node_types = stats.get("node_types", {})
    types = list(node_types.keys())
    counts = list(node_types.values())
    colors = plt.cm.Set3(np.linspace(0, 1, len(types)))
    bars = ax1.bar(types, counts, color=colors)
    ax1.set_title("Node Type Distribution")
    ax1.set_ylabel("Count")
    ax1.tick_params(axis="x", rotation=45)
    for bar, count in zip(bars, counts):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 str(count), ha="center", va="bottom", fontsize=9)

    # 2. Relation type distribution
    ax2 = axes[0, 1]
    edge_types = stats.get("edge_types", {})
    if edge_types:
        relations = list(edge_types.keys())
        e_counts = list(edge_types.values())
        colors2 = plt.cm.Set2(np.linspace(0, 1, len(relations)))
        bars2 = ax2.barh(relations, e_counts, color=colors2)
        ax2.set_title("Relation Type Distribution")
        ax2.set_xlabel("Count")
        for bar, count in zip(bars2, e_counts):
            ax2.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                     str(count), ha="left", va="center", fontsize=9)

    # 3. Provider distribution
    ax3 = axes[1, 0]
    if "node_types" in stats and "Tool" in node_types:
        providers = ["native", "gdal", "grass7", "qgis", "pdal", "saga", "other"]
        p_counts = []
        for p in providers:
            # approximate from the full stats
            pass
        ax3.text(0.5, 0.5, "See kg_statistics.json\nfor detailed provider breakdown",
                 ha="center", va="center", transform=ax3.transAxes, fontsize=12)
    ax3.set_title("Provider Distribution")

    # 4. Degree distribution
    ax4 = axes[1, 1]
    ax4.text(0.5, 0.5, "See subgraph visualizations\nin results/figures/",
             ha="center", va="center", transform=ax4.transAxes, fontsize=12)
    ax4.set_title("Sample Subgraph Visualizations")

    plt.tight_layout()
    stats_plot_path = config.FIGURES_DIR / "kg_statistics.png"
    plt.savefig(stats_plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"统计图已保存至: {stats_plot_path}")


def visualize_subgraph(G: nx.DiGraph, center_tool: str, radius: int = 1,
                        filename: str = "kg_subgraph_sample.png"):
    """Visualize the local subgraph of a tool node."""
    if center_tool not in G:
        print(f"  [WARN] 工具 {center_tool} 不在图中")
        return

    # Extract subgraph
    neighbors = set(nx.single_source_shortest_path_length(G, center_tool, cutoff=radius).keys())
    subG = G.subgraph(neighbors)

    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    fig.suptitle(f"GeoTKG Subgraph: {center_tool} (radius={radius})", fontsize=14, fontweight="bold")

    # Node color by type
    color_map = {
        "Tool": "#FF6B6B",
        "Parameter": "#4ECDC4",
        "DataType": "#45B7D1",
        "Category": "#FFA07A",
        "EntityType": "#98D8C8",
    }
    node_colors = []
    node_sizes = []
    for n in subG.nodes():
        ntype = subG.nodes[n].get("type", "Unknown")
        node_colors.append(color_map.get(ntype, "#95A5A6"))
        if ntype == "Tool":
            node_sizes.append(800)
        elif ntype == "Parameter":
            node_sizes.append(400)
        else:
            node_sizes.append(300)

    # Layout
    pos = nx.spring_layout(subG, k=1.5, iterations=50, seed=42)

    # Draw
    nx.draw_networkx_nodes(subG, pos, node_color=node_colors, node_size=node_sizes, alpha=0.9)
    nx.draw_networkx_edges(subG, pos, alpha=0.5, arrows=True, arrowsize=10, edge_color="#666666")

    # Short labels
    labels = {}
    for n in subG.nodes():
        node_type = subG.nodes[n].get("type", "")
        if node_type == "Tool":
            labels[n] = subG.nodes[n].get("name", n.split(":")[-1])
        elif node_type == "Parameter":
            labels[n] = subG.nodes[n].get("name", n.split(":")[-1])
        elif node_type == "DataType":
            labels[n] = subG.nodes[n].get("label", n.split(":")[-1])
        elif node_type == "Category":
            labels[n] = subG.nodes[n].get("label", n.split(":")[-1])
        else:
            labels[n] = n.split(":")[-1] if ":" in n else n

    nx.draw_networkx_labels(subG, pos, labels, font_size=7, font_weight="bold")

    # Legend
    legend_elements = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#FF6B6B",
                   markersize=10, label="Tool"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#4ECDC4",
                   markersize=10, label="Parameter"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#45B7D1",
                   markersize=10, label="DataType"),
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFA07A",
                   markersize=10, label="Category"),
    ]
    ax.legend(handles=legend_elements, loc="upper right", fontsize=10)
    ax.axis("off")

    save_path = config.FIGURES_DIR / filename
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"子图可视化已保存至: {save_path}")


# ==============================
#  Main pipeline
# ==============================

def main():
    """Main pipeline: load tools -> build KG -> statistics -> visualize."""
    set_seed()

    print("\n" + "#" * 60)
    print("# GeoTKG 知识图谱构建")
    print("#" * 60)

    # 1. Load tools
    print("\n[1/4] 加载 QGIS 工具 TOML 文档...")
    tools = load_all_tools()
    print(f"  成功加载 {len(tools)} 个工具")

    # 2. Build the knowledge graph
    print("\n[2/4] 构建 GeoTKG 知识图谱...")
    G = build_geotkg(tools)

    # Save the graph
    with open(config.KG_CACHE_FILE, "wb") as f:
        pickle.dump(G, f)
    print(f"\n  图谱已缓存至: {config.KG_CACHE_FILE}")

    # 3. Statistics
    print("\n[3/4] 计算知识图谱统计指标...")
    stats = compute_kg_statistics(G)
    print_kg_statistics(stats)
    save_kg_stats(stats)

    # 4. Visualization
    print("\n[4/4] 生成可视化...")
    visualize_kg_statistics(stats)

    # Visualize subgraphs for a few representative tools
    sample_tools = ["native:buffer", "native:clip", "native:intersection",
                    "gdal:dissolve", "qgis:slope"]
    for st in sample_tools:
        fname = f"kg_subgraph_{st.replace(':', '_')}.png"
        visualize_subgraph(G, st, radius=1, filename=fname)

    print("\n" + "#" * 60)
    print("# GeoTKG 构建完成！")
    print("#" * 60)

    return G


if __name__ == "__main__":
    G = main()

