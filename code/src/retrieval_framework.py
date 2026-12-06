# -*- coding: utf-8 -*-
"""
02_retrieval_framework.py — Subgraph Retrieval Framework (Paper Section 4)

Functions:
  1. Query Graph Construction (Section 4.2)
  2. Coarse Filtering (Section 4.3)
  3. Fine Ranking with GSD (Section 4.4)
  4. Constrained Prompt Generation (Section 4.5)

Core algorithm:
  - Graph Semantic Distance (GSD) = α * d_struct + (1-α) * d_semantic
"""
import sys
import json
import pickle
import math
import re
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict, Counter

import networkx as nx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.utils import (
    call_llm, set_seed, save_json, load_json, compute_recall_at_k, compute_mrr
)


def _parse_json_object(response: str) -> Dict:
    """Robustly parse a JSON object from an LLM response (tolerant of markdown fences / leading/trailing text / bare arrays)."""
    if not response:
        return {}
    text = response.strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if m:
        text = m.group(1)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else {}
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


# ==============================
#  Section 4.2: Query Graph Construction
# ==============================

_CORE_OP_GROUPS = {
    "slope", "aspect", "hillshade", "dissolve", "polygonize", "rastercalc",
    "intersection", "buffer", "clip", "union", "difference", "reclassify",
    "zonalstatistics", "rasterize", "merge", "densify", "fixgeo",
    "join_by_location", "join_by_field", "heatmap", "contour", "idw", "tin",
    "shortestpath", "viewshed", "reproject",
}


def _longtail_op_names() -> str:
    """Long-tail equivalence groups -> LLM-friendly canonical operation names (strip r_/v_/i_/pdal_/net_ prefixes + underscores to spaces)."""
    names = []
    for gid in sorted(config.TOOL_EQUIVALENCE_GROUPS):
        if gid in _CORE_OP_GROUPS:
            continue
        name = gid
        for prefix in ("r_", "v_", "i_", "pdal_", "net_"):
            if name.startswith(prefix):
                name = name[len(prefix):]
                break
        names.append(name.replace("_", " "))
    return ", ".join(names)


class QueryGraphBuilder:
    """Query graph builder: extract semantic elements from a natural-language task description and build a query graph."""

    # Canonical GIS operation vocabulary: core operations + long-tail equivalence groups
    # (generated dynamically to avoid maintaining two places by hand).
    # Used to normalize implicit/paraphrased operation descriptions back to standard names.
    CANONICAL_OPS = (
        "buffer, clip, intersection, union, dissolve, difference, "
        "slope, aspect, hillshade, reclassify, raster calculator, "
        "polygonize, rasterize, zonal statistics, merge, densify, "
        "fix geometries, join, join by location, join by field, "
        "heatmap (kernel density), contour, interpolate, idw, tin, "
        "shortest path (network analysis), viewshed, reproject, "
        + _longtail_op_names()
    )

    def __init__(self, llm_name: str = "GPT-4o"):
        self.llm_name = llm_name

    def extract_semantic_elements(self, task_description: str) -> Dict:
        """
        Step 1: Use an LLM to extract the task's semantic elements
        - Input data type
        - Target output type
        - Operation intent (normalized to a canonical GIS operation name, handling implicit/paraphrased tasks)
        - Key entities
        - Constraints
        """
        prompt = f"""Analyze the following geospatial task and extract semantic elements.
Task: {task_description}

IMPORTANT — operation_intent normalization: the task may describe operations in
vague or paraphrased language. You MUST map any such wording to its canonical GIS
operation name by *function* (what the operation does), not by surface wording. If no
operation in the vocabulary below clearly matches, output the closest canonical name.

Standard operation vocabulary (output the canonical name from this list):
{self.CANONICAL_OPS}

Please extract:
1. Input data type(s) (e.g., vector, raster, point cloud)
2. Geometry type(s) (e.g., Point, Line, Polygon)
3. Target output type(s)
4. Operation intent: canonical operation name(s) from the vocabulary above,
   comma-separated if multiple (e.g. "buffer" or "slope, aspect")
5. Key entities mentioned
6. Any constraints or parameters mentioned
7. is_composite: a boolean. Set true when the task needs MULTIPLE distinct GIS
   operations chained together (e.g. site selection, service-area analysis,
   nearest-facility routing), not just one operation.

Respond in JSON format with keys: input_data_type, geometry_type, target_output_type, operation_intent, key_entities, constraints, is_composite
"""
        response = call_llm(prompt, self.llm_name)
        elements = _parse_json_object(response)
        if not elements:
            return {
                "input_data_type": "vector",
                "geometry_type": "Polygon",
                "target_output_type": "vector",
                "operation_intent": "unknown",
                "key_entities": [],
                "constraints": {},
                "is_composite": False,
            }
        # Normalize field types: a real LLM may return arrays/nested structures, so flatten them to scalar strings
        for key in ("input_data_type", "geometry_type", "target_output_type", "operation_intent"):
            val = elements.get(key)
            if isinstance(val, (list, tuple)):
                elements[key] = ", ".join(str(v) for v in val) if val else ""
            elif val is None:
                elements[key] = ""
        if not isinstance(elements.get("key_entities"), list):
            elements["key_entities"] = []
        if not isinstance(elements.get("constraints"), dict):
            elements["constraints"] = {}
        # Normalize is_composite to bool (tolerant of string forms like "true"/"True"/1)
        _comp = elements.get("is_composite", False)
        elements["is_composite"] = (
            _comp is True
            or (isinstance(_comp, str) and _comp.strip().lower() in ("true", "yes", "1"))
            or _comp == 1
        )
        return elements

    def decompose_task(self, task_description: str) -> Dict:
        """High-level task -> ordered sequence of GIS sub-operations (each step with purpose and parameters).

        First identify the task type (site selection / nearest facility / service area / routing / ...),
        then decompose it into 2-4 key sub-operations in a targeted way, instead of piling many
        generic operations into an indiscriminate mix.
        Returns {task_type, steps: [{operation, purpose, params}]}.
        """
        prompt = f"""This geospatial task likely needs MULTIPLE GIS operations chained
together, not a single operation. First identify the high-level task type (e.g.
site selection, nearest facility, service area, routing, terrain analysis), then
decompose it into the FEWEST essential sub-operations (2 to 4, no more), ordered by
execution. Prefer canonical names from the vocabulary below; if a needed operation
is not listed, output the closest canonical name.

Canonical vocabulary:
{self.CANONICAL_OPS}

Task: {task_description}

Respond in JSON with keys:
- "task_type": a short high-level category
- "steps": an ordered list, each with "operation" (canonical name), "purpose"
  (one sentence on what it does for this task), "params" (object of key parameters)

Example for "select a suitable site within 5 km":
{{"task_type": "site selection",
  "steps": [
    {{"operation": "buffer", "purpose": "delineate the 5 km search area", "params": {{"distance": "5 km"}}}},
    {{"operation": "select by location", "purpose": "keep candidate points inside the buffer", "params": {{}}}},
    {{"operation": "join by location", "purpose": "attach area attributes to candidates", "params": {{}}}}
  ]}}"""
        response = call_llm(prompt, self.llm_name)
        obj = _parse_json_object(response)
        steps = obj.get("steps", [])
        if isinstance(steps, dict):
            steps = [steps]
        clean_steps = []
        for s in steps:
            if isinstance(s, str):
                clean_steps.append({"operation": s, "purpose": "", "params": {}})
            elif isinstance(s, dict) and s.get("operation"):
                clean_steps.append({
                    "operation": str(s.get("operation")).strip(),
                    "purpose": str(s.get("purpose", "")).strip(),
                    "params": s.get("params", {}) or {},
                })
        return {
            "task_type": str(obj.get("task_type", "")).strip(),
            "steps": clean_steps,
        }

    def build_query_graph(self, semantic_elements: Dict) -> nx.DiGraph:
        """
        Step 2: Build the query graph Q_G from semantic elements

        The query graph contains:
        - InputData node: input data type
        - Operation node: operation intent
        - OutputData node: output data type
        - Semantic relation edges between nodes
        """
        QG = nx.DiGraph()

        # Add the input data node
        input_type = semantic_elements.get("input_data_type", "vector")
        input_node = f"Query:Input:{input_type}"
        QG.add_node(input_node, type="InputData", label=input_type, query=True)

        # Add the operation node
        operation = semantic_elements.get("operation_intent", "unknown")
        op_node = f"Query:Operation:{operation}"
        QG.add_node(op_node, type="Operation", label=operation, query=True,
                    constraints=semantic_elements.get("constraints", {}))

        # Add the output data node
        output_type = semantic_elements.get("target_output_type", "vector")
        output_node = f"Query:Output:{output_type}"
        QG.add_node(output_node, type="OutputData", label=output_type, query=True)

        # Add relation edges
        QG.add_edge(input_node, op_node, relation="requires_input", query=True)
        QG.add_edge(op_node, output_node, relation="produces_output", query=True)

        # Add geometry type information
        geometry = semantic_elements.get("geometry_type", "") or ""
        if geometry:
            geo_node = f"Query:Geometry:{geometry}"
            QG.add_node(geo_node, type="GeometryType", label=geometry, query=True)
            QG.add_edge(input_node, geo_node, relation="has_geometry", query=True)

        return QG

    def process(self, task_description: str) -> Tuple[nx.DiGraph, Dict]:
        """Full pipeline: extract semantic elements -> build the query graph."""
        elements = self.extract_semantic_elements(task_description)
        qg = self.build_query_graph(elements)
        # Attach the full task text to the query graph for multi-intent/multi-entity matching in coarse filtering
        qg.graph["task_description"] = task_description
        return qg, elements


# ==============================
#  Section 4.3: Coarse Filtering
# ==============================

class CoarseFilter:
    """Coarse filtering stage: entity-type matching + first-order neighborhood expansion."""

    def __init__(self, kg: nx.DiGraph, use_type_filter: bool = True):
        self.kg = kg
        # Whether to enable type-consistency filtering (point-cloud exclusion + strict type pruning; ablation switch)
        self.use_type_filter = use_type_filter
        # Precompute type labels of tool nodes
        self.tool_nodes = [n for n, d in kg.nodes(data=True) if d.get("type") == "Tool"]
        self.tool_categories = {}
        for n in self.tool_nodes:
            cat = kg.nodes[n].get("category", "")
            self.tool_categories[n] = cat

    # Mapping from Chinese/English operation intents to tool keywords (used for multi-intent matching)
    INTENT_KEYWORDS = {
        "buffer": ["缓冲", "buffer"],
        "clip": ["裁剪", "clip", "cut", "切割"],
        "intersection": ["相交", "交集", "intersection", "overlay"],
        "union": ["联合", "合并几何", "union"],
        "dissolve": ["融合", "dissolve"],
        "difference": ["差分", "擦除", "差异", "difference"],
        "slope": ["坡度", "slope"],
        "aspect": ["坡向", "aspect"],
        "hillshade": ["山影", "晕渲", "hillshade"],
        "reclassify": ["重分类", "reclassif"],
        "rastercalc": ["栅格计算", "raster calculator", "raster calc"],
        "polygonize": ["矢量化", "栅格转矢量", "转矢量", "矢量多边形", "polygonize", "raster to vector"],
        "rasterize": ["栅格化", "矢量转栅格", "rasterize"],
        "zonalstat": ["分区统计", "zonal", "统计", "statist", "statistics"],
        "merge": ["合并", "merge"],
        "dissolve": ["融合", "溶解", "dissolve"],
        "densify": ["加密", "densify"],
        "fixgeo": ["修复几何", "fix geometr"],
        "join": ["连接", "join"],
        "join_by_location": ["空间连接", "按空间位置", "空间位置", "joinbylocation", "joinattributesbylocation"],
        "join_by_field": ["属性表", "joinattributestable"],
        "heatmap": ["核密度", "热力", "heatmap", "kernel density"],
        "contour": ["等高线", "contour"],
        "interpolate": ["插值", "interpolat", "kriging"],
        "idw": ["反距离加权", "idw", "idwinterpolation"],
        "tin": ["不规则三角网", "三角网", "tin", "tininterpolation", "triangular", "mesh"],
        "network": ["最短路径", "网络分析", "shortest path", "shortestpath", "shortest"],
        "view": ["可视域", "viewshed", "可视分析"],
        "project": ["投影", "project", "reproject"],
        # ===== Long-tail operations (grass7/pdal/3d; cover niche algorithms so coarse
        # filtering does not fail on the long tail) =====
        # Note: English keywords must be pure [a-z0-9_]+ (they are used by
        # _extract_intent_terms for tool-ID substring matching), so tool names containing
        # dots/colons (e.g. r.mode, pdal:clip) must be split into pure alphabetic words.
        "watershed": ["watershed", "流域", "分水岭", "集水区"],
        "stream_extract": ["stream", "河网", "水系", "水流"],
        "cost_distance": ["cost", "成本距离", "代价"],
        "topidx": ["topidx", "topographic", "湿度指数", "湿度"],
        "voronoi": ["voronoi", "thiessen", "泰森"],
        "delaunay": ["delaunay", "triangulation", "德劳内", "三角网"],
        "generalize": ["generalize", "线简化", "简化"],
        "pointcloud_filter": ["filter", "点云滤波", "滤波"],
        "pointcloud_density": ["density", "点云密度", "密度估计"],
        "pointcloud_boundary": ["boundary", "点云边界", "边界提取"],
        "basins_fill": ["basins", "depression", "洼地", "填洼", "坑穴"],
        "drain": ["drain", "流向", "排水"],
        "grow_distance": ["grow", "距离增长"],
        "raster_neighbors": ["neighbors", "邻域分析", "邻域"],
        "raster_resample": ["resample", "重采样"],
        "raster_texture": ["texture", "纹理"],
        "net_alloc": ["alloc", "网络分配", "资源分配"],
        "net_distance": ["distance", "网络距离"],
        "net_centrality": ["centrality", "中心性", "网络中心性"],
        "topology_clean": ["clean", "拓扑清理", "拓扑", "清理"],
        "hull": ["hull", "凸包", "凸壳"],
        "parallel": ["parallel", "平行线", "平行"],
        "spline_interp": ["spline", "rst", "样条", "曲面插值"],
        "image_segment": ["segment", "影像分割", "分割"],
        "pansharpen": ["pansharpen", "全色锐化", "锐化"],
        "tasscap": ["tasscap", "tasseled", "缨帽"],
        "emissivity": ["emissivity", "发射率"],
        "biomass": ["biomass", "生物量"],
        "pdal_clip": ["clip", "点云裁剪"],
        "pdal_merge": ["merge", "点云合并"],
        "pdal_reproject": ["reproject", "点云重投影"],
        "pdal_thin": ["thin", "decimate", "点云抽稀", "抽稀"],
        "pdal_exportraster": ["exportraster", "点云栅格化", "点云转栅格"],
        "pdal_info": ["info", "点云信息", "查看点云"],
        "pdal_tile": ["tile", "点云分块", "分块"],
        "pdal_createcopc": ["createcopc", "copc", "点云打包"],
        "tessellate": ["tessellate", "三角化", "镶嵌"],
        "r_clump": ["clump", "连通域", "连通"],
        "r_fillnulls": ["fillnulls", "空值填充", "填补空值"],
        "r_mode": ["mode", "众数", "多数滤波"],
        "r_patch": ["patch", "栅格拼接"],
        "r_plane": ["plane", "平面拟合", "拟合平面"],
        "r_random_surface": ["random", "随机表面"],
        "r_rescale": ["rescale", "重缩放", "数值拉伸"],
        "r_series": ["series", "栅格序列", "多时相"],
        "r_spreadpath": ["spread", "扩散路径", "传播路径"],
        "r_statistics": ["statistics", "栅格统计"],
        "r_to_vect": ["vect", "栅格转矢量"],
        "r_surf_area": ["surf", "area", "表面积"],
        "v_cluster": ["cluster", "聚类", "矢量聚类"],
        "v_distance": ["distance", "矢量距离", "要素距离"],
        "v_drape": ["drape", "贴附", "高程采样"],
        "v_extrude": ["extrude", "拉伸", "三维拉伸"],
        "v_neighbors": ["neighbors", "矢量邻域"],
        "v_outlier": ["outlier", "异常值", "离群"],
        "v_patch": ["patch", "矢量拼接"],
        "v_sample": ["sample", "矢量采样", "随机抽取"],
        "v_split": ["split", "矢量分割"],
        "v_to_rast": ["rast", "矢量转栅格"],
        "v_transform": ["transform", "仿射变换", "线性变换"],
        "v_vect_stats": ["stats", "vect", "矢量统计"],
        "i_albedo": ["albedo", "反照率"],
        "i_fft": ["fft", "fourier", "傅里叶", "频率域"],
        "i_mosaic": ["mosaic", "影像镶嵌", "镶嵌"],
        "i_landsat_acca": ["landsat", "acca", "云检测"],
        "i_rgb_his": ["rgb", "his", "颜色空间", "色相"],
        "i_topo_corr": ["topo", "corr", "地形校正"],
        "pdal_assignproj": ["assignprojection", "赋投影", "指定坐标系"],
        "pdal_convertformat": ["convertformat", "点云格式", "格式转换"],
        "pdal_exportrastertin": ["exportrastertin", "点云三角化"],
        "pdal_exportvector": ["exportvector", "点云转矢量"],
        "pdal_vpc": ["virtualpointcloud", "vpc", "虚拟点云"],
    }

    # Synonym operation mapping: in implicit tasks "merge" often corresponds to the GT
    # union tool (qgis:union), and vice versa. When expanding intent keys, add synonymous keys
    # too, to avoid missing recall from surface-level mismatches.
    INTENT_SYNONYMS = {
        "merge": {"union"},
        "union": {"merge"},
    }

    # English stopwords: when falling back to extracting words from the query text, filter out
    # generic words (articles/prepositions/generic verbs/generic data words) and keep only
    # discriminating operation words (fill/near-black/roughness/grid/sieve...).
    STOPWORDS = {
        "the", "a", "an", "of", "to", "in", "on", "by", "at", "as", "is", "it", "or",
        "and", "for", "with", "from", "into", "that", "this", "are", "was", "were",
        "each", "its", "their", "one", "two", "all", "any", "some", "based", "given",
        "create", "perform", "compute", "calculate", "apply", "convert", "generate", "use",
        "using", "given", "target", "source", "specified", "multiple", "several", "single", "new",
        "data", "layer", "layers", "map", "maps", "cells", "cell", "values", "value",
        "result", "results", "input", "output", "raster", "vector", "image", "images",
        "features", "feature", "point", "points", "line", "lines", "polygon", "polygons",
    }

    # ===== Approach A: normalize LLM structured intent -> canonical intent keys =====
    # The operation_intent extracted by a real LLM (DeepSeek, etc.) is often a variant with
    # modifiers/underscores/spaces, e.g. "buffer_analysis", "Buffer analysis",
    # "clip and intersection", "slope calculation", which does not exactly match the canonical
    # words in KG tool names/descriptions (buffer, clip, intersection...). It must be normalized
    # to the canonical keys of INTENT_KEYWORDS to serve as the "structured input" for coarse
    # filtering / intent signals.

    @staticmethod
    def _normalize_llm_intent(llm_intent) -> Set[str]:
        """Normalize the LLM-extracted operation_intent text into a set of canonical intent keys.

        Handles variants such as buffer_analysis / Buffer analysis / clip and intersection /
        slope calculation: lowercased, with underscores/hyphens converted to spaces, then
        substring-matched against the canonical keys and English keywords of INTENT_KEYWORDS.
        """
        if not llm_intent:
            return set()
        text = str(llm_intent).lower().replace("_", " ").replace("-", " ")
        keys = set()
        for intent_name, keywords in CoarseFilter.INTENT_KEYWORDS.items():
            if intent_name in text:
                keys.add(intent_name)
                continue
            for kw in keywords:
                kwl = kw.lower()
                is_ascii = kwl.isascii()
                if ((is_ascii and len(kwl) > 2) or (not is_ascii and len(kwl) >= 2)) and kwl in text:
                    keys.add(intent_name)
                    break
        return keys

    @staticmethod
    def _llm_intents_from_query_graph(query_graph: nx.DiGraph) -> Set[str]:
        """Read the LLM structured operation intent from the query graph's Operation nodes and normalize it into a set of intent keys (Approach A)."""
        intent_keys = set()
        if query_graph is None:
            return intent_keys
        for n, data in query_graph.nodes(data=True):
            if data.get("type") != "Operation":
                continue
            llm_intent = data.get("label", "")
            intent_keys |= CoarseFilter._normalize_llm_intent(llm_intent)
        return intent_keys

    @staticmethod
    def _expand_intent_keys(keys: Set[str]) -> Set[str]:
        """Expand a set of canonical intent keys into a set of matching terms (canonical keys + each key's English keywords).

        Ensures zonalstat -> {"zonalstat", "zonal", "statist", "statistics"}, so the expanded
        terms can hit substrings in tool IDs/names (e.g. grass7_r.stats.zonal). Also expands
        synonym keys via INTENT_SYNONYMS (merge<->union) to avoid missing recall from
        surface-level misalignment in implicit tasks.
        """
        expanded_keys = set(keys)
        for key in keys:
            expanded_keys |= CoarseFilter.INTENT_SYNONYMS.get(key, set())
        terms = set()
        for key in expanded_keys:
            terms.add(key)
            for kw in CoarseFilter.INTENT_KEYWORDS.get(key, ()):
                if re.fullmatch(r"[a-z0-9_]+", kw.lower()):
                    terms.add(kw.lower())
        terms.discard("")
        return terms

    @staticmethod
    def _extract_intent_terms(query_graph: nx.DiGraph) -> Set[str]:
        """Intent signal = full-text lexical scan ∪ query-graph LLM structured intent (Approach A).

        The full-text scan (INTENT_KEYWORDS substring matching) ensures multi-intent and Chinese
        tasks are all hit, and the LLM's operation_intent extracted from Operation nodes
        (normalized + keyword expansion) is joined in as the "structured input", covering cases
        where the canonical word does not appear verbatim in the full text but the LLM has
        recognized the intent. The union ensures that when the LLM misses one intent (e.g.
        "buffer and clip" missing zonalstat), full-text lexical matching still provides a
        fallback, preventing the structural signal from dropping tools.
        """
        intent_terms = set()
        task_text = query_graph.graph.get("task_description", "")
        task_lower = task_text.lower()
        for intent_name, keywords in CoarseFilter.INTENT_KEYWORDS.items():
            if any(kw.lower() in task_lower for kw in keywords):
                # Add the intent's English name (e.g. intersection) to match English tool IDs
                intent_terms.add(intent_name)
                # Also add the English keywords in the list (buffer, clip, etc.), dropping non-pure-English words
                for kw in keywords:
                    if re.fullmatch(r"[a-z0-9_]+", kw.lower()):
                        intent_terms.add(kw.lower())
        # Join in the LLM structured intent (query-graph Operation node -> normalized keys -> expanded keywords)
        llm_keys = CoarseFilter._llm_intents_from_query_graph(query_graph)
        if llm_keys:
            intent_terms |= CoarseFilter._expand_intent_keys(llm_keys)
        # Fallback: extract English words from the query text (len > 2 and not a stopword) to
        # cover tool operations not covered by INTENT_KEYWORDS (e.g. fill no-data, near-black,
        # roughness, grid average, sieve), preventing many core tools from failing recall due to
        # an incomplete coarse-filter vocabulary.
        for w in re.findall(r"[a-z][a-z0-9\-]*", task_lower):
            if len(w) > 2 and w not in CoarseFilter.STOPWORDS:
                intent_terms.add(w)
        intent_terms.discard("")
        return intent_terms

    @staticmethod
    def _canonical_intent_keys(query_graph: nx.DiGraph) -> Set[str]:
        """Return only canonical intent keys (keys of INTENT_KEYWORDS), without English-word fallback noise.

        Used by the structure signal: full-text lexically matched intent keys ∪ LLM-normalized
        intent keys, for exact alignment with tool-ID tails/names, avoiding the generic words
        (expand/outward/overlap...) that _extract_intent_terms' English-word fallback would
        introduce and that would pollute the alignment.
        """
        if query_graph is None:
            return set()
        keys = set()
        task_text = query_graph.graph.get("task_description", "").lower()
        for intent_name, keywords in CoarseFilter.INTENT_KEYWORDS.items():
            if any(kw.lower() in task_text for kw in keywords):
                keys.add(intent_name)
        keys |= CoarseFilter._llm_intents_from_query_graph(query_graph)
        keys.discard("")
        return keys

    @staticmethod
    def _terms_for_operation(op: str) -> Set[str]:
        """Single sub-operation name -> matching term set (normalized to canonical keys + expanded English keywords + English-word fallback)."""
        op_l = str(op).lower()
        terms = CoarseFilter._expand_intent_keys(
            CoarseFilter._normalize_llm_intent(op_l))
        for w in re.findall(r"[a-z][a-z0-9\-]*", op_l):
            if len(w) > 2 and w not in CoarseFilter.STOPWORDS:
                terms.add(w)
        terms.discard("")
        return terms

    def _match_tools_with_terms(self, terms: Set[str],
                                query_graph: nx.DiGraph = None) -> Set[str]:
        """Match tools using a set of intent terms (including point-cloud category filtering)."""
        if not terms:
            return set()
        candidates = set()
        for tool_node in self.tool_nodes:
            tool_name = self.kg.nodes[tool_node].get("name", "").lower()
            tool_desc = self.kg.nodes[tool_node].get("description", "").lower()
            tool_id = tool_node.lower()
            tool_combined = f"{tool_name} {tool_id}"
            # Any intent keyword matching the tool name/ID/description is sufficient
            for term in terms:
                if (term in tool_name or term in tool_id or
                        term in tool_desc or term in tool_combined):
                    candidates.add(tool_node)
                    break
        # Type-consistency filtering: when the task does not mention point clouds, exclude Point Cloud (PDAL) tools
        if query_graph is not None:
            task_text = query_graph.graph.get("task_description", "").lower()
            pc_keywords = ["点云", "lidar", "point cloud", "pdal", "las 文件"]
            if self.use_type_filter and not any(k in task_text for k in pc_keywords):
                candidates = {c for c in candidates
                              if self.tool_categories.get(c, "") != "Point Cloud (PDAL)"}
        return candidates

    def _match_tools_by_type(self, query_graph: nx.DiGraph) -> Set[str]:
        """Match candidate tools by entity type (multi-intent supported)."""
        intent_terms = self._extract_intent_terms(query_graph)
        return self._match_tools_with_terms(intent_terms, query_graph)

    def matches_empty(self, query_graph: nx.DiGraph) -> bool:
        """Whether the candidate set is empty (used to trigger high-level task decomposition retry)."""
        return len(self._match_tools_by_type(query_graph)) == 0

    def recall_by_steps(self, steps: List[Dict],
                        query_graph: nx.DiGraph = None) -> List[Tuple[int, str, Set[str]]]:
        """Step-wise recall: recall tools for each sub-operation separately, returning [(step_idx, operation, tools)]."""
        per_step = []
        for i, step in enumerate(steps):
            op = step.get("operation", step) if isinstance(step, dict) else step
            terms = self._terms_for_operation(op)
            tools = self._match_tools_with_terms(terms, query_graph)
            per_step.append((i, str(op), tools))
        return per_step

    def score_matched_by_steps(self, query_graph: nx.DiGraph,
                               steps: List[Dict]) -> List[Tuple[str, float]]:
        """Step-wise recall + scoring: recall tools per step, then merge/deduplicate and sort by lexical score + type bonus."""
        per_step = self.recall_by_steps(steps, query_graph)
        all_terms = set()
        all_tools = set()
        for _, op, tools in per_step:
            all_terms |= self._terms_for_operation(op)
            all_tools |= tools
        if not all_tools:
            return []
        bonus_map = self._type_bonus_map(query_graph, all_tools)
        scores = [(t, self._score_tool(t, list(all_terms))[1] + bonus_map.get(t, 0.0))
                  for t in all_tools]
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores

    def _tool_type_hits(self, tool_node: str) -> Set[str]:
        """Set of canonical types explicitly hit by the tool's description/parameters (domain-knowledge type-consistency check)."""
        text = self.kg.nodes[tool_node].get("description", "").lower()
        if getattr(config, "COARSE_USE_PARAM_DESC", True):
            for _, _, d in self.kg.out_edges(tool_node, data=True):
                if d.get("relation") == "has_parameter":
                    tgt = d.get("target", "")
                    if tgt and self.kg.has_node(tgt):
                        text += " " + self.kg.nodes[tgt].get("description", "").lower()
        hits = set()
        for tn in CoarseFilter.TYPE_KEYWORDS:
            if any(kw in text for kw in CoarseFilter.TYPE_KEYWORDS[tn]):
                hits.add(tn)
        return hits

    def _type_bonus_map(self, query_graph: nx.DiGraph, candidates) -> Dict[str, float]:
        """Domain-knowledge constraint (soft weighting): compute a type-consistency bonus for candidate tools.

        Enabled only when the query graph's type labels agree with the full task text's types
        (double confirmation), avoiding erroneous bonuses from LLM-mislabeled types. Tools whose
        type matches receive COARSE_TYPE_BONUS; tools with conflicting or no type words get no
        bonus (soft constraint, not excluded).
        """
        bonus = getattr(config, "COARSE_TYPE_BONUS", 0.0)
        if bonus <= 0:
            return {}

        # Query-graph type labels -> canonical type set
        norm_types = set()
        for n, data in query_graph.nodes(data=True):
            if data.get("type") in ("InputData", "OutputData"):
                dt = data.get("label", "").lower()
                for type_name, type_kws in CoarseFilter.TYPE_KEYWORDS.items():
                    if any(tk in dt for tk in type_kws):
                        norm_types.add(type_name)

        # Full task-text types (cross-validation reference)
        task_text = query_graph.graph.get("task_description", "").lower()
        text_types = set()
        for type_name, type_kws in CoarseFilter.TYPE_KEYWORDS.items():
            if any(kw in task_text for kw in type_kws):
                text_types.add(type_name)

        # Double confirmation: disable if either is missing or they conflict (avoid LLM mislabels dragging down correct tools)
        if not (norm_types and text_types and (norm_types & text_types)):
            return {}

        bonus_map = {}
        for tool_node in candidates:
            hits = self._tool_type_hits(tool_node)
            if hits and (hits & norm_types):
                bonus_map[tool_node] = bonus
        return bonus_map

    def _expand_neighborhood(self, candidates: Set[str], radius: int = 1) -> Set[str]:
        """First-order neighborhood expansion."""
        expanded = set(candidates)
        for node in candidates:
            if node in self.kg:
                neighbors = set(nx.single_source_shortest_path_length(
                    self.kg, node, cutoff=radius).keys())
                expanded.update(neighbors)
        return expanded

    # Chinese/English data-type keywords (used to extract the real data type from the full task text, bypassing simulated-intent contamination)
    TYPE_KEYWORDS = {
        "raster": ["栅格", "dem", "dtm", "影像", "高程", "raster"],
        "vector": ["矢量", "图层", "要素", "vector"],
        "point": ["点", "point"],
        "line": ["线", "line"],
        "polygon": ["多边形", "polygon", "面"],
    }

    def _build_query_terms(self, query_graph: nx.DiGraph) -> List[str]:
        """
        Normalize the query graph into matchable terms:
        - operation-intent words extracted from the full task text (INTENT_KEYWORDS, reliable)
        - real data type extracted from the full task text (TYPE_KEYWORDS, bypassing simulated-intent contamination)
        """
        query_terms = set(self._extract_intent_terms(query_graph))

        # Extract the data type from the full task text (the query graph's data-type labels are
        # contaminated by LLM simulation, e.g. a buffer task mislabeled as raster/Point, which
        # would cause wrong tool weighting)
        task_text = query_graph.graph.get("task_description", "").lower()
        for type_name, keywords in self.TYPE_KEYWORDS.items():
            if any(kw in task_text for kw in keywords):
                query_terms.add(type_name)

        query_terms.discard("")
        return list(query_terms)

    def _score_tool(self, tool_node: str, query_terms: List[str]) -> Tuple[str, float]:
        """Compute a single tool's lexical match score (shared by coarse filtering / RRF candidate pool)."""
        tool_text = (self.kg.nodes[tool_node].get("name", "") + " " +
                     self.kg.nodes[tool_node].get("description", "") + " " + tool_node)
        tool_text = tool_text.lower()
        score = sum(1 for t in query_terms if t in tool_text)
        # Bonus for exact tool-ID matches
        for t in query_terms:
            if t in tool_node.lower():
                score += 2
        return (tool_node, float(score))

    def score_matched(self, query_graph: nx.DiGraph) -> List[Tuple[str, float]]:
        """
        Score only the full type-matched candidate set (no truncation, no neighborhood expansion),
        serving as the RRF fusion candidate pool to avoid correct tools being squeezed out by top-20 truncation.
        """
        candidates = self._match_tools_by_type(query_graph)
        if not candidates:
            return [(n, 0.0) for n in self.tool_nodes[: config.RETRIEVAL_TOP_K]]
        query_terms = self._build_query_terms(query_graph)
        # Domain-knowledge constraint (soft weighting): type-consistent tools get an additive bonus (conflicting tools are not excluded)
        bonus_map = self._type_bonus_map(query_graph, candidates)
        scores = [(tc, self._score_tool(tc, query_terms)[1] + bonus_map.get(tc, 0.0))
                  for tc in candidates]
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores

    def filter(self, query_graph: nx.DiGraph, top_k: int = None) -> List[Tuple[str, float]]:
        """
        Coarse filtering pipeline:
        1. Type matching -> candidate tool set
        2. First-order neighborhood expansion
        3. Compute preliminary relevance scores
        """
        if top_k is None:
            top_k = config.RETRIEVAL_TOP_K

        # Step 1: type matching
        candidates = self._match_tools_by_type(query_graph)

        # Step 2: neighborhood expansion
        expanded = self._expand_neighborhood(candidates, radius=1)

        # Keep only tool nodes as primary candidates
        tool_candidates = [n for n in expanded if n in self.tool_nodes]

        # If no candidates are found, use all tools
        if not tool_candidates:
            tool_candidates = self.tool_nodes[:top_k]

        # Step 3: compute preliminary scores (TF-IDF-style scores based on text matching)
        query_terms = self._build_query_terms(query_graph)
        # Domain-knowledge constraint (soft weighting): type-consistent tools get an additive bonus (conflicting tools are not excluded)
        bonus_map = self._type_bonus_map(query_graph, tool_candidates)
        scores = [(tc, self._score_tool(tc, query_terms)[1] + bonus_map.get(tc, 0.0))
                  for tc in tool_candidates]

        # Sort and return top_k
        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k]


# ==============================
#  Section 4.4: Fine Ranking (GSD)
# ==============================

class GSDRanker:
    """
    Graph Semantic Distance (GSD) fine ranker

    GSD = α * d_struct + (1-α) * d_semantic

    where:
    - d_struct: structural similarity (approximated by graph edit distance)
    - d_semantic: semantic similarity (cosine similarity of node/description embeddings)
    """

    def __init__(self, kg: nx.DiGraph, alpha: float = None, dense=None):
        self.kg = kg
        self.alpha = alpha if alpha is not None else config.GSD_STRUCTURE_WEIGHT
        # Semantic similarity now uses real BGE-M3 embeddings (reusing DenseRetriever's module-level + disk cache),
        # replacing the original bag-of-words TF vectors so d_semantic shares its source with the B3 Dense baseline
        # and can be reconciled against BGE semantics.
        self._dense = dense
        self._dense_idx = None
        self._dense_emb = None
        self._query_emb_cache = {}

    def _ensure_dense(self):
        """Lazily load the shared BGE index (encoded once per process, with disk cache as fallback)."""
        if self._dense is None:
            from src.baselines import DenseRetriever
            self._dense = DenseRetriever()
        if self._dense_idx is None:
            self._dense_idx = {tid: i for i, tid in enumerate(self._dense.tool_ids)}
            self._dense_emb = self._dense.embeddings
        return self._dense

    def _query_embedding(self, query_text: str) -> np.ndarray:
        """Encode the query text (BGE-M3, normalized), cached within a task to avoid repeated encoding."""
        q = (query_text or "").strip().lower()
        if q not in self._query_emb_cache:
            dense = self._ensure_dense()
            self._query_emb_cache[q] = dense.model.encode(
                [query_text], normalize_embeddings=True,
                show_progress_bar=False, convert_to_numpy=True,
            ).astype("float32")[0]
        return self._query_emb_cache[q]

    def compute_structure_similarity(self, tool_node: str, query_graph: nx.DiGraph) -> float:
        """
        Compute structural similarity d_struct (rewritten version).

        The original three-part score (binary full-text op-word hit / parameter-count prior /
        coarse-grained type) gave zero discrimination for long-tail tools, making the structural
        signal counterproductive on implicit long-tail tasks. Rewritten as "exact alignment of the
        canonical operation intent to the tool-ID tail/name + input/output type consistency":
        - op_score (dominant): exact/substring alignment of canonical intent keys (INTENT_KEYWORDS
          hits, excluding English-word fallback noise) to the tool-ID tail / name;
        - type_score (auxiliary): consistency between the query graph's Input/Output/Geometry type
          nodes and type words in the tool description;
        - the "parameter-count/10" prior is removed (unrelated to the query, and favors large tools
          with many parameters).
        """
        if tool_node not in self.kg:
            return 0.0

        tool_data = self.kg.nodes[tool_node]
        tool_name = tool_data.get("name", "").lower()
        tail = tool_node.split(":")[-1].split(".")[-1].lower()

        # 1. Exact operation-intent alignment (70%)
        op_score = 0.0
        intent_keys = CoarseFilter._canonical_intent_keys(query_graph)
        if intent_keys:
            for ik in intent_keys:
                ik_u = ik.replace(" ", "_").lower()
                # Exact: tool-ID tail == intent key, or tool name == intent key
                if tail == ik_u or tool_name == ik_u or tool_name == ik:
                    op_score = 1.0
                    break
                # Substring: intent key and tail/name mutually contain each other (covers net_steiner -> steiner, r_mode -> mode)
                if ik_u and (ik_u in tail or tail in ik_u or ik_u in tool_name):
                    op_score = 0.8
                    break

        # 2. Input/output type consistency (30%)
        type_score = 0.0
        query_types = set()
        for n, data in query_graph.nodes(data=True):
            if data.get("type") in ("InputData", "OutputData", "GeometryType"):
                label = data.get("label", "")
                if label:
                    query_types.add(str(label).lower())
        if query_types:
            tool_desc = tool_data.get("description", "").lower()
            matches = sum(1 for qt in query_types if qt in tool_desc)
            type_score = min(matches / len(query_types), 1.0)

        return 0.7 * op_score + 0.3 * type_score

    def compute_semantic_similarity(self, tool_node: str, query_text: str) -> float:
        """
        Compute semantic similarity d_semantic (BGE-M3 cosine).

        Reuses DenseRetriever's BGE index: tool vectors are pre-encoded, the query text is encoded
        online, and the dot product is taken (dot product of normalized vectors == cosine
        similarity). The multilingual BGE-M3 can encode the raw task description directly,
        covering semantic near-synonym matches that lexical matching cannot.
        """
        if tool_node is None:
            return 0.0
        self._ensure_dense()
        idx = self._dense_idx.get(tool_node)
        if idx is None:
            return 0.0
        qv = self._query_embedding(query_text)
        return float(self._dense_emb[idx] @ qv)

    def rank(self, candidates: List[Tuple[str, float]], query_graph: nx.DiGraph,
             task_description: str, top_k: int = None) -> List[Tuple[str, float]]:
        """
        Fine-rank candidate tools using GSD

        Args:
          candidates: list of (tool_node, coarse_score)
          query_graph: the query graph
          task_description: raw task description
          top_k: number to return

        Returns:
          sorted list of (tool_node, gsd_score)
        """
        if top_k is None:
            top_k = config.RERANK_TOP_K

        ranked = []
        for tool_node, coarse_score in candidates[:config.RETRIEVAL_TOP_K]:
            # Structural similarity
            struct_sim = self.compute_structure_similarity(tool_node, query_graph)

            # Semantic similarity
            semi_sim = self.compute_semantic_similarity(tool_node, task_description)

            # Weighted GSD fusion
            gsd_score = self.alpha * struct_sim + (1 - self.alpha) * semi_sim

            # Combine with the coarse score
            final_score = 0.7 * gsd_score + 0.3 * min(coarse_score / 10, 1.0)
            ranked.append((tool_node, final_score))

        # Sort and take top_k
        ranked.sort(key=lambda x: (-x[1], x[0]))
        return ranked[:top_k]


# ==============================
#  Section 4.4b: RRF signal-level weighted fusion reranking
#  (RRF original source: Cormack et al., SIGIR 2009; unlike the type-specific
#   wRRF of Agent-as-a-Graph [arXiv:2511.18194], this paper weights by retrieval signal)
# ==============================

class RRFRanker:
    """
    Reciprocal Rank Fusion (RRF) fusion reranker.

    Uses signal-level weighted multi-signal fusion RRF (Cormack et al., SIGIR 2009):
    convert multiple heterogeneous ranking signals (lexical, structural, semantic, graph
    structure) into 1-based ranks, then fuse them with a weighted RRF formula to avoid the
    scale-mismatch problem of directly linearly combining raw scores.

        RRF_score(t) = Σ_i  w_i / (k + rank_i(t))

    where k is the RRF constant (default 60) and rank_i(t) is tool t's rank in the i-th signal.
    When a tool does not appear in a signal, its signal length + 1 (worst rank) is used as a
    penalty. The weights w_i are assigned by "retrieval signal" (see config.RRF_WEIGHTS), not by
    node type (tool/agent) — the latter is Agent-as-a-Graph's (arXiv:2511.18194) type-specific
    wRRF; the two are different variants.

    Four fused signals:
      1. coarse       : coarse lexical match score (CoarseFilter)
      2. gsd_structure: GSD structural similarity (GSDRanker.compute_structure_similarity)
      3. gsd_semantic : GSD semantic similarity (GSDRanker.compute_semantic_similarity)
      4. graph        : graph-structure signal — Personalized PageRank seeded with coarse-filter
                        entry tools (multi-hop tool-dependency expansion along
                        depends_on / alternative_to edges)
    """

    def __init__(self, kg: nx.DiGraph, k: int = None,
                 weights: Dict[str, float] = None,
                 use_graph_signal: bool = True, use_intent_boost: bool = None,
                 use_gis_semantic: bool = False, use_gis_transition: bool = False,
                 gis_query_method: str = "llm", gis_boost_mode: str = "boost",
                 base_tool_bonus: float = None):
        self.kg = kg
        self.k = k if k is not None else config.RRF_K
        self.weights = weights if weights is not None else config.RRF_WEIGHTS
        # Ablation switch: whether to enable the graph-structure signal (PPR) / multiplicative intent exact-alignment boost
        self.use_graph_signal = use_graph_signal
        # use_intent_boost follows config.USE_INTENT_BOOST by default (False under the new fusion
        # scheme); pass True/False explicitly for ablation comparison (w/ IntentBoost legacy negative result).
        self.use_intent_boost = (getattr(config, "USE_INTENT_BOOST", True)
                                 if use_intent_boost is None else use_intent_boost)
        # Additive soft bonus for base tools (direction ③): follows config.BASE_TOOL_BONUS by default (0 = off)
        self.base_tool_bonus = (getattr(config, "BASE_TOOL_BONUS", 0.0)
                                if base_tool_bonus is None else base_tool_bonus)
        # GIS domain-signal switches
        self.use_gis_semantic = use_gis_semantic
        self.use_gis_transition = use_gis_transition
        self.gis_query_method = gis_query_method  # "llm" or "keyword"
        # GIS category-consistency mode: "boost"=boost matched categories (original); "penalty"=penalize unmatched categories (reverse operation)
        self.gis_boost_mode = gis_boost_mode
        # Reuse GSD's computation logic (structural/semantic similarity)
        self.gsd_ranker = GSDRanker(kg)
        self.tool_nodes = [n for n, d in kg.nodes(data=True) if d.get("type") == "Tool"]
        # Build the tool-tool subgraph (depends_on / alternative_to edges) for PPR
        self.tool_subgraph = self._build_tool_subgraph()
        # GIS signal calculator (lazy-loaded)
        self._gis_signal = None

    # Intent keyword mapping (same as CoarseFilter, used to build English semantic query vectors)
    INTENT_KEYWORDS = CoarseFilter.INTENT_KEYWORDS

    def _build_tool_subgraph(self) -> nx.DiGraph:
        """Build a subgraph containing only tool nodes and their relation edges, for Personalized PageRank."""
        sub = nx.DiGraph()
        sub.add_nodes_from(self.tool_nodes)
        for u, v, d in self.kg.edges(data=True):
            if u in sub and v in sub and d.get("relation") in ("depends_on", "alternative_to"):
                sub.add_edge(u, v, relation=d.get("relation", ""))
        return sub

    @staticmethod
    def _to_rank_map(scored_list: List[Tuple[str, float]]) -> Dict[str, int]:
        """Convert a (tool, score) list into {tool: 1-based_rank}, ordered by descending score."""
        ordered = sorted(scored_list, key=lambda x: (-x[1], x[0]))
        return {tool: i + 1 for i, (tool, _) in enumerate(ordered)}

    def _coarse_signal(self, coarse_candidates: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """Signal 1: coarse lexical match score (keep the original ordering)."""
        return list(coarse_candidates)

    def _structure_signal(self, coarse_candidates: List[Tuple[str, float]],
                          query_graph: nx.DiGraph) -> List[Tuple[str, float]]:
        """Signal 2: GSD structural similarity."""
        return [(t, self.gsd_ranker.compute_structure_similarity(t, query_graph))
                for t, _ in coarse_candidates]

    def _semantic_signal(self, coarse_candidates: List[Tuple[str, float]],
                         query_graph: nx.DiGraph) -> List[Tuple[str, float]]:
        """
        Signal 3: GSD semantic similarity (BGE-M3).

        BGE-M3 is multilingual and can encode the raw task description (Chinese/English) directly,
        without degrading to the sparse concatenation of "English intent words + data-type words" —
        which would lose the functional semantic details in implicit long-tail queries. The query
        side uses the full task text directly.
        """
        task_text = query_graph.graph.get("task_description", "")
        return [(t, self.gsd_ranker.compute_semantic_similarity(t, task_text))
                for t, _ in coarse_candidates]

    def _extract_intent_keywords(self, query_graph: nx.DiGraph) -> List[str]:
        """Reuse the coarse filter's intent-extraction logic and return English intent words."""
        return [t for t in self._intent_extract_from_text(query_graph)
                if re.fullmatch(r"[a-z0-9_]+", t)]

    def _intent_extract_from_text(self, query_graph: nx.DiGraph) -> Set[str]:
        # Unified with CoarseFilter: the intent signal is primarily the LLM structured
        # operation_intent (not a union); fall back to full-text lexical matching when the LLM is
        # empty; w/o (no Operation nodes) -> pure lexical.
        return CoarseFilter._extract_intent_terms(query_graph)

    def _intent_exact_signal(self, coarse_candidates: List[Tuple[str, float]],
                             query_graph: nx.DiGraph) -> List[Tuple[str, float]]:
        """
        Signal 5: intent exact-alignment signal.

        Tool-ID tail == operation intent (+1), or tool name == operation intent (+2, stronger).
        Exactly matched canonical tools (e.g. native:buffer, qgis:union) rank above semantically
        equivalent same-family tools with modifiers (gdal:onesidebuffer, qgis:multiunion,
        gdal:cliprasterbymasklayer, etc.), aligning GT labels across multiple equivalent implementations.
        """
        intent_terms = self._extract_intent_keywords(query_graph)
        scored = []
        for tool, _ in coarse_candidates:
            if not intent_terms:
                scored.append((tool, 0.0))
                continue
            name = self.kg.nodes[tool].get("name", "").lower()
            tail = tool.split(":")[-1].split(".")[-1].lower()
            s = 0.0
            for it in intent_terms:
                if tail == it:
                    s += 1.0
                if name == it:
                    s += 2.0
            scored.append((tool, s))
        return scored

    @property
    def gis_signal(self):
        """Lazily load the GIS signal calculator."""
        if self._gis_signal is None:
            try:
                sys.path.insert(0, str(Path(__file__).resolve().parent))
                from gis_semantic_signal import GISSemanticSignal
                self._gis_signal = GISSemanticSignal()
            except Exception as e:
                print(f"[WARN] GIS signal load failed: {e}")
                self._gis_signal = None
        return self._gis_signal

    def _gis_semantic_signal(self, coarse_candidates: List[Tuple[str, float]],
                             query_graph: nx.DiGraph, task_description: str) -> List[Tuple[str, float]]:
        """Signal 6: GIS semantic matching (tool category probability × query intent category)."""
        if self.gis_signal is None:
            return [(t, 0.0) for t, _ in coarse_candidates]
        # Get the query intent category
        if self.gis_query_method == "llm":
            query_probs = self.gis_signal.extract_query_category_llm(task_description)
        else:
            query_probs = self.gis_signal.extract_query_category_keyword(task_description)
        # Compute each tool's match degree
        scored = []
        for tool, _ in coarse_candidates:
            s = self.gis_signal.gis_semantic_score(tool, query_probs)
            scored.append((tool, s))
        return scored

    def _gis_category_transition_signal(self, coarse_candidates: List[Tuple[str, float]],
                                         query_graph: nx.DiGraph, task_description: str) -> List[Tuple[str, float]]:
        """Signal 7: GIS category transition (chained boosting based on the competition's real transition matrix)."""
        if self.gis_signal is None:
            return [(t, 0.0) for t, _ in coarse_candidates]
        # Get the query intent category
        if self.gis_query_method == "llm":
            query_probs = self.gis_signal.extract_query_category_llm(task_description)
        else:
            query_probs = self.gis_signal.extract_query_category_keyword(task_description)
        # Take the coarse top-1 as the "previous tool" (simulating the toolchain start)
        prev_tools = [coarse_candidates[0][0]] if coarse_candidates else []
        scored = []
        for tool, _ in coarse_candidates:
            s = self.gis_signal.gis_category_transition_score(tool, prev_tools, query_probs)
            scored.append((tool, s))
        return scored

    def _graph_signal(self, coarse_candidates: List[Tuple[str, float]],
                      seed_ratio: float = 0.3) -> List[Tuple[str, float]]:
        """
        Signal 4: graph-structure signal (Personalized PageRank, reranking the candidate pool).

        Seed PPR on the tool subgraph with the top few coarse tools (multi-hop entry), then return
        only the in-pool tools sorted by their PPR score. The PPR score reflects a tool's
        structural importance in the multi-hop dependency network, used to break ties in coarse
        lexical scores and weight structurally more "central" tools.
        (Note: the tool subgraph is nearly fully connected, so PPR must not be used to recall new
        tools outside the pool — otherwise it would inject many noise tools that never passed
        intent matching.)
        """
        if not self.tool_subgraph or len(self.tool_subgraph) == 0:
            return []
        n_seeds = max(1, int(len(coarse_candidates) * seed_ratio))
        seeds = [t for t, _ in coarse_candidates[:n_seeds] if t in self.tool_subgraph]
        if not seeds:
            return []
        personalization = {s: 1.0 for s in seeds}
        try:
            ppr = nx.pagerank(self.tool_subgraph, alpha=0.85,
                              personalization=personalization)
        except Exception:
            return []
        # Keep only in-pool tools, sorted by PPR (prevent injecting out-of-pool noise tools)
        pool_set = set(t for t, _ in coarse_candidates)
        in_pool = [(t, ppr[t]) for t in pool_set if t in ppr]
        in_pool.sort(key=lambda x: (-x[1], x[0]))
        return in_pool[: config.RRF_SIGNAL_TOP_K]

    def rank(self, coarse_candidates: List[Tuple[str, float]],
             query_graph: nx.DiGraph, task_description: str,
             top_k: int = None) -> List[Tuple[str, float]]:
        """
        Main entry point for RRF fusion reranking.

        Args:
          coarse_candidates: list of (tool_node, coarse_score)
          query_graph: the query graph
          task_description: raw task description

        Returns:
          sorted list of (tool_node, rrf_score)
        """
        if top_k is None:
            top_k = config.RERANK_TOP_K

        # 1. Collect the ranking results of the seven signals
        coarse_signal = self._coarse_signal(coarse_candidates)
        structure_signal = self._structure_signal(coarse_candidates, query_graph)
        semantic_signal = self._semantic_signal(coarse_candidates, query_graph)
        graph_signal = self._graph_signal(coarse_candidates) if self.use_graph_signal else []
        intent_exact_signal = self._intent_exact_signal(coarse_candidates, query_graph)
        # New GIS domain signals (optional)
        gis_semantic_signal = self._gis_semantic_signal(coarse_candidates, query_graph, task_description) if self.use_gis_semantic else []
        gis_transition_signal = self._gis_category_transition_signal(coarse_candidates, query_graph, task_description) if self.use_gis_transition else []

        # 2. Build the fusion candidate pool = coarse candidates ∪ graph-signal multi-hop recall (beyond the coarse boundary)
        pool_set = set(t for t, _ in coarse_signal)
        if self.use_graph_signal:
            pool_set.update(t for t, _ in graph_signal)
        all_tools = list(pool_set)

        # 3. Convert each signal into a rank map (a tool absent from a signal gets the worst rank)
        signals = {
            "coarse": coarse_signal,
            "gsd_structure": structure_signal,
            "gsd_semantic": semantic_signal,
        }
        if self.use_graph_signal:
            signals["graph"] = graph_signal
        if self.use_gis_semantic:
            signals["gis_semantic"] = gis_semantic_signal
        if self.use_gis_transition:
            signals["gis_category_transition"] = gis_transition_signal
        rank_maps = {}
        max_rank = {}
        for name, scored_list in signals.items():
            rank_maps[name] = self._to_rank_map(scored_list)
            max_rank[name] = max(len(scored_list), 1)

        # 4. Fused scoring: semantic signal uses the raw cosine score (preserving fine granularity); other signals use RRF ranks
        fused_scores = {}
        if getattr(config, "RRF_SEMANTIC_RAW", False):
            # Optimization: gsd_semantic uses the raw cosine score and coarse uses a normalized
            # lexical score, linearly fused. Fixes the problem where RRF rank fusion compresses
            # semantic scores into ranks and loses top-1 discrimination among core high-frequency tools.
            sem_raw = dict(semantic_signal) if semantic_signal else {}
            coarse_raw = dict(coarse_signal)
            max_c = max((s for _, s in coarse_signal), default=1.0)
            w = getattr(config, "RRF_RAW_WEIGHTS", {"coarse": 0.3, "gsd_semantic": 0.7})
            for tool in all_tools:
                sem = sem_raw.get(tool, 0.0)
                cn = min(coarse_raw.get(tool, 0.0) / max(1.0, max_c), 1.0)
                fused_scores[tool] = w.get("gsd_semantic", 0.7) * sem + w.get("coarse", 0.3) * cn
        else:
            for tool in all_tools:
                score = 0.0
                for name, weight in self.weights.items():
                    if name not in rank_maps:
                        continue
                    # Rank: a tool absent from a signal gets the worst rank (signal length + 1)
                    rank = rank_maps[name].get(tool, max_rank[name] + 1)
                    score += weight / (self.k + rank)
                fused_scores[tool] = score

        # 5. Intent exact-alignment rerank boost: multiplicatively weight canonical tools whose
        #    tool-ID tail/name exactly matches the operation intent (e.g. native:buffer, qgis:union).
        #    RRF's k=60 compresses rank differences, so a single rank signal is insufficient to
        #    break competition from same-family tools with modifiers like gdal:onesidebuffer;
        #    hence boost the fused score directly.
        if self.use_intent_boost:
            canonical = {tool: s for tool, s in intent_exact_signal if s > 0}
            boost = config.RRF_INTENT_EXACT_BOOST
            for tool, s in canonical.items():
                if tool in fused_scores:
                    fused_scores[tool] *= (1.0 + boost * min(s / 3.0, 1.0))

        # 5b. Additive soft bonus for base tools (direction ③): use only canonical intent keys (no
        #     fallback English-word noise) to identify "base tools" (ID tail/name exactly equals an
        #     intent key) and give them an additive soft bonus so they stably rank above semantically
        #     similar same-family modified variants (taperedbuffer / densifygeometriesgivenaninterval,
        #     etc.). Unlike the old intent boost's multiplicative global weighting, the additive soft
        #     bonus does not distort other tools' relative scores, only breaking the
        #     "base tool vs modified variant" tie.
        if self.base_tool_bonus > 0:
            canonical_keys = CoarseFilter._canonical_intent_keys(query_graph)
            if canonical_keys:
                for tool in list(fused_scores.keys()):
                    name = self.kg.nodes[tool].get("name", "").lower()
                    tail = tool.split(":")[-1].split(".")[-1].lower()
                    for ik in canonical_keys:
                        ik_u = ik.replace(" ", "_").lower()
                        if tail == ik_u or name == ik_u or name == ik:
                            fused_scores[tool] += self.base_tool_bonus
                            break

        # 6. GIS category-consistency boost: multiplicatively boost tools whose category matches the
        #    query intent category. When the BGE-M3 semantic signal cannot distinguish same-category
        #    tools (e.g. buffer vs clip), GIS category consistency provides domain-knowledge-level
        #    discrimination.
        if self.use_gis_semantic and self.gis_signal is not None:
            # Get the query intent category
            if self.gis_query_method == "llm":
                query_probs = self.gis_signal.extract_query_category_llm(task_description)
            else:
                query_probs = self.gis_signal.extract_query_category_keyword(task_description)
            query_top_cat = max(query_probs.items(), key=lambda x: x[1])[0] if query_probs else None
            # Only correct queries with a clear top-1 category (avoid noise from ambiguous queries)
            if query_top_cat and query_probs.get(query_top_cat, 0) > 0.5:
                factor = getattr(config, "GIS_CATEGORY_BOOST", 0.3)
                mode = getattr(self, "gis_boost_mode", "boost")
                for tool in list(fused_scores.keys()):
                    if tool in self.gis_signal.tool_cats:
                        tool_cat = self.gis_signal.tool_cats[tool]["top1"]
                        if mode == "penalty":
                            # Reverse operation: penalize tools not matching the query's top-1 category (soft constraint)
                            if tool_cat != query_top_cat:
                                fused_scores[tool] *= (1.0 - factor)
                        else:
                            # Original: boost tools whose category matches
                            if tool_cat == query_top_cat:
                                fused_scores[tool] *= (1.0 + factor)

        # 7. Sort and return top_k
        ranked = sorted(fused_scores.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:top_k]


# ==============================
#  Section 4.5: Constrained Prompt Generation
# ==============================

class ConstrainedPromptGenerator:
    """Constrained prompt generator: serialize the subgraph into a structured prompt."""

    def __init__(self, kg: nx.DiGraph):
        self.kg = kg

    def generate(self, retrieved_tools: List[Tuple[str, float]],
                 task_description: str) -> str:
        """
        Generate the constrained prompt.

        Includes:
        1. Task description
        2. Retrieved tools and their context (triple list + tool signature)
        3. Inter-tool relation constraints
        4. Output format requirements
        """
        prompt_parts = []

        # 1. Task description
        prompt_parts.append("【任务】")
        prompt_parts.append(task_description)
        prompt_parts.append("")

        # 2. Retrieved tool list
        prompt_parts.append("【可用工具列表】（来自 GeoTKG 检索）")
        for i, (tool_node, score) in enumerate(retrieved_tools, 1):
            if tool_node not in self.kg:
                continue
            data = self.kg.nodes[tool_node]
            tool_name = data.get("name", tool_node)
            tool_desc = data.get("description", "No description available.")[:200]
            prompt_parts.append(f"{i}. {tool_node} (\"{tool_name}\")")
            prompt_parts.append(f"   描述: {tool_desc}")
            prompt_parts.append(f"   相关性分数: {score:.4f}")

            # Add parameter information
            params = []
            for _, tgt, d in self.kg.out_edges(tool_node, data=True):
                if d.get("relation") == "has_parameter" and self.kg.has_node(tgt):
                    pname = self.kg.nodes[tgt].get("name", tgt.split(":")[-1])
                    ptype = self.kg.nodes[tgt].get("data_type", "unknown")
                    params.append(f"{pname} ({ptype})")
            if params:
                prompt_parts.append(f"   参数: {', '.join(params[:8])}")

            # Add inter-tool relations
            relations = []
            for _, tgt, d in self.kg.out_edges(tool_node, data=True):
                if d.get("relation") in ("depends_on", "alternative_to"):
                    relations.append(f"{d['relation']}: {tgt}")
            if relations:
                prompt_parts.append(f"   关系: {'; '.join(relations[:3])}")
            prompt_parts.append("")

        # 3. Constraints
        prompt_parts.append("【约束条件】")
        prompt_parts.append("- 只能从上述工具列表中选择工具")
        prompt_parts.append("- 注意工具间的依赖关系（depends_on）")
        prompt_parts.append("- 注意工具的替代关系（alternative_to）")
        prompt_parts.append("- 确保输入输出数据类型匹配")
        prompt_parts.append("")

        # 4. Output format
        prompt_parts.append("【输出格式】")
        prompt_parts.append("请依次输出以下内容：")
        prompt_parts.append("1. 你选择的工具链（按执行顺序排列的工具ID列表）")
        prompt_parts.append("2. 每个工具的参数配置")
        prompt_parts.append("3. 简要解释为什么选择这些工具")
        prompt_parts.append("")
        prompt_parts.append("以 JSON 格式输出：")
        prompt_parts.append('{"tool_chain": ["tool_id_1", "tool_id_2", ...], "parameters": {...}, "reasoning": "..."}')

        return "\n".join(prompt_parts)


# ==============================
#  Increment 1: I/O data-flow validator (domain-engineering constraint: executability check)
# ==============================

class IOChainValidator:
    """Toolchain I/O data-flow validator.

    Based on tool_io_profile.json (each tool's coarse-grained input/output data types), validate
    the I/O compatibility of adjacent tools in a toolchain: the upstream tool's output types must
    intersect the downstream tool's input types, otherwise the chain is not executable in terms of
    data flow.

    Positioning: it does not participate in ranking, serving only as a post-generation "legality
    check" of the toolchain, triggering re-planning within the iterative loop when a chain is
    invalid (drawing on MCP-Zero's Iterative Proactive Invocation).
    """

    PROFILE_PATH = Path(__file__).resolve().parent.parent / "data" / "tool_io_profile.json"

    def __init__(self, profile_path: Path = None):
        self.profile_path = profile_path or self.PROFILE_PATH
        self.profile = json.load(open(self.profile_path, encoding="utf-8"))

    def _io(self, tool_id: str) -> Tuple[Set[str], Set[str]]:
        p = self.profile.get(tool_id, {})
        return set(p.get("inputs", [])), set(p.get("outputs", []))

    def is_compatible(self, prev_tool: str, next_tool: str) -> bool:
        """Upstream output ∩ downstream input non-empty -> compatible; if either annotation is missing -> treat as compatible rather than false-killing."""
        _, prev_out = self._io(prev_tool)
        next_in, _ = self._io(next_tool)
        if not prev_out or not next_in:
            return True
        return bool(prev_out & next_in)

    def validate(self, chain: List[str]) -> List[Dict]:
        """Return the list of incompatible adjacent pairs [{idx, prev, next, prev_out, next_in}]."""
        broken = []
        for i in range(len(chain) - 1):
            a, b = chain[i], chain[i + 1]
            _, a_out = self._io(a)
            b_in, _ = self._io(b)
            if a_out and b_in and not (a_out & b_in):
                broken.append({"idx": i, "prev": a, "next": b,
                               "prev_out": sorted(a_out), "next_in": sorted(b_in)})
        return broken


# ==============================
#  Increment 2: platform/organization-level hierarchical routing (drawing on MCP-Zero's server->tool two-level routing)
# ==============================

class ProviderRouter:
    """Platform/organization-level hierarchical routing.

    Group tools by provider prefix (QGIS algorithm providers native/gdal/grass7/pdal/qgis/3d/saga)
    as proxies for "platforms/organizations", supporting coarse-to-fine retrieval that "first
    routes to an organization, then selects tools within it".

    Paper-proposition support: Layer 4 argues that the vocabulary can be purified to the
    cross-platform spatial-operator layer; this routing layer provides the "platform -> tool"
    architectural abstraction — when integrating ArcGIS/SuperMap in the future, one only needs to
    extend the provider-prefix set (mapping the platform into PLATFORM_PROVIDERS), with the
    operator vocabulary and retrieval logic unchanged, i.e. "changing platforms without changing
    the vocabulary".
    """

    # provider prefix -> domain description (used to decide activation during intent routing)
    PROVIDER_DOMAINS = {
        "native": "core vector/raster processing",
        "qgis": "core vector/raster/analysis",
        "gdal": "raster/vector io & conversion",
        "grass7": "raster/vector/imagery spatial analysis",
        "pdal": "point cloud",
        "3d": "3d / mesh / tin",
        "saga": "geostatistics / interpolation",
    }

    PROVIDER_PREFIXES = tuple(PROVIDER_DOMAINS.keys())

    @classmethod
    def provider_of(cls, tool_id: str) -> str:
        for p in cls.PROVIDER_PREFIXES:
            if tool_id.startswith(p + ":") or tool_id.startswith(p + "_"):
                return p
        return "unknown"

    @classmethod
    def group(cls, tools: List[str]) -> Dict[str, List[str]]:
        """Group a tool list by provider."""
        groups: Dict[str, List[str]] = defaultdict(list)
        for t in tools:
            groups[cls.provider_of(t)].append(t)
        return dict(groups)

    @classmethod
    def route(cls, task_text: str) -> Set[str]:
        """Coarse-grained routing: decide which providers to activate from the task text (default core + domain hits)."""
        active = {"native", "qgis", "gdal"}
        tl = task_text.lower()
        if any(k in tl for k in ["点云", "lidar", "point cloud", "pdal", "las"]):
            active.add("pdal")
        if any(k in tl for k in ["dem", "水文", "流域", "watershed", "地形", "grass", "地形分析"]):
            active.add("grass7")
        if any(k in tl for k in ["3d", "三维", "mesh", "tin"]):
            active.add("3d")
        if any(k in tl for k in ["saga", "地统计", "kriging", "克里金"]):
            active.add("saga")
        return active

    @classmethod
    def soft_filter(cls, candidates: List[Tuple[str, float]],
                    task_text: str) -> List[Tuple[str, float]]:
        """Provider-level soft routing over the candidate pool: down-weight inactive providers (no hard removal, to avoid false kills)."""
        active = cls.route(task_text)
        scored = []
        for tool, score in candidates:
            weight = 1.0 if cls.provider_of(tool) in active else 0.5
            scored.append((tool, score * weight))
        return scored


# ==============================
#  Complete Retrieval Pipeline
# ==============================

class GeoTKGRetriever:
    """
    Complete pipeline of the GeoTKG subgraph retriever.

    Pipeline:
      NL_Q → [QueryGraphBuilder] → Q_G → [CoarseFilter] → C_set → [GSDRanker] → G_sub → [PromptGenerator] → Prompt
    """

    def __init__(self, kg: nx.DiGraph, llm_name: str = "GPT-4o", use_rrf: bool = None):
        self.kg = kg
        self.llm_name = llm_name
        # RRF enabled by default (can be turned off for ablation)
        self.use_rrf = config.USE_RRF if use_rrf is None else use_rrf
        self.query_builder = QueryGraphBuilder(llm_name)
        self.coarse_filter = CoarseFilter(kg)
        self.gsd_ranker = GSDRanker(kg)
        # Graph-structure signal (PPR) off by default (dev calibration: harmful for single-tool long-tail, no gain for multi)
        self.rrf_ranker = RRFRanker(kg, use_graph_signal=config.USE_GRAPH_SIGNAL)
        self.prompt_generator = ConstrainedPromptGenerator(kg)
        # BGE retriever (Approach 3: dense fallback recall for coarse filtering, lazy-loaded shared index)
        self._dense = None
        # I/O data-flow validator (Increment 1, lazy-loaded)
        self._io_validator = None

    def _ensure_dense_recall(self):
        """Lazily load the shared BGE retriever (encoded once per process, with disk cache as fallback)."""
        if self._dense is None:
            from src.baselines import DenseRetriever
            self._dense = DenseRetriever()
        return self._dense

    def _augment_dense_recall(self, coarse_candidates: List[Tuple[str, float]],
                              task_description: str) -> List[Tuple[str, float]]:
        """Approach 3: coarse candidate pool ∪ BGE top-N fallback recall.

        Lexical coarse filtering has a hard blind spot (17.8%) for long-tail queries with "no
        lexical overlap in functional semantics"; fill it with BGE-M3 semantic recall: merge the
        KG tools in dense top-N that are not in the lexical candidate pool, record their lexical
        score as 0, and let the semantic/structure signals give the real ranking in RRF.
        """
        if not getattr(config, "DENSE_RECALL_ENABLED", False):
            return coarse_candidates
        dense = self._ensure_dense_recall()
        topn = getattr(config, "DENSE_RECALL_TOP_K", 50)
        dense_top = dense.retrieve(task_description, top_k=topn)
        tool_set = set(self.coarse_filter.tool_nodes)
        existing = {c[0] for c in coarse_candidates}
        added = [(tid, 0.0) for tid, _ in dense_top
                 if tid in tool_set and tid not in existing]
        if not added:
            return coarse_candidates
        return list(coarse_candidates) + added

    def _augment_dependency(self, coarse_candidates: List[Tuple[str, float]],
                            task_description: str) -> List[Tuple[str, float]]:
        """Dependency-aware candidate expansion (DAE): recover upstream/downstream tools of
        candidate-pool anchors along I/O-compatibility relations.

        Multi-step task ground truth is a data-flow dependency chain (clip->rasterize->aspect).
        Semantic/lexical retrieval may recall some tools on the chain while missing I/O-compatible
        upstream/downstream tools; DAE takes the candidate pool's top-K tools by coarse score as
        anchors, recovers their upstream/downstream in tool_io_profile's I/O-compatibility graph,
        filters noise by semantic similarity, then merges them into the candidate pool (lexical
        score 0, re-ranked by subsequent fine ranking).
        """
        if not getattr(config, "DEPENDENCY_EXPANSION_ENABLED", False):
            return coarse_candidates

        tool_set = self.coarse_filter.tool_nodes
        pool = {t for t, _ in coarse_candidates}
        anchor_k = getattr(config, "DEPENDENCY_ANCHOR_TOP_K", 10)
        thr = getattr(config, "DEPENDENCY_SEMANTIC_THRESHOLD", 0.3)
        anchors = [t for t, _ in coarse_candidates[:anchor_k]]

        added = []
        seen = set(pool)
        for a in anchors:
            a_in, a_out = self.io_validator._io(a)
            if not a_in and not a_out:
                continue
            for t in tool_set:
                if t in seen:
                    continue
                t_in, t_out = self.io_validator._io(t)
                is_down = bool(a_out and t_in and (a_out & t_in))
                is_up = bool(t_out and a_in and (t_out & a_in))
                if not (is_down or is_up):
                    continue
                sim = self.gsd_ranker.compute_semantic_similarity(t, task_description)
                if sim >= thr:
                    added.append((t, 0.0))
                    seen.add(t)

        if not added:
            return coarse_candidates
        return list(coarse_candidates) + added

    def retrieve(self, task_description: str, top_k: int = None,
                 use_rrf: bool = None, use_llm_selection: bool = True,
                 llm_candidate_pool: int = None) -> Dict:
        """
        Complete retrieval pipeline.

        Returns:
          {
            "task": str,
            "query_graph": nx.DiGraph,
            "semantic_elements": Dict,
            "coarse_candidates": List,
            "ranked_tools": List,
            "prompt": str,
            "metrics": Dict
          }
        """
        if top_k is None:
            top_k = config.RERANK_TOP_K
        # Ablation switch: explicit argument takes precedence, otherwise use the instance default
        use_rrf = self.use_rrf if use_rrf is None else use_rrf
        # LLM final-selection candidate pool size (Approach A controlled via config.LLM_CANDIDATE_POOL)
        if llm_candidate_pool is None:
            llm_candidate_pool = config.LLM_CANDIDATE_POOL

        # Step 1: query graph construction (Section 4.2)
        query_graph, elements = self.query_builder.process(task_description)

        # High-level task decomposition (capability verification; off by default, does not affect
        # the main experiment): when the LLM judges the task as composite/multi-step (is_composite)
        # or the regular coarse candidates are empty, use the LLM to decompose the high-level task
        # into ordered GIS sub-operations and recall tools for each step separately.
        decomposed = None
        if getattr(config, "TASK_DECOMPOSE_ENABLED", False):
            is_composite = bool(elements.get("is_composite", False))
            if is_composite or self.coarse_filter.matches_empty(query_graph):
                decomposed = self.query_builder.decompose_task(task_description)
                if decomposed.get("steps"):
                    query_graph.graph["decomposed"] = decomposed

        # Step 2: coarse filtering (Section 4.3)
        # RRF uses the full type-matched candidate pool (no top-20 truncation, to avoid squeezing out correct tools)
        if use_rrf:
            if decomposed and decomposed.get("steps"):
                # Step-wise recall: recall tools for each sub-operation, then merge/deduplicate and score
                coarse_candidates = self.coarse_filter.score_matched_by_steps(
                    query_graph, decomposed["steps"])
                if not coarse_candidates:  # fall back to regular coarse filtering when step-wise recall is empty
                    coarse_candidates = self.coarse_filter.score_matched(query_graph)
            else:
                coarse_candidates = self.coarse_filter.score_matched(query_graph)
            # Approach 3: dense semantic fallback recall to fill lexical blind spots (only active on the RRF full-pool path)
            coarse_candidates = self._augment_dense_recall(
                coarse_candidates, task_description)
            # Dependency-aware candidate expansion (DAE): recover anchors' upstream/downstream along I/O-compatibility relations to improve chain coverage
            coarse_candidates = self._augment_dependency(
                coarse_candidates, task_description)
        else:
            coarse_candidates = self.coarse_filter.filter(query_graph)

        coarse_tool_ids = [c[0] for c in coarse_candidates]

        # Step 3: fine ranking (Section 4.4) — RRF fusion rerank / GSD linear weighting
        if use_rrf:
            ranked_tools = self.rrf_ranker.rank(
                coarse_candidates, query_graph, task_description, top_k=top_k
            )
        else:
            ranked_tools = self.gsd_ranker.rank(
                coarse_candidates, query_graph, task_description, top_k=top_k
            )

        # Step 3b: LLM final selection (core of Section 4.5's constrained prompting)
        # The structural components first recall a larger candidate pool, then the LLM fine-ranks
        # it down to top_k under structural constraints, aligning GeoTKG with B7/B8 (recall + LLM
        # rerank), but with recall constrained by the KG.
        if use_llm_selection:
            if use_rrf:
                pool = self.rrf_ranker.rank(
                    coarse_candidates, query_graph, task_description,
                    top_k=llm_candidate_pool,
                )
            else:
                pool = self.gsd_ranker.rank(
                    coarse_candidates, query_graph, task_description,
                    top_k=llm_candidate_pool,
                )
            ranked_tools = self._llm_select(task_description, pool, top_k, elements)

        # Step 4: generate the constrained prompt (Section 4.5)
        prompt = self.prompt_generator.generate(ranked_tools, task_description)

        return {
            "task": task_description,
            "query_graph": query_graph,
            "semantic_elements": elements,
            "coarse_candidates": coarse_candidates,
            "ranked_tools": ranked_tools,
            "prompt": prompt,
            "num_coarse": len(coarse_candidates),
            "num_ranked": len(ranked_tools),
            "use_rrf": use_rrf,
        }

    def _llm_select(self, task_description: str, candidates: List[Tuple[str, float]],
                    top_k: int, elements: Dict = None) -> List[Tuple[str, float]]:
        """LLM final selection (core of Section 4.5's constrained prompting): fine-rank from the
        KG-retrieved candidate pool.

        GeoTKG's structural components (query graph + coarse filter + RRF) handle "constrained
        recall", producing a shortlist with consistent types/data flow; the final ranking is left
        to the LLM under structural constraints rather than pure lexical/TF heuristics. This aligns
        with B7/B8 (dense/BM25 recall + LLM rerank) on "recall + model selection", but the recall
        stage is constrained by the knowledge graph rather than flat vectors/lexical matching.
        """
        if not candidates:
            return []
        arbitration = getattr(config, "LLM_TOP1_ARBITRATION", False)
        pool_ids = {t for t, _ in candidates}
        lines = []
        for i, (tool_node, _score) in enumerate(candidates, 1):
            data = self.kg.nodes.get(tool_node, {})
            name = data.get("name", tool_node)
            desc = (data.get("description") or "").replace("\n", " ")[:120]
            lines.append(f"{i}. {tool_node} | {name} | {desc}")
        catalog = "\n".join(lines)

        intent_hint = ""
        if elements:
            op = str(elements.get("operation_intent", "") or "").strip()
            itype = str(elements.get("input_data_type", "") or "").strip()
            otype = str(elements.get("target_output_type", "") or "").strip()
            parts = []
            if op:
                parts.append(f"operation intent: {op}")
            if itype:
                parts.append(f"input type: {itype}")
            if otype:
                parts.append(f"output type: {otype}")
            if parts:
                intent_hint = ("\nStructural constraints (from query graph): "
                               + "; ".join(parts) + ".")

        anchor = ""
        if arbitration:
            anchor = ("\nThe candidates are pre-ranked by a specialized geospatial "
                      "knowledge-graph retrieval model (best first). Prefer the "
                      "top-ranked candidate; pick a lower-ranked one ONLY when it "
                      "clearly better matches the required operation and data types.")

        prompt = f"""You are a geospatial analysis agent. Select the QGIS processing tools that best implement the task.{anchor}

Task: {task_description}
{intent_hint}

Candidate tools (retrieved from a geospatial knowledge graph):
{catalog}

Select and rank the top {top_k} most relevant tools.
Respond in JSON: {{"selected_tools": ["tool_id", ...]}}
"""
        resp = call_llm(prompt, self.llm_name)
        selected = [s for s in _parse_json_object(resp).get("selected_tools", [])
                    if isinstance(s, str) and s in pool_ids]
        seen = set()
        out = []
        for s in selected:
            if s not in seen:
                seen.add(s)
                out.append(s)

        # top-1 disagreement arbitration: when the LLM's top choice differs from the ranker's, a binary check decides whether the override is allowed
        if arbitration and out and out[0] != candidates[0][0]:
            if not self._arbitrate_top1(task_description, candidates[0][0], out[0]):
                ranker_top = candidates[0][0]
                out = [ranker_top] + [s for s in out if s != ranker_top]

        return [(s, 1.0 / (i + 1)) for i, s in enumerate(out[:top_k])]

    def _arbitrate_top1(self, task_description: str, ranker_top: str,
                        llm_top: str) -> bool:
        """Binary top-1 disagreement check. Returns True = keep the LLM's choice, False = revert to the ranker's top-1."""
        def _info(tid):
            data = self.kg.nodes.get(tid, {})
            return (tid, data.get("name", tid),
                    (data.get("description") or "").replace("\n", " ")[:200])

        a_id, a_name, a_desc = _info(ranker_top)
        b_id, b_name, b_desc = _info(llm_top)
        prompt = f"""You are a geospatial analysis expert. Choose the ONE QGIS processing tool that best implements the task.

Task: {task_description}

Tool A: {a_id} | {a_name} | {a_desc}
Tool B: {b_id} | {b_name} | {b_desc}

Compare the EXACT operation semantics and input/output data types required by the task.
Respond ONLY in JSON: {{"tool_id": "<exact id of Tool A or Tool B>"}}
"""
        resp = call_llm(prompt, self.llm_name)
        choice = str(_parse_json_object(resp).get("tool_id", "") or "").strip()
        # Choosing A -> revert to the ranker (False); choosing B or unparseable -> keep the LLM's choice
        return choice != a_id

    # ========== Increment 1: iterative toolchain retrieval with I/O data-flow validation (iterative loop) ==========

    @property
    def io_validator(self) -> IOChainValidator:
        """Lazily load the I/O data-flow validator."""
        if self._io_validator is None:
            self._io_validator = IOChainValidator()
        return self._io_validator

    def retrieve_chain(self, task_description: str, top_k: int = 5,
                       max_iter: int = 3) -> List[str]:
        """Iterative toolchain retrieval with I/O data-flow validation (iterative loop).

        Reuse "query graph -> coarse filter -> RRF" to get the candidate pool, have the LLM produce
        an ordered toolchain (tool_chain), and validate I/O compatibility of adjacent tools with
        IOChainValidator; when incompatibility is found, feed the failed pairs back into the prompt
        to trigger re-planning, up to max_iter rounds.

        Returns the list of tool IDs in execution order (possibly empty).
        """
        query_graph, elements = self.query_builder.process(task_description)
        coarse_candidates = self.coarse_filter.score_matched(query_graph)
        coarse_candidates = self._augment_dense_recall(
            coarse_candidates, task_description)
        pool = self.rrf_ranker.rank(
            coarse_candidates, query_graph, task_description,
            top_k=getattr(config, "LLM_CANDIDATE_POOL", 30))

        feedback = ""
        chain: List[str] = []
        for _ in range(max_iter):
            chain = self._llm_generate_chain(task_description, pool, elements, feedback)
            if not chain:
                break
            broken = self.io_validator.validate(chain)
            if not broken:
                return chain
            feedback = self._format_broken_feedback(broken)
        return chain

    def retrieve_chain_local(self, task_description: str, top_k: int = 5,
                             max_iter: int = 3) -> List[str]:
        """Local-repair version of the iterative loop: only replace the downstream tool at a broken
        transition, keeping the rest of the chain.

        Difference from retrieve_chain (full regeneration): when I/O incompatibility is found, do
        not regenerate the whole chain; instead use the I/O validator to deterministically filter
        candidates whose "input is compatible with the upstream output", then let the LLM pick one
        by semantics to replace the broken downstream tool — avoiding the new type jumps that full
        regeneration would introduce.
        """
        query_graph, elements = self.query_builder.process(task_description)
        coarse_candidates = self.coarse_filter.score_matched(query_graph)
        coarse_candidates = self._augment_dense_recall(
            coarse_candidates, task_description)
        pool = self.rrf_ranker.rank(
            coarse_candidates, query_graph, task_description,
            top_k=getattr(config, "LLM_CANDIDATE_POOL", 30))
        pool_ids = {t for t, _ in pool}

        chain = self._llm_generate_chain(task_description, pool, elements, "")
        if not chain:
            return []

        for _ in range(max_iter):
            broken = self.io_validator.validate(chain)
            if not broken:
                return chain
            b = broken[0]
            prev, bad_next = b["prev"], b["next"]
            compat = self._compatible_downstream(prev, pool_ids, exclude=set(chain))
            if not compat:
                return chain
            repl = self._llm_pick_replacement(task_description, prev, bad_next, compat)
            if not repl:
                return chain
            try:
                idx = chain.index(bad_next)
                chain = chain[:idx] + [repl] + chain[idx + 1:]
            except ValueError:
                return chain
        return chain

    def _compatible_downstream(self, prev_tool: str, pool_ids: Set[str],
                               exclude: Set[str]) -> List[str]:
        """Tools in the candidate pool whose input type is compatible with prev_tool's output (deterministic I/O filtering, no LLM needed)."""
        _, prev_out = self.io_validator._io(prev_tool)
        compat = []
        for tid in pool_ids:
            if tid in exclude:
                continue
            next_in, _ = self.io_validator._io(tid)
            if (not prev_out) or (not next_in) or (prev_out & next_in):
                compat.append(tid)
        return compat

    def _llm_pick_replacement(self, task_description: str, prev_tool: str,
                              bad_next: str, compat: List[str]) -> Optional[str]:
        """Have the LLM pick one replacement for bad_next from the I/O-compatible candidates by semantics (preserving functional semantics)."""
        if len(compat) == 1:
            return compat[0]
        lines = []
        for i, tid in enumerate(compat, 1):
            data = self.kg.nodes.get(tid, {})
            name = data.get("name", tid)
            desc = (data.get("description") or "").replace("\n", " ")[:80]
            lines.append(f"{i}. {tid} | {name} | {desc}")
        catalog = "\n".join(lines)
        prompt = f"""You are repairing a broken toolchain transition.

Task: {task_description}

The tool {prev_tool} outputs a type that cannot feed into {bad_next}'s input.
Pick the single best tool from the I/O-compatible candidates below to replace {bad_next} (the downstream tool after {prev_tool}).

I/O-compatible candidates (all can consume {prev_tool}'s output):
{catalog}

Respond in JSON: {{"tool": "tool_id"}}
"""
        resp = call_llm(prompt, self.llm_name)
        tool = _parse_json_object(resp).get("tool", "")
        return tool if tool in compat else None

    def _llm_generate_chain(self, task_description: str,
                            pool: List[Tuple[str, float]],
                            elements: Dict, feedback: str) -> List[str]:
        """Have the LLM produce an ordered toolchain (tool_chain) from the candidate pool."""
        pool_ids = {t for t, _ in pool}
        lines = []
        for i, (tool_node, _score) in enumerate(pool, 1):
            data = self.kg.nodes.get(tool_node, {})
            name = data.get("name", tool_node)
            desc = (data.get("description") or "").replace("\n", " ")[:100]
            lines.append(f"{i}. {tool_node} | {name} | {desc}")
        catalog = "\n".join(lines)

        feedback_text = ""
        if feedback:
            feedback_text = (
                "\n\nI/O compatibility feedback (fix these broken transitions):\n"
                + feedback)

        prompt = f"""You are a geospatial analysis agent. Build an ordered toolchain (execution order) that implements the task.

Task: {task_description}

Candidate tools:
{catalog}
{feedback_text}

Respond in JSON: {{"tool_chain": ["tool_id_in_order", ...]}}
"""
        resp = call_llm(prompt, self.llm_name)
        chain = [s for s in _parse_json_object(resp).get("tool_chain", [])
                 if isinstance(s, str) and s in pool_ids]
        seen, out = set(), []
        for s in chain:
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out

    @staticmethod
    def _format_broken_feedback(broken: List[Dict]) -> str:
        """Format incompatible adjacent pairs into LLM-readable feedback."""
        lines = []
        for b in broken:
            lines.append(
                f"- {b['prev']} (outputs {b['prev_out']}) -> {b['next']} "
                f"(inputs {b['next_in']}): type mismatch")
        return "\n".join(lines)


# ==============================
#  Test Run
# ==============================

def main():
    """Test the retrieval framework."""
    set_seed()

    print("\n" + "#" * 60)
    print("# 子图检索框架测试")
    print("#" * 60)

    # Load the KG
    print("\n[1/4] 加载 GeoTKG 知识图谱...")
    if not config.KG_CACHE_FILE.exists():
        print("  错误：请先运行 01_kg_construction.py 构建知识图谱")
        return

    with open(config.KG_CACHE_FILE, "rb") as f:
        kg = pickle.load(f)
    print(f"  加载完成: {kg.number_of_nodes()} 节点, {kg.number_of_edges()} 边")

    # Create the retriever
    retriever = GeoTKGRetriever(kg)

    # Test tasks
    test_tasks = [
        "对道路图层进行100米的缓冲区分析，然后与建筑物图层进行相交分析",
        "从DEM数据中提取坡度和坡向，然后进行重分类",
        "将多个矢量图层合并，然后按行政区字段进行融合",
        "对点数据进行核密度分析，生成热力图",
        "将栅格数据按矢量边界进行裁剪，然后转换为矢量格式",
    ]

    print("\n[2/4] 测试检索流程...")
    for i, task in enumerate(test_tasks, 1):
        print(f"\n--- 测试任务 {i}: {task[:50]}... ---")
        result = retriever.retrieve(task)

        print(f"  语义要素: {result['semantic_elements']}")
        print(f"  粗筛候选数: {result['num_coarse']}")
        print(f"  精排结果:")
        for tool, score in result["ranked_tools"][:5]:
            print(f"    {tool}: {score:.4f}")
        print(f"  提示词长度: {len(result['prompt'])} 字符")

    print("\n" + "#" * 60)
    print("# 检索框架测试完成！")
    print("#" * 60)


if __name__ == "__main__":
    main()

