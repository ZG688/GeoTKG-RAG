# -*- coding: utf-8 -*-
"""
Shared utility functions: TOML parsing, LLM invocation, metric computation, etc.
"""
import re
import json
import random
import hashlib
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Set, Any
try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:
    import tomli as tomllib  # Python < 3.11

import config


# ========== TOML Parsing ==========




def _simple_toml_parse(filepath: Path) -> Dict:
    """Simple TOML parser (only handles the TOML structure used in this project)"""
    result = {}
    with open(filepath, "r", encoding="utf-8") as f:
        content = f.read()

    # Extract tool_ID
    m = re.search(r'tool_ID\s*=\s*["\']([^"\']+)["\']', content)
    if m:
        result["tool_ID"] = m.group(1)

    # Extract tool_name
    m = re.search(r'tool_name\s*=\s*["\']([^"\']+)["\']', content)
    if m:
        result["tool_name"] = m.group(1)

    # Extract brief_description (triple-quoted)
    m = re.search(r"brief_description\s*=\s*'''(.+?)'''", content, re.DOTALL)
    if m:
        result["brief_description"] = m.group(1).strip()

    # Extract parameters
    m = re.search(r"parameters\s*=\s*'''(.+?)'''", content, re.DOTALL)
    if m:
        result["parameters"] = m.group(1).strip()

    # Extract full_description if present
    m = re.search(r"full_description\s*=\s*'''(.+?)'''", content, re.DOTALL)
    if m:
        result["full_description"] = m.group(1).strip()

    # Extract code_example
    m = re.search(r"code_example\s*=\s*'''(.+?)'''", content, re.DOTALL)
    if m:
        result["code_example"] = m.group(1).strip()

    return result


def parse_toml_file(filepath: Path) -> Optional[Dict]:
    """Parse a single TOML tool file"""
    try:
        with open(filepath, "rb") as f:
            return tomllib.load(f)
    except Exception:
        return _simple_toml_parse(filepath)


def load_all_tools(tools_dir: Path = None) -> List[Dict]:
    """Load all TOML tool files"""
    if tools_dir is None:
        tools_dir = config.TOOLS_DIR
    tools = []
    for f in sorted(tools_dir.glob("*.toml")):
        try:
            data = parse_toml_file(f)
            if data and "tool_ID" in data:
                tools.append(data)
        except Exception as e:
            print(f"  [WARN] 解析失败 {f.name}: {e}")
    return tools


def extract_params_from_text(param_text: str) -> List[Dict]:
    """Extract structured parameter information from the parameters field text"""
    if not param_text:
        return []
    params = []
    lines = param_text.strip().split("\n")
    for line in lines:
        line = line.strip()
        if not line or line.startswith("Type:") or line.startswith("Default:"):
            continue
        # Match "PARAM_NAME: Description"
        m = re.match(r'^([A-Z_][A-Z_0-9]*)\s*:\s*(.+)$', line)
        if m:
            name = m.group(1)
            desc = m.group(2).strip()
            # Detect type hints
            type_match = re.search(r'Type:\s*\[([^\]]+)\]', desc)
            ptype = type_match.group(1) if type_match else "unknown"
            # Detect optional
            is_optional = "Optional" in desc or "optional" in desc
            params.append({
                "name": name,
                "description": desc,
                "type": ptype,
                "optional": is_optional,
            })
    return params


def parse_code_example(code_text: str) -> Dict:
    """Extract the tool call signature from code_example"""
    if not code_text:
        return {"has_example": False, "processing_call": None, "parameters": {}}
    result = {"has_example": True, "processing_call": None, "parameters": {}}
    # Extract processing.run call
    m = re.search(r'processing\.run\s*\(\s*"([^"]+)"\s*,\s*(\{.+?\})\s*\)', code_text, re.DOTALL)
    if m:
        result["processing_call"] = m.group(1)
        # Extract parameter keys
        param_dict_str = m.group(2)
        param_keys = re.findall(r'["\']([A-Z_][A-Z_0-9]*)["\']\s*:', param_dict_str)
        result["parameters"] = param_keys
    return result


# ========== Tool Classification ==========

def classify_tool_category(tool_id: str) -> str:
    """Classify a tool by its tool_ID"""
    prefix = tool_id.split(":")[0].lower() if ":" in tool_id else tool_id.lower()
    category_map = {
        "native": "Vector Analysis",
        "gdal": "GDAL Raster/Vector",
        "grass7": "GRASS GIS",
        "qgis": "QGIS Native",
        "pdal": "Point Cloud (PDAL)",
        "saga": "SAGA GIS",
        "otb": "Orfeo Toolbox",
    }
    for key, cat in category_map.items():
        if prefix.startswith(key):
            return cat
    return "Other"


# ========== LLM Call Wrapper ==========

def call_llm(prompt: str, llm_name: str = "GPT-4o", system_prompt: str = None) -> str:
    """
    Call the LLM API.
    Returns a simulated result under LLM_SIMULATION_MODE, for framework validation.
    """
    if config.LLM_SIMULATION_MODE:
        return _simulate_llm_response(prompt, llm_name)
    return _real_llm_call(prompt, llm_name, system_prompt)


def _simulate_llm_response(prompt: str, llm_name: str) -> str:
    """Simulate an LLM response (for framework validation and debugging)"""
    # Return a reasonable simulated response based on the prompt content
    prompt_lower = prompt.lower()

    if "semantic elements" in prompt_lower or "意图识别" in prompt_lower or "意图" in prompt_lower:
        return _simulate_intent_extraction(prompt)
    if "query graph" in prompt_lower or "查询图" in prompt_lower:
        return _simulate_query_graph(prompt)
    if "tool selection" in prompt_lower or "choose the correct" in prompt_lower or "选择工具" in prompt_lower:
        return _simulate_tool_selection(prompt, llm_name)
    if "参数填写" in prompt_lower or "parameter" in prompt_lower:
        return _simulate_parameter_filling(prompt)
    return f"[{llm_name} Simulated Response]: Analysis of the given task."


def _simulate_intent_extraction(prompt: str) -> str:
    """Simulate intent / semantic element extraction (based on keywords in the task description)"""
    prompt_lower = prompt.lower()
    
    # Detect operation intent from keywords
    intent = "unknown"
    if any(w in prompt_lower for w in ["缓冲", "buffer"]):
        intent = "buffer_analysis"
    elif any(w in prompt_lower for w in ["裁剪", "clip"]):
        intent = "clip_analysis"
    elif any(w in prompt_lower for w in ["相交", "intersection", "交集"]):
        intent = "intersection_analysis"
    elif any(w in prompt_lower for w in ["融合", "dissolve", "溶解"]):
        intent = "dissolve_analysis"
    elif any(w in prompt_lower for w in ["坡度", "slope"]):
        intent = "slope_analysis"
    elif any(w in prompt_lower for w in ["坡向", "aspect"]):
        intent = "aspect_analysis"
    elif any(w in prompt_lower for w in ["山影", "hillshade", "晕渲"]):
        intent = "hillshade_analysis"
    elif any(w in prompt_lower for w in ["重分类", "reclassif"]):
        intent = "reclassification"
    elif any(w in prompt_lower for w in ["栅格计算", "raster calc"]):
        intent = "raster_calculator"
    elif any(w in prompt_lower for w in ["联合", "union"]):
        intent = "union_analysis"
    elif any(w in prompt_lower for w in ["差分", "difference", "差异", "擦除"]):
        intent = "difference_analysis"
    elif any(w in prompt_lower for w in ["核密度", "heatmap", "热力"]):
        intent = "heatmap_analysis"
    elif any(w in prompt_lower for w in ["转矢量", "polygonize", "栅格转"]):
        intent = "raster_to_vector"
    elif any(w in prompt_lower for w in ["统计", "zonal", "分区统计"]):
        intent = "zonal_statistics"
    elif any(w in prompt_lower for w in ["合并", "merge"]):
        intent = "merge_analysis"
    
    # Detect geometry type
    geo_type = "Polygon"
    if any(w in prompt_lower for w in ["点", "point"]):
        geo_type = "Point"
    elif any(w in prompt_lower for w in ["线", "line", "道路", "河流", "管线"]):
        geo_type = "Line"
    
    # Detect input type
    input_type = "vector"
    if any(w in prompt_lower for w in ["栅格", "raster", "dem", "高程", "坡度"]):
        input_type = "raster"
    elif any(w in prompt_lower for w in ["点云", "point cloud", "pdal", "lidar"]):
        input_type = "pointcloud"
    
    # Detect output type
    output_type = "vector"
    if any(w in prompt_lower for w in ["栅格", "raster", "tif", "坡度", "坡向"]):
        output_type = "raster"
    
    return json.dumps({
        "input_data_type": input_type,
        "geometry_type": geo_type,
        "target_output_type": output_type,
        "operation_intent": intent,
        "key_entities": [],
        "constraints": {},
    }, ensure_ascii=False)


def _simulate_query_graph(prompt: str) -> str:
    """Simulate query graph construction"""
    return json.dumps({
        "nodes": [
            {"type": "InputData", "label": "VectorLayer", "properties": {"geometry": "Polygon"}},
            {"type": "OutputData", "label": "VectorLayer", "properties": {"geometry": "Polygon"}},
            {"type": "Operation", "label": "Buffer", "properties": {"distance": "100"}},
        ],
        "edges": [
            {"source": "InputData", "target": "Operation", "relation": "requires_input"},
            {"source": "Operation", "target": "OutputData", "relation": "produces_output"},
        ],
    }, ensure_ascii=False)


def _simulate_tool_selection(prompt: str, llm_name: str) -> str:
    """Simulate tool selection"""
    # Extract the candidate tool list from the prompt
    lines = prompt.split("\n")
    tools_in_prompt = []
    for line in lines:
        m = re.match(r'^\d+\.\s*([a-z_]+(?:[:.][a-z_]+)?)', line.strip(), re.IGNORECASE)
        if m:
            tools_in_prompt.append(m.group(1))

    # Simple heuristic: prefer common tools such as native:buffer and native:clip
    preferred = ["native:buffer", "native:clip", "native:intersection", "native:difference",
                  "native:dissolve", "gdal:dissolve", "native:buffer", "qgis:clip"]
    selected = []
    for p in preferred:
        if p in tools_in_prompt:
            selected.append(p)
            if len(selected) >= 3:
                break
    if not selected and tools_in_prompt:
        selected = tools_in_prompt[:3]

    accuracy = {"GPT-4o": 0.85, "Claude-3.5-Sonnet": 0.82, "Gemini-1.5-Pro": 0.80,
                "Qwen2.5-72B": 0.76, "DeepSeek-V3": 0.78}
    acc = accuracy.get(llm_name, 0.78)

    # Simulate correct / incorrect selection
    if random.random() < acc:
        return json.dumps({"selected_tools": ["native:buffer", "native:dissolve"], "confidence": acc}, ensure_ascii=False)
    else:
        wrong_choices = [t for t in tools_in_prompt if t not in selected]
        if wrong_choices:
            return json.dumps({"selected_tools": [wrong_choices[0]], "confidence": 0.3}, ensure_ascii=False)
    return json.dumps({"selected_tools": selected[:2], "confidence": acc}, ensure_ascii=False)


def _simulate_parameter_filling(prompt: str) -> str:
    """Simulate parameter filling"""
    return json.dumps({
        "parameters": {"INPUT": "input_layer", "DISTANCE": 100, "SEGMENTS": 5, "OUTPUT": "result"},
    }, ensure_ascii=False)


def _real_llm_call(prompt: str, llm_name: str, system_prompt: str = None) -> str:
    """Real LLM API call (OpenAI-compatible protocol, requests-based, works with DeepSeek/OpenAI/Qwen, etc.)"""
    llm_config = config.LLM_API_CONFIG.get(llm_name, {})
    api_key = llm_config.get("api_key", "")
    if not api_key:
        print(f"  [WARN] {llm_name} API Key 未配置，使用模拟模式")
        return _simulate_llm_response(prompt, llm_name)

    provider = llm_config.get("provider", "openai")
    model = llm_config.get("model", "gpt-4o")
    base_url = llm_config.get("base_url", "https://api.openai.com/v1")

    if provider != "openai":
        print(f"  [WARN] 不支持的 provider: {provider}，使用模拟模式")
        return _simulate_llm_response(prompt, llm_name)

    import time
    max_retries = 3
    for attempt in range(max_retries):
        try:
            import requests
            url = f"{base_url.rstrip('/')}/chat/completions"
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            resp = requests.post(
                url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": model, "messages": messages, "temperature": 0.1, "max_tokens": 2048},
                timeout=120,
            )
            if resp.status_code != 200:
                print(f"  [ERROR] LLM API 返回 {resp.status_code}: {resp.text[:300]}")
                return _simulate_llm_response(prompt, llm_name)
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"  [WARN] LLM 调用失败 (attempt {attempt+1}/{max_retries}): {e}")
            if attempt < max_retries - 1:
                time.sleep(2 * (attempt + 1))
                continue
            return _simulate_llm_response(prompt, llm_name)
    return _simulate_llm_response(prompt, llm_name)


# ========== Evaluation Metrics ==========

def canonical_tool_id(tool_id: str) -> str:
    """Normalize a tool ID to its algorithm-equivalent group (native/gdal/qgis implementations of the same algorithm are treated as equivalent)"""
    if not tool_id:
        return tool_id
    # First map via GT (native:* missing from the KG -> gdal:/qgis:*), then normalize to the equivalent group
    mapped = config.GT_TOOL_ID_MAP.get(tool_id, tool_id)
    return config.TOOL_TO_GROUP.get(mapped, mapped)


def compute_recall_at_k(relevant: Set[str], retrieved: List[str], k: int) -> float:
    """Compute Recall@K (a hit is judged by algorithm-equivalent group, and hits are counted per distinct group)"""
    if not relevant:
        return 1.0
    relevant_c = {canonical_tool_id(t) for t in relevant}
    retrieved_c = {canonical_tool_id(t) for t in retrieved[:k]}
    hits = len(retrieved_c & relevant_c)
    return hits / len(relevant_c)


def compute_mrr(relevant: Set[str], retrieved: List[str]) -> float:
    """Compute MRR (Mean Reciprocal Rank, with hits judged by algorithm-equivalent group)"""
    relevant_c = {canonical_tool_id(t) for t in relevant}
    for i, t in enumerate(retrieved, 1):
        if canonical_tool_id(t) in relevant_c:
            return 1.0 / i
    return 0.0


def compute_precision_at_k(predicted: List[str], ground_truth: List[str], k: int = None) -> float:
    """Compute Precision@k (with hits judged by algorithm-equivalent group).

    The denominator is fixed to k: when k is None it falls back to len(predicted)
    (for backward compatibility); when k is passed explicitly, missing positions
    among fewer than k returned items count as misses, so that Precision stays
    comparable across methods that return different numbers of items (e.g. GeoTKG
    often returns fewer than 10).
    """
    if k is None:
        k = len(predicted)
    if k <= 0:
        return 0.0
    pred_set = {canonical_tool_id(p) for p in predicted}
    gt_set = {canonical_tool_id(g) for g in ground_truth}
    correct = len(pred_set & gt_set)
    return correct / k


def compute_accuracy(predicted: List[str], ground_truth: List[str]) -> float:
    """Backward-compatible call: the old "accuracy" was actually Recall@5, now unified as Precision@k."""
    return compute_precision_at_k(predicted, ground_truth)


def compute_parameter_accuracy(pred_params: Dict, gt_params: Dict) -> float:
    """Compute parameter accuracy"""
    if not gt_params:
        return 1.0
    correct = 0
    for key, value in gt_params.items():
        if key in pred_params and str(pred_params[key]) == str(value):
            correct += 1
    return correct / len(gt_params)


def compute_task_completion_rate(success: List[bool]) -> float:
    """Compute task completion rate"""
    if not success:
        return 0.0
    return sum(success) / len(success)


def compute_executable_rate(executable: List[bool]) -> float:
    """Compute executable rate"""
    if not executable:
        return 0.0
    return sum(executable) / len(executable)


# ========== Utility Functions ==========

def set_seed(seed: int = None):
    """Set the random seed"""
    if seed is None:
        seed = config.RANDOM_SEED
    random.seed(seed)
    np.random.seed(seed)


def ensure_dir(path: Path):
    """Ensure the directory exists"""
    path.mkdir(parents=True, exist_ok=True)


def save_json(data, filepath: Path):
    """Save a JSON file"""
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(filepath: Path) -> Dict:
    """Load a JSON file"""
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)


def get_tool_id_short(tool_id: str) -> str:
    """Get the short form of a tool ID"""
    return tool_id.replace(":", "_").replace("-", "_")


# ========== Implicit Rewriting (Mixed Task Set Construction) ==========

# Implicit-rewriting rules for operation words: each category -> (regex, rewrite function)
# \1 \2 are capture groups (entities/numbers); the rewrite function returns a new
# description without the canonical operation word
IMPLICIT_RULES = [
    # 1. Buffer + intersect combination: buffer X by D meters, then intersect with Y
    (r'对(.+?)进行(\d+)米缓冲区分析，然后与(.+?)进行相交分析',
     lambda m: '划定{}周边{}米的影响范围，找出其中与{}重叠的部分'.format(m.group(1), m.group(2), m.group(3))),
    # 2. Vector intersection: compute the intersection area of X and Y
    (r'计算(.+?)与(.+?)的交集区域',
     lambda m: '计算{}与{}共同覆盖的区域'.format(m.group(1), m.group(2))),
    # 3. Raster to vector: convert raster X to vector polygons
    (r'将栅格(.+?)转换为矢量多边形',
     lambda m: '把栅格{}按像元勾画为面状要素'.format(m.group(1))),
    # 4. Vector buffer: buffer X by D meters
    (r'对(.+?)进行(\d+)米的缓冲区分析',
     lambda m: '划定{}周边{}米的影响区域'.format(m.group(1), m.group(2))),
    # 5. Clip + dissolve combination: clip Y with X, then dissolve by field Z
    (r'先用(.+?)裁剪(.+?)，然后按(.+?)字段进行融合',
     lambda m: '先按{}取{}的边界内范围，再按{}字段归并同类区域'.format(m.group(1), m.group(2), m.group(3))),
    # 6. Slope + reclassify combination: extract slope from X, then reclassify into N classes
    (r'从(.+?)中提取坡度，然后对坡度进行重分类为(\d+)类',
     lambda m: '根据{}计算地面倾斜程度，并将倾斜程度划分为{}级'.format(m.group(1), m.group(2))),
    # 7. Vector difference: compute the difference area of X and Y
    (r'计算(.+?)与(.+?)的差异区域',
     lambda m: '计算{}中不属于{}的部分'.format(m.group(1), m.group(2))),
    # 8. Raster reclassification: reclassify raster X, reassigning Z to new values
    (r'对(.+?)栅格进行重分类，将(.+?)重新赋值',
     lambda m: '将{}栅格的数值{}按新规则重新赋值'.format(m.group(1), m.group(2))),
    # 9. Buffer + clip + statistics: buffer points X by D meters, then clip Y with the result and summarize
    (r'对(.+?)点进行(\d+)米缓冲区，然后用结果裁剪(.+?)并统计',
     lambda m: '划定{}点周边{}米范围，用该范围截取{}并汇总其值'.format(m.group(1), m.group(2), m.group(3))),
    # 10. Multi-step spatial analysis: compute the intersection of X and Y, then dissolve and summarize by Z
    (r'计算(.+?)与(.+?)的交集，然后按(.+?)进行融合统计',
     lambda m: '计算{}与{}共同覆盖的部分，再按{}归并同类并汇总'.format(m.group(1), m.group(2), m.group(3))),
    # 11. Vector union: union X and Y
    (r'对(.+?)和(.+?)进行联合操作',
     lambda m: '将{}与{}整合为一份完整图层'.format(m.group(1), m.group(2))),
    # 12. Vector clip: clip Y using X
    (r'使用(.+?)对(.+?)进行裁剪',
     lambda m: '使用{}截取{}的对应部分'.format(m.group(1), m.group(2))),
    # 13. Raster calculation: use the raster calculator to perform operation Z on rasters X and Y
    (r'使用栅格计算器对(.+?)和(.+?)栅格进行(.+?)运算',
     lambda m: '对{}与{}两幅栅格执行条件运算：{}'.format(m.group(1), m.group(2), m.group(3))),
    # 14. Vector dissolve: dissolve/merge Y by field X
    (r'按(.+?)字段对(.+?)进行融合/溶解操作',
     lambda m: '按{}字段将{}中属性相同的相邻要素归并为一类'.format(m.group(1), m.group(2))),
    # 15. Raster hillshade: perform hillshade/terrain shading analysis on X
    (r'对(.+?)进行山影/地貌晕渲分析',
     lambda m: '对{}模拟光照阴影下的明暗效果'.format(m.group(1))),
    # 16. Raster slope: extract slope information from X
    (r'从(.+?)中提取坡度信息',
     lambda m: '根据{}计算地面倾斜程度'.format(m.group(1))),
    # 17. Raster aspect: extract aspect information from X
    (r'从(.+?)中提取坡向信息',
     lambda m: '根据{}计算坡面朝向'.format(m.group(1))),
    # 18. Vector to raster: rasterize vector X with an N-meter pixel size
    (r'将矢量(.+?)栅格化，像元大小为(\d+)米',
     lambda m: '把矢量{}按{}米大小的像元划分为规则格网'.format(m.group(1), m.group(2))),
    # 19. Vector merge: merge X into a single layer
    (r'将(.+?)合并为一个图层',
     lambda m: '把{}整合到同一个图层中'.format(m.group(1))),
    # 20. Contour generation: generate contours from X with an N-meter interval
    (r'从(.+?)生成等高线，等高距为(\d+)米',
     lambda m: '根据{}的地形起伏，按{}米间隔勾画等值线'.format(m.group(1), m.group(2))),
    # 21. Reprojection: reproject X to the Y coordinate system
    (r'将(.+?)重投影到(.+?)坐标系',
     lambda m: '把{}转换到{}坐标系统'.format(m.group(1), m.group(2))),
    # 22. Geometry densification: densify the geometries of X by adding N vertices per segment
    (r'对(.+?)的几何进行加密，每段增加(\d+)个顶点',
     lambda m: '在{}的几何边界上，每个线段再补充{}个中间节点'.format(m.group(1), m.group(2))),
    # 23. Geometry repair: fix invalid geometries in X
    (r'修复(.+?)中的无效几何',
     lambda m: '检查{}中不规范的几何对象并使其符合拓扑规则'.format(m.group(1))),
    # 24. Spatial join: join attributes from X to Y by spatial location
    (r'将(.+?)的属性按空间位置连接到(.+)',
     lambda m: '依据空间位置关系，把{}的属性信息挂接到{}'.format(m.group(1), m.group(2))),
    # 25. Attribute table join: join the attribute table of X to Y by field F
    (r'按(.+?)字段将(.+?)的属性表连接到(.+)',
     lambda m: '依据{}字段，把{}的属性信息附加到{}'.format(m.group(1), m.group(2), m.group(3))),
    # 26. Kernel density: estimate kernel density of X to generate a heatmap
    (r'对(.+?)进行核密度估计，生成热力图',
     lambda m: '根据{}的空间分布密度，生成连续的热度分布图'.format(m.group(1))),
    # 27. IDW interpolation: use inverse distance weighting to generate raster Y from X
    (r'使用反距离加权插值，从(.+?)生成(.+?)栅格',
     lambda m: '基于{}的采样值，估计整个区域{}的空间连续分布'.format(m.group(1), m.group(2))),
    # 28. TIN interpolation: use triangulated irregular network interpolation to generate raster Y from X
    (r'使用不规则三角网插值，从(.+?)生成(.+?)栅格',
     lambda m: '基于{}构建三角网格面，推求全区{}的连续分布'.format(m.group(1), m.group(2))),
    # 29. Viewshed analysis: compute the viewshed of X over Y
    (r'计算(.+?)在(.+?)上的可视域',
     lambda m: '判断从{}出发在{}范围内能够通视的区域'.format(m.group(1), m.group(2))),
    # 30. Shortest path: compute the shortest path from start to end on X
    (r'计算(.+?)中从起点到终点的最短路径',
     lambda m: '在{}上寻找连接起点与终点距离最小的通行路线'.format(m.group(1))),
]

# description_en synchronized rewriting rules (canonical English operation word -> implicit phrasing)
IMPLICIT_EN_RULES = [
    (r'Create buffer on (.+?), then intersect with (.+)',
     lambda m: 'Delineate the zone within the given distance around {}, then find parts overlapping with {}'.format(m.group(1), m.group(2))),
    (r'Calculate the intersection of (.+?) and (.+)',
     lambda m: 'Calculate the area jointly covered by {} and {}'.format(m.group(1), m.group(2))),
    (r'Convert raster (.+?) to vector polygons',
     lambda m: 'Outline the raster {} into polygon features by pixels'.format(m.group(1))),
    (r'Perform a \d+-meter buffer analysis on (.+)',
     lambda m: 'Delineate the surrounding zone within the given distance around {}'.format(m.group(1))),
    (r'Clip (.+?) by (.+?), then dissolve by (.+)',
     lambda m: 'Take the portion of {} within {}, then merge adjacent similar zones by {}'.format(m.group(1), m.group(2), m.group(3))),
    (r'Extract slope from (.+?), then reclassify into (\d+) classes',
     lambda m: 'Compute the terrain inclination from {}, then divide the inclination into {} levels'.format(m.group(1), m.group(2))),
    (r'Calculate the difference \(erase\) of (.+?) minus (.+)',
     lambda m: 'Calculate the parts of {} not belonging to {}'.format(m.group(1), m.group(2))),
    (r'Reclassify (.+)',
     lambda m: 'Reassign values of the {} according to new rules'.format(m.group(1))),
    (r'Buffer, clip, then compute zonal statistics',
     lambda m: 'Delineate a zone, take its intersection area, and summarize the values'),
    (r'Intersect, dissolve, and compute statistics by (.+)',
     lambda m: 'Calculate the jointly covered area, then merge similar types and summarize by {}'.format(m.group(1))),
    (r'Perform a union operation on (.+?) and (.+)',
     lambda m: 'Integrate {} and {} into a single complete layer'.format(m.group(1), m.group(2))),
    (r'Clip (.+?) using (.+)',
     lambda m: 'Extract the corresponding portion of {} using {}'.format(m.group(1), m.group(2))),
    (r'Use raster calculator to perform (.+?) on (.+)',
     lambda m: 'Perform conditional computation on {}: {}'.format(m.group(2), m.group(1))),
    (r'Dissolve (.+?) by the (.+?) field',
     lambda m: 'Merge adjacent features with the same {} value within {} into one class'.format(m.group(2), m.group(1))),
    (r'Generate hillshade from (.+)',
     lambda m: 'Simulate the light-shadow shading effect on {}'.format(m.group(1))),
    (r'Extract slope from (.+)',
     lambda m: 'Compute the terrain inclination from {}'.format(m.group(1))),
    (r'Extract aspect from (.+)',
     lambda m: 'Compute the slope-facing direction from {}'.format(m.group(1))),
    (r'Rasterize the vector layer (.+?) with a (\d+)-meter pixel size',
     lambda m: 'Turn the vector layer {} into a regular grid with {}-meter cells'.format(m.group(1), m.group(2))),
    (r'Merge (.+?) into a single layer',
     lambda m: 'Combine {} into one single layer'.format(m.group(1))),
    (r'Generate contour lines from (.+?) with a (\d+)-meter interval',
     lambda m: 'Trace elevation isolines from {} at {}-meter intervals'.format(m.group(1), m.group(2))),
    (r'Reproject (.+?) to the (.+?) coordinate system',
     lambda m: 'Transform {} into the {} coordinate system'.format(m.group(1), m.group(2))),
    (r'Densify the geometries of (.+?) by adding (\d+) vertices per segment',
     lambda m: 'Add {} extra points along each segment of the geometry of {}'.format(m.group(2), m.group(1))),
    (r'Fix geometries in (.+)',
     lambda m: 'Repair invalid geometries within {}'.format(m.group(1))),
    (r'Join attributes from (.+?) to (.+?) by location',
     lambda m: 'Transfer the attributes of {} onto {} according to their spatial location'.format(m.group(1), m.group(2))),
    (r'Join attributes from (.+?) to (.+?) by the (.+?) field',
     lambda m: 'Attach the attributes of {} to {} using the shared {} field'.format(m.group(1), m.group(2), m.group(3))),
    (r'Generate a heatmap using kernel density estimation on (.+)',
     lambda m: 'Estimate the spatial density distribution of {} as a continuous surface'.format(m.group(1))),
    (r'Perform IDW interpolation on (.+?) to produce a (.+?) raster',
     lambda m: 'Estimate the continuous {} surface across the region from the samples at {}'.format(m.group(2), m.group(1))),
    (r'Perform TIN interpolation on (.+?) to produce a (.+?) raster',
     lambda m: 'Build a triangular mesh surface from {} to derive the continuous {} field'.format(m.group(1), m.group(2))),
    (r'Compute the viewshed of (.+?) on (.+)',
     lambda m: 'Determine the area visible from {} over {}'.format(m.group(1), m.group(2))),
    (r'Compute the shortest path from a start point to an end point on (.+)',
     lambda m: 'Find the minimum-distance route between the start and end points along {}'.format(m.group(1))),
]


def implicit_rewrite_description(desc: str) -> str:
    """Make the operation word in a task description implicit (the operation word no longer appears explicitly, forcing the query-graph LLM to infer it)"""
    for pattern, fn in IMPLICIT_RULES:
        if re.search(pattern, desc):
            return fn(re.match(pattern, desc))
    return desc  # leave unchanged if no rule matches


def implicit_rewrite_description_en(desc_en: str) -> str:
    """Make the operation word in an English task description implicit (synchronized rewriting to keep data consistent)"""
    for pattern, fn in IMPLICIT_EN_RULES:
        if re.search(pattern, desc_en):
            return fn(re.match(pattern, desc_en))
    return desc_en




