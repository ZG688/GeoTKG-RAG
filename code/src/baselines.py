# -*- coding: utf-8 -*-
"""
03_baselines.py — Baseline method implementations (paper Section 5.1)

Implements the baseline comparison methods:
  B1: Zero-shot prompting (full tool list)
  B2: BM25 retrieval
  B3: Dense vector retrieval (BGE-large style)
  B4: Generic GraphRAG (Microsoft GraphRAG style)
  B5: Proposed GeoTKG (calls 02_retrieval_framework)
"""
import sys
import json
import re
import math
import pickle
from pathlib import Path
from collections import Counter, defaultdict
from typing import List, Dict, Tuple, Optional, Set

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.utils import (
    call_llm, load_all_tools, set_seed, compute_recall_at_k, compute_mrr
)


# ==============================
#  B1: Zero-shot Prompting
# ==============================

class ZeroShotBaseline:
    """
    B1: Zero-shot prompting baseline.

    Strategy: put all 607 tools (ID + name only, to keep the prompt compact) into the
    prompt at once and let the LLM directly rank and select the top-k by relevance.
    DeepSeek-V3's context window is large enough to hold the full tool list.
    """

    def __init__(self, llm_name: str = "DeepSeek-V3"):
        self.tools = load_all_tools()
        self.llm_name = llm_name

    def _tool_list(self) -> str:
        """Generate the tool list text (all 607 tools, ID + name only to keep the prompt compact)."""
        lines = []
        for i, t in enumerate(self.tools, 1):
            tid = t.get("tool_ID", "")
            name = t.get("tool_name", "")
            lines.append(f"{i}. {tid} ({name})")
        return "\n".join(lines)

    def retrieve(self, task_description: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Use the LLM to select tools directly."""
        tool_list = self._tool_list()

        prompt = f"""Given the following geospatial task, select the most appropriate QGIS processing tools.

Task: {task_description}

Available tools (full list):
{tool_list}

Please select the top-{top_k} most relevant tools, ordered by relevance (most relevant first).
Output as a JSON list of tool IDs.
Respond in JSON format: {{"selected_tools": ["tool_id_1", "tool_id_2", ...], "reasoning": "..."}}
"""
        response = call_llm(prompt, llm_name=self.llm_name)
        result = _extract_json_obj(response)
        selected = result.get("selected_tools", []) if isinstance(result, dict) else []
        if not isinstance(selected, list):
            selected = []
        # Assign equal (reciprocal-rank) weights
        return [(t, 1.0 / (i + 1)) for i, t in enumerate(selected[:top_k])]


# ==============================
#  B2: BM25 retrieval
# ==============================

class BM25Retriever:
    """
    B2: BM25 retrieval baseline.

    BM25 is the classic bag-of-words retrieval model.
    """

    def __init__(self):
        self.tools = load_all_tools()
        self.corpus = []
        self.tool_ids = []
        self._build_index()

    def _build_index(self):
        """Build the BM25 index."""
        self.corpus = []
        self.tool_ids = []
        for t in self.tools:
            text = f"{t.get('tool_ID', '')} {t.get('tool_name', '')} {t.get('brief_description', '') or ''} {t.get('full_description', '') or ''} {t.get('parameters', '') or ''}"
            self.corpus.append(text.lower())
            self.tool_ids.append(t.get("tool_ID", ""))

        # Compute document frequency (DF)
        self.doc_count = len(self.corpus)
        self.df = Counter()
        for doc in self.corpus:
            terms = set(doc.split())
            for t in terms:
                self.df[t] += 1

        # Compute document lengths
        self.doc_lengths = [len(doc.split()) for doc in self.corpus]
        self.avg_doc_length = np.mean(self.doc_lengths)

        # BM25 parameters
        self.k1 = 1.5
        self.b = 0.75

    def _bm25_score(self, query_terms: List[str], doc_idx: int) -> float:
        """Compute the BM25 score for a single document."""
        doc = self.corpus[doc_idx]
        doc_terms = doc.split()
        doc_len = self.doc_lengths[doc_idx]
        score = 0.0

        for q in query_terms:
            if q not in doc_terms:
                continue
            tf = doc_terms.count(q)
            idf = math.log((self.doc_count - self.df[q] + 0.5) / (self.df[q] + 0.5) + 1)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_length)
            score += idf * numerator / denominator

        return score

    def retrieve(self, task_description: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """BM25 retrieval."""
        query_terms = task_description.lower().split()

        scores = []
        for i in range(len(self.corpus)):
            score = self._bm25_score(query_terms, i)
            scores.append((self.tool_ids[i], score))

        scores.sort(key=lambda x: (-x[1], x[0]))
        return scores[:top_k]


# ==============================
#  B3: Dense vector retrieval
# ==============================

class DenseRetriever:
    """
    B3: Dense vector retrieval baseline (real BGE embeddings).

    Uses a sentence-transformers BGE model to encode tool documents and task
    descriptions, and retrieves by cosine similarity. Tool embeddings are encoded
    only once per process (module-level cache) to avoid re-encoding per task.
    """

    # Module-level cache: encode tool documents only once per process
    _model = None
    _tool_ids = None
    _tool_embeddings = None

    def __init__(self, embedding_model: str = None):
        if embedding_model is None:
            embedding_model = getattr(config, "EMBEDDING_MODEL", "BAAI/bge-m3")
        self.embedding_model = embedding_model
        self._build_index()

    def _build_index(self):
        """Build the vector index (BGE embeddings + cosine retrieval); tool vectors are cached to disk to avoid re-encoding."""
        if DenseRetriever._tool_embeddings is not None:
            self.model = DenseRetriever._model
            self.tool_ids = DenseRetriever._tool_ids
            self.embeddings = DenseRetriever._tool_embeddings
            return

        # Disk cache: tool vectors are encoded once and loaded directly by later processes (encoding 607 tool documents on CPU is very slow)
        cache_file = getattr(config, "KG_EMBEDDING_FILE", None)
        cache_hit = False
        if cache_file is not None and Path(cache_file).exists():
            try:
                with open(cache_file, "rb") as f:
                    cached = pickle.load(f)
                if cached.get("embedding_model") == self.embedding_model:
                    self.tool_ids = cached["tool_ids"]
                    self.embeddings = cached["embeddings"]
                    cache_hit = True
            except Exception:
                cache_hit = False

        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(self.embedding_model, device="cpu")

        if not cache_hit:
            tools = load_all_tools()
            texts = []
            self.tool_ids = []
            for t in tools:
                text = f"{t.get('tool_ID', '')} {t.get('tool_name', '')} {t.get('brief_description', '') or ''} {t.get('full_description', '') or ''} {t.get('parameters', '') or ''}"
                texts.append(text)
                self.tool_ids.append(t.get("tool_ID", ""))

            self.embeddings = self.model.encode(
                texts, normalize_embeddings=True, show_progress_bar=False,
                batch_size=16, convert_to_numpy=True,
            ).astype("float32")

            if cache_file is not None:
                try:
                    with open(cache_file, "wb") as f:
                        pickle.dump({
                            "embedding_model": self.embedding_model,
                            "tool_ids": self.tool_ids,
                            "embeddings": self.embeddings,
                        }, f)
                except Exception:
                    pass

        # Write to module-level cache
        DenseRetriever._model = self.model
        DenseRetriever._tool_ids = self.tool_ids
        DenseRetriever._tool_embeddings = self.embeddings

    def retrieve(self, task_description: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Dense retrieval (BGE cosine similarity)."""
        q = self.model.encode(
            [task_description], normalize_embeddings=True,
            show_progress_bar=False, convert_to_numpy=True,
        ).astype("float32")[0]
        similarities = self.embeddings @ q  # After normalization, the dot product equals cosine similarity

        results = [(self.tool_ids[i], float(similarities[i]))
                   for i in range(len(self.tool_ids))]
        results.sort(key=lambda x: (-x[1], x[0]))
        return results[:top_k]


# ==============================
#  B11: BM25 + Dense RRF fusion (no KG)
# ==============================

class HybridRRFBaseline:
    """
    B11: BM25 + Dense RRF fusion (no KG).

    Fuses BM25 lexical and Dense vector retrieval scores via RRF, as a "multi-path
    fusion without KG" control. Used to decompose GeoTKG's gains into "RRF fusion
    gain" and "KG structural gain": if B11 is close to B5 (GeoTKG-Index), most of the
    gain comes from multi-path fusion rather than KG structure.
    """

    def __init__(self, embedding_model: str = None):
        self.bm25 = BM25Retriever()
        self.dense = DenseRetriever(embedding_model)

    def retrieve(self, task_description: str, top_k: int = 10) -> List[Tuple[str, float]]:
        # Fuse over the full tool set to avoid missing recalls from top-k truncation
        n = len(self.bm25.tool_ids)
        bm25_res = self.bm25.retrieve(task_description, top_k=n)
        dense_res = self.dense.retrieve(task_description, top_k=n)

        k = 60  # RRF constant
        rrf = {}
        for rank, (tid, _) in enumerate(bm25_res, 1):
            rrf[tid] = rrf.get(tid, 0.0) + 1.0 / (k + rank)
        for rank, (tid, _) in enumerate(dense_res, 1):
            rrf[tid] = rrf.get(tid, 0.0) + 1.0 / (k + rank)

        ranked = sorted(rrf.items(), key=lambda x: (-x[1], x[0]))
        return ranked[:top_k]


# ==============================
#  B4: Generic GraphRAG
# ==============================

class GraphRAGBaseline:
    """
    B4: Generic GraphRAG baseline (simplified Microsoft GraphRAG style).

    Retrieval flow (fixed version):
      1. Text retrieval: BM25 lexically matches tool documents (name + brief/full
         description + parameters) to locate seed tools (same text channel as
         B2_BM25, ensuring a fair comparison);
      2. Community detection: organize tool communities by KG category membership
         (belongs_to_category);
      3. Graph traversal: seeds propagate along alternative_to (equivalent tools,
         strong weight) and depends_on (dependency, weak weight) edges, keeping only
         type=="Tool" nodes to avoid polluting candidates with parameter nodes.

    Fixes (relative to the old version):
      - Old version used tool_id substring matching (a natural-language query almost
        never hits an abbreviated ID) -> switched to BM25 document matching;
      - Old version split providers into 5 "communities" by prefix (almost no
        filtering) -> switched to KG category membership;
      - Old graph propagation pushed has_parameter Parameter nodes into candidates
        -> switched to keeping only Tool nodes.
    """

    def __init__(self, kg_graph=None):
        self.tools = load_all_tools()
        self.kg = kg_graph
        # Reuse BM25 as the text retrieval channel (same source as B2_BM25, for fairness)
        self.bm25 = BM25Retriever()
        self._build_communities()

    def _build_communities(self):
        """Organize tool communities by KG category membership (a simplified GraphRAG community detection)."""
        self.communities = defaultdict(list)
        for t in self.tools:
            tid = t.get("tool_ID", "")
            if self.kg is not None and tid in self.kg:
                cat = self.kg.nodes[tid].get("category", "Unknown")
            else:
                cat = tid.split(":")[0] if ":" in tid else "unknown"
            self.communities[cat].append(tid)

    def retrieve(self, task_description: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """GraphRAG retrieval: BM25 text recall for seeds -> graph traversal propagation (keeping only Tool nodes)."""
        # Step 1: text retrieval (BM25 scores the full set; take non-zero scores as seeds)
        n = len(self.bm25.tool_ids)
        text_res = self.bm25.retrieve(task_description, top_k=n)
        scores = {tid: s for tid, s in text_res if s > 0}
        if not scores:
            return []

        # Step 2: graph traversal propagation (seed tools expand along inter-tool relation edges)
        #   - alternative_to (equivalent tools) high weight, depends_on (dependency) low weight
        #   - keep only type=="Tool" neighbors to avoid Parameter/Category node pollution
        if self.kg is not None:
            seeds = sorted(scores.items(), key=lambda x: -x[1])[:40]
            for tid, s in seeds:
                if tid not in self.kg:
                    continue
                for _, nb in self.kg.out_edges(tid):
                    if self.kg.nodes[nb].get("type") != "Tool":
                        continue
                    rel = self.kg.edges[tid, nb].get("relation", "")
                    decay = 0.9 if rel == "alternative_to" else 0.01
                    scores[nb] = scores.get(nb, 0.0) + s * decay  # Accumulate (PageRank-style), not max

        results = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return results[:top_k]


# ==============================
#  Adversarial baselines: mainstream agent / reranker tool retrieval
# ==============================

def _extract_json_obj(response: str) -> Dict:
    """Robustly parse a JSON object from an LLM response (tolerates markdown fences, surrounding text, and bare arrays)."""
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


def _tool_catalog(items: List[Dict], max_desc: int = 80) -> str:
    """Build candidate tool catalog text: id | name | short description."""
    lines = []
    for i, t in enumerate(items, 1):
        tid = t.get("tool_ID", "")
        name = t.get("tool_name", "")
        desc = (t.get("brief_description") or t.get("full_description") or "").replace("\n", " ")[:max_desc]
        lines.append(f"{i}. {tid} | {name} | {desc}")
    return "\n".join(lines)


class ReActBaseline:
    """B6: ReAct-style iterative tool selection (two rounds of Thought->Action, closest to mainstream agent frameworks).

    Unlike B1's single-pass direct ranking, ReAct first asks the LLM to explicitly
    reason about the required spatial operations and propose a broad candidate
    shortlist, then re-ranks that shortlist in a second round, mimicking an agent's
    think-act-reflect loop.
    """

    def __init__(self, llm_name: str = "DeepSeek-V3"):
        self.tools = load_all_tools()
        self.llm_name = llm_name
        self._by_id = {t.get("tool_ID"): t for t in self.tools}

    def retrieve(self, task_description: str, top_k: int = 10) -> List[Tuple[str, float]]:
        catalog = _tool_catalog(self.tools)

        # Turn 1: Thought + broad candidate shortlist
        prompt1 = f"""You are a geospatial analysis agent selecting QGIS tools.

Task: {task_description}

Available tools (id | name | description):
{catalog}

Reason step by step (Thought), then propose a candidate shortlist of up to 30 tool IDs (Action).
Respond in JSON: {{"thought": "...", "candidate_tools": ["tool_id", ...]}}
"""
        resp1 = call_llm(prompt1, self.llm_name)
        cand_ids = _extract_json_obj(resp1).get("candidate_tools", [])
        cand_ids = [c for c in cand_ids if c in self._by_id]
        if not cand_ids:
            return []
        # Deduplicate while preserving order
        seen = set()
        shortlist = []
        for c in cand_ids:
            if c not in seen:
                seen.add(c)
                shortlist.append(self._by_id[c])

        # Turn 2: re-rank the shortlist to top_k
        short_catalog = _tool_catalog(shortlist)
        prompt2 = f"""Re-rank the following candidate QGIS tools for this task, most relevant first.

Task: {task_description}

Candidates:
{short_catalog}

Return exactly {top_k} tool IDs ranked by relevance.
Respond in JSON: {{"selected_tools": ["tool_id", ...]}}
"""
        resp2 = call_llm(prompt2, self.llm_name)
        selected = _extract_json_obj(resp2).get("selected_tools", [])
        selected = [s for s in selected if s in self._by_id]
        return [(s, 1.0 / (i + 1)) for i, s in enumerate(selected[:top_k])]


class DenseLLMRerankBaseline:
    """B7: Dense + LLM reranking (the common "dynamic tool discovery" approach in LangGraph).

    Recalls Top-N with BGE dense retrieval, then re-ranks Top-N to top_k with an LLM.
    This mirrors the "vector recall + model tool selection" combination in mainstream
    agent frameworks, rather than similarity alone.
    """

    POOL = 50

    def __init__(self, llm_name: str = "DeepSeek-V3"):
        self.llm_name = llm_name
        self.tools = load_all_tools()
        self._by_id = {t.get("tool_ID"): t for t in self.tools}
        self.dense = DenseRetriever()

    def retrieve(self, task_description: str, top_k: int = 10) -> List[Tuple[str, float]]:
        pool = self.dense.retrieve(task_description, top_k=self.POOL)
        pool_ids = [t for t, _ in pool]
        items = [self._by_id[t] for t in pool_ids if t in self._by_id]
        catalog = _tool_catalog(items)
        prompt = f"""Given the candidate QGIS tools below, select and rank the top {top_k} most relevant to the task.

Task: {task_description}

Candidates:
{catalog}

Respond in JSON: {{"selected_tools": ["tool_id", ...]}}
"""
        resp = call_llm(prompt, self.llm_name)
        selected = _extract_json_obj(resp).get("selected_tools", [])
        selected = [s for s in selected if s in self._by_id]
        return [(s, 1.0 / (i + 1)) for i, s in enumerate(selected[:top_k])]


class BM25LLMRerankBaseline:
    """B8: BM25 + LLM reranking (a non-vector reranker baseline)."""

    POOL = 50

    def __init__(self, llm_name: str = "DeepSeek-V3"):
        self.llm_name = llm_name
        self.tools = load_all_tools()
        self._by_id = {t.get("tool_ID"): t for t in self.tools}
        self.bm25 = BM25Retriever()

    def retrieve(self, task_description: str, top_k: int = 10) -> List[Tuple[str, float]]:
        pool = self.bm25.retrieve(task_description, top_k=self.POOL)
        pool_ids = [t for t, _ in pool]
        items = [self._by_id[t] for t in pool_ids if t in self._by_id]
        catalog = _tool_catalog(items)
        prompt = f"""Given the candidate QGIS tools below, select and rank the top {top_k} most relevant to the task.

Task: {task_description}

Candidates:
{catalog}

Respond in JSON: {{"selected_tools": ["tool_id", ...]}}
"""
        resp = call_llm(prompt, self.llm_name)
        selected = _extract_json_obj(resp).get("selected_tools", [])
        selected = [s for s in selected if s in self._by_id]
        return [(s, 1.0 / (i + 1)) for i, s in enumerate(selected[:top_k])]


class StrongZeroShotBaseline:
    """B9: Strengthened zero-shot prompt baseline (structured task decomposition + data type/operation hints).

    Addresses the "is it just a prompt design problem?" concern: provides richer
    structured prompts but still does not use the knowledge graph, isolating the
    independent contribution of KG structural constraints.
    """

    def __init__(self, llm_name: str = "DeepSeek-V3"):
        self.tools = load_all_tools()
        self.llm_name = llm_name
        self._by_id = {t.get("tool_ID"): t for t in self.tools}

    def retrieve(self, task_description: str, top_k: int = 10) -> List[Tuple[str, float]]:
        catalog = _tool_catalog(self.tools)
        prompt = f"""You are an expert geospatial analyst. Select QGIS processing tools for the task.

Task: {task_description}

Instructions:
1. Decompose the task into required spatial operations.
2. Identify input/output data types (vector/raster/point cloud) and geometry types.
3. From the catalog, select the {top_k} tools that best implement these operations.
4. Rank them by relevance, most relevant first.

Available tools (id | name | description):
{catalog}

Respond in JSON: {{"analysis": "...", "selected_tools": ["tool_id", ...]}}
"""
        resp = call_llm(prompt, self.llm_name)
        selected = _extract_json_obj(resp).get("selected_tools", [])
        selected = [s for s in selected if s in self._by_id]
        return [(s, 1.0 / (i + 1)) for i, s in enumerate(selected[:top_k])]


# ==============================
#  B5: GeoTKG (proposed method)
# ==============================

class GeoTKGBaseline:
    """B5: proposed GeoTKG retrieval (wrapped from retrieval_framework)."""

    def __init__(self, kg):
        from src.retrieval_framework import GeoTKGRetriever
        self.retriever = GeoTKGRetriever(kg)

    def retrieve(self, task_description: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """Retrieve using the GeoTKG framework."""
        try:
            result = self.retriever.retrieve(task_description, top_k=top_k)
            return result.get("ranked_tools", [])
        except Exception as e:
            print(f"    [WARN] GeoTKG 检索失败: {e}")
            return []

# ==============================
#  Baseline manager
# ==============================

class BaselineManager:
    """Unified interface for managing all baseline methods."""

    def __init__(self, kg=None, llm_name: str = "DeepSeek-V3"):
        self.baselines = {}
        print("\n初始化所有 Baseline 方法...")

        print("  [B1] Zero-shot Prompting...")
        self.baselines["B1_ZeroShot"] = ZeroShotBaseline(llm_name=llm_name)

        print("  [B2] BM25 Retrieval...")
        self.baselines["B2_BM25"] = BM25Retriever()

        print("  [B3] Dense Retrieval (TF-IDF)...")
        self.baselines["B3_Dense"] = DenseRetriever()

        print("  [B4] GraphRAG...")
        self.baselines["B4_GraphRAG"] = GraphRAGBaseline(kg)

        print("  [B5] GeoTKG (本文方法)...")
        from src.retrieval_framework import GeoTKGRetriever
        self.baselines["B5_GeoTKG"] = GeoTKGBaseline(kg)

        print("  Baseline 初始化完成。\n")

    def get_baseline(self, name: str):
        """Get a specific baseline method."""
        return self.baselines.get(name)

    def get_all_baselines(self):
        """Get all baseline methods."""
        return self.baselines

    def run_all(self, task_description: str, top_k: int = 10) -> Dict[str, List[Tuple[str, float]]]:
        """Run retrieval across all baselines."""
        results = {}
        for name, baseline in self.baselines.items():
            try:
                results[name] = baseline.retrieve(task_description, top_k=top_k)
            except Exception as e:
                print(f"  [ERROR] {name} 运行失败: {e}")
                results[name] = []
        return results


# ==============================
#  Test run
# ==============================

def main():
    """Test all baselines."""
    set_seed()

    print("\n" + "#" * 60)
    print("# Baseline 方法测试")
    print("#" * 60)

    # Load KG (for B4 and B5)
    print("\n[1/3] 加载 GeoTKG...")
    kg = None
    if config.KG_CACHE_FILE.exists():
        import pickle
        with open(config.KG_CACHE_FILE, "rb") as f:
            kg = pickle.load(f)
        print(f"  加载完成: {kg.number_of_nodes()} 节点")
    else:
        print("  警告: KG 文件未找到，B4/B5 将使用简化模式")

    # Initialize the baseline manager
    try:
        manager = BaselineManager(kg)
    except ImportError:
        print("  需要先运行 02_retrieval_framework.py 生成检索模块")
        return

    # Test task
    test_task = "对道路图层进行100米的缓冲区分析"
    print(f"\n[2/3] 测试任务: {test_task}")

    results = manager.run_all(test_task, top_k=5)
    for name, tools in results.items():
        print(f"\n  {name}:")
        for tool, score in tools[:5]:
            print(f"    {tool}: {score:.4f}")

    print("\n[3/3] 保存 Baseline 结果...")
    serializable = {}
    for name, tools in results.items():
        serializable[name] = [(t, float(s)) for t, s in tools]
    save_path = config.RESULTS_DIR / "baseline_test_results.json"
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, ensure_ascii=False, indent=2)
    print(f"  已保存至: {save_path}")

    print("\n" + "#" * 60)
    print("# Baseline 测试完成！")
    print("#" * 60)


if __name__ == "__main__":
    main()







