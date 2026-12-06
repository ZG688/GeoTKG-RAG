# GeoTKG-RAG

**GeoTKG-RAG: Query-Graph-Guided Tool Retrieval under Domain Knowledge Constraints for Geospatial Task Planning**

Official code and data release for the paper *"GeoTKG-RAG: Query-Graph-Guided Tool Retrieval under Domain Knowledge Constraints for Geospatial Task Planning"*.

GeoTKG-RAG is a retrieval framework that helps large language models (LLMs) select the right GIS tools for geospatial task planning. It builds a domain knowledge graph (**GeoTKG**) over QGIS tools, maps a natural-language task into a structured **query graph**, and then retrieves and ranks candidate tools by combining operation-intent alignment, data-type consistency constraints, and dense semantic similarity, with an optional LLM re-ranking stage guarded by rank-anchored arbitration.

---

## Overview

Geospatial agents must pick the correct GIS tool from a large pool of functionally similar tools. Pure text-similarity retrieval struggles with (1) implicit operation intent, (2) data-type / parameter constraints, and (3) set coverage for multi-tool tasks. GeoTKG-RAG addresses these three issues:

1. **GeoTKG construction** — tool functionality, parameters, data types and candidate inter-tool relations are organized into a structured knowledge graph from QGIS tool documentation.
2. **Query graph construction** — an LLM turns the task into a structured query graph (operation intent, inputs/outputs, constraints) and decomposes compound tasks into ordered sub-operations.
3. **Domain-constrained retrieval** — candidate tools are recalled and filtered using operation-intent matching and type-consistency constraints.
4. **Multi-signal fusion ranking** — a domain-constraint score is fused with a BGE-M3 semantic score.
5. **LLM-assisted selection** — optional LLM re-ranking over the top candidates, with rank-anchored arbitration to reconcile the retriever and the LLM.

The paper evaluates the framework on **604 QGIS tools** and an **800-task benchmark** (GeoCompetition-Eval) with explicit and implicit task descriptions.

---

## Repository structure

```
.
├── README.md
├── requirements.txt
├── code/                          # experiment code (all runnable Python)
│   ├── config.py                  # global configuration (paths, retrieval, LLM, ablation)
│   └── src/
│       ├── kg_construction.py     # Section 3: GeoTKG construction
│       ├── retrieval_framework.py # Section 4: GeoTKG-RAG retrieval framework
│       ├── baselines.py           # Section 5.1: baseline methods (B1-B10)
│       ├── generate_eval_tasks.py # Section 5.1: GeoCompetition-Eval generation
│       ├── main_experiment.py     # Section 5.2-5.3: main experiments
│       ├── ablation.py            # Section 5.4: ablation study
│       ├── analysis.py            # Section 6: result analysis
│       ├── visualization.py       # figure / case-study helpers
│       ├── utils.py               # shared utilities (TOML parsing, metrics, LLM calls)
│       └── __init__.py
├── data/                          # datasets (separated from code)
│   ├── qgis_tools/                # 607 QGIS tool TOML documents (raw source)
│   ├── processed/
│   │   ├── geotkg_graph.pkl       # the built GeoTKG (NetworkX DiGraph)
│   │   └── kg_node_embeddings.pkl # cached BGE-M3 node embeddings
│   ├── geo_competition_eval.json  # GeoCompetition-Eval: 800 tasks (explicit + implicit)
│   └── eval_split.json            # core / longtail / multi split metadata
└── results/                       # final experiment results (paper Tables 5-9 & figures)
    ├── v5_FINAL_SUMMARY.md
    ├── v5_paper_numbers.json
    ├── v5_final_stats.json
    ├── v5_replicates_summary.json
    ├── main_experiment_results__{explicit,implicit}_800_v5_final.json
    ├── ablation_v5_summary.json
    ├── multi_ablation.json
    ├── exp_poolsize.json
    ├── flat_baseline_800.json
    ├── flat_baseline_ablation.json
    ├── dep_edge_ablation.json
    ├── giscomp_stratified.json
    ├── kg_statistics.json
    ├── tables/                    # LaTeX source of the main result tables
    └── figures/                   # final PNG figures
```

---

## The GeoTKG knowledge graph

The graph is serialized at `data/processed/geotkg_graph.pkl` (NetworkX `DiGraph`). Node attribute `type` is one of `Tool`, `Parameter`, `DataType`, `Category`; edge attribute `relation` is one of `depends_on`, `has_parameter`, `has_data_type`, `belongs_to_category`, `alternative_to`.

| Statistic | Value |
|-----------|-------|
| Nodes     | 2,816 |
| Edges     | 66,640 |
| Tool nodes | 604 |
| Parameter nodes | 2,191 |
| Category nodes | 6 |
| DataType nodes | 15 |

Note that `depends_on` (61,441 edges) is a coarse-grained, type-compatibility-based **candidate** connection inferred from tool input/output type profiles; it is *not* a verified workflow dependency and is excluded from the main ranking (its retrieval utility is evaluated separately in the ablation).

---

## Datasets

### 1. QGIS tool documents (`data/qgis_tools/`)

607 TOML files describing QGIS processing tools (native, GDAL, GRASS GIS, QGIS, PDAL, and others). Each document contains the tool identifier, name, descriptions, and parameter list. These are the raw input to GeoTKG construction.

### 2. GeoTKG (`data/processed/geotkg_graph.pkl`)

The constructed knowledge graph (see above).

### 3. GeoCompetition-Eval (`data/geo_competition_eval.json`)

800 tool-retrieval tasks, programmatically generated from geospatial operation templates. Each task has:

- `task_id`
- explicit description (retains the operation name / direct cues)
- implicit description (semantically rewritten to reduce lexical overlap)
- `relevant_tools` (ground-truth tool IDs)

The benchmark is split into `core`, `longtail`, and `multi` subsets (see `data/eval_split.json`).

---

## Requirements

- Python 3.8+
- See `requirements.txt` for the core dependencies (`networkx`, `numpy`, `scipy`, `tomli`, `scikit-learn`, `matplotlib`, `openai`).

Full dense retrieval (the BGE-M3 semantic signal) additionally requires `sentence-transformers` and `torch` with a locally cached `BAAI/bge-m3` model (the code forces Hugging Face offline loading by default — see `config.py`). If these are unavailable, the framework falls back to simulation mode.

```bash
pip install -r requirements.txt
```

---

## Configuration

Edit `code/config.py` as needed. Two things to be aware of:

- **LLM backend**: set the `DEEPSEEK_API_KEY` environment variable (or another OpenAI-compatible key) before running the LLM-dependent methods. No API key is bundled with the repository.
- **Paths**: `config.py` derives all paths relative to its own location, so the repository can be placed anywhere. The default layout assumes `data/` and `results/` sit next to `code/`.

---

## Running the pipeline

Run from the repository root. The scripts insert the code directory into `sys.path` automatically.

```bash
# 1. Build the GeoTKG knowledge graph (Section 3)
python code/src/kg_construction.py

# 2. (Optional) Regenerate the evaluation task set (Section 5.1)
python code/src/generate_eval_tasks.py

# 3. Run the main experiment — methods B1-B10 on explicit tasks (Section 5.2-5.3)
python code/src/main_experiment.py

# 4. Ablation study (Section 5.4)
python code/src/ablation.py

# 5. Analysis and visualization (Section 6)
python code/src/analysis.py
python code/src/visualization.py
```

For a quick smoke test, `main_experiment.py` and `ablation.py` accept a `--sample N` flag to use a task subset, and `--simulate` to run without a live LLM.

---

## Methods (B1–B10)

| ID | Method | Description |
|----|--------|-------------|
| B1 | Zero-Shot | LLM directly selects tools from the name/description prompt |
| B2 | BM25 | Lexical (BM25) retrieval |
| B3 | Dense | BGE-M3 dense semantic retrieval |
| B4 | GraphRAG | Graph-based retrieval baseline |
| B5 | GeoTKG-Index | Our index-only variant (query graph + coarse filter + fusion, no final LLM) |
| B6 | ReAct | Iterative reasoning/acting baseline |
| B7 | Dense + LLM Rerank | Dense retrieval followed by LLM re-ranking |
| B8 | BM25 + LLM Rerank | BM25 retrieval followed by LLM re-ranking |
| B9 | Strong Zero-Shot | Stronger zero-shot LLM baseline |
| B10 | GeoTKG + LLM | Our full method (B5 + LLM re-ranking + rank-anchored arbitration) |
| B11 | Hybrid RRF | BM25 + Dense reciprocal-rank fusion |

> The paper's main results (Panel A / Panel B) use these method names; the final numbers are stored in `results/v5_paper_numbers.json` and `results/main_experiment_results__*_800_v5_final.json`.

---

## Results

The final experiment results are provided under `results/` so the paper's numbers can be checked without re-running the (LLM-costly) pipeline.

- **Main results (Tables 5, 6, 7)** — `v5_paper_numbers.json` (Recall@1 / Recall@5 / MRR, stratified by `core` / `longtail` / `multi` / `single`, plus multi-task all-hit recall and paired significance tests), `v5_final_stats.json`, `v5_replicates_summary.json`.
- **Ablation (Table 8)** — `ablation_v5_summary.json`.
- **Dependency-expansion & flat-representation ablation (Table 9)** — `multi_ablation.json`, `dep_edge_ablation.json`, `flat_baseline_800.json`, `flat_baseline_ablation.json`.
- **Candidate-pool size sensitivity (Figure 9)** — `exp_poolsize.json`.
- **LaTeX tables** — `results/tables/*.tex`.
- **Figures** — `results/figures/*.png` (main R@1/R@5, MRR, multi-step recall, ablation, pool size, KG statistics/ontology/subgraph).

A human-readable summary is in `results/v5_FINAL_SUMMARY.md`.

---

## Prompts

All LLM prompts used in the experiments are defined inline in the source code (as Python string literals) so they are fully reproducible and version-controlled together with the code. The main prompt locations are:

| Purpose | File | Where |
|---------|------|-------|
| Query-graph construction (operation intent, I/O, constraints, sub-operation decomposition) | `code/src/retrieval_framework.py` | `QueryGraphBuilder` and related prompt constants |
| Domain-constrained coarse filtering / type-consistency | `code/src/retrieval_framework.py` | `CoarseFilter` helpers |
| LLM-assisted selection (B10 candidate re-ranking) | `code/src/retrieval_framework.py` | `GeoTKGRetriever._llm_select` |
| Rank-anchored arbitration (top-1 disagreement resolution) | `code/src/retrieval_framework.py` | `GeoTKGRetriever._arbitrate_top1` |
| Baseline LLM prompts (Zero-Shot, ReAct, Dense/BM25 + LLM rerank, Strong Zero-Shot) | `code/src/baselines.py` | per-baseline `retrieve` methods |
| Shared LLM request formatting | `code/src/utils.py` | `call_llm` and prompt builders |

Search for the `prompt` / `PROMPT` variables or the `SYSTEM` / `【任务】` markers within those files to locate the exact prompt text.

---

## Access, anonymity & reproducibility

- **Data, code, prompts, config files**: all are included in this repository (`data/`, `code/`, and the prompt definitions above). `config.py` derives all paths relative to its own location, so the repository runs as-is after cloning.
- **Access restrictions**: there are **no access restrictions** on the repository contents. The only external prerequisites are (1) an OpenAI-compatible LLM API key (e.g., `DEEPSEEK_API_KEY`) for the LLM-dependent methods, and (2) the public `BAAI/bge-m3` model weights for the dense-retrieval signal. Both are supplied by the user and are not bundled here.
- **Anonymity**: the repository contains no author names, affiliations, or personal paths. Please host the repository under an anonymized account (or an anonymous file-sharing service) when providing the reviewer link.

---

## Notes & limitations

- The evaluation measures **tool-retrieval accuracy and set coverage** on canonical tool equivalence groups; it does not directly measure end-to-end workflow execution success.
- The `depends_on` relation is coarse (type-compatibility) and is treated as a *candidate* connection only.
- The experiments use a single LLM backend (DeepSeek, OpenAI-compatible API). Cross-model comparison was not performed.
- `generate_eval_tasks.py` optionally imports a few legacy helper modules (`_explicit_rewrite`, `_multi_step_templates`, etc.) with graceful fallbacks; the released benchmark in `data/geo_competition_eval.json` is the authoritative 800-task set and does not require those modules.

---

## Citation

If you use this code or data in your research, please cite our paper:

> *GeoTKG-RAG: Query-Graph-Guided Tool Retrieval under Domain Knowledge Constraints for Geospatial Task Planning.*

---

## License

This repository is provided for research and reproducibility purposes. Please contact the authors for licensing or reuse questions.
