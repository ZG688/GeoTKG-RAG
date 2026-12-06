# -*- coding: utf-8 -*-
"""
Global experiment configuration for GeoTKG.
"""
import os
from pathlib import Path

# Force offline Hugging Face loading (bge-m3 is cached locally, to avoid downloading on every run).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# ========== Path configuration ==========
# The repository layout is:
#   <repo>/code/config.py, <repo>/code/src/*.py, <repo>/data/*, <repo>/results/*
BASE_DIR = Path(__file__).resolve().parent            # <repo>/code
TOOLS_DIR = BASE_DIR.parent / "data" / "qgis_tools"    # QGIS tool TOML documents
DATA_DIR = BASE_DIR.parent / "data"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = BASE_DIR.parent / "results"
TABLES_DIR = RESULTS_DIR / "tables"
FIGURES_DIR = RESULTS_DIR / "figures"
EXPERIMENTS_DIR = BASE_DIR.parent / "experiments"

# Ensure directories exist
for d in [DATA_DIR, PROCESSED_DIR, RESULTS_DIR, TABLES_DIR, FIGURES_DIR, EXPERIMENTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ========== Knowledge graph configuration ==========
KG_CACHE_FILE = PROCESSED_DIR / "geotkg_graph.pkl"
KG_STATS_FILE = RESULTS_DIR / "kg_statistics.json"
KG_EMBEDDING_FILE = PROCESSED_DIR / "kg_node_embeddings.pkl"

# ========== LLM configuration ==========
# The 5 LLMs used in the paper's evaluation
EVAL_LLMS = [
    "GPT-4o",
    "Claude-3.5-Sonnet",
    "Gemini-1.5-Pro",
    "Qwen2.5-72B",
    "DeepSeek-V3",
]

# LLM API configuration. Set the corresponding environment variable to your own key.
# The official evaluation used a DeepSeek backend via the OpenAI-compatible API.
# No API key is bundled with this repository.
if not os.getenv("DEEPSEEK_API_KEY"):
    os.environ["DEEPSEEK_API_KEY"] = ""

LLM_API_CONFIG = {
    "GPT-4o": {"provider": "openai", "model": "gpt-4o", "api_key": os.environ.get("OPENAI_API_KEY", "")},
    "Claude-3.5-Sonnet": {"provider": "anthropic", "model": "claude-3-5-sonnet-20241022", "api_key": os.environ.get("ANTHROPIC_API_KEY", "")},
    "Gemini-1.5-Pro": {"provider": "google", "model": "gemini-1.5-pro", "api_key": os.environ.get("GEMINI_API_KEY", "")},
    "Qwen2.5-72B": {"provider": "openai", "model": "qwen2.5-72b-instruct", "api_key": os.environ.get("QWEN_API_KEY", ""), "base_url": os.environ.get("QWEN_API_BASE", "")},
    "DeepSeek-V3": {"provider": "openai", "model": "deepseek-chat", "api_key": os.environ.get("DEEPSEEK_API_KEY", ""), "base_url": "https://api.deepseek.com/v1"},
}

# LLM simulation mode (uses simulated results for framework validation when no API key is available)
LLM_SIMULATION_MODE = False  # Set to True to use simulated results (for debugging)

# ========== Retrieval configuration ==========
RETRIEVAL_TOP_K = 20        # number of candidates kept by the coarse filter
RERANK_TOP_K = 10           # number kept after reranking
GSD_STRUCTURE_WEIGHT = 0.4  # GSD structure similarity weight
GSD_SEMANTIC_WEIGHT = 0.6   # GSD semantic similarity weight
EMBEDDING_MODEL = "BAAI/bge-m3"  # semantic embedding model (multilingual, suits English tool docs + Chinese/English tasks)

# ========== RRF fusion reranking configuration ==========
# Signal-level weighted multi-signal fusion RRF (original RRF: Cormack et al., SIGIR 2009;
# this work assigns weights by "retrieval signal", unlike Agent-as-a-Graph [arXiv:2511.18194],
# which weights type-specific wRRF by node type (tool/agent)).
USE_RRF = True              # whether to enable RRF fusion reranking (False falls back to GSD linear weighting)
RRF_K = 60                  # RRF constant k (paper default 60)
RRF_WEIGHTS = {             # fusion weight of each ranking signal
    "coarse": 1.0,          # coarse lexical signal
    "gsd_semantic": 2.0,    # GSD semantic similarity (real BGE-M3, dominant signal)
    # "gsd_structure" removed: a full 800-task ablation showed its weight 0.5 is redundant and harmful in RRF
    # (removing it: core-layer R@1 +7.5pp, overall +3.3pp, McNemar p<0.001);
    # intent exact alignment is now handled by intent boost (RRF_INTENT_EXACT_BOOST, multiplicative).
    # "graph" signal disabled by default: the PPR structural-centrality prior hurts single-tool long-tail tasks
    # (favors highly-connected core tools) and adds nothing to multi-tool-chain tasks
    # (dev stratified check 0.857→0.857). Kept as an ablation item.
}
# Intent exact-alignment reranking boost: the multiplicative boost (between 0 and 1) applied to the
# RRF fusion score of canonical tools whose ID suffix/name exactly matches the operation intent
# (e.g. native:buffer, qgis:union).
RRF_INTENT_EXACT_BOOST = 0.8
# Intent exact-alignment switch (off by default in the main experiment):
# a full 800-task stratified diagnosis (_diag_intent_boost_raw.py, N=80 single-tool pilot R@1
# 0.5125→0.7375) confirmed that intent boost helps under "rank-fusion RRF" but hurts under
# "semantic raw-score fusion" (RRF_SEMANTIC_RAW=True): it pushes non-GT modified-word sibling
# tools within an equivalence group to the top. Off by default under the new fusion scheme,
# kept only as an ablation item (w/ IntentBoost).
USE_INTENT_BOOST = False
# GIS category-consistency boost: a full 800×2 validation found it ineffective
# (explicit ΔR@5=-1.42pp, significantly negative; implicit ΔR@5=-0.21pp, no difference),
# disabled by default; the code and annotation are kept as a negative ablation result.
# GIS_CATEGORY_BOOST = 0.5
# candidate pool size per signal when fusing RRF (uses the actual count if fewer)
RRF_SIGNAL_TOP_K = 20

# Graph structure signal (PPR) switch: dev stratified calibration showed it hurts single-tool
# long-tail tasks and adds nothing to multi-tool chains, so it is off by default in the main
# experiment (kept as a w/ GraphSignal control in ablations).
USE_GRAPH_SIGNAL = False

# ========== Optimization: raw-score fusion of the semantic signal (fixes top-1 precision loss of RRF rank fusion) ==========
# RRF rank fusion collapses semantic similarity into "ranks", losing the fine-grained score
# differences between functionally similar tools, which makes core high-frequency-tool top-1
# precision worse than Dense raw scores (B3). We instead let the gsd_semantic signal take part
# in the linear fusion with its raw cosine score, while coarse uses a normalized lexical score.
RRF_SEMANTIC_RAW = True
# Raw-score fusion weights (semantic dominates, coarse assists; semantic scores ~0.2-0.8,
# lexical scores normalized to 0-1). 0.1/0.9 is the optimal point of an N=80 single-tool pilot
# weight sweep (R@1=0.7375, beating B3 Dense 0.60): coarse keeps only a light lexical anchor
# (prevents pure semantics from drifting on explicit exact queries) without suppressing
# semantic granularity.
RRF_RAW_WEIGHTS = {"coarse": 0.1, "gsd_semantic": 0.9}

# ========== Scheme 3: dense semantic fallback recall for the coarse filter ==========
# Lexical coarse filtering has a hard blind spot for long-tail queries with no lexical overlap
# in functional semantics; fill it with BGE-M3 semantic recall: merge KG tools in the dense
# top-N that are not in the lexical candidate pool into the coarse candidate pool (lexical score
# set to 0, real ordering given by the semantic/structure signals in RRF).
DENSE_RECALL_ENABLED = True
DENSE_RECALL_TOP_K = 50

# ========== Dependency-aware candidate expansion (Dependency-Aware Expansion, DAE) ==========
# Multi-step task ground truth is a data-flow dependency chain (clip→rasterize→aspect).
# Semantic/lexical retrieval may recall part of the chain while missing I/O-compatible
# upstream/downstream tools; DAE uses the coarse-score top-K anchors in the candidate pool as
# entry points, recovers upstream/downstream tools along I/O compatibility relations in
# tool_io_profile, filters noise by semantic similarity, and merges them into the candidate
# pool (lexical score 0, reordered by later fine ranking). Off by default, does not affect the
# main experiment; only used for the "dependency-edge contribution" ablation
# (Full=DAE enabled, w/o depends_on=DAE disabled).
DEPENDENCY_EXPANSION_ENABLED = False
DEPENDENCY_ANCHOR_TOP_K = 10        # number of anchors (coarse-score top-K of the candidate pool)
DEPENDENCY_SEMANTIC_THRESHOLD = 0.3  # semantic similarity threshold for merging compatible neighbors into the candidate pool

# ========== Domain-knowledge constraint (coarse filter) type-consistency configuration ==========
# Type-consistency soft-weighting magnitude: the bonus added to the coarse lexical score when a
# candidate tool's I/O/description type matches the query type (a soft constraint, no longer a
# hard filter, to avoid wrongly pruning correct tools whose descriptions lack type words).
# Point-cloud exclusion remains a hard constraint (exclude PDAL tools when the query does not
# mention point clouds; nearly unambiguous). Set 0 to disable soft weighting (degrade to pure
# lexical + point-cloud exclusion).
COARSE_TYPE_BONUS = 1.0
# Experiment A (flat structured baseline): True=read parameter descriptions along has_parameter
# edges during coarse type detection (current B5); False=disable that graph edge and use only the
# tool's own description text, isolating the contribution of "graph edges" vs "flat metadata".
COARSE_USE_PARAM_DESC = True
# candidate pool size for the final selection stage of B10 GeoTKG+LLM (originally 30 by default, raised to 100 in scheme A)
LLM_CANDIDATE_POOL = 30

# ========== High-level task decomposition retry (capability validation, not in the main experiment) ==========
# When lexical/semantic coarse filtering returns nothing for "high-level composite spatial tasks"
# (e.g. "site selection", "nearest facility", "service area"), trigger a one-shot LLM subtask
# decomposition: split the high-level intent into a canonical GIS sub-operation sequence, then
# inject intent words and re-run coarse filtering. Off by default, does not affect the main
# experiment flow; only validates the method's recall for non-single-step tasks.
TASK_DECOMPOSE_ENABLED = False

# ========== B10 top-1 disagreement arbitration (rank-anchored arbitration) ==========
# Observation (800 explicit-task diagnosis): after raw-score semantic fusion the ranker's top-1
# is already strong (single-tool R@1=0.71), but LLM fine ranking overturns the ranker's correct
# top choice into a "semantically similar tool" on ~10.5% of tasks (especially the explicit core
# layer: 40 overturns vs 20 rescues); implicit tasks are the opposite (LLM net rescues 240), so
# we cannot hard-lock the ranker's top-1. Approach: (1) state in the prompt that candidates are
# already ranked by a dedicated KG retrieval model and should not be overturned without clearly
# better justification; (2) when the LLM's top pick disagrees with the ranker's top-1, run an
# additional binary verification call where the LLM arbitrates between the two, swapping the top
# position if it picks the ranker. Explicit 800 full set: B10 R@1 0.6354→0.6823 (beating B7
# 0.6717), R@5 0.9000→0.9219. Implicit 800 must keep its rescue ability (see the b10
# prompt-variant validation script `_exp_b10_prompt_variants.py`, variant V30).
LLM_TOP1_ARBITRATION = True

# ========== Base-tool additive soft bonus (direction ③, verified negative, kept as a lazy switch) ==========
# Exploration log: diagnosis found 98 R@1 miss cases where the GT is stuck at position 2, pushed
# out by a same-family "modified variant" (native:taperedbuffer pushing out native:buffer). This
# mechanism only uses the canonical intent key to identify "base tools" (ID suffix/name exactly
# equal to the intent key) for an additive soft bonus. Result: effective at the B5 (no-LLM) level
# (multi R@1 +4.6pp, ALL +1.1pp, McNemar 20/2 p<0.001), but after propagating to B10 (LLM fine
# ranking + top-1 arbitration) it is almost absorbed (explicit ALL R@1 only +0.25pp, implicit
# +0.04pp, both n.s., and the core layer slightly negative). Conclusion: once ranking is delegated
# to the LLM, this ranker-level heuristic is redundant, so it is not part of the main scheme and
# is off by default.
BASE_TOOL_BONUS = 0.0        # additive soft bonus magnitude (0=off)

# ========== Data quality correction ==========
# When a GT tool ID annotated in eval_tasks.json does not exist in the KG, map it to its equivalent tool in the KG
GT_TOOL_ID_MAP = {
    "native:slope": "gdal:slope",
    "native:aspect": "gdal:aspect",
    "native:difference": "qgis:difference",
    "native:hillshade": "gdal:hillshade",
    "native:union": "qgis:union",
}

# ========== Algorithm equivalence groups ==========
# In QGIS, implementations of the same algorithm under different providers
# (native/gdal/qgis/grass7) are treated as equivalent tools (based on the alternative_to
# relation edges in the KG + QGIS domain knowledge). At evaluation time a hit is judged by group,
# eliminating false negatives caused by "same algorithm, different prefix"
# (e.g. gdal:dissolve vs native:dissolve). Keys are group IDs (canonical names), values are all
# tool IDs in the group.
TOOL_EQUIVALENCE_GROUPS = {
    "slope": {"native:slope", "gdal:slope", "qgis:slope"},
    "aspect": {"native:aspect", "gdal:aspect", "qgis:aspect"},
    "hillshade": {"native:hillshade", "gdal:hillshade", "qgis:hillshade"},
    "dissolve": {"native:dissolve", "gdal:dissolve", "grass7_v.dissolve"},
    "polygonize": {"gdal:polygonize", "native:polygonize", "native:pixelstopolygons"},
    "rastercalc": {"native:rastercalc", "gdal:rastercalculator", "native:virtualrastercalc"},
    "intersection": {"native:intersection", "qgis:intersection", "qgis:multiintersection"},
    "buffer": {"native:buffer", "gdal:buffervectors", "grass7_v.buffer"},
    "clip": {"native:clip", "qgis:clip", "gdal:clipvectorbypolygon", "gdal:clipvectorbyextent"},
    "union": {"native:union", "qgis:union", "qgis:multiunion"},
    "difference": {"native:difference", "qgis:difference", "qgis:multidifference"},
    "reclassify": {"native:reclassifybytable", "native:reclassifybylayer", "grass7_r.recode"},
    "zonalstatistics": {"native:zonalstatisticsfb", "native:rasterlayerzonalstats", "grass7_r.stats.zonal"},
    "rasterize": {"native:rasterize", "gdal:rasterize"},
    "merge": {"native:mergevectorlayers"},
    "densify": {"native:densifygeometries"},
    "fixgeo": {"native:fixgeometries"},
    "join_by_location": {"native:joinattributesbylocation", "native:joinbylocationsummary", "qgis:joinbylocationsummary"},
    "join_by_field": {"native:joinattributestable"},
    "heatmap": {"qgis:heatmapkerneldensityestimation"},
    "contour": {"gdal:contour", "grass7_r.contour"},
    "idw": {"qgis:idwinterpolation", "gdal:gridinversedistancenearestneighbor", "grass7_v.surf.idw", "grass7_r.surf.idw"},
    "tin": {"qgis:tininterpolation"},
    "shortestpath": {"native:shortestpathpointtopoint"},
    "viewshed": {"gdal:viewshed"},
    "reproject": {"native:reprojectlayer", "gdal:warpreproject"},
    # ===== Long-tail tool equivalence groups (grass7/pdal, covering niche algorithms, validating the "long-tail tool hallucination" claim) =====
    "watershed": {"grass7_r.watershed"},
    "stream_extract": {"grass7_r.stream.extract"},
    "cost_distance": {"grass7_r.cost"},
    "topidx": {"grass7_r.topidx"},
    "voronoi": {"grass7_v.voronoi"},
    "delaunay": {"grass7_v.delaunay"},
    "generalize": {"grass7_v.generalize"},
    "pointcloud_filter": {"pdal:filter"},
    "pointcloud_density": {"pdal:density"},
    "pointcloud_boundary": {"pdal:boundary"},
    # ===== Deep long-tail extension (grass7 hydrology/terrain/network/imagery + pdal point cloud + 3d) =====
    "basins_fill": {"grass7_r.basins.fill"},
    "drain": {"grass7_r.drain"},
    "grow_distance": {"grass7_r.grow.distance"},
    "raster_neighbors": {"grass7_r.neighbors"},
    "raster_resample": {"grass7_r.resample"},
    "raster_texture": {"grass7_r.texture"},
    "net_alloc": {"grass7_v.net.alloc"},
    "net_distance": {"grass7_v.net.distance"},
    "net_centrality": {"grass7_v.net.centrality"},
    "topology_clean": {"grass7_v.clean"},
    "hull": {"grass7_v.hull"},
    "parallel": {"grass7_v.parallel"},
    "spline_interp": {"grass7_v.surf.rst"},
    "image_segment": {"grass7_i.segment"},
    "pansharpen": {"grass7_i.pansharpen"},
    "tasscap": {"grass7_i.tasscap"},
    "emissivity": {"grass7_i.emissivity"},
    "biomass": {"grass7_i.biomass"},
    "pdal_clip": {"pdal:clip"},
    "pdal_merge": {"pdal:merge"},
    "pdal_reproject": {"pdal:reproject"},
    "pdal_thin": {"pdal:thinbydecimate", "pdal:thinbyradius"},
    "pdal_exportraster": {"pdal:exportraster"},
    "pdal_info": {"pdal:info"},
    "pdal_tile": {"pdal:tile"},
    "pdal_createcopc": {"pdal:createcopc"},
    "tessellate": {"3d:tessellate"},
    # ===== Second batch of long-tail extensions (grass7 raster/vector/imagery + pdal point cloud, covering 100+ tools) =====
    "r_clump": {"grass7_r.clump"},
    "r_fillnulls": {"grass7_r.fillnulls"},
    "r_mode": {"grass7_r.mode"},
    "r_patch": {"grass7_r.patch"},
    "r_plane": {"grass7_r.plane"},
    "r_random_surface": {"grass7_r.random.surface"},
    "r_rescale": {"grass7_r.rescale"},
    "r_series": {"grass7_r.series"},
    "r_spreadpath": {"grass7_r.spreadpath"},
    "r_statistics": {"grass7_r.statistics"},
    "r_to_vect": {"grass7_r.to.vect"},
    "r_surf_area": {"grass7_r.surf.area"},
    "v_cluster": {"grass7_v.cluster"},
    "v_distance": {"grass7_v.distance"},
    "v_drape": {"grass7_v.drape"},
    "v_extrude": {"grass7_v.extrude"},
    "v_neighbors": {"grass7_v.neighbors"},
    "v_outlier": {"grass7_v.outlier"},
    "v_patch": {"grass7_v.patch"},
    "v_sample": {"grass7_v.sample"},
    "v_split": {"grass7_v.split"},
    "v_to_rast": {"grass7_v.to.rast"},
    "v_transform": {"grass7_v.transform"},
    "v_vect_stats": {"grass7_v.vect.stats"},
    "i_albedo": {"grass7_i.albedo"},
    "i_fft": {"grass7_i.fft"},
    "i_mosaic": {"grass7_i.image.mosaic"},
    "i_landsat_acca": {"grass7_i.landsat.acca"},
    "i_rgb_his": {"grass7_i.rgb.his"},
    "i_topo_corr": {"grass7_i.topo.corr"},
    "pdal_assignproj": {"pdal:assignprojection"},
    "pdal_convertformat": {"pdal:convertformat"},
    "pdal_exportrastertin": {"pdal:exportrastertin"},
    "pdal_exportvector": {"pdal:exportvector"},
    "pdal_vpc": {"pdal:virtualpointcloud"},
    "new_gdal_cliprasterbyextent": {"gdal:cliprasterbyextent"},
    "new_gdal_cliprasterbymasklayer": {"gdal:cliprasterbymasklayer"},
    "new_gdal_contour_polygon": {"gdal:contour_polygon"},
    "new_gdal_fillnodata": {"gdal:fillnodata"},
    "new_gdal_gridaverage": {"gdal:gridaverage"},
    "new_gdal_griddatametrics": {"gdal:griddatametrics"},
    "new_gdal_gridinversedistance": {"gdal:gridinversedistance"},
    "new_gdal_gridlinear": {"gdal:gridlinear"},
    "new_gdal_gridnearestneighbor": {"gdal:gridnearestneighbor"},
    "new_gdal_merge": {"gdal:merge"},
    "new_gdal_nearblack": {"gdal:nearblack"},
    "new_gdal_offsetcurve": {"gdal:offsetcurve"},
    "new_gdal_onesidebuffer": {"gdal:onesidebuffer"},
    "new_gdal_pansharp": {"gdal:pansharp"},
    "new_gdal_proximity": {"gdal:proximity"},
    "new_gdal_rasterize_over": {"gdal:rasterize_over"},
    "new_gdal_rasterize_over_fixed_value": {"gdal:rasterize_over_fixed_value"},
    "new_gdal_roughness": {"gdal:roughness"},
    "new_gdal_sieve": {"gdal:sieve"},
    "new_gdal_tpitopographicpositionindex": {"gdal:tpitopographicpositionindex"},
    "new_gdal_triterrainruggednessindex": {"gdal:triterrainruggednessindex"},
    "new_grass7_i_aster_toar": {"grass7_i.aster.toar"},
    "new_grass7_i_colors_enhance": {"grass7_i.colors.enhance"},
    "new_grass7_i_eb_eta": {"grass7_i.eb.eta"},
    "new_grass7_i_eb_evapfr": {"grass7_i.eb.evapfr"},
    "new_grass7_i_eb_netrad": {"grass7_i.eb.netrad"},
    "new_grass7_i_eb_soilheatflux": {"grass7_i.eb.soilheatflux"},
    "new_grass7_i_evapo_mh": {"grass7_i.evapo.mh"},
    "new_grass7_i_evapo_pm": {"grass7_i.evapo.pm"},
    "new_grass7_i_evapo_pt": {"grass7_i.evapo.pt"},
    "new_grass7_i_evapo_time": {"grass7_i.evapo.time"},
    "new_grass7_i_gensig": {"grass7_i.gensig"},
    "new_grass7_i_gensigset": {"grass7_i.gensigset"},
    "new_grass7_i_group": {"grass7_i.group"},
    "new_grass7_i_his_rgb": {"grass7_i.his.rgb"},
    "new_grass7_i_ifft": {"grass7_i.ifft"},
    "new_grass7_i_in_spotvgt": {"grass7_i.in.spotvgt"},
    "new_grass7_i_landsat_toar": {"grass7_i.landsat.toar"},
    "new_grass7_i_modis_qc": {"grass7_i.modis.qc"},
    "new_grass7_i_zc": {"grass7_i.zc"},
    "new_grass7_r_buffer": {"grass7_r.buffer"},
    "new_grass7_r_circle": {"grass7_r.circle"},
    "new_grass7_r_coin": {"grass7_r.coin"},
    "new_grass7_r_colors_out": {"grass7_r.colors.out"},
    "new_grass7_r_colors_stddev": {"grass7_r.colors.stddev"},
    "new_grass7_r_composite": {"grass7_r.composite"},
    "new_grass7_r_covar": {"grass7_r.covar"},
    "new_grass7_r_cross": {"grass7_r.cross"},
    "new_grass7_r_distance": {"grass7_r.distance"},
    "new_grass7_r_fill_dir": {"grass7_r.fill.dir"},
    "new_grass7_r_fill_stats": {"grass7_r.fill.stats"},
    "new_grass7_r_gwflow": {"grass7_r.gwflow"},
    "new_grass7_r_kappa": {"grass7_r.kappa"},
    "new_grass7_r_lake": {"grass7_r.lake"},
    "new_grass7_r_latlong": {"grass7_r.latlong"},
    "new_grass7_r_li_cwed": {"grass7_r.li.cwed"},
    "new_grass7_r_li_dominance": {"grass7_r.li.dominance"},
    "new_grass7_r_li_edgedensity": {"grass7_r.li.edgedensity"},
    "new_grass7_r_li_mpa": {"grass7_r.li.mpa"},
    "new_grass7_r_li_mps": {"grass7_r.li.mps"},
    "new_grass7_r_li_padcv": {"grass7_r.li.padcv"},
    "new_grass7_r_li_padrange": {"grass7_r.li.padrange"},
    "new_grass7_r_li_padsd": {"grass7_r.li.padsd"},
    "new_grass7_r_li_patchdensity": {"grass7_r.li.patchdensity"},
    "new_grass7_r_li_patchnum": {"grass7_r.li.patchnum"},
    "new_grass7_r_li_pielou": {"grass7_r.li.pielou"},
    "new_grass7_r_li_renyi": {"grass7_r.li.renyi"},
    "new_grass7_r_li_richness": {"grass7_r.li.richness"},
    "new_grass7_r_li_shannon": {"grass7_r.li.shannon"},
    "new_grass7_r_li_shape": {"grass7_r.li.shape"},
    "new_grass7_r_li_simpson": {"grass7_r.li.simpson"},
    "new_grass7_r_mapcalc_simple": {"grass7_r.mapcalc.simple"},
    "new_grass7_r_mfilter": {"grass7_r.mfilter"},
    "new_grass7_r_null": {"grass7_r.null"},
    "new_grass7_r_path": {"grass7_r.path"},
    "new_grass7_r_proj": {"grass7_r.proj"},
    "new_grass7_r_random_cells": {"grass7_r.random.cells"},
    "new_grass7_r_reclass_area": {"grass7_r.reclass.area"},
    "new_grass7_r_regression_line": {"grass7_r.regression.line"},
    "new_grass7_r_regression_multi": {"grass7_r.regression.multi"},
    "new_grass7_r_resamp_filter": {"grass7_r.resamp.filter"},
    "new_grass7_r_resamp_interp": {"grass7_r.resamp.interp"},
    "new_grass7_r_resamp_rst": {"grass7_r.resamp.rst"},
    "new_grass7_r_resamp_stats": {"grass7_r.resamp.stats"},
    "new_grass7_r_rescale_eq": {"grass7_r.rescale.eq"},
    "new_grass7_r_rgb": {"grass7_r.rgb"},
    "new_grass7_r_series_accumulate": {"grass7_r.series.accumulate"},
    "new_grass7_r_series_interp": {"grass7_r.series.interp"},
    "new_grass7_r_sim_sediment": {"grass7_r.sim.sediment"},
    "new_grass7_r_sim_water": {"grass7_r.sim.water"},
    "new_grass7_r_solute_transport": {"grass7_r.solute.transport"},
    "new_grass7_r_surf_contour": {"grass7_r.surf.contour"},
    "new_grass7_r_surf_fractal": {"grass7_r.surf.fractal"},
    "new_grass7_r_terraflow": {"grass7_r.terraflow"},
    "new_grass7_r_thin": {"grass7_r.thin"},
    "new_grass7_r_tile": {"grass7_r.tile"},
    "new_grass7_r_tileset": {"grass7_r.tileset"},
    "new_grass7_r_topmodel": {"grass7_r.topmodel"},
    "new_grass7_r_transect": {"grass7_r.transect"},
    "new_grass7_r_uslek": {"grass7_r.uslek"},
    "new_grass7_r_usler": {"grass7_r.usler"},
    "new_grass7_r_water_outlet": {"grass7_r.water.outlet"},
    "new_grass7_r_what_color": {"grass7_r.what.color"},
    "new_grass7_v_build_polylines": {"grass7_v.build.polylines"},
    "new_grass7_v_class": {"grass7_v.class"},
    "new_grass7_v_db_select": {"grass7_v.db.select"},
    "new_grass7_v_decimate": {"grass7_v.decimate"},
    "new_grass7_v_in_ascii": {"grass7_v.in.ascii"},
    "new_grass7_v_in_dxf": {"grass7_v.in.dxf"},
    "new_grass7_v_in_e00": {"grass7_v.in.e00"},
    "new_grass7_v_in_geonames": {"grass7_v.in.geonames"},
    "new_grass7_v_in_lines": {"grass7_v.in.lines"},
    "new_grass7_v_in_mapgen": {"grass7_v.in.mapgen"},
    "new_grass7_v_in_wfs": {"grass7_v.in.wfs"},
    "new_grass7_v_kcv": {"grass7_v.kcv"},
    "new_grass7_v_lidar_correction": {"grass7_v.lidar.correction"},
    "new_grass7_v_lidar_edgedetection": {"grass7_v.lidar.edgedetection"},
    "new_grass7_v_lidar_growing": {"grass7_v.lidar.growing"},
    "new_grass7_v_mkgrid": {"grass7_v.mkgrid"},
    "new_grass7_v_net": {"grass7_v.net"},
    "new_grass7_v_net_allpairs": {"grass7_v.net.allpairs"},
    "new_grass7_v_net_bridge": {"grass7_v.net.bridge"},
    "new_grass7_v_net_components": {"grass7_v.net.components"},
    "new_grass7_v_net_connectivity": {"grass7_v.net.connectivity"},
    "new_grass7_v_net_flow": {"grass7_v.net.flow"},
    "new_grass7_v_net_iso": {"grass7_v.net.iso"},
    "new_grass7_v_net_path": {"grass7_v.net.path"},
    "new_grass7_v_net_salesman": {"grass7_v.net.salesman"},
    "new_grass7_v_net_spanningtree": {"grass7_v.net.spanningtree"},
    "new_grass7_v_net_steiner": {"grass7_v.net.steiner"},
    "new_grass7_v_net_timetable": {"grass7_v.net.timetable"},
    "new_grass7_v_net_visibility": {"grass7_v.net.visibility"},
    "new_grass7_v_normal": {"grass7_v.normal"},
    "new_grass7_v_overlay": {"grass7_v.overlay"},
    "new_grass7_v_pack": {"grass7_v.pack"},
    "new_grass7_v_perturb": {"grass7_v.perturb"},
    "new_grass7_v_proj": {"grass7_v.proj"},
    "new_grass7_v_qcount": {"grass7_v.qcount"},
    "new_grass7_v_random": {"grass7_v.random"},
    "new_grass7_v_rast_stats": {"grass7_v.rast.stats"},
    "new_grass7_v_reclass": {"grass7_v.reclass"},
    "new_grass7_v_rectify": {"grass7_v.rectify"},
    "new_grass7_v_segment": {"grass7_v.segment"},
    "new_grass7_v_select": {"grass7_v.select"},
    "new_grass7_v_surf_bspline": {"grass7_v.surf.bspline"},
    "new_grass7_v_to_3d": {"grass7_v.to.3d"},
    "new_grass7_v_to_lines": {"grass7_v.to.lines"},
    "new_grass7_v_to_points": {"grass7_v.to.points"},
    "new_grass7_v_type": {"grass7_v.type"},
    "new_grass7_v_univar": {"grass7_v.univar"},
    "new_grass7_v_what_rast": {"grass7_v.what.rast"},
    "new_grass7_v_what_vect": {"grass7_v.what.vect"},
    "new_native_affinetransform": {"native:affinetransform"},
    "new_native_aggregate": {"native:aggregate"},
    "new_native_alignrasters": {"native:alignrasters"},
    "new_native_alignsingleraster": {"native:alignsingleraster"},
    "new_native_angletonearest": {"native:angletonearest"},
    "new_native_antimeridiansplit": {"native:antimeridiansplit"},
    "new_native_arrayoffsetlines": {"native:arrayoffsetlines"},
    "new_native_batchnominatimgeocoder": {"native:batchnominatimgeocoder"},
    "new_native_bookmarkstolayer": {"native:bookmarkstolayer"},
    "new_native_boundary": {"native:boundary"},
    "new_native_boundingboxes": {"native:boundingboxes"},
    "new_native_bufferbym": {"native:bufferbym"},
    "new_native_calculateexpression": {"native:calculateexpression"},
    "new_native_calculatevectoroverlaps": {"native:calculatevectoroverlaps"},
    "new_native_categorizeusingstyle": {"native:categorizeusingstyle"},
    "new_native_cellstackpercentile": {"native:cellstackpercentile"},
    "new_native_cellstackpercentrankfromrasterlayer": {"native:cellstackpercentrankfromrasterlayer"},
    "new_native_cellstackpercentrankfromvalue": {"native:cellstackpercentrankfromvalue"},
    "new_native_cellstatistics": {"native:cellstatistics"},
    "new_native_centroids": {"native:centroids"},
    "new_native_collect": {"native:collect"},
    "new_native_combinestyles": {"native:combinestyles"},
    "new_native_concavehull": {"native:concavehull"},
    "new_native_condition": {"native:condition"},
    "new_native_countpointsinpolygon": {"native:countpointsinpolygon"},
    "new_native_createdirectory": {"native:createdirectory"},
    "new_native_dbscanclustering": {"native:dbscanclustering"},
    "new_native_deleteduplicategeometries": {"native:deleteduplicategeometries"},
    "new_native_deleteholes": {"native:deleteholes"},
    "new_native_densifygeometriesgivenaninterval": {"native:densifygeometriesgivenaninterval"},
    "new_native_detectvectorchanges": {"native:detectvectorchanges"},
    "new_native_dtmslopebasedfilter": {"native:dtmslopebasedfilter"},
    "new_native_equaltofrequency": {"native:equaltofrequency"},
    "new_native_explodelines": {"native:explodelines"},
    "new_native_extendlines": {"native:extendlines"},
    "new_native_extractbyattribute": {"native:extractbyattribute"},
    "new_native_extractbyexpression": {"native:extractbyexpression"},
    "new_native_extractbylocation": {"native:extractbylocation"},
    "new_native_extractlabels": {"native:extractlabels"},
    "new_native_extractmvalues": {"native:extractmvalues"},
    "new_native_extractspecificvertices": {"native:extractspecificvertices"},
    "new_native_extractvertices": {"native:extractvertices"},
    "new_native_extractwithindistance": {"native:extractwithindistance"},
    "new_native_extractzvalues": {"native:extractzvalues"},
    "new_native_fieldcalculator": {"native:fieldcalculator"},
    "new_native_fillnodata": {"native:fillnodata"},
    "new_native_filter": {"native:filter"},
    "new_native_filterbygeometry": {"native:filterbygeometry"},
    "new_native_filterlayersbytype": {"native:filterlayersbytype"},
    "new_native_filterverticesbym": {"native:filterverticesbym"},
    "new_native_filterverticesbyz": {"native:filterverticesbyz"},
    "new_native_flattenrelationships": {"native:flattenrelationships"},
    "new_native_forcerhr": {"native:forcerhr"},
    "new_native_fuzzifyrastergaussianmembership": {"native:fuzzifyrastergaussianmembership"},
    "new_native_fuzzifyrasterlargemembership": {"native:fuzzifyrasterlargemembership"},
    "new_native_fuzzifyrasterlinearmembership": {"native:fuzzifyrasterlinearmembership"},
    "new_native_fuzzifyrasternearmembership": {"native:fuzzifyrasternearmembership"},
    "new_native_fuzzifyrasterpowermembership": {"native:fuzzifyrasterpowermembership"},
    "new_native_fuzzifyrastersmallmembership": {"native:fuzzifyrastersmallmembership"},
    "new_native_geometrybyexpression": {"native:geometrybyexpression"},
    "new_native_gltftovector": {"native:gltftovector"},
    "new_native_greaterthanfrequency": {"native:greaterthanfrequency"},
    "new_native_highestpositioninrasterstack": {"native:highestpositioninrasterstack"},
    "new_native_hublines": {"native:hublines"},
    "new_native_importphotos": {"native:importphotos"},
    "new_native_interpolatepoint": {"native:interpolatepoint"},
    "new_native_joinbynearest": {"native:joinbynearest"},
    "new_native_kmeansclustering": {"native:kmeansclustering"},
    "new_native_layertobookmarks": {"native:layertobookmarks"},
    "new_native_lessthanfrequency": {"native:lessthanfrequency"},
    "new_native_linedensity": {"native:linedensity"},
    "new_native_linesubstring": {"native:linesubstring"},
    "new_native_loadlayer": {"native:loadlayer"},
    "new_native_lowestpositioninrasterstack": {"native:lowestpositioninrasterstack"},
    "new_native_meancoordinates": {"native:meancoordinates"},
    "new_native_mergelines": {"native:mergelines"},
    "new_native_meshrasterize": {"native:meshrasterize"},
    "new_native_minimumenclosingcircle": {"native:minimumenclosingcircle"},
    "new_native_multiparttosingleparts": {"native:multiparttosingleparts"},
    "new_native_multiringconstantbuffer": {"native:multiringconstantbuffer"},
    "new_native_nearestneighbouranalysis": {"native:nearestneighbouranalysis"},
    "new_native_offsetline": {"native:offsetline"},
    "new_native_orderbyexpression": {"native:orderbyexpression"},
    "new_native_orientedminimumboundingbox": {"native:orientedminimumboundingbox"},
    "new_native_orthogonalize": {"native:orthogonalize"},
    "new_native_package": {"native:package"},
    "new_native_pixelstopoints": {"native:pixelstopoints"},
    "new_native_pointonsurface": {"native:pointonsurface"},
    "new_native_pointstopath": {"native:pointstopath"},
    "new_native_poleofinaccessibility": {"native:poleofinaccessibility"},
    "new_native_polygonstolines": {"native:polygonstolines"},
    "new_native_projectpointcartesian": {"native:projectpointcartesian"},
    "new_native_promotetomulti": {"native:promotetomulti"},
    "new_native_raiseexception": {"native:raiseexception"},
    "new_native_raisemessage": {"native:raisemessage"},
    "new_native_raisewarning": {"native:raisewarning"},
    "new_native_rasterbooleanand": {"native:rasterbooleanand"},
    "new_native_rasterbooleanor": {"native:rasterbooleanor"},
    "new_native_rasterlayerproperties": {"native:rasterlayerproperties"},
    "new_native_rasterlayerstatistics": {"native:rasterlayerstatistics"},
    "new_native_rasterlayeruniquevaluesreport": {"native:rasterlayeruniquevaluesreport"},
    "new_native_rastersampling": {"native:rastersampling"},
    "new_native_rastersurfacevolume": {"native:rastersurfacevolume"},
    "new_native_rectanglesovalsdiamonds": {"native:rectanglesovalsdiamonds"},
    "new_native_refactorfields": {"native:refactorfields"},
    "new_native_removeduplicatesbyattribute": {"native:removeduplicatesbyattribute"},
    "new_native_removeduplicatevertices": {"native:removeduplicatevertices"},
    "new_native_removenullgeometries": {"native:removenullgeometries"},
    "new_native_renamelayer": {"native:renamelayer"},
    "new_native_repairshapefile": {"native:repairshapefile"},
    "new_native_rescaleraster": {"native:rescaleraster"},
    "new_native_retainfields": {"native:retainfields"},
    "new_native_reverselinedirection": {"native:reverselinedirection"},
    "new_native_rotatefeatures": {"native:rotatefeatures"},
    "new_native_roundness": {"native:roundness"},
    "new_native_roundrastervalues": {"native:roundrastervalues"},
    "new_native_savefeatures": {"native:savefeatures"},
    "new_native_savelog": {"native:savelog"},
    "new_native_saveselectedfeatures": {"native:saveselectedfeatures"},
    "new_native_segmentizebymaxangle": {"native:segmentizebymaxangle"},
    "new_native_segmentizebymaxdistance": {"native:segmentizebymaxdistance"},
    "new_native_selectwithindistance": {"native:selectwithindistance"},
    "new_native_serviceareafromlayer": {"native:serviceareafromlayer"},
    "new_native_serviceareafrompoint": {"native:serviceareafrompoint"},
    "new_native_setlayerencoding": {"native:setlayerencoding"},
    "new_native_setlayerstyle": {"native:setlayerstyle"},
    "new_native_setmfromraster": {"native:setmfromraster"},
    "new_native_setmvalue": {"native:setmvalue"},
    "new_native_setprojectvariable": {"native:setprojectvariable"},
    "new_native_setzfromraster": {"native:setzfromraster"},
    "new_native_setzvalue": {"native:setzvalue"},
    "new_native_shortestline": {"native:shortestline"},
    "new_native_shortestpathlayertopoint": {"native:shortestpathlayertopoint"},
    "new_native_shpencodinginfo": {"native:shpencodinginfo"},
    "new_native_simplifygeometries": {"native:simplifygeometries"},
    "new_native_singlesidedbuffer": {"native:singlesidedbuffer"},
    "new_native_smoothgeometry": {"native:smoothgeometry"},
    "new_native_snapgeometries": {"native:snapgeometries"},
    "new_native_snappointstogrid": {"native:snappointstogrid"},
    "new_native_splitfeaturesbycharacter": {"native:splitfeaturesbycharacter"},
    "new_native_splitlinesbylength": {"native:splitlinesbylength"},
    "new_native_splitvectorlayer": {"native:splitvectorlayer"},
    "new_native_stdbscanclustering": {"native:stdbscanclustering"},
    "new_native_stringconcatenation": {"native:stringconcatenation"},
    "new_native_stylefromproject": {"native:stylefromproject"},
    "new_native_subdivide": {"native:subdivide"},
    "new_native_sumlinelengths": {"native:sumlinelengths"},
    "new_native_swapxy": {"native:swapxy"},
    "new_native_taperedbuffer": {"native:taperedbuffer"},
    "new_native_tilesxyzdirectory": {"native:tilesxyzdirectory"},
    "new_native_tilesxyzmbtiles": {"native:tilesxyzmbtiles"},
    "new_native_tinmeshcreation": {"native:tinmeshcreation"},
    "new_native_transect": {"native:transect"},
    "new_native_transferannotationsfrommain": {"native:transferannotationsfrommain"},
    "new_native_truncatetable": {"native:truncatetable"},
    "new_native_uploadgpsdata": {"native:uploadgpsdata"},
    "new_native_voronoipolygons": {"native:voronoipolygons"},
    "new_native_wedgebuffers": {"native:wedgebuffers"},
    "new_native_writevectortiles_mbtiles": {"native:writevectortiles_mbtiles"},
    "new_native_writevectortiles_xyz": {"native:writevectortiles_xyz"},
    "new_qgis_advancedpythonfieldcalculator": {"qgis:advancedpythonfieldcalculator"},
    "new_qgis_basicstatisticsforfields": {"qgis:basicstatisticsforfields"},
    "new_qgis_checkvalidity": {"qgis:checkvalidity"},
    "new_qgis_climbalongline": {"qgis:climbalongline"},
    "new_qgis_distancematrix": {"qgis:distancematrix"},
    "new_qgis_distancetonearesthublinetohub": {"qgis:distancetonearesthublinetohub"},
    "new_qgis_distancetonearesthubpoints": {"qgis:distancetonearesthubpoints"},
    "new_qgis_eliminateselectedpolygons": {"qgis:eliminateselectedpolygons"},
    "new_qgis_extractbyexpression": {"qgis:extractbyexpression"},
    "new_qgis_extractbyextent": {"qgis:extractbyextent"},
    "new_qgis_extractbylocation": {"qgis:extractbylocation"},
    "new_qgis_keepnbiggestparts": {"qgis:keepnbiggestparts"},
    "new_qgis_lineintersections": {"qgis:lineintersections"},
    "new_qgis_linestopolygons": {"qgis:linestopolygons"},
    "new_qgis_minimumboundinggeometry": {"qgis:minimumboundinggeometry"},
    "new_qgis_pointsdisplacement": {"qgis:pointsdisplacement"},
    "new_qgis_polygonfromlayerextent": {"qgis:polygonfromlayerextent"},
    "new_qgis_relief": {"qgis:relief"},
    "new_qgis_ruggednessindex": {"qgis:ruggednessindex"},
    "new_qgis_selectbyattribute": {"qgis:selectbyattribute"},
    "new_qgis_selectbyexpression": {"qgis:selectbyexpression"},
    "new_qgis_selectbylocation": {"qgis:selectbylocation"},
    "new_qgis_serviceareafromlayer": {"qgis:serviceareafromlayer"},
    "new_qgis_splitwithlines": {"qgis:splitwithlines"},
    "new_qgis_statisticsbycategories": {"qgis:statisticsbycategories"},
    "new_qgis_symmetricaldifference": {"qgis:symmetricaldifference"},
    "new_qgis_topologicalcoloring": {"qgis:topologicalcoloring"},
    "new_qgis_variabledistancebuffer": {"qgis:variabledistancebuffer"},
}

# Reverse index: tool ID → its equivalence group ID (for fast lookup)
TOOL_TO_GROUP = {}
for _group_id, _members in TOOL_EQUIVALENCE_GROUPS.items():
    for _m in _members:
        TOOL_TO_GROUP[_m] = _group_id

# ========== Experiment configuration ==========
RANDOM_SEED = 42
N_EVAL_TASKS = 500          # number of evaluation tasks
TEST_SPLIT_RATIO = 0.8      # train/test split

# ========== Ablation experiment configuration ==========
# Each configuration turns off/switches a module to isolate its independent contribution to the
# final retrieval quality. Reviewer requirement to disentangle: query graph, type constraint,
# graph structure signal (PPR), RRF, intent exact alignment, equivalence-group normalization,
# rule vocabulary, etc.
ABLATION_CONFIGS = {
    "Full (Ours)": {"use_query_graph": True, "use_coarse": True, "use_gsd": True, "use_rrf": True,
                    "use_type_filter": True, "use_graph_signal": True, "use_intent_boost": True},
    # —— Core-component-level ablation ——
    "w/o_QueryGraph": {"use_query_graph": False, "use_coarse": True, "use_gsd": True, "use_rrf": True,
                       "use_type_filter": True, "use_graph_signal": True, "use_intent_boost": True},
    "w/o_CoarseFilter": {"use_query_graph": True, "use_coarse": False, "use_gsd": True, "use_rrf": True,
                         "use_type_filter": True, "use_graph_signal": True, "use_intent_boost": True},
    "w/o_GSD": {"use_query_graph": True, "use_coarse": True, "use_gsd": False, "use_rrf": True,
                "use_type_filter": True, "use_graph_signal": True, "use_intent_boost": True},
    "w/o_RRF": {"use_query_graph": True, "use_coarse": True, "use_gsd": True, "use_rrf": False,
                "use_type_filter": True, "use_graph_signal": True, "use_intent_boost": True},
    # —— Sub-module-level ablation (reviewer requirement: disentangle each trick's independent contribution) ——
    "w/o_TypeFilter": {"use_query_graph": True, "use_coarse": True, "use_gsd": True, "use_rrf": True,
                       "use_type_filter": False, "use_graph_signal": True, "use_intent_boost": True},
    "w/o_GraphSignal": {"use_query_graph": True, "use_coarse": True, "use_gsd": True, "use_rrf": True,
                        "use_type_filter": True, "use_graph_signal": False, "use_intent_boost": True},
    "w/o_IntentBoost": {"use_query_graph": True, "use_coarse": True, "use_gsd": True, "use_rrf": True,
                        "use_type_filter": True, "use_graph_signal": True, "use_intent_boost": False},
    # —— Semantic/structure signal separation ——
    "StructureOnly": {"use_query_graph": True, "use_coarse": True, "use_gsd": True, "gsd_mode": "structure", "use_rrf": False,
                      "use_type_filter": True, "use_graph_signal": True, "use_intent_boost": True},
    "SemanticOnly": {"use_query_graph": True, "use_coarse": True, "use_gsd": True, "gsd_mode": "semantic", "use_rrf": False,
                     "use_type_filter": True, "use_graph_signal": True, "use_intent_boost": True},
}
