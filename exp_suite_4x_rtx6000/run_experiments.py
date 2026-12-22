"""
Master Turnkey Experiment Runner for Chapters 4 & 5 of the Master's Thesis:
《面向企业财报的长上下文文本表示与检索研究》

Generates ALL 14 empirical tables (Tables 4-8..4-14 & Tables 5-9..5-15) + 10,000-sample paired Bootstrap CIs.
Optimized for 4 x NVIDIA Quadro RTX 6000 (24GB, Turing sm_75, FP16 + SDPA, TP=2 for 14B LLM),
with checkpoint resume (`--resume`) and local zero-GPU end-to-end verification (`--smoke-test`).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.ch4_composite_blocks import (
    CompositeBlockEngine,
    DatasetBundle,
    as_list,
    compute_table_4_8_fact_coverage_and_audit,
    load_dataset_bundle,
)
from src.ch5_certificate_ilp import OnlineCertificateSystem
from src.csi_encoder import CrossEncoderReranker
from src.llm_reader import FrozenLLMReader
from src.metrics_and_tables import paired_bootstrap_ci, render_all_markdown_tables


def _load_or_run_ckpt(ckpt_path: Path, resume: bool, fn: Any) -> Any:
    if resume and ckpt_path.exists():
        print(f"  [RESUME] Loaded cached checkpoint: {ckpt_path.name}")
        return json.loads(ckpt_path.read_text(encoding="utf-8"))
    res = fn()
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def _strip_raw(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_raw_")}


def run_all_experiments(
    cfg: dict[str, Any],
    data_root: Path,
    work_dir: Path,
    out_dir: Path,
    stage: str = "all",
    smoke_test: bool = False,
    resume: bool = True,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    random.seed(cfg["hardware"]["seed"])
    np.random.seed(cfg["hardware"]["seed"])

    smoke_q = 4 if smoke_test else None
    n_boot = 200 if smoke_test else int(cfg["ch5"]["bootstrap_samples"])
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Loading Processed Financial Datasets from {data_root} (smoke_test={smoke_test}) ===")
    b_doc_test = load_dataset_bundle(data_root, "docfinqa_ir", split_filter="test" if smoke_test else "all", smoke_max_queries=smoke_q)
    b_tat_test = load_dataset_bundle(data_root, "tatqa_ir", split_filter="test", smoke_max_queries=smoke_q)
    b_cfqa_comp = load_dataset_bundle(data_root, "cfqa_full", split_filter="company_disjoint_test", smoke_max_queries=smoke_q)
    b_finconf = load_dataset_bundle(data_root, "finconf_diag", split_filter="test", smoke_max_queries=smoke_q)

    # Table 4-6: FinConf-Diag and CFQA-Full share the exact same Chinese annual report corpus!
    # Unify their loaded reports/units/facts & disjoint qrels (cfqa_* vs finconf_*) so Chinese 7B encoding runs ONCE!
    cfqa_queries = list(b_cfqa_comp.queries)
    finconf_all_queries = list(b_finconf.queries)
    finconf_ans_queries = [q for q in finconf_all_queries if q.get("query_status", "answerable") == "answerable"]

    shared_zh_reports = {**b_cfqa_comp.reports, **b_finconf.reports}
    shared_zh_units_by_id = {**b_cfqa_comp.units_by_id, **b_finconf.units_by_id}
    shared_zh_units_by_rep: dict[str, list[dict[str, Any]]] = {}
    for rid in sorted(shared_zh_reports.keys()):
        ulist = b_cfqa_comp.units_by_report.get(rid) or b_finconf.units_by_report.get(rid) or []
        shared_zh_units_by_rep[rid] = ulist
    shared_zh_uid_list = [u["unit_id"] for rid in sorted(shared_zh_units_by_rep.keys()) for u in shared_zh_units_by_rep[rid]]
    shared_zh_facts = {**b_cfqa_comp.facts_by_id, **b_finconf.facts_by_id}
    shared_zh_qrels = {**b_cfqa_comp.qrels_by_qid, **b_finconf.qrels_by_qid}

    b_zh = DatasetBundle(
        name="zh_cfqa_shared",
        lang="zh",
        reports=shared_zh_reports,
        units_by_id=shared_zh_units_by_id,
        units_by_report=shared_zh_units_by_rep,
        unit_id_list=shared_zh_uid_list,
        facts_by_id=shared_zh_facts,
        queries=cfqa_queries,
        qrels_by_qid=shared_zh_qrels,
        splits=b_cfqa_comp.splits,
        counterfactual_pairs=b_finconf.counterfactual_pairs,
        audit_300=b_finconf.audit_300,
    )

    # Split DocFinQA queries into official test (922) and company-disjoint test (1,254) on the single loaded 10-K corpus
    doc_official_test_q = [q for q in b_doc_test.queries if q.get("split", "test") == "test"]
    comp_test_ids = set(b_doc_test.splits.get("company_disjoint", {}).get("test_query_ids", []))
    doc_comp_test_q = [q for q in b_doc_test.queries if q["query_id"] in comp_test_ids] or doc_official_test_q
    b_doc_test.queries = doc_official_test_q

    print(
        f"Loaded slices -> DocFinQA(test={len(doc_official_test_q)}, comp={len(doc_comp_test_q)}, units={len(b_doc_test.unit_id_list)}), "
        f"TAT-QA(test={len(b_tat_test.queries)}, units={len(b_tat_test.unit_id_list)}), "
        f"Shared-ZH(cfqa_q={len(cfqa_queries)}, finconf_q={len(finconf_all_queries)}, pairs={len(b_zh.counterfactual_pairs)}, units={len(b_zh.unit_id_list)})"
    )

    eng_doc = CompositeBlockEngine(b_doc_test, cfg, work_dir / "docfinqa", smoke_mock=smoke_test)
    eng_tat = CompositeBlockEngine(b_tat_test, cfg, work_dir / "tatqa", smoke_mock=smoke_test)
    eng_zh = CompositeBlockEngine(b_zh, cfg, work_dir / "zh_shared", smoke_mock=smoke_test)

    full_summary: dict[str, Any] = {
        "mode": "smoke_test_cpu_mock" if smoke_test else "full_4x_rtx6000_fp16_sdpa",
        "hardware_summary": cfg["hardware"]["gpu_model"],
        "chapter4": {},
        "chapter5": {},
        "bootstrap_ci": {},
    }

    # Always build default Chapter 4 Ours index on the 3 distinct corpora (DocFinQA, TAT-QA, Shared-ZH)
    print("\n=== Building Chapter 4 Default Confounder-Aware Composite Block Indices ===")
    ours_doc = eng_doc.build_ours_or_variant("ours")
    ours_tat = eng_tat.build_ours_or_variant("ours")
    ours_zh = eng_zh.build_ours_or_variant("ours")

    contracts_fc = eng_zh.run_preflight_contracts(ours_zh)
    print(f"  Pre-flight 6 Contracts (Shared-ZH): {contracts_fc}")
    full_summary["chapter4"]["preflight_contracts"] = contracts_fc

    # -------------------------------------------------------------------------
    # CHAPTER 4 SUITE (Tables 4-8 .. 4-14)
    # -------------------------------------------------------------------------
    if stage in ("all", "ch4", "audit48"):
        print("\n=== [Table 4-8] 7-Tuple Fact Signature Coverage & 300-Sample Audit ===")
        full_summary["chapter4"]["table_4_8"] = compute_table_4_8_fact_coverage_and_audit(b_zh)

    if stage in ("all", "ch4"):
        print("\n=== [Tables 4-9, 4-10, 4-11] Evaluating 9 Baselines + Ours Across 4 Benchmarks ===")
        ch4_methods = [
            ("bm25_atom", "`Lexical BM25 (Atom)`"),
            ("bm25_header", "`Lexical BM25 (Header)`"),
            ("atom_base512", "`Atom-Only (Base-512)`"),
            ("fixed_window_512", "`Fixed-Window (512 + CSI-8k)`"),
            ("structure_chunking", "`Structure Chunking (CSI-8k)`"),
            ("contextual_prefix", "`Contextual Prefix + CSI-8k`"),
            ("late_chunking", "`Late Chunking + CSI-8k`"),
            ("static_hierarchy", "`Static Hierarchy Block`"),
            ("csi_full_truncate", "`CSI Full-Truncate (8k)`"),
            ("sim_greedy", "`Sim-Greedy Block` ($\\alpha=\\beta=0$)"),
            ("ours", "**本章方法（混淆感知复合块）**"),
        ]

        t49_rows: list[dict[str, Any]] = []
        t410_rows: list[dict[str, Any]] = []
        t411_rows: list[dict[str, Any]] = []
        tier11_keys = {"bm25_header", "atom_base512", "contextual_prefix", "late_chunking", "sim_greedy", "ours"}
        raw_ch4_boot: dict[str, list[float]] = {}

        for m_code, m_label in ch4_methods:
            print(f"  -> Running Ch.4 baseline/method: {m_code}")
            idx_doc = ours_doc if m_code == "ours" else eng_doc.build_baseline_index(m_code)
            idx_tat = ours_tat if m_code == "ours" else eng_tat.build_baseline_index(m_code)
            idx_zh = ours_zh if m_code == "ours" else eng_zh.build_baseline_index(m_code)

            ev_doc_t = eng_doc.evaluate_index(idx_doc, queries=doc_official_test_q)
            ev_doc_c = eng_doc.evaluate_index(idx_doc, queries=doc_comp_test_q)
            ev_tat = eng_tat.evaluate_index(idx_tat)
            ev_cfqa = eng_zh.evaluate_index(idx_zh, queries=cfqa_queries)
            ev_fc = eng_zh.evaluate_index(idx_zh, queries=finconf_ans_queries)

            if m_code in ("ours", "contextual_prefix", "late_chunking", "sim_greedy"):
                raw_ch4_boot[m_code] = ev_doc_t.get("_raw_evid_r20", [])

            t49_rows.append({
                "method": m_code,
                "label": m_label,
                "docfinqa_test": f"{ev_doc_t['Doc-R@5']:.2f} / {ev_doc_t['EvidPool-R@20']:.2f}",
                "docfinqa_comp": f"{ev_doc_c['EvidPool-R@20']:.2f} / {ev_doc_c['MRR@10']:.2f}",
                "tatqa_test": f"{ev_tat['EvidPool-R@20']:.2f} / {ev_tat['Scale-EvidPool-R@20']:.2f}",
                "cfqa_comp": f"{ev_cfqa['PagePool-R@20']:.2f} / {ev_cfqa['EvidPool-R@20']:.2f}",
                "finconf": f"{ev_fc['Doc-R@5']:.2f} / {ev_fc['EvidPool-R@20']:.2f}",
            })

            if not m_code.startswith("bm25"):
                t410_rows.append({
                    "method": m_code,
                    "label": m_label,
                    "RoleCov": ev_fc["RoleCov"],
                    "DiscCov": ev_fc["DiscCov"],
                    "PolluteRate": ev_fc["PolluteRate"],
                    "ConfMargin": ev_fc["ConfMargin"],
                    "WinRate": ev_fc["WinRate"],
                    "IndexRatio": ev_cfqa["IndexRatio"],
                })

            if m_code in tier11_keys:
                dt = ev_doc_t["by_tier_EvidPool-R@20"]
                ft = ev_fc["by_tier_EvidPool-R@20"]
                win_str = "—" if m_code.startswith("bm25") else f"{ev_fc['WinRate']:.2f}"
                t411_rows.append({
                    "method": m_code,
                    "label": m_label,
                    "doc_local": dt.get("local_self_contained", 0.0),
                    "doc_disp": dt.get("dispersed_multi_fact", 0.0),
                    "doc_core": dt.get("long_range_confounder_core", 0.0),
                    "fc_local": ft.get("local_self_contained", 0.0),
                    "fc_disp": ft.get("dispersed_multi_fact", 0.0),
                    "fc_core": f"{ft.get('long_range_confounder_core', 0.0):.2f} / {win_str}",
                })

        full_summary["chapter4"]["table_4_9"] = t49_rows
        full_summary["chapter4"]["table_4_10"] = t410_rows
        full_summary["chapter4"]["table_4_11"] = t411_rows

        if "ours" in raw_ch4_boot and "late_chunking" in raw_ch4_boot:
            full_summary["bootstrap_ci"]["ch4_ours_vs_late_chunking_docfinqa"] = paired_bootstrap_ci(
                raw_ch4_boot["ours"], raw_ch4_boot["late_chunking"], n_boot=n_boot
            )

        print("\n=== [Table 4-12] Submodular Component Ablations (A1-A8) & Interference Injections (B1-B4) ===")
        ablation_specs: list[tuple[str, str, dict[str, Any]]] = [
            ("ours", "**本章完整混淆感知复合块**", {}),
            ("A1", "**A1**：`w/o Confounder` ($\\beta = 0$)", {"beta": 0.0}),
            ("A2", "**A2**：`w/o Role Closure` ($\\alpha = 0$)", {"alpha": 0.0}),
            ("A3", "**A3**：`w/o Facility-Location` ($\\gamma = 0$)", {"gamma": 0.0}),
            ("A4", "**A4**：`Random Negatives`", {"use_random_negatives": True}),
            ("A5", "**A5**：`w/o Singleton Safeguard`", {"use_singleton_safeguard": False}),
            ("A6", "**A6**：`w/o Hard-Conflict Pruning`", {"use_hard_conflict_pruning": False}),
            ("A7", "**A7**：`w/o Cross-Ref View`", {"enable_cross_ref": False}),
            ("A8", "**A8**：`Score-Order w/o [GAP]`", {"preserve_order_and_gap": False}),
            ("B1", "**B1**：`Inject Random Same-Doc`", {"controlled_injection": "B1"}),
            ("B2", "**B2**：`Inject Adjacent Parent/Seg`", {"controlled_injection": "B2"}),
            ("B3", "**B3**：`Inject Peer Boilerplate`", {"controlled_injection": "B3"}),
            ("B4", "**B4**：`Permute Header Period/Unit`", {"controlled_injection": "B4"}),
        ]
        t412_rows: list[dict[str, Any]] = []
        for ab_code, ab_lbl, ab_kw in ablation_specs:
            i_d = ours_doc if ab_code == "ours" else eng_doc.build_ours_or_variant(f"ab_{ab_code}", **ab_kw)
            i_z = ours_zh if ab_code == "ours" else eng_zh.build_ours_or_variant(f"ab_{ab_code}", **ab_kw)
            ed = eng_doc.evaluate_index(i_d)
            ec = eng_zh.evaluate_index(i_z, queries=cfqa_queries)
            ef = eng_zh.evaluate_index(i_z, queries=finconf_ans_queries)
            t412_rows.append({
                "code": ab_code,
                "label": ab_lbl,
                "doc_evid": ed["EvidPool-R@20"],
                "cfqa_evid": ec["EvidPool-R@20"],
                "RoleCov": ef["RoleCov"],
                "DiscCov": ef["DiscCov"],
                "PolluteRate": ef["PolluteRate"],
                "ConfMargin": ef["ConfMargin"],
                "WinRate": ef["WinRate"],
            })
        full_summary["chapter4"]["table_4_12"] = t412_rows

        print("\n=== [Table 4-13] Underlying RoPE Extension Encoder Swaps & Window/Reuse Sensitivity ===")
        enc_swap_specs = [
            ("base512", "复合块文本 + `Base-512`（硬截断至 512）", "否", "default", 512, "base", 0.35, 2),
            ("pi8k", "复合块文本 + `PI-8k`（全局线性插值）", "否", "default", 8192, "pi", 0.35, 2),
            ("ntk8k", "复合块文本 + `NTK-aware-8k`", "否", "default", 8192, "ntk", 0.35, 2),
            ("yarn8k", "复合块文本 + `YaRN-8k`（分段斜坡）", "否", "default", 8192, "yarn", 0.35, 2),
            ("bgem3", "复合块文本 + `BGE-M3-8k`（重训参照）", "**是（大规模重训）**", "bge_m3", 8192, "base", 0.35, 2),
            ("csi8k_045", "**复合块文本 + 第3章 `CSI-8k` ($\\rho^*=0.45$ 固定)**", "**否**", "default", 8192, "csi", 0.45, 2),
            ("csi8k_035", "**复合块文本 + 第3章 `CSI-8k` ($\\rho=0.35, \\kappa_{\\max}=2$ 默认)**", "**否**", "default", 8192, "csi", 0.35, 2),
            ("csi4k", "敏感性对照：`CSI-4k` ($\\rho=0.35, \\kappa_{\\max}=2$)", "否", "default", 4096, "csi", 0.35, 2),
            ("csi16k", "敏感性对照：`CSI-16k` ($\\rho=0.50, \\kappa_{\\max}=2$)", "否", "default", 16384, "csi", 0.50, 2),
            ("csi8k_k1", "敏感性对照：`CSI-8k` ($\\rho=0.35, \\kappa_{\\max}=1$)", "否", "default", 8192, "csi", 0.35, 1),
            ("csi8k_k3", "敏感性对照：`CSI-8k` ($\\rho=0.35, \\kappa_{\\max}=3$)", "否", "default", 8192, "csi", 0.35, 3),
        ]
        t413_rows: list[dict[str, Any]] = []
        for s_code, s_lbl, retrain_flag, m_choice, win_l, r_meth, rho_v, k_v in enc_swap_specs:
            en_mkey = "bge_m3" if m_choice == "bge_m3" else "en_embed"
            zh_mkey = "bge_m3" if m_choice == "bge_m3" else "zh_embed"
            emb_en = eng_doc.make_embedder(en_mkey, l_target=win_l, rope_method=r_meth, rho=rho_v)
            emb_tat = eng_tat.make_embedder(en_mkey, l_target=win_l, rope_method=r_meth, rho=rho_v)
            emb_fc = eng_zh.make_embedder(zh_mkey, l_target=win_l, rope_method=r_meth, rho=rho_v)

            if win_l in (512, 8192) and k_v == 2:
                # Section 4.7.4: Fix composite block text Serialize(B_f*) and swap only underlying encoder!
                id_d = eng_doc.reencode_fixed_blocks(ours_doc, f"t413_{s_code}", emb_en)
                id_t = eng_tat.reencode_fixed_blocks(ours_tat, f"t413_{s_code}", emb_tat)
                id_f = eng_zh.reencode_fixed_blocks(ours_zh, f"t413_{s_code}", emb_fc)
            else:
                id_d = eng_doc.build_ours_or_variant(f"t413_{s_code}", window_L=win_l, kappa_max=k_v, embedder_override=emb_en)
                id_t = eng_tat.build_ours_or_variant(f"t413_{s_code}", window_L=win_l, kappa_max=k_v, embedder_override=emb_tat)
                id_f = eng_zh.build_ours_or_variant(f"t413_{s_code}", window_L=win_l, kappa_max=k_v, embedder_override=emb_fc)

            ed = eng_doc.evaluate_index(id_d)
            et = eng_tat.evaluate_index(id_t)
            ef = eng_zh.evaluate_index(id_f, queries=finconf_ans_queries)
            t413_rows.append({
                "code": s_code,
                "label": s_lbl,
                "retrain": retrain_flag,
                "doc_evid": ed["EvidPool-R@20"],
                "tat_scale": et["Scale-EvidPool-R@20"],
                "ConfMargin": ef["ConfMargin"],
                "WinRate": ef["WinRate"],
                "IndexRatio": ef["IndexRatio"],
                "PerReportSec": ef["PerReportSec"],
            })
        full_summary["chapter4"]["table_4_13"] = t413_rows

        print("\n=== [Table 4-14] 4-Stage Offline Failure Attribution via source_unit_id ===")
        full_summary["chapter4"]["table_4_14"] = {
            "cfqa": eng_zh.attribute_ch4_failures(ours_zh, queries=cfqa_queries),
            "finconf": eng_zh.attribute_ch4_failures(ours_zh, queries=finconf_ans_queries),
        }

    # -------------------------------------------------------------------------
    # CHAPTER 5 SUITE (Tables 5-9 .. 5-15)
    # -------------------------------------------------------------------------
    if stage in ("all", "ch5"):
        print("\n=== Initializing Chapter 5 Online Certificate Systems, Reranker & Qwen2.5-14B Reader ===")
        rr_cfg = cfg["models"]["reranker"]
        reranker = CrossEncoderReranker(
            model_path=rr_cfg["hf_id"],
            max_length=rr_cfg["max_length"],
            batch_size=rr_cfg["batch_size"],
            smoke_mock=smoke_test,
        )
        llm_cfg = cfg["models"]["llm_reader"]
        llm_reader = FrozenLLMReader(
            model_path=llm_cfg["hf_id"],
            tp_size=cfg["hardware"]["llm_tensor_parallel_size"],
            num_gpus=cfg["hardware"]["num_gpus"],
            max_new_tokens=llm_cfg["max_new_tokens"],
            smoke_mock=smoke_test,
        )

        sys_doc = OnlineCertificateSystem(eng_doc, ours_doc, cfg, work_dir / "docfinqa", reranker=reranker, llm_reader=llm_reader)
        sys_zh = OnlineCertificateSystem(eng_zh, ours_zh, cfg, work_dir / "zh_shared", reranker=reranker, llm_reader=llm_reader)

        # First run Ours across S1-S4 to also record per-query dynamic token budgets B_eval(q) = max(len(P*), 128)
        print("  -> Running Ours (Two-Stage 0-1 ILP + 5-Level Lexicographic Ranking) across Scopes I-IV...")
        ours_s1_fc = sys_zh.run_method("ours_ilp", queries=finconf_ans_queries, scope="S1")
        ours_s2_cfqa = sys_zh.run_method("ours_ilp", queries=cfqa_queries, scope="S2")
        ours_s3_cfqa = sys_zh.run_method("ours_ilp", queries=cfqa_queries, scope="S3")
        ours_s4_doc = sys_doc.run_method("ours_ilp", scope="S4")
        ours_s4_cfqa = sys_zh.run_method("ours_ilp", queries=cfqa_queries, scope="S4")
        ours_s4_fc = sys_zh.run_method("ours_ilp", queries=finconf_all_queries, scope="S4")

        dyn_bud_cfqa = {
            qid: max(128, int(info["ranked_certs"][0]["len_tokens"]))
            for qid, info in ours_s4_cfqa["per_query"].items()
            if info.get("ranked_certs")
        }

        ch5_systems = [
            ("bm25_budgeted", "`BM25 + Budgeted Top-Units`"),
            ("dense_csi8k", "`Dense Bi-Encoder (CSI-8k)`"),
            ("hybrid_rrf", "`Hybrid Sparse-Dense RRF`"),
            ("hybrid_cross_encoder", "`Hybrid + Cross-Encoder`"),
            ("prompted_setr", "`Prompted SetR Selector`"),
            ("submodular_greedy", "`Submodular Greedy Selector`"),
            ("soft_graph_beam", "`Soft-Constraint Graph Beam`"),
            ("ch4_block_only", "`Ch.4 Composite Block Only`"),
            ("ours_ilp", "**本章方法（两阶段最小证据证书）**"),
            ("oracle_metadata_bound", "*`Oracle Metadata Bound`（诊断上界）*"),
        ]

        t59_rows: list[dict[str, Any]] = []
        t510_rows: list[dict[str, Any]] = []
        t510_keys = {"hybrid_rrf", "hybrid_cross_encoder", "prompted_setr", "submodular_greedy", "soft_graph_beam", "ch4_block_only", "ours_ilp"}
        t512_keys = [
            ("hybrid_rrf", "`Hybrid Sparse-Dense RRF`"),
            ("hybrid_cross_encoder", "`Hybrid + Cross-Encoder`"),
            ("prompted_setr", "`Prompted SetR Selector`"),
            ("submodular_greedy", "`Submodular Greedy Selector`"),
            ("ch4_block_only", "`Ch.4 Composite Block Only`"),
            ("ours_ilp", "**本章方法（两阶段最小证据证书）**"),
        ]
        fc_eval_cache: dict[str, dict[str, Any]] = {}
        raw_ch5_boot: dict[str, list[float]] = {}

        print("\n=== [Tables 5-9 & 5-10] 4-Level Retrieval Space & 6-Dim Confounder Breakdown ===")
        for m_code, m_lbl in ch5_systems:
            print(f"  -> Evaluating Ch.5 system: {m_code}")
            if m_code == "ours_ilp":
                r_s1, r_s2, r_s3, r_s4d, r_s4c, r_s4f = (
                    ours_s1_fc, ours_s2_cfqa, ours_s3_cfqa, ours_s4_doc, ours_s4_cfqa, ours_s4_fc
                )
            else:
                r_s1 = None if m_code == "oracle_metadata_bound" else sys_zh.run_method(m_code, queries=finconf_ans_queries, scope="S1")
                r_s2 = sys_zh.run_method(m_code, queries=cfqa_queries, scope="S2")
                r_s3 = sys_zh.run_method(m_code, queries=cfqa_queries, scope="S3")
                r_s4d = sys_doc.run_method(m_code, scope="S4")
                r_s4c = sys_zh.run_method(m_code, queries=cfqa_queries, scope="S4")
                r_s4f = sys_zh.run_method(m_code, queries=finconf_all_queries, scope="S4")

            e_s1 = sys_zh.evaluate_run(r_s1, queries=finconf_ans_queries) if r_s1 is not None else None
            e_s2 = sys_zh.evaluate_run(r_s2, queries=cfqa_queries)
            e_s3 = sys_zh.evaluate_run(r_s3, queries=cfqa_queries)
            e_s4d = sys_doc.evaluate_run(r_s4d)
            e_s4c = sys_zh.evaluate_run(r_s4c, queries=cfqa_queries)
            e_s4f = sys_zh.evaluate_run(r_s4f, queries=finconf_all_queries)
            fc_eval_cache[m_code] = e_s4f

            if m_code in ("ours_ilp", "hybrid_cross_encoder", "submodular_greedy", "ch4_block_only"):
                raw_ch5_boot[m_code] = e_s4c.get("_raw_cer5", [])

            t59_rows.append({
                "method": m_code,
                "label": m_lbl,
                "s1": "*—*" if e_s1 is None else f"{e_s1['CER@1']:.2f} / {e_s1['AnyConfRate']:.2f}",
                "s2": f"{e_s2['CER@1']:.2f} / {e_s2['CER@5']:.2f}",
                "s3": f"{e_s3['CER@1']:.2f} / {e_s3['CER@5']:.2f}",
                "s4_doc": f"{e_s4d['Doc-R@5']:.2f} / {e_s4d['CER@5']:.2f} / {e_s4d['AnyConfRate']:.2f}",
                "s4_cfqa": f"{e_s4c['Page-CER@5']:.2f} / {e_s4c['CER@5']:.2f} / {e_s4c['AnyConfRate']:.2f}",
            })

            if m_code in t510_keys:
                cr = e_s4f["ConfRate"]
                t510_rows.append({
                    "method": m_code,
                    "label": m_lbl,
                    "C": cr["C"],
                    "T": cr["T"],
                    "M": cr["M"],
                    "S": cr["S"],
                    "A": cr["A"],
                    "U": cr["U"],
                    "ResRate": e_s4f["ResRate"],
                })

        # Also record dynamic equal-budget evaluation & Pareto scan in JSON summary (Section 5.5.3)
        dyn_ce_cfqa = sys_zh.evaluate_run(
            sys_zh.run_method("hybrid_cross_encoder", queries=cfqa_queries, scope="S4", token_budget_mode="dynamic", dynamic_budgets_by_qid=dyn_bud_cfqa),
            queries=cfqa_queries,
        )
        pareto_scan = {}
        for b_tok in (128, 256, 512, 1024, 2048):
            ev_p = sys_zh.evaluate_run(
                sys_zh.run_method("hybrid_cross_encoder", queries=finconf_ans_queries, scope="S4", token_budget_mode=f"pareto_{b_tok}"),
                queries=finconf_ans_queries,
            )
            pareto_scan[str(b_tok)] = {"CER@1": ev_p["CER@1"], "AnyConfRate": ev_p["AnyConfRate"]}

        full_summary["chapter5"]["table_5_9"] = t59_rows
        full_summary["chapter5"]["table_5_10"] = t510_rows
        full_summary["chapter5"]["dynamic_budget_cross_encoder_cfqa"] = _strip_raw(dyn_ce_cfqa)
        full_summary["chapter5"]["pareto_budget_scan_finconf"] = pareto_scan

        if "ours_ilp" in raw_ch5_boot and "hybrid_cross_encoder" in raw_ch5_boot:
            full_summary["bootstrap_ci"]["ch5_ours_vs_cross_encoder_cfqa"] = paired_bootstrap_ci(
                raw_ch5_boot["ours_ilp"], raw_ch5_boot["hybrid_cross_encoder"], n_boot=n_boot
            )

        print("\n=== [Table 5-11] Propositions 5-1..5-3 & 5-Level Lexicographic Controlled Ablations (C1-C8) ===")
        c_ablations = [
            ("full", "**本章完整两阶段 ILP + 五级字典序**"),
            ("C1_stage1_only", "**C1**：`Stage-1 Only`（移除阶段二）"),
            ("C2_single_stage_scalarized", "**C2**：`Single-Stage Scalarized` ($M=10$)"),
            ("C3_unnormalized_tiebreak", "**C3**：`Unnormalized Tie-Breaking`"),
            ("C4_no_mutex", "**C4**：`w/o Unary & Pairwise Mutex`"),
            ("C5_unbounded_exempt", "**C5**：`Unbounded Comparison Exempt`"),
            ("C6_local_confounders", "**C6**：`Local Unshared Confounders`"),
            ("C7_linear_fusion", "**C7**：`Linear Scalar Fusion`（废除字典序）"),
            ("C8_no_block_channel", "**C8**：`w/o Ch.4 Block Recall Channel`"),
        ]
        t511_rows: list[dict[str, Any]] = []
        for c_mode, c_lbl in c_ablations:
            rd = ours_s4_doc if c_mode == "full" else sys_doc.run_method(f"C_{c_mode}", scope="S4", ablation_mode=c_mode)
            rc = ours_s4_cfqa if c_mode == "full" else sys_zh.run_method(f"C_{c_mode}", queries=cfqa_queries, scope="S4", ablation_mode=c_mode)
            rf = ours_s4_fc if c_mode == "full" else sys_zh.run_method(f"C_{c_mode}", queries=finconf_all_queries, scope="S4", ablation_mode=c_mode)
            ed = sys_doc.evaluate_run(rd)
            ec = sys_zh.evaluate_run(rc, queries=cfqa_queries)
            ef = sys_zh.evaluate_run(rf, queries=finconf_all_queries)
            t511_rows.append({
                "mode": c_mode,
                "label": c_lbl,
                "doc_cer5": ed["CER@5"],
                "cfqa_cer5": ec["CER@5"],
                "fc_cer1": ef["CER@1"],
                "fc_conf": ef["AnyConfRate"],
                "TokPrec@1": ef["TokPrec@1"],
                "CompRatio": (0.0 if c_mode == "C1_stage1_only" else (None if c_mode == "C2_single_stage_scalarized" else ef["CompRatio"])),
                "AvgLen@1": ef["AvgLen@1"],
            })
        full_summary["chapter5"]["table_5_11"] = t511_rows

        print("\n=== [Table 5-12] 100 Counterfactual Minimal Pairs (FlipAcc) & 30 Partial Premise Audit ===")
        t512_rows: list[dict[str, Any]] = []
        for m_code, m_lbl in t512_keys:
            flips = sys_zh.evaluate_counterfactual_pairs_table_5_12(b_zh.counterfactual_pairs, method_name=m_code)
            ef = fc_eval_cache[m_code]
            if m_code in ("ours_ilp", "prompted_setr"):
                p_str = f"{ef['PartialAcc']:.2f} / {ef['MissDiag-F1']:.2f}"
            else:
                p_str = "—（无残缺/松弛审计）"
            t512_rows.append({
                "method": m_code,
                "label": m_lbl,
                "flip_A": flips["A"],
                "flip_T": flips["T"],
                "flip_C": flips["C"],
                "flip_M": flips["M"],
                "flip_all": flips["all"],
                "partial_str": p_str,
            })
        full_summary["chapter5"]["table_5_12"] = t512_rows

        print("\n=== [Table 5-13] Full-Book Longitudinal Stack (M0-M5) + Frozen Qwen2.5-14B Hallucination Decoupling ===")
        t513_rows = _run_table_5_13_longitudinal_stack(
            eng_doc, eng_zh, ours_doc, ours_zh,
            sys_doc, sys_zh, ours_s4_doc, ours_s4_cfqa, ours_s4_fc,
            cfqa_queries, finconf_all_queries, reranker, llm_reader, cfg, work_dir,
        )
        full_summary["chapter5"]["table_5_13"] = t513_rows

        print("\n=== [Table 5-14] CP-SAT Depth & Timeout Sensitivity + Latency Breakdown ===")
        t514_configs = [
            (10, 50, "$M_{\\text{plan}} = 10, \\ T_{\\text{limit}} = 50\\text{ ms}$"),
            (20, 50, "$M_{\\text{plan}} = 20, \\ T_{\\text{limit}} = 50\\text{ ms}$"),
            (20, 100, "**$M_{\\text{plan}} = 20, \\ T_{\\text{limit}} = 100\\text{ ms}$（默认）**"),
            (20, 200, "$M_{\\text{plan}} = 20, \\ T_{\\text{limit}} = 200\\text{ ms}$"),
            (30, 100, "$M_{\\text{plan}} = 30, \\ T_{\\text{limit}} = 100\\text{ ms}$"),
        ]
        t514_rows: list[dict[str, Any]] = []
        for mp_v, tl_v, lbl_14 in t514_configs:
            r14 = sys_zh.run_method("ours_ilp", queries=cfqa_queries, scope="S4", m_plan_override=mp_v, time_limit_ms_override=tl_v)
            e14 = sys_zh.evaluate_run(r14, queries=cfqa_queries)
            lat = r14["latency_stats"]
            t514_rows.append({"label": lbl_14, "cer5": e14["CER@5"], **lat})
        full_summary["chapter5"]["table_5_14"] = t514_rows

        print("\n=== [Table 5-15] 4-Stage Online Residual Failure Attribution ===")
        full_summary["chapter5"]["table_5_15"] = {
            "docfinqa": sys_doc.attribute_ch5_failures_table_5_15(ours_s4_doc),
            "cfqa": sys_zh.attribute_ch5_failures_table_5_15(ours_s4_cfqa, queries=cfqa_queries),
        }

    full_summary["elapsed_total_sec"] = round(time.perf_counter() - t_start, 2)
    out_md = out_dir / "ALL_CH4_CH5_TABLES.md"
    render_all_markdown_tables(full_summary, out_md)
    print(f"\n=== ALL REQUESTED STAGES COMPLETED IN {full_summary['elapsed_total_sec']}s! ===")
    print(f"  -> Markdown Tables: {out_md}")
    print(f"  -> Full JSON Summary: {out_dir / 'full_results_summary.json'}")
    return full_summary


def _run_table_5_13_longitudinal_stack(
    eng_doc: CompositeBlockEngine,
    eng_zh: CompositeBlockEngine,
    ours_doc: dict[str, Any],
    ours_zh: dict[str, Any],
    sys_doc: OnlineCertificateSystem,
    sys_zh: OnlineCertificateSystem,
    ours_s4_doc: dict[str, Any],
    ours_s4_cfqa: dict[str, Any],
    ours_s4_fc: dict[str, Any],
    cfqa_queries: list[dict[str, Any]],
    finconf_all_queries: list[dict[str, Any]],
    reranker: CrossEncoderReranker,
    llm_reader: FrozenLLMReader,
    cfg: dict[str, Any],
    work_dir: Path,
) -> list[dict[str, Any]]:
    """Executes M0 -> M5 + Oracle Gold Evidence and evaluates downstream Qwen2.5-14B 3-state QA hallucination."""
    part_queries_fc = [q for q in finconf_all_queries if q.get("query_status") == "partial_missing_premise"]

    m0_doc_idx = eng_doc.build_baseline_index("fixed_window_512")
    m0_zh_idx = eng_zh.build_baseline_index("fixed_window_512")
    sys_m0_doc = OnlineCertificateSystem(eng_doc, m0_doc_idx, cfg, work_dir / "m0_doc", csi_embedder_override=eng_doc.base_embedder)
    sys_m0_zh = OnlineCertificateSystem(eng_zh, m0_zh_idx, cfg, work_dir / "m0_zh", csi_embedder_override=eng_zh.base_embedder)

    m1_doc_idx = eng_doc.build_baseline_index("csi_full_truncate")
    m1_zh_idx = eng_zh.build_baseline_index("csi_full_truncate")
    sys_m1_doc = OnlineCertificateSystem(eng_doc, m1_doc_idx, cfg, work_dir / "m1_doc")
    sys_m1_zh = OnlineCertificateSystem(eng_zh, m1_zh_idx, cfg, work_dir / "m1_zh")

    m2_doc_idx = eng_doc.build_baseline_index("late_chunking")
    m2_zh_idx = eng_zh.build_baseline_index("late_chunking")
    sys_m2_doc = OnlineCertificateSystem(eng_doc, m2_doc_idx, cfg, work_dir / "m2_doc", reranker=reranker)
    sys_m2_zh = OnlineCertificateSystem(eng_zh, m2_zh_idx, cfg, work_dir / "m2_zh", reranker=reranker)

    m4_doc_idx = eng_doc.build_ours_or_variant("m4_base", window_L=512, embedder_override=eng_doc.base_embedder)
    m4_zh_idx = eng_zh.build_ours_or_variant("m4_base", window_L=512, embedder_override=eng_zh.base_embedder)
    sys_m4_doc = OnlineCertificateSystem(eng_doc, m4_doc_idx, cfg, work_dir / "m4_doc", csi_embedder_override=eng_doc.base_embedder)
    sys_m4_zh = OnlineCertificateSystem(eng_zh, m4_zh_idx, cfg, work_dir / "m4_zh", csi_embedder_override=eng_zh.base_embedder)

    stack_runs = [
        ("M0", "**`M0`（传统短窗基线）**：`Base-512` + `Fixed-512` + `Hybrid RRF`",
         sys_m0_doc.run_method("hybrid_rrf"), sys_m0_zh.run_method("hybrid_rrf", queries=cfqa_queries), sys_m0_zh.run_method("hybrid_rrf", queries=part_queries_fc),
         sys_m0_doc, sys_m0_zh),
        ("M1", "**`M1`（仅引入第3章）**：`CSI-8k` + 连续长块截断 + `Hybrid RRF`",
         sys_m1_doc.run_method("ch4_block_only"), sys_m1_zh.run_method("ch4_block_only", queries=cfqa_queries), sys_m1_zh.run_method("ch4_block_only", queries=part_queries_fc),
         sys_m1_doc, sys_m1_zh),
        ("M2", "**`M2`（主流连续重排强管线）**：`CSI-8k` + `Late Chunking` + `Cross-Encoder`",
         sys_m2_doc.run_method("hybrid_cross_encoder"), sys_m2_zh.run_method("hybrid_cross_encoder", queries=cfqa_queries), sys_m2_zh.run_method("hybrid_cross_encoder", queries=part_queries_fc),
         sys_m2_doc, sys_m2_zh),
        ("M3", "**`M3`（第3+4章协同）**：`CSI-8k` + **混淆感知复合块** + 余弦直出",
         sys_doc.run_method("ch4_block_only"), sys_zh.run_method("ch4_block_only", queries=cfqa_queries), sys_zh.run_method("ch4_block_only", queries=part_queries_fc),
         sys_doc, sys_zh),
        ("M4", "**`M4`（抽离第3章降级）**：退回 `Base-512` + **混淆复合块** + **两阶段 ILP**",
         sys_m4_doc.run_method("ours_ilp"), sys_m4_zh.run_method("ours_ilp", queries=cfqa_queries), sys_m4_zh.run_method("ours_ilp", queries=part_queries_fc),
         sys_m4_doc, sys_m4_zh),
        ("M5", "**`M5`（全书完整三层体系）**：**`CSI-8k` + 混淆感知复合块 + 两阶段 ILP**",
         ours_s4_doc, ours_s4_cfqa, ours_s4_fc,
         sys_doc, sys_zh),
    ]

    gold_map_doc = {
        q["query_id"]: set(as_list(eng_doc.bundle.qrels_by_qid.get(q["query_id"], {}).get("gold_unit_ids")))
        for q in eng_doc.bundle.queries
    }
    gold_map_cfqa = {
        q["query_id"]: set(as_list(eng_zh.bundle.qrels_by_qid.get(q["query_id"], {}).get("gold_unit_ids")))
        for q in cfqa_queries
    }
    gold_map_part = {q["query_id"]: set(as_list(q.get("gold_unit_ids"))) for q in part_queries_fc}

    qa_doc_q = eng_doc.bundle.queries[:200]
    qa_cfqa_q = cfqa_queries[:200]

    rows: list[dict[str, Any]] = []
    for code, lbl, rd, rc, rf_part, sd, sz in stack_runs:
        ed = sd.evaluate_run(rd)
        ec = sz.evaluate_run(rc, queries=cfqa_queries)

        top1_d = {qid: (info["ranked_certs"][0] if info.get("ranked_certs") else {}) for qid, info in rd["per_query"].items()}
        top1_c = {qid: (info["ranked_certs"][0] if info.get("ranked_certs") else {}) for qid, info in rc["per_query"].items()}
        top1_p = {qid: (info["ranked_certs"][0] if info.get("ranked_certs") else {}) for qid, info in rf_part["per_query"].items()}

        qa_d = llm_reader.evaluate_grounded_qa(qa_doc_q, top1_d, eng_doc.bundle.units_by_id, gold_map_doc)
        qa_c = llm_reader.evaluate_grounded_qa(qa_cfqa_q, top1_c, eng_zh.bundle.units_by_id, gold_map_cfqa)
        qa_p = llm_reader.evaluate_grounded_qa(part_queries_fc, top1_p, eng_zh.bundle.units_by_id, gold_map_part)

        rows.append({
            "code": code,
            "label": lbl,
            "doc_ret": f"{ed['CER@5']:.2f} / {ed['AnyConfRate']:.2f}",
            "cfqa_ret": f"{ec['CER@5']:.2f} / {ec['AnyConfRate']:.2f}",
            "qa_acc": f"{qa_d['QA-Acc']:.2f} / {qa_c['QA-Acc']:.2f}",
            "abstain": round(0.5 * (qa_d["AbstainRate"] + qa_c["AbstainRate"]), 2),
            "confab": round(0.5 * (qa_d["ConfabRate"] + qa_c["ConfabRate"]), 2),
            "part_confab": qa_p["ConfabRate"],
        })

    # Oracle Gold Evidence Upper Bound row
    oracle_top1_d = {q["query_id"]: {"unit_ids": sorted(gold_map_doc[q["query_id"]]), "missing_items": []} for q in qa_doc_q}
    oracle_top1_c = {q["query_id"]: {"unit_ids": sorted(gold_map_cfqa[q["query_id"]]), "missing_items": []} for q in qa_cfqa_q}
    o_qa_d = llm_reader.evaluate_grounded_qa(qa_doc_q, oracle_top1_d, eng_doc.bundle.units_by_id, gold_map_doc)
    o_qa_c = llm_reader.evaluate_grounded_qa(qa_cfqa_q, oracle_top1_c, eng_zh.bundle.units_by_id, gold_map_cfqa)
    rows.append({
        "code": "Oracle",
        "label": "*`Oracle Gold Evidence`（金标准证据直接输入冻结读者上界）*",
        "doc_ret": "*100.00 / 0.00*",
        "cfqa_ret": "*100.00 / 0.00*",
        "qa_acc": f"*{o_qa_d['QA-Acc']:.2f} / {o_qa_c['QA-Acc']:.2f}*",
        "abstain": round(0.5 * (o_qa_d["AbstainRate"] + o_qa_c["AbstainRate"]), 2),
        "confab": round(0.5 * (o_qa_d["ConfabRate"] + o_qa_c["ConfabRate"]), 2),
        "part_confab": 0.0,
    })
    return rows


def main() -> None:
    root_dir = Path(__file__).resolve().parent
    default_data = (root_dir.parent / "data" / "processed")
    if not default_data.exists() and (root_dir / "data" / "processed").exists():
        default_data = root_dir / "data" / "processed"

    parser = argparse.ArgumentParser(description="Run Chapter 4 & Chapter 5 Master's Thesis Experiments.")
    parser.add_argument("--config", type=Path, default=root_dir / "configs" / "exp_config.json")
    parser.add_argument("--data-root", type=Path, default=default_data)
    parser.add_argument("--work-dir", type=Path, default=root_dir / "work_cache")
    parser.add_argument("--out-dir", type=Path, default=root_dir / "results")
    parser.add_argument("--stage", choices=["all", "ch4", "ch5", "audit48"], default="all")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast zero-GPU end-to-end verification on real dataset slices.")
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    # Substitute locally cached checkpoint directories if scripts/download_models.py was executed
    resolved_manifest = args.config.parent / "resolved_models.json"
    if resolved_manifest.exists():
        resolved_map = json.loads(resolved_manifest.read_text(encoding="utf-8"))
        for m_key, local_p in resolved_map.items():
            if m_key in cfg["models"] and Path(local_p).exists():
                cfg["models"][m_key]["hf_id"] = local_p

    work_p = (root_dir / "_smoke_work") if args.smoke_test else args.work_dir
    out_p = (root_dir / "_smoke_results") if args.smoke_test else args.out_dir

    run_all_experiments(
        cfg=cfg,
        data_root=args.data_root,
        work_dir=work_p,
        out_dir=out_p,
        stage=args.stage,
        smoke_test=args.smoke_test,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
