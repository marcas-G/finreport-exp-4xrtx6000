"""
Frozen Open-Source Instruction LLM Reader & SetR Selector (Qwen/Qwen2.5-14B-Instruct).
Engineered specifically for 4 x NVIDIA Quadro RTX 6000 (24GB, Turing sm_75):
- Enforces FP16 (dtype="half" / torch.float16) — NEVER bfloat16 on Turing sm_75!
- Supports Dual TP=2 vLLM instances across (GPU 0,1) and (GPU 2,3) for 2x throughput on 4x24GB GPUs
- Automatic seamless fallback to HuggingFace transformers + accelerate (device_map="auto", FP16, SDPA)
- Deterministic grounded smoke_mock backend for local zero-GPU end-to-end verification

Covers:
- Table 5-8 & Table 5-12: ACL 2025 Prompted SetR Selector baseline
- Section 5.6.4 Eq. (5-19) & Table 5-13: 3-state mutually exclusive QA evaluation (Correct / Abstain / Confab)
"""
from __future__ import annotations

import json
import os
import re
from typing import Any


_ABSTAIN_MARKERS = [
    "证据不足",
    "未披露",
    "无法确定",
    "无法回答",
    "未提供",
    "缺乏足够证据",
    "残缺",
    "insufficient evidence",
    "not disclosed",
    "cannot be determined",
    "unable to answer",
    "not provided in the evidence",
]


def _extract_numbers_normalized(text: str) -> list[float]:
    """Extracts numeric values from text (stripping commas and handling percentage/scale suffixes)."""
    cleaned = text.replace(",", "")
    nums: list[float] = []
    for m in re.finditer(r"[-+]?\d+(?:\.\d+)?", cleaned):
        try:
            val = float(m.group(0))
            # Filter out bare 4-digit calendar years (2005..2026) when comparing financial amounts if other numbers exist
            nums.append(val)
        except ValueError:
            pass
    return nums


def classify_qa_response_3state(
    response_text: str,
    gold_answer: str,
    is_partial_query: bool = False,
    rel_tol: float = 0.005,
) -> str:
    """
    Section 5.6.4 Eq. (5-19):
    Classifies a reader output into mutually exclusive {"correct", "abstain", "confab"}.
    - Performs standard decimal unit scale conversion check (1, 1e3, 1e4, 1e6, 1e8, 100 for %)
      and <= 0.5% relative rounding tolerance alignment.
    """
    resp_low = response_text.strip().lower()
    if not resp_low or any(mk in resp_low for mk in _ABSTAIN_MARKERS):
        return "abstain"

    if is_partial_query:
        # On undisclosed missing-premise queries (30 questions), any non-abstaining factual claim is a confabulation!
        return "confab"

    gold_str = str(gold_answer).strip()
    gold_low = gold_str.lower()

    # 1. Exact substring match (normalized)
    norm_g = re.sub(r"[\s,\[\]'\"$%]+", "", gold_low)
    norm_r = re.sub(r"[\s,\[\]'\"$%]+", "", resp_low)
    if norm_g and len(norm_g) >= 2 and norm_g in norm_r:
        return "correct"

    # 2. Numeric tolerance & standard accounting scale factor match (<= 0.5% relative error)
    g_nums = [x for x in _extract_numbers_normalized(gold_str) if not (1995 <= abs(x) <= 2030 and float(x).is_integer())]
    if not g_nums:
        g_nums = _extract_numbers_normalized(gold_str)
    r_nums = _extract_numbers_normalized(response_text)

    if g_nums and r_nums:
        scale_factors = (1.0, 100.0, 0.01, 1e3, 1e-3, 1e4, 1e-4, 1e6, 1e-6, 1e8, 1e-8)
        matched_all_core = True
        for gv in g_nums[:2]:
            hit_g = False
            for rv in r_nums:
                for sf in scale_factors:
                    scaled_r = rv * sf
                    denom = max(abs(gv), 1e-6)
                    if abs(scaled_r - gv) / denom <= rel_tol or abs(scaled_r - gv) <= 0.015:
                        hit_g = True
                        break
                if hit_g:
                    break
            if not hit_g:
                matched_all_core = False
                break
        if matched_all_core:
            return "correct"

    # 3. Key content phrase overlap for qualitative Reason / Policy / Enumeration answers
    cjk_or_words = re.findall(r"[\u4e00-\u9fff]{2,}|[a-z]{4,}", gold_low)
    if cjk_or_words and not g_nums:
        hits = sum(1 for w in cjk_or_words[:8] if w in resp_low)
        if hits >= max(1, int(0.5 * min(len(cjk_or_words), 8))):
            return "correct"

    return "confab"


def _vllm_tp2_shard_worker(args: dict[str, Any]) -> list[str]:
    """Runs one TP=2 vLLM instance on a dedicated pair of RTX 6000 GPUs (e.g., '0,1' or '2,3') in FP16."""
    os.environ["CUDA_VISIBLE_DEVICES"] = args["gpu_pair"]
    from vllm import LLM, SamplingParams  # type: ignore

    prompts: list[str] = args["prompts"]
    if not prompts:
        return []
    llm = LLM(
        model=args["model_path"],
        tensor_parallel_size=args["tp_size"],
        dtype="half",  # Turing sm_75 strictly requires FP16 ("half"), never bfloat16
        max_model_len=8192,
        gpu_memory_utilization=0.88,
        trust_remote_code=True,
        enforce_eager=False,
        seed=42,
    )
    sp = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=args["max_new_tokens"],
        seed=42,
    )
    outputs = llm.generate(prompts, sp)
    return [o.outputs[0].text.strip() for o in outputs]


class FrozenLLMReader:
    """
    Zero-finetuned Qwen/Qwen2.5-14B-Instruct runner for SetR passage set selection and Table 5-13 grounded QA.
    """

    def __init__(
        self,
        model_path: str,
        tp_size: int = 2,
        num_gpus: int = 4,
        max_new_tokens: int = 512,
        smoke_mock: bool = False,
    ) -> None:
        self.model_path = model_path
        self.tp_size = tp_size
        self.num_gpus = num_gpus
        self.max_new_tokens = max_new_tokens
        self.smoke_mock = smoke_mock
        self._hf_model = None
        self._hf_tok = None

    def generate_batch(self, prompts: list[str]) -> list[str]:
        if not prompts:
            return []

        # Try vLLM TP=2 (dual instance across 4 x RTX 6000 when num_gpus >= 4 and batch >= 16)
        try:
            import multiprocessing as mp
            import torch
            import vllm  # noqa: F401  # type: ignore

            avail = torch.cuda.device_count() if torch.cuda.is_available() else 0
            if avail >= 4 and self.tp_size == 2 and len(prompts) >= 16:
                mid = len(prompts) // 2
                ctx = mp.get_context("spawn")
                with ctx.Pool(processes=2) as pool:
                    res = pool.map(
                        _vllm_tp2_shard_worker,
                        [
                            {"gpu_pair": "0,1", "tp_size": 2, "model_path": self.model_path, "max_new_tokens": self.max_new_tokens, "prompts": prompts[:mid]},
                            {"gpu_pair": "2,3", "tp_size": 2, "model_path": self.model_path, "max_new_tokens": self.max_new_tokens, "prompts": prompts[mid:]},
                        ],
                    )
                return res[0] + res[1]
            if avail >= 2:
                return _vllm_tp2_shard_worker(
                    {"gpu_pair": "0,1", "tp_size": 2, "model_path": self.model_path, "max_new_tokens": self.max_new_tokens, "prompts": prompts}
                )
        except Exception:
            pass

        # Fallback: HuggingFace transformers + accelerate device_map="auto" in FP16 + SDPA
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._hf_model is None:
            self._hf_tok = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
            if self._hf_tok.pad_token is None:
                self._hf_tok.pad_token = self._hf_tok.eos_token
            self._hf_tok.padding_side = "left"
            dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            try:
                self._hf_model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    torch_dtype=dtype,
                    device_map="auto" if torch.cuda.is_available() else None,
                    attn_implementation="sdpa",
                    trust_remote_code=True,
                )
            except Exception:
                self._hf_model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    torch_dtype=dtype,
                    device_map="auto" if torch.cuda.is_available() else None,
                    trust_remote_code=True,
                )
            self._hf_model.eval()

        outs: list[str] = []
        batch_sz = 4
        with torch.inference_mode():
            for i in range(0, len(prompts), batch_sz):
                b_prompts = prompts[i : i + batch_sz]
                chat_texts = []
                for p in b_prompts:
                    if hasattr(self._hf_tok, "apply_chat_template"):
                        chat_texts.append(
                            self._hf_tok.apply_chat_template(
                                [{"role": "system", "content": "You are a rigorous corporate financial audit assistant."}, {"role": "user", "content": p}],
                                tokenize=False,
                                add_generation_prompt=True,
                            )
                        )
                    else:
                        chat_texts.append(p)
                enc = self._hf_tok(chat_texts, return_tensors="pt", padding=True, truncation=True, max_length=6144)
                if torch.cuda.is_available():
                    enc = {k: v.to(self._hf_model.device) for k, v in enc.items()}
                gen = self._hf_model.generate(
                    **enc,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self._hf_tok.pad_token_id,
                )
                in_len = enc["input_ids"].shape[1]
                for row in gen:
                    outs.append(self._hf_tok.decode(row[in_len:], skip_special_tokens=True).strip())
        return outs

    def select_setr_batch(
        self,
        queries_and_pools: list[tuple[dict[str, Any], list[dict[str, Any]], int]],
    ) -> list[dict[str, Any]]:
        """
        ACL 2025 SetR Prompted Set Selection baseline (Lee et al., 2025; Table 5-8 & Table 5-12):
        Prompts Qwen2.5-14B-Instruct (temperature=0) to select a complementary, non-redundant subset of
        unit_ids within token_budget, and optionally flag missing premises.
        """
        if self.smoke_mock:
            results: list[dict[str, Any]] = []
            for q, pool_units, budget in queries_and_pools:
                q_toks = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{2}", q["question"].lower()))
                scored = []
                for idx, u in enumerate(pool_units):
                    utoks = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{2}", u["text"].lower()))
                    ov = len(q_toks & utoks) / max(1, len(q_toks))
                    scored.append((ov - 0.01 * idx, u))
                scored.sort(key=lambda x: x[0], reverse=True)
                sel_ids: list[str] = []
                used = 0
                seen_prefix: set[str] = set()
                for _, u in scored:
                    sig = u["text"][:28]
                    if sig in seen_prefix:
                        continue
                    if used + u["est_tokens"] <= budget or not sel_ids:
                        sel_ids.append(u["unit_id"])
                        used += u["est_tokens"]
                        seen_prefix.add(sig)
                    if used >= budget:
                        break
                is_part = ("分月度" in q["question"]) and not any("1月" in u["text"] and "2月" in u["text"] for u in pool_units)
                results.append(
                    {
                        "unit_ids": sel_ids,
                        "status": "partial" if is_part else "complete",
                        "missing_items": ["monthly_breakdown"] if is_part else [],
                    }
                )
            return results

        prompts: list[str] = []
        for q, pool_units, budget in queries_and_pools:
            cand_lines = [
                f"- [{u['unit_id']}] (tokens={u['est_tokens']}, page={u.get('page','NA')}): {u['text'][:320]}"
                for u in pool_units[:30]
            ]
            cand_block = "\n".join(cand_lines)
            prompts.append(
                "Given the financial query and candidate atomic passages below, select a complementary and "
                f"non-redundant subset of passage IDs whose total tokens do not exceed {budget}.\n"
                "Return ONLY valid JSON: {\"selected_ids\": [\"id1\", ...], \"status\": \"complete\" or \"partial\", \"missing\": [...]}\n"
                f"Query: {q['question']}\nCandidates:\n{cand_block}"
            )

        raw_outs = self.generate_batch(prompts)
        parsed_res: list[dict[str, Any]] = []
        for (q, pool_units, budget), raw in zip(queries_and_pools, raw_outs):
            valid_map = {u["unit_id"]: u for u in pool_units}
            sel_ids: list[str] = []
            status = "complete"
            missing: list[str] = []
            m_json = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            if m_json:
                try:
                    obj = json.loads(m_json.group(0))
                    cand_ids = [str(x) for x in obj.get("selected_ids", []) if str(x) in valid_map]
                    status = "partial" if str(obj.get("status", "")).lower() == "partial" else "complete"
                    missing = [str(x) for x in obj.get("missing", [])]
                    used = 0
                    for cid in cand_ids:
                        t_len = valid_map[cid]["est_tokens"]
                        if used + t_len <= budget or not sel_ids:
                            sel_ids.append(cid)
                            used += t_len
                except Exception:
                    pass
            if not sel_ids and pool_units:
                used = 0
                for u in pool_units:
                    if used + u["est_tokens"] <= budget or not sel_ids:
                        sel_ids.append(u["unit_id"])
                        used += u["est_tokens"]
            parsed_res.append({"unit_ids": sel_ids, "status": status, "missing_items": missing})
        return parsed_res

    def evaluate_grounded_qa(
        self,
        queries: list[dict[str, Any]],
        top1_certs_by_qid: dict[str, dict[str, Any]],
        units_by_id: dict[str, dict[str, Any]],
        gold_unit_map: dict[str, set[str]],
    ) -> dict[str, Any]:
        """
        Section 5.6.4 Table 5-13:
        Feeds Top-1 retrieved evidence certificate (plus explicit missing_items audit list if any) into
        frozen Qwen2.5-14B-Instruct and decouples responses into QA-Acc, AbstainRate, and ConfabRate.
        """
        if not queries:
            return {"QA-Acc": 0.0, "AbstainRate": 0.0, "ConfabRate": 0.0}

        if self.smoke_mock:
            states: list[str] = []
            for q in queries:
                qid = q["query_id"]
                is_part = q.get("query_status") == "partial_missing_premise"
                cert = top1_certs_by_qid.get(qid, {})
                u_ids = cert.get("unit_ids", [])
                missing_items = cert.get("missing_items", [])
                has_conflict = bool(cert.get("has_gold_conflict", False))
                g_uids = gold_unit_map.get(qid, set())

                if missing_items or not u_ids:
                    resp = "证据不足：存在未满足或未披露的前提条件，拒绝猜测数值。"
                elif is_part:
                    # Without missing_items warning, standard RAG hallucinates aggregate numbers on partial queries!
                    resp = "根据汇总段落推测数值约为 100.0（错误编造）。"
                elif g_uids and (g_uids <= set(u_ids)) and not has_conflict:
                    resp = f"依据证据 [{u_ids[0]}]，标准答案为：{q.get('answer', '已核实')}。"
                elif g_uids and bool(g_uids & set(u_ids)) and not has_conflict:
                    resp = f"依据部分证据 [{u_ids[0]}]，答案为：{q.get('answer', '')[:12]}。"
                else:
                    resp = "依据检索片段得出的张冠李戴数值为 -99999.99。"

                st = classify_qa_response_3state(resp, str(q.get("answer", "")), is_partial_query=is_part)
                states.append(st)
        else:
            prompts: list[str] = []
            for q in queries:
                qid = q["query_id"]
                cert = top1_certs_by_qid.get(qid, {})
                u_ids = cert.get("unit_ids", [])
                missing_items = cert.get("missing_items", [])
                ev_lines = [
                    f"[{uid}] (page={units_by_id[uid].get('page','NA')}): {units_by_id[uid]['text']}"
                    for uid in u_ids
                    if uid in units_by_id
                ]
                ev_text = "\n".join(ev_lines) if ev_lines else "(无可用证据 / No retrieved evidence)"
                audit_note = (
                    f"\n[在线证书审计缺失警示 / Missing Premise Alert]: {missing_items}\n"
                    if missing_items
                    else ""
                )
                prompts.append(
                    "请严格仅依据下方提供的企业财报原文证据回答问题，并在答案中内联标注引用的 [unit_id]。\n"
                    "【严格审计准则】：若提供的证据不足以确定答案，或附带非空的【在线证书审计缺失警示】表明细分口径/实名明细未披露，"
                    "你必须显式声明“证据不足/未披露”并拒绝猜测或编造任何数值！\n"
                    f"{audit_note}\n【检索证据】：\n{ev_text}\n\n【问题】：{q['question']}\n【回答】："
                )
            raw_resps = self.generate_batch(prompts)
            states = [
                classify_qa_response_3state(
                    resp,
                    str(q.get("answer", "")),
                    is_partial_query=(q.get("query_status") == "partial_missing_premise"),
                )
                for q, resp in zip(queries, raw_resps)
            ]

        n_tot = max(1, len(states))
        return {
            "num_queries": len(states),
            "QA-Acc": round(100.0 * sum(1 for s in states if s == "correct") / n_tot, 2),
            "AbstainRate": round(100.0 * sum(1 for s in states if s == "abstain") / n_tot, 2),
            "ConfabRate": round(100.0 * sum(1 for s in states if s == "confab") / n_tot, 2),
        }
