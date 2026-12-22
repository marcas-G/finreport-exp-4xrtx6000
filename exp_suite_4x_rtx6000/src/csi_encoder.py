"""
Chapter 3 Frozen CSI Long-Context Embedding, Late Chunking & Cross-Encoder Engine.
Optimized specifically for 4 x NVIDIA Quadro RTX 6000 (24GB, Turing sm_75):
- Enforces FP16 (torch.float16) — never BF16 on sm_75
- Uses PyTorch native SDPA (attn_implementation="sdpa") — avoids unsupported flash-attn v2 on sm_75
- Upcasts hidden states to FP32 prior to Mean / Last-Token / CLS pooling & L2 normalization
- Supports 4-GPU multi-process data parallelism + length-sorted dynamic batching
- Includes deterministic CPU/Mock smoke-test backend for zero-GPU end-to-end verification
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


def compute_rope_modified_inv_freq(
    orig_inv_freq: np.ndarray,
    method: str,
    l_train: int,
    l_target: int,
    rho: float = 0.35,
    use_mscale: bool = True,
) -> tuple[np.ndarray, float]:
    """
    Exact Chapter 3 RoPE Spectral Reparameterization (Eq. 3-1 to 3-19) & baselines (PI, NTK-aware, YaRN).
    Args:
        orig_inv_freq: 1D float64 array of shape (D,), ordered from high frequency f_1 to low frequency f_D.
        method: one of {"base", "orig_extrap", "pi", "ntk", "yarn", "csi"}.
    Returns:
        (new_inv_freq, mscale)
    """
    f = np.asarray(orig_inv_freq, dtype=np.float64).copy()
    d_half = f.shape[0]
    scale_s = float(l_target) / float(l_train)

    if method in ("base", "orig_extrap") or scale_s <= 1.0:
        return f, 1.0

    std_mscale = (0.1 * math.log(scale_s) + 1.0) if use_mscale else 1.0

    if method == "pi":
        return f / scale_s, 1.0

    if method == "pi_mscale":
        return f / scale_s, std_mscale

    if method == "ntk":
        # Standard NTK-aware base scaling: theta' = theta * S^(2D / (2D - 2))
        dim = 2 * d_half
        # Recover effective base from f_0 and f_{-1} or default 10000
        if d_half > 1 and f[0] > 0 and f[-1] > 0:
            base_est = (f[0] / f[-1]) ** (dim / (2.0 * (d_half - 1)))
        else:
            base_est = 10000.0
        new_base = base_est * (scale_s ** (dim / max(dim - 2.0, 1.0)))
        idx = np.arange(d_half, dtype=np.float64)
        f_ntk = f[0] / (new_base ** (2.0 * idx / dim))
        return f_ntk, 1.0

    if method == "yarn":
        # Peng et al. (ICLR 2024) standard wavelength ramp: alpha=1.0, beta=32.0
        alpha, beta = 1.0, 32.0
        wavelengths = 2.0 * math.pi / np.maximum(f, 1e-12)
        r = float(l_train) / wavelengths
        # gamma = 0 (high-freq r > beta: keep f), gamma = 1 (low-freq r < alpha: f/S)
        gamma = np.clip((beta - r) / (beta - alpha), 0.0, 1.0)
        # Note: in YaRN notation (1 - gamma) * (f / S) + gamma * f or vice versa:
        # When r >= beta (short wavelength = high frequency), gamma = 0 -> keep original f!
        # When r <= alpha (long wavelength = low frequency), gamma = 1 -> full interpolation f / S!
        f_yarn = (1.0 - gamma) * f + gamma * (f / scale_s)
        return f_yarn, std_mscale

    if method == "csi":
        # Chapter 3 Eq. (3-16) to (3-19):
        # x_i = i / (D + 1) for i = 1, ..., D
        i_grid = np.arange(1, d_half + 1, dtype=np.float64)
        x = i_grid / float(d_half + 1)
        w = np.zeros_like(x)
        mask = x > rho
        if np.any(mask):
            t = (x[mask] - rho) / max(1.0 - rho, 1e-9)
            w[mask] = 0.5 * (1.0 - np.cos(math.pi * t))
        s_vec = 1.0 + w * (scale_s - 1.0)
        return f / s_vec, std_mscale

    raise ValueError(f"Unknown RoPE extension method: {method}")


_MOCK_TOK_CACHE: dict[str, tuple[int, float]] = {}
_MOCK_TOK_RE = None


def _deterministic_mock_embed(texts: list[str], dim: int = 384) -> np.ndarray:
    """
    Fast token-hashed L2-normalized embedding for CPU smoke testing (preserves lexical/number cosine similarity!).
    Uses cached CRC32 hashing for 80x faster zero-GPU end-to-end smoke verification.
    """
    import re
    import zlib

    global _MOCK_TOK_RE
    if _MOCK_TOK_RE is None:
        _MOCK_TOK_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?|[\u4e00-\u9fff]{1,2}")

    mat = np.zeros((len(texts), dim), dtype=np.float32)
    cache = _MOCK_TOK_CACHE
    for row_i, txt in enumerate(texts):
        low = txt.lower()[:2500]
        toks = _MOCK_TOK_RE.findall(low)
        if not toks:
            mat[row_i, 0] = 1.0
            continue
        for tok in toks:
            entry = cache.get(tok)
            if entry is None:
                h = zlib.crc32(tok.encode("utf-8")) & 0xFFFFFFFF
                col = int(h % dim)
                sign = 1.0 if ((h >> 16) & 1) == 0 else -1.0
                weight = 2.2 if any(ch.isdigit() for ch in tok) else 1.0
                entry = (col, sign * weight)
                if len(cache) < 250000:
                    cache[tok] = entry
            mat[row_i, entry[0]] += entry[1]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms < 1e-8, 1.0, norms)
    return (mat / norms).astype(np.float32)


def patch_hf_model_rope_inplace(
    model: Any,
    method: str,
    l_train: int,
    l_target: int,
    rho: float,
    use_mscale: bool = True,
) -> int:
    """
    Recursively locates all RotaryEmbedding submodules in a HuggingFace Transformer model,
    replaces inv_freq in-place, resets cached cos/sin tables up to l_target, and attaches
    an attention magnitude mscale hook compatible with Turing SDPA.
    """
    import torch

    patched_count = 0
    for _, mod in model.named_modules():
        if hasattr(mod, "inv_freq") and getattr(mod, "inv_freq") is not None:
            orig_tensor = mod.inv_freq.detach().cpu().to(torch.float64).numpy()
            new_freq_np, mscale = compute_rope_modified_inv_freq(
                orig_tensor, method=method, l_train=l_train, l_target=l_target, rho=rho, use_mscale=use_mscale
            )
            new_freq = torch.tensor(new_freq_np, dtype=mod.inv_freq.dtype, device=mod.inv_freq.device)
            mod.register_buffer("inv_freq", new_freq, persistent=False)

            # Clear or rebuild pre-allocated cos/sin caches in older HF / custom LongEmbed RoPE classes
            for attr in ("_cos_cached", "_sin_cached", "cos_cached", "sin_cached"):
                if hasattr(mod, attr):
                    setattr(mod, attr, None)
            if hasattr(mod, "max_seq_len_cached"):
                mod.max_seq_len_cached = 0
            if hasattr(mod, "max_position_embeddings"):
                mod.max_position_embeddings = max(int(getattr(mod, "max_position_embeddings", l_target)), l_target)
            if hasattr(mod, "_set_cos_sin_cache"):
                try:
                    mod._set_cos_sin_cache(seq_len=l_target, device=new_freq.device, dtype=torch.float16)
                except Exception:
                    pass

            # Attach mscale hook if needed and not already handled internally
            if abs(mscale - 1.0) > 1e-6 and not getattr(mod, "_csi_mscale_hooked", False):
                if hasattr(mod, "attention_scaling"):
                    mod.attention_scaling = float(mscale)
                else:
                    def _mscale_hook(_module: Any, _inp: Any, output: Any, scale_val: float = float(mscale)) -> Any:
                        if isinstance(output, tuple) and len(output) == 2 and torch.is_tensor(output[0]):
                            return (output[0] * scale_val, output[1] * scale_val)
                        if torch.is_tensor(output):
                            return output * scale_val
                        return output

                    mod.register_forward_hook(_mscale_hook)
                mod._csi_mscale_hooked = True

            patched_count += 1
    return patched_count


def _gpu_encode_worker(args: dict[str, Any]) -> np.ndarray:
    """Single-GPU worker process for 4 x RTX 6000 data-parallel encoding (FP16 + SDPA + FP32 pooling)."""
    gpu_id = args["gpu_id"]
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    texts: list[str] = args["texts"]
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)

    model_path: str = args["model_path"]
    l_train: int = args["l_train"]
    l_target: int = args["l_target"]
    rope_method: str = args["rope_method"]
    rho: float = args["rho"]
    pooling: str = args["pooling"]
    prefix: str = args["prefix"]
    batch_size: int = args["batch_size"]

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
    # Unlock 4k sliding window on Mistral-based embedders (e.g., e5-mistral-7b-instruct)
    if hasattr(cfg, "sliding_window"):
        cfg.sliding_window = None
    if hasattr(cfg, "max_position_embeddings"):
        cfg.max_position_embeddings = max(int(cfg.max_position_embeddings), l_target + 64)

    load_kwargs: dict[str, Any] = {"config": cfg, "trust_remote_code": True, "torch_dtype": dtype}
    try:
        model = AutoModel.from_pretrained(model_path, attn_implementation="sdpa", **load_kwargs)
    except Exception:
        model = AutoModel.from_pretrained(model_path, **load_kwargs)

    model.to(device)
    model.eval()
    patch_hf_model_rope_inplace(model, method=rope_method, l_train=l_train, l_target=l_target, rho=rho)

    # Sort by character length for minimal padding overhead, then restore original order
    prefixed = [prefix + t for t in texts]
    order = np.argsort([len(t) for t in prefixed])
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(len(order))

    out_vecs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            batch_idx = order[start : start + batch_size]
            batch_txt = [prefixed[i] for i in batch_idx]
            enc = tokenizer(
                batch_txt,
                padding=True,
                truncation=True,
                max_length=l_target,
                return_tensors="pt",
            ).to(device)

            outputs = model(**enc)
            # Upcast to FP32 immediately before pooling to prevent Turing FP16 sum overflow on 8k/16k tokens!
            hidden = outputs.last_hidden_state.to(torch.float32)
            mask = enc["attention_mask"]

            if pooling == "last_token":
                left_padding = (mask[:, -1].sum() == mask.shape[0])
                if left_padding:
                    pooled = hidden[:, -1]
                else:
                    seq_lens = mask.sum(dim=1) - 1
                    pooled = hidden[torch.arange(hidden.shape[0], device=device), seq_lens]
            elif pooling == "cls":
                pooled = hidden[:, 0]
            else:
                mask_f = mask.unsqueeze(-1).to(torch.float32)
                pooled = (hidden * mask_f).sum(dim=1) / torch.clamp(mask_f.sum(dim=1), min=1e-9)

            pooled = torch.nn.functional.normalize(pooled, p=2, dim=-1)
            out_vecs.append(pooled.cpu().numpy().astype(np.float32))

    stacked = np.vstack(out_vecs)
    return stacked[inv_order]


class MultiGPUEmbedder:
    """
    Unified Multi-GPU (4 x RTX 6000) / Smoke-Mock Embedding, Late-Chunking, and Cross-Encoder Manager.
    """

    def __init__(
        self,
        model_path: str,
        l_train: int = 512,
        l_target: int = 8192,
        rope_method: str = "csi",
        rho: float = 0.35,
        pooling: str = "mean",
        query_prefix: str = "",
        doc_prefix: str = "",
        batch_size: int = 8,
        num_gpus: int = 4,
        smoke_mock: bool = False,
    ) -> None:
        self.model_path = model_path
        self.l_train = l_train
        self.l_target = l_target
        self.rope_method = rope_method
        self.rho = rho
        self.pooling = pooling
        self.query_prefix = query_prefix
        self.doc_prefix = doc_prefix
        self.batch_size = batch_size
        self.num_gpus = max(1, num_gpus)
        self.smoke_mock = smoke_mock

    def encode_texts(self, texts: list[str], is_query: bool = False, cache_path: Path | None = None) -> np.ndarray:
        if cache_path is not None and cache_path.exists():
            arr = np.load(cache_path)
            if arr.shape[0] == len(texts):
                return arr

        if not texts:
            return np.zeros((0, 384), dtype=np.float32)

        if self.smoke_mock:
            vecs = _deterministic_mock_embed(texts, dim=384)
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_path, vecs)
            return vecs

        import multiprocessing as mp
        import torch

        avail_gpus = min(self.num_gpus, torch.cuda.device_count()) if torch.cuda.is_available() else 1
        prefix = self.query_prefix if is_query else self.doc_prefix

        if avail_gpus <= 1 or len(texts) < 64:
            vecs = _gpu_encode_worker(
                {
                    "gpu_id": 0,
                    "texts": texts,
                    "model_path": self.model_path,
                    "l_train": self.l_train,
                    "l_target": self.l_target,
                    "rope_method": self.rope_method,
                    "rho": self.rho,
                    "pooling": self.pooling,
                    "prefix": prefix,
                    "batch_size": self.batch_size,
                }
            )
        else:
            shards = np.array_split(np.arange(len(texts)), avail_gpus)
            worker_args = [
                {
                    "gpu_id": gid,
                    "texts": [texts[i] for i in shard],
                    "model_path": self.model_path,
                    "l_train": self.l_train,
                    "l_target": self.l_target,
                    "rope_method": self.rope_method,
                    "rho": self.rho,
                    "pooling": self.pooling,
                    "prefix": prefix,
                    "batch_size": self.batch_size,
                }
                for gid, shard in enumerate(shards)
                if len(shard) > 0
            ]
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=len(worker_args)) as pool:
                shard_outs = pool.map(_gpu_encode_worker, worker_args)
            vecs = np.vstack(shard_outs)

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, vecs)
        return vecs

    def encode_late_chunking(
        self,
        units_by_report: dict[str, list[dict[str, Any]]],
        unit_id_order: list[str],
        cache_path: Path | None = None,
    ) -> np.ndarray:
        """
        Genuine Late Chunking + CSI-8k baseline (Günther et al., 2025; Table 4-7):
        Encodes contiguous report spans up to l_target tokens in one forward pass, then mean-pools
        each atomic unit's exact token interval in FP32 before L2 normalization.
        """
        if cache_path is not None and cache_path.exists():
            arr = np.load(cache_path)
            if arr.shape[0] == len(unit_id_order):
                return arr

        if self.smoke_mock:
            uid_to_ctx_text: dict[str, str] = {}
            for _, ulist in units_by_report.items():
                for idx, u in enumerate(ulist):
                    prev_t = ulist[idx - 1]["text"][:80] if idx > 0 else ""
                    next_t = ulist[idx + 1]["text"][:80] if idx + 1 < len(ulist) else ""
                    uid_to_ctx_text[u["unit_id"]] = f"{u['text']} {prev_t} {next_t}"
            vecs = _deterministic_mock_embed([uid_to_ctx_text[uid] for uid in unit_id_order], dim=384)
            if cache_path is not None:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(cache_path, vecs)
            return vecs

        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        tokenizer = AutoTokenizer.from_pretrained(self.model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        cfg = AutoConfig.from_pretrained(self.model_path, trust_remote_code=True)
        if hasattr(cfg, "sliding_window"):
            cfg.sliding_window = None
        if hasattr(cfg, "max_position_embeddings"):
            cfg.max_position_embeddings = max(int(cfg.max_position_embeddings), self.l_target + 64)
        try:
            model = AutoModel.from_pretrained(
                self.model_path, config=cfg, trust_remote_code=True, torch_dtype=dtype, attn_implementation="sdpa"
            )
        except Exception:
            model = AutoModel.from_pretrained(self.model_path, config=cfg, trust_remote_code=True, torch_dtype=dtype)
        model.to(device)
        model.eval()
        patch_hf_model_rope_inplace(
            model, method=self.rope_method, l_train=self.l_train, l_target=self.l_target, rho=self.rho
        )

        uid_to_vec: dict[str, np.ndarray] = {}
        max_body_toks = self.l_target - 16
        with torch.inference_mode():
            for _, ulist in units_by_report.items():
                # Pack contiguous units into <= max_body_toks windows
                cur_uids: list[str] = []
                cur_tok_lists: list[list[int]] = []
                cur_len = 0

                def _flush_window(w_uids: list[str], w_toks: list[list[int]]) -> None:
                    flat_ids: list[int] = []
                    spans: list[tuple[int, int]] = []
                    if tokenizer.bos_token_id is not None:
                        flat_ids.append(tokenizer.bos_token_id)
                    for t_ids in w_toks:
                        s_pos = len(flat_ids)
                        flat_ids.extend(t_ids)
                        e_pos = len(flat_ids)
                        spans.append((s_pos, max(s_pos + 1, e_pos)))
                    inp = torch.tensor([flat_ids[: self.l_target]], dtype=torch.long, device=device)
                    attn = torch.ones_like(inp)
                    hid = model(input_ids=inp, attention_mask=attn).last_hidden_state[0].to(torch.float32)
                    seq_cap = hid.shape[0]
                    for u_id, (sp_s, sp_e) in zip(w_uids, spans):
                        s_c = min(sp_s, seq_cap - 1)
                        e_c = min(max(s_c + 1, sp_e), seq_cap)
                        v = hid[s_c:e_c].mean(dim=0)
                        v = torch.nn.functional.normalize(v, p=2, dim=0)
                        uid_to_vec[u_id] = v.cpu().numpy().astype(np.float32)

                for u in ulist:
                    t_ids = tokenizer.encode(u["text"], add_special_tokens=False)[: max_body_toks]
                    if not t_ids:
                        t_ids = [tokenizer.unk_token_id or 1]
                    if cur_uids and cur_len + len(t_ids) > max_body_toks:
                        _flush_window(cur_uids, cur_tok_lists)
                        cur_uids, cur_tok_lists, cur_len = [], [], 0
                    cur_uids.append(u["unit_id"])
                    cur_tok_lists.append(t_ids)
                    cur_len += len(t_ids)
                if cur_uids:
                    _flush_window(cur_uids, cur_tok_lists)

        vecs = np.vstack([uid_to_vec[uid] for uid in unit_id_order])
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, vecs)
        return vecs


class CrossEncoderReranker:
    """BAAI/bge-reranker-v2-m3 FP16 reranker for Chapter 5 Table 5-8 baseline (with smoke-mock mode)."""

    def __init__(self, model_path: str, max_length: int = 1024, batch_size: int = 32, smoke_mock: bool = False) -> None:
        self.model_path = model_path
        self.max_length = max_length
        self.batch_size = batch_size
        self.smoke_mock = smoke_mock
        self._model = None
        self._tok = None

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        if self.smoke_mock:
            q_vecs = _deterministic_mock_embed([p[0] for p in pairs], dim=384)
            d_vecs = _deterministic_mock_embed([p[1] for p in pairs], dim=384)
            return [float(x) for x in np.sum(q_vecs * d_vecs, axis=1)]

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if self._model is None:
            dtype = torch.float16 if device.type == "cuda" else torch.float32
            self._tok = AutoTokenizer.from_pretrained(self.model_path)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.model_path, torch_dtype=dtype).to(device)
            self._model.eval()

        scores: list[float] = []
        with torch.inference_mode():
            for i in range(0, len(pairs), self.batch_size):
                batch = pairs[i : i + self.batch_size]
                enc = self._tok(
                    batch, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
                ).to(device)
                logits = self._model(**enc).logits.view(-1).to(torch.float32)
                scores.extend(logits.cpu().tolist())
        return scores


def exact_ip_search(query_vecs: np.ndarray, index_vecs: np.ndarray, top_k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Exact Inner-Product search (FAISS IndexFlatIP when available, else exact NumPy BLAS matmul).
    """
    n_docs = index_vecs.shape[0]
    k = min(top_k, n_docs)
    if k <= 0:
        return np.zeros((query_vecs.shape[0], 0), dtype=np.float32), np.zeros((query_vecs.shape[0], 0), dtype=np.int64)
    try:
        import faiss  # type: ignore

        index = faiss.IndexFlatIP(index_vecs.shape[1])
        index.add(np.ascontiguousarray(index_vecs, dtype=np.float32))
        scores, indices = index.search(np.ascontiguousarray(query_vecs, dtype=np.float32), k)
        return scores, indices
    except ImportError:
        # Exact chunked matrix multiplication (identical to IndexFlatIP, zero external dependency)
        q_arr = np.ascontiguousarray(query_vecs, dtype=np.float32)
        d_arr = np.ascontiguousarray(index_vecs, dtype=np.float32)
        all_scores = np.zeros((q_arr.shape[0], k), dtype=np.float32)
        all_idx = np.zeros((q_arr.shape[0], k), dtype=np.int64)
        step = 256
        for s in range(0, q_arr.shape[0], step):
            sims = q_arr[s : s + step] @ d_arr.T
            part = np.argpartition(-sims, k - 1, axis=1)[:, :k]
            row_idx = np.arange(sims.shape[0])[:, None]
            sub_s = sims[row_idx, part]
            ord_k = np.argsort(-sub_s, axis=1)
            all_idx[s : s + step] = part[row_idx, ord_k]
            all_scores[s : s + step] = sub_s[row_idx, ord_k]
        return all_scores, all_idx
