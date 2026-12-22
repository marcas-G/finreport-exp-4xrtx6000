"""
Automated Open-Source Model Downloader with Mainland China Multi-Mirror Failover
(ModelScope -> hf-mirror.com -> huggingface.co).

Downloads all 5 frozen checkpoints specified in configs/exp_config.json:
1. dwzhu/e5rope-base                  (0.11B, Ch.3/4/5 English base & CSI-8k embedder)
2. intfloat/e5-mistral-7b-instruct    (7.1B,  Ch.3/4/5 Chinese CSI-8k embedder)
3. BAAI/bge-m3                        (0.57B, Ch.4 Table 4-13 native 8k retrained reference)
4. BAAI/bge-reranker-v2-m3            (0.57B, Ch.5 Table 5-8 Cross-Encoder reranker)
5. Qwen/Qwen2.5-14B-Instruct          (14.7B, Ch.5 SetR selector & Table 5-13 frozen QA reader)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def _has_weights(folder: Path) -> bool:
    if not folder.exists() or not (folder / "config.json").exists():
        return False
    return any(folder.glob("*.safetensors")) or any(folder.glob("*.bin"))


def download_single_model(key: str, hf_id: str, ms_id: str | None, cache_root: Path) -> str:
    target_dir = cache_root / key
    if _has_weights(target_dir):
        print(f"[OK] {key} ({hf_id}) already cached at {target_dir}")
        return str(target_dir.resolve())

    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Try ModelScope first if modelscope_id is available (fast domestic CDN)
    if ms_id:
        try:
            from modelscope.hub.snapshot_download import snapshot_download as ms_download  # type: ignore

            print(f"[1/3 ModelScope] Downloading {ms_id} -> {target_dir} ...")
            dl_path = Path(ms_download(model_id=ms_id, local_dir=str(target_dir)))
            if _has_weights(dl_path):
                print(f"[SUCCESS] Downloaded {key} via ModelScope: {dl_path}")
                return str(dl_path.resolve())
        except Exception as exc:
            print(f"[WARN] ModelScope download failed for {ms_id}: {exc}. Trying HF-Mirror...")

    # 2. Try HuggingFace Mirror (hf-mirror.com) then official HuggingFace
    for idx, endpoint in enumerate(["https://hf-mirror.com", "https://huggingface.co"], start=2):
        try:
            os.environ["HF_ENDPOINT"] = endpoint
            from huggingface_hub import snapshot_download as hf_download

            print(f"[{idx}/3 {endpoint}] Downloading {hf_id} -> {target_dir} ...")
            dl_path = Path(
                hf_download(
                    repo_id=hf_id,
                    local_dir=str(target_dir),
                    local_dir_use_symlinks=False,
                    resume_download=True,
                    ignore_patterns=["*.msgpack", "*.h5", "*.ot", "flax_model*"],
                )
            )
            if _has_weights(dl_path):
                print(f"[SUCCESS] Downloaded {key} via {endpoint}: {dl_path}")
                return str(dl_path.resolve())
        except Exception as exc:
            print(f"[WARN] Download via {endpoint} failed for {hf_id}: {exc}")

    raise RuntimeError(f"Failed to download model {key} ({hf_id}) from all mirrors!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download all 5 open-source checkpoints for Ch.4 & Ch.5 experiments.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent.parent / "configs" / "exp_config.json")
    parser.add_argument("--cache-dir", type=Path, default=Path(__file__).resolve().parent.parent / "models_cache")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of model keys to download")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    resolved_path = args.config.parent / "resolved_models.json"
    resolved: dict[str, str] = (
        json.loads(resolved_path.read_text(encoding="utf-8")) if resolved_path.exists() else {}
    )

    for key, m_info in cfg["models"].items():
        if args.only and key not in args.only:
            continue
        local_dir = download_single_model(
            key=key,
            hf_id=m_info["hf_id"],
            ms_id=m_info.get("modelscope_id"),
            cache_root=args.cache_dir,
        )
        resolved[key] = local_dir
        resolved_path.write_text(json.dumps(resolved, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nAll requested models verified! Local path manifest written to: {resolved_path}")


if __name__ == "__main__":
    try:
        main()
    except Exception as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        sys.exit(1)
