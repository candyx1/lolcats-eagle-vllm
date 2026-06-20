# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Materialize a minimal lolcats_eagle checkpoint directory for vLLM.

This helper is intended for smoke-testing the vLLM EAGLE integration before the
training/export pipeline writes the final checkpoint format itself.

It creates:
- config.json with `model_type = "lolcats_eagle"`
- optional copied/symlinked drafter weight files
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from transformers import AutoConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-model",
        required=True,
        help="Base verifier model config source, e.g. mistralai/Mistral-7B-v0.1",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Target directory that will be used as --eagle-dir.",
    )
    parser.add_argument(
        "--weights-src",
        default=None,
        help="Optional drafter weight file or directory to stage into output-dir.",
    )
    parser.add_argument(
        "--weights-mode",
        default="copy",
        choices=["copy", "symlink", "skip"],
        help="How to stage weights when --weights-src is provided.",
    )
    parser.add_argument(
        "--method",
        default="eagle",
        choices=["eagle"],
        help="Minimal scaffold currently only supports EAGLE-1/2 style checkpoints.",
    )
    parser.add_argument(
        "--attention-type",
        default="lolcats_llama_window_sw",
    )
    parser.add_argument("--state-chunk-len", type=int, default=512)
    parser.add_argument(
        "--use-prefusion-norm",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--use-final-norm",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
    )
    return parser.parse_args()


def map_architecture_name(arch: str) -> str:
    if arch.startswith("Lolcats"):
        return arch
    if arch == "Qwen2ForCausalLM":
        return "LolcatsEagleQwen2ForCausalLM"
    if arch == "MistralForCausalLM":
        return "LolcatsEagleMistralForCausalLM"
    return f"LolcatsEagle{arch}"


def build_config_dict(args: argparse.Namespace) -> dict:
    base_config = AutoConfig.from_pretrained(
        args.base_model,
        trust_remote_code=args.trust_remote_code,
    )
    if not getattr(base_config, "architectures", None):
        raise ValueError(
            "Base model config must define `architectures` so vLLM can map the "
            "lolcats_eagle wrapper to a concrete model class."
        )

    return {
        "model_type": "lolcats_eagle",
        "architectures": [
            map_architecture_name(arch) for arch in base_config.architectures
        ],
        "method": args.method,
        "attention_type": args.attention_type,
        "state_chunk_len": args.state_chunk_len,
        "use_prefusion_norm": args.use_prefusion_norm,
        "use_final_norm": args.use_final_norm,
        "model": base_config.to_dict(),
    }


def iter_weight_files(weights_src: Path) -> list[Path]:
    if weights_src.is_file():
        return [weights_src]

    patterns = (
        "*.safetensors",
        "*.safetensors.index.json",
        "pytorch_model*.bin",
        "pytorch_model*.bin.index.json",
        "*.pt",
    )
    files: list[Path] = []
    for pattern in patterns:
        files.extend(sorted(weights_src.glob(pattern)))
    unique_files = []
    seen: set[Path] = set()
    for path in files:
        if path not in seen and path.is_file():
            unique_files.append(path)
            seen.add(path)
    return unique_files


def stage_weight_file(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        raise ValueError(f"Unsupported weights mode: {mode}")


def maybe_stage_weights(args: argparse.Namespace, output_dir: Path) -> list[Path]:
    if args.weights_src is None or args.weights_mode == "skip":
        return []

    weights_src = Path(args.weights_src)
    if not weights_src.exists():
        raise FileNotFoundError(f"Weights source does not exist: {weights_src}")

    weight_files = iter_weight_files(weights_src)
    if not weight_files:
        raise FileNotFoundError(
            f"No supported weight files found under: {weights_src}"
        )

    staged_files: list[Path] = []
    for src in weight_files:
        dst = output_dir / src.name
        stage_weight_file(src, dst, args.weights_mode)
        staged_files.append(dst)
    return staged_files


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    config = build_config_dict(args)
    config_path = output_dir / "config.json"
    with config_path.open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)
        f.write("\n")

    staged_files = maybe_stage_weights(args, output_dir)

    print(f"Wrote {config_path}")
    if staged_files:
        print("Staged weight files:")
        for path in staged_files:
            print(f"  {path}")
    else:
        print("No weight files staged.")


if __name__ == "__main__":
    main()
