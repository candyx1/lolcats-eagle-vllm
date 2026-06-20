# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Export target hidden states for training a lolcats-style EAGLE drafter.

Input can come from either:
- a local JSONL file
- a Hugging Face dataset

For JSONL, each line should contain one of:
- {"text": "..."}
- {"prompt": "..."}
- any field specified via --text-field

The exported training samples are sharded `.pt` files containing:
- input_ids: verifier tokens shifted by one step, matching vLLM EAGLE's
  `set_inputs_first_pass()` behavior
- next_token_ids: teacher labels shifted by two steps relative to the
  stored hidden states
- hidden_states: selected verifier hidden states at timestep `t`
- attention_mask
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from datasets import load_dataset
except ImportError:
    load_dataset = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True to Hugging Face config/tokenizer/model loading.",
    )
    parser.add_argument("--input-jsonl", default=None)
    parser.add_argument("--hf-name", default=None)
    parser.add_argument("--hf-subset", default=None)
    parser.add_argument("--hf-split", default="train")
    parser.add_argument("--max-texts", type=int, default=None)
    parser.add_argument("--text-field", default=None)
    parser.add_argument(
        "--hf-text-format",
        default="auto",
        choices=["auto", "text", "alpaca"],
    )
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument(
        "--num-shards",
        type=int,
        default=1,
        help="Split the input dataset into this many deterministic shards.",
    )
    parser.add_argument(
        "--shard-index",
        type=int,
        default=0,
        help="0-based shard index to export. Must satisfy 0 <= shard-index < num-shards.",
    )
    parser.add_argument("--dtype", default="auto", choices=["auto", "float16", "bfloat16", "float32"])
    parser.add_argument(
        "--layer-ids",
        default="-1",
        help="Comma-separated hidden-state layer ids. Use -1 for the final hidden state.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if bool(args.input_jsonl) == bool(args.hf_name):
        raise ValueError("Specify exactly one of --input-jsonl or --hf-name.")
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1.")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must satisfy 0 <= shard-index < num-shards.")
    return args


def resolve_dtype(name: str) -> torch.dtype | None:
    if name == "auto":
        return None
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float32


def read_texts(path: Path, text_field: str | None, max_texts: int | None = None) -> list[str]:
    texts: list[str] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            record = json.loads(line)
            if text_field is not None:
                text = record[text_field]
            else:
                text = record.get("text") or record.get("prompt")
            if not isinstance(text, str) or not text:
                raise ValueError(f"Missing text at line {line_no}")
            texts.append(text)
            if max_texts is not None and len(texts) >= max_texts:
                break
    return texts


def format_hf_record(
    record: dict,
    text_field: str | None,
    text_format: str,
) -> str:
    if text_field is not None:
        text = record[text_field]
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Field {text_field!r} is empty or not a string.")
        return text.strip()

    if text_format in ("auto", "text"):
        text = record.get("text") or record.get("prompt")
        if isinstance(text, str) and text.strip():
            return text.strip()
        if text_format == "text":
            raise ValueError("HF record does not contain a usable text/prompt field.")

    if text_format in ("auto", "alpaca"):
        instruction = record.get("instruction", "")
        input_text = record.get("input", "")
        output_text = record.get("output", "")
        if isinstance(instruction, str) and isinstance(input_text, str) and isinstance(output_text, str):
            prompt = (
                "Below is an instruction that describes a task. "
                "Write a response that appropriately completes the request.\n\n"
                f"### Instruction:\n{instruction.strip()}\n\n"
            )
            if input_text.strip():
                prompt += f"### Input:\n{input_text.strip()}\n\n"
            prompt += f"### Response:\n{output_text.strip()}"
            if instruction.strip() or output_text.strip():
                return prompt.strip()
        if text_format == "alpaca":
            raise ValueError("HF record does not match the alpaca instruction/input/output schema.")

    raise ValueError("Could not infer a text field from the HF record. Set --text-field or --hf-text-format.")


def read_hf_texts(
    hf_name: str,
    hf_subset: str | None,
    hf_split: str,
    text_field: str | None,
    text_format: str,
    max_texts: int | None,
) -> list[str]:
    if load_dataset is None:
        raise ImportError(
            "datasets is not installed. Install it with `pip install datasets` to use --hf-name."
        )

    dataset = load_dataset(hf_name, hf_subset, split=hf_split)
    texts: list[str] = []
    for row in dataset:
        text = format_hf_record(row, text_field=text_field, text_format=text_format)
        texts.append(text)
        if max_texts is not None and len(texts) >= max_texts:
            break
    return texts


def parse_layer_ids(spec: str) -> list[int]:
    return [int(part.strip()) for part in spec.split(",") if part.strip()]


def flush_shard(output_dir: Path, shard_id: int, samples: list[dict[str, torch.Tensor]]) -> None:
    shard_path = output_dir / f"lolcats_eagle_train_{shard_id:05d}.pt"
    torch.save(samples, shard_path)


def write_export_metadata(
    output_dir: Path,
    *,
    model_name: str,
    base_config,
    layer_ids: list[int],
    max_length: int,
    dtype: str,
    num_shards: int,
    shard_index: int,
) -> None:
    metadata = {
        "model": model_name,
        "model_type": getattr(base_config, "model_type", None),
        "architectures": list(getattr(base_config, "architectures", []) or []),
        "alignment": "eagle_shifted_inputs_v1",
        "layer_ids": layer_ids,
        "max_length": max_length,
        "dtype": dtype,
        "num_shards": num_shards,
        "shard_index": shard_index,
    }
    metadata_path = output_dir / "export_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def slice_texts_for_shard(
    texts: list[str],
    *,
    num_shards: int,
    shard_index: int,
) -> list[str]:
    if num_shards == 1:
        return texts
    return [text for idx, text in enumerate(texts) if idx % num_shards == shard_index]


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    base_config = AutoConfig.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs = {}
    model_dtype = resolve_dtype(args.dtype)
    if model_dtype is not None:
        model_kwargs["dtype"] = model_dtype
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
        **model_kwargs,
    )
    model.to(args.device)
    model.eval()

    layer_ids = parse_layer_ids(args.layer_ids)
    write_export_metadata(
        output_dir,
        model_name=args.model,
        base_config=base_config,
        layer_ids=layer_ids,
        max_length=args.max_length,
        dtype=args.dtype,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    print(
        "Loaded verifier config:",
        {
            "model_type": getattr(base_config, "model_type", None),
            "architectures": getattr(base_config, "architectures", None),
        },
    )
    if args.input_jsonl is not None:
        texts = read_texts(
            Path(args.input_jsonl),
            args.text_field,
            max_texts=args.max_texts,
        )
    else:
        texts = read_hf_texts(
            hf_name=args.hf_name,
            hf_subset=args.hf_subset,
            hf_split=args.hf_split,
            text_field=args.text_field,
            text_format=args.hf_text_format,
            max_texts=args.max_texts,
        )

    texts = slice_texts_for_shard(
        texts,
        num_shards=args.num_shards,
        shard_index=args.shard_index,
    )
    print(
        f"Exporting shard {args.shard_index + 1}/{args.num_shards} "
        f"with {len(texts)} texts to {output_dir}"
    )

    shard_id = 0
    shard_samples: list[dict[str, torch.Tensor]] = []

    for start in range(0, len(texts), args.batch_size):
        batch_texts = texts[start : start + args.batch_size]
        batch = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        batch = {k: v.to(args.device) for k, v in batch.items()}

        with torch.inference_mode():
            outputs = model(
                **batch,
                use_cache=False,
                output_hidden_states=True,
                return_dict=True,
            )

        assert outputs.hidden_states is not None
        selected_layers = [outputs.hidden_states[layer_id] for layer_id in layer_ids]
        merged_hidden_states = torch.cat(selected_layers, dim=-1)

        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        for row_idx in range(input_ids.shape[0]):
            valid_len = int(attention_mask[row_idx].sum().item())
            if valid_len < 3:
                continue

            sample = {
                # Match vLLM EAGLE's first-pass drafting inputs:
                # hidden_state[t] + token[t + 1] -> predict token[t + 2]
                "input_ids": input_ids[row_idx, 1 : valid_len - 1].cpu(),
                "next_token_ids": input_ids[row_idx, 2:valid_len].cpu(),
                "hidden_states": merged_hidden_states[row_idx, : valid_len - 2].cpu(),
                "attention_mask": attention_mask[row_idx, : valid_len - 2].cpu(),
                "layer_ids": torch.tensor(layer_ids, dtype=torch.int32),
            }
            shard_samples.append(sample)

            if len(shard_samples) >= args.shard_size:
                flush_shard(output_dir, shard_id, shard_samples)
                shard_id += 1
                shard_samples = []

    if shard_samples:
        flush_shard(output_dir, shard_id, shard_samples)


if __name__ == "__main__":
    main()
