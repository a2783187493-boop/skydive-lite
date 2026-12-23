#!/usr/bin/env python3
"""Convert MLX LoRA adapter (mlx_lm: lora_a [in,r], lora_b [r,out], direct scale) to PEFT format.
PEFT lora_A [r,in], lora_B [out,r] = transposes; PEFT scaling alpha/r must equal MLX scale -> alpha = scale*rank.
"""
import json, sys, argparse
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="MLX adapter dir with adapters.safetensors + adapter_config.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-name", default="Qwen3.5-2B")
    args = ap.parse_args()
    src = Path(args.src); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    from safetensors import safe_open
    from safetensors.numpy import save_file
    cfg = json.loads((src / "adapter_config.json").read_text())
    rank = int(cfg.get("lora_parameters", {}).get("rank", 8))
    scale = float(cfg.get("lora_parameters", {}).get("scale", 16.0))
    dropout = float(cfg.get("lora_parameters", {}).get("dropout", 0.05))
    alpha = int(round(scale * rank))
    tensors = {}
    with safe_open(str(src / "adapters.safetensors"), framework="numpy") as f:
        for k in f.keys():
            if k.endswith(".lora_a"):
                base = k[:-len(".lora_a")]
                a = f.get_tensor(k).astype("float32")  # [in, r]
                suffix = "lora_A.weight"
                t = a.T.copy()
            elif k.endswith(".lora_b"):
                base = k[:-len(".lora_b")]
                b = f.get_tensor(k).astype("float32")  # [r, out]
                suffix = "lora_B.weight"
                t = b.T.copy()
            else:
                raise SystemExit(f"unexpected MLX key {k}")
            if base.startswith("language_model.model."):
                rest = base[len("language_model.model."):]
            elif base.startswith("language_model."):
                rest = base[len("language_model."):]
            elif base.startswith("model."):
                rest = base[len("model."):]
            else:
                rest = base
            pk = f"base_model.model.model.language_model.{rest}.{suffix}"
            tensors[pk] = t
    fixed = tensors
    save_file(fixed, str(out / "adapter_model.safetensors"), metadata={"format": "pt"})
    peft_cfg = {
        "alora_invocation_tokens": None, "alpha_pattern": {}, "arrow_config": None, "astra_config": None,
        "auto_mapping": None, "base_model_name_or_path": args.base_name, "bias": "none",
        "corda_config": None, "ensure_weight_tying": False, "eva_config": None, "exclude_modules": None,
        "fan_in_fan_out": False, "inference_mode": False, "init_lora_weights": True, "kasa_config": None,
        "layer_replication": None, "layers_pattern": None, "layers_to_transform": [20, 21, 22, 23],
        "loftq_config": {}, "lora_alpha": alpha, "lora_bias": False, "lora_dropout": dropout,
        "lora_ga_config": None, "megatron_config": None, "megatron_core": "megatron.core",
        "modules_to_save": None, "monteclora_config": None, "peft_type": "LORA", "peft_version": "0.22.0",
        "qalora_group_size": 16, "r": rank, "rank_pattern": {}, "revision": None,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a",
                           "in_proj_b", "out_proj", "gate_proj", "up_proj", "down_proj"],
        "target_parameters": None, "task_type": "CAUSAL_LM", "trainable_token_indices": None,
        "use_bdlora": None, "use_dora": False, "use_qalora": False, "use_rslora": False, "velora_config": None,
    }
    (out / "adapter_config.json").write_text(json.dumps(peft_cfg, indent=2) + "\n")
    print(f"WROTE {out} tensors={len(fixed)} rank={rank} scale={scale} -> alpha={alpha}")
    print("sample:", list(fixed)[:2], fixed[list(fixed)[0]].shape)

if __name__ == "__main__":
    main()
