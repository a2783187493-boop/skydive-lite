#!/usr/bin/env python3
"""Convert a PEFT LoRA adapter (CUDA ORPO variant) back to MLX mlx_lm adapter format
so it can be served by local_mlx_server.py / eval_blind.py for blind_final.

PEFT lora_A.weight [r,in] -> MLX lora_a [in,r]; PEFT lora_B.weight [out,r] -> MLX lora_b [r,out].
MLX scale = lora_alpha / r (matches PEFT scaling alpha/r).
"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="PEFT adapter dir with adapter_model.safetensors")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-name", default="models/qwen3.5-2b-4bit")
    args = ap.parse_args()
    src = Path(args.src)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    from safetensors import safe_open
    from safetensors.numpy import save_file

    cfg = json.loads((src / "adapter_config.json").read_text())
    rank = int(cfg.get("r", 8))
    alpha = float(cfg.get("lora_alpha", 128))
    scale = alpha / rank
    dropout = float(cfg.get("lora_dropout", 0.05))
    prefix = "base_model.model.model.language_model."
    tensors = {}
    with safe_open(str(src / "adapter_model.safetensors"), framework="numpy") as f:
        for k in f.keys():
            if k.endswith(".lora_A.weight"):
                base = k[: -len(".lora_A.weight")]
                assert base.startswith(prefix), k
                rest = base[len(prefix):]
                t = f.get_tensor(k).astype("float32").T.copy()  # [in, r]
                mk = f"language_model.model.{rest}.lora_a"
            elif k.endswith(".lora_B.weight"):
                base = k[: -len(".lora_B.weight")]
                assert base.startswith(prefix), k
                rest = base[len(prefix):]
                t = f.get_tensor(k).astype("float32").T.copy()  # [r, out]
                mk = f"language_model.model.{rest}.lora_b"
            else:
                raise SystemExit(f"unexpected PEFT key {k}")
            tensors[mk] = t
    save_file(tensors, str(out / "adapters.safetensors"), metadata={"format": "mlx"})
    mlx_cfg = {
        "adapter_path": str(out),
        "fine_tune_type": "lora",
        "num_layers": 4,
        "lora_parameters": {"rank": rank, "dropout": dropout, "scale": scale},
        "model": args.base_name,
    }
    (out / "adapter_config.json").write_text(json.dumps(mlx_cfg, indent=4) + "\n")
    print(f"WROTE {out} tensors={len(tensors)} rank={rank} alpha={alpha} scale={scale}")


if __name__ == "__main__":
    main()
