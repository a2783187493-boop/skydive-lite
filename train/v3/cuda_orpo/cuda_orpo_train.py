#!/usr/bin/env python3
"""CUDA QLoRA ORPO trainer aligned with train_pref_mlx.py (v3 teacher-verified pairs).

Loads Qwen3.5-2B (HF full weights), 4-bit/8-bit PEFT LoRA on last N decoder layers, trains ORPO:
  L = -mean_logp(chosen) + lambda_orpo * -log_sigmoid(logodds(chosen) - logodds(rejected))
  logodds(lp) = lp - log1p(-exp(lp))  [lp = mean per-token completion logprob]
Mean token score (like MLX ORPO), cosine LR with warmup, AdamW wd 0.01, grad clip,
gradient checkpointing, optional daytime duty-cycle sleep to keep average GPU util <80%.

No external service calls; no secrets read/logged.
"""
from __future__ import annotations

import argparse
import collections
import gc
import hashlib
import json
import math
import os
import random
import re
import statistics
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "0")


def parse_json_obj(s):
    if not isinstance(s, str):
        return None
    t = s.strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    try:
        v = json.loads(t)
        return v if isinstance(v, dict) else None
    except Exception:
        m = re.search(r"\{[^{}]*\}", t)
        if m:
            try:
                v = json.loads(m.group(0))
                return v if isinstance(v, dict) else None
            except Exception:
                return None
    return None


def norm_act(d):
    if not isinstance(d, dict):
        return None
    if "action" in d:
        a = str(d.get("action") or "").strip().lower()
        out = {"action": a}
        if a == "click":
            eid = d.get("id")
            if isinstance(eid, list) and eid:
                eid = eid[0]
            try:
                eid = int(str(eid).strip())
            except Exception:
                pass
            out["id"] = eid
        elif a == "type":
            out["text"] = str(d.get("text", ""))
        elif a == "key":
            out["key"] = str(d.get("key", "")).lower()
        return out
    if "id" in d:
        try:
            return {"id": int(d["id"])}
        except Exception:
            return {"id": d["id"]}
    return None


def pair_key(r):
    return hashlib.sha1((str(r.get("schema", "")) + "|" + json.dumps(r["prompt_messages"], ensure_ascii=False, sort_keys=True) + "|" + r["chosen"] + "|" + r["rejected"]).encode()).hexdigest()[:16]


def tok_chat_ids(tokenizer, msgs, add_gen=False):
    try:
        ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=add_gen, return_dict=False)
    except TypeError:
        ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=add_gen)
    if isinstance(ids, dict):
        ids = ids.get("input_ids")
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def tokenize_pair(r, tokenizer, max_seq_length):
    pmsgs = [dict(m) for m in r["prompt_messages"]]
    chosen, rejected = r["chosen"], r["rejected"]
    dropped = 0
    while True:
        p_ids = tok_chat_ids(tokenizer, pmsgs, add_gen=True)
        c_full = tok_chat_ids(tokenizer, pmsgs + [{"role": "assistant", "content": chosen}], add_gen=False)
        r_full = tok_chat_ids(tokenizer, pmsgs + [{"role": "assistant", "content": rejected}], add_gen=False)
        if c_full[:len(p_ids)] != p_ids or r_full[:len(p_ids)] != p_ids:
            return None, "prefix_mismatch"
        c_comp = c_full[len(p_ids):]
        r_comp = r_full[len(p_ids):]
        if not c_comp or not r_comp:
            return None, "empty_completion"
        maxlen = max(len(c_full), len(r_full))
        if maxlen <= max_seq_length:
            return {
                "key": pair_key(r), "id": r.get("id"), "split": r.get("split"),
                "task_group": r.get("task_group"), "task_family": r.get("task_family"),
                "failure_type": r.get("failure_type"), "origin": r.get("origin"),
                "schema": r.get("schema"), "prompt_ids": p_ids, "chosen_ids": c_full,
                "rejected_ids": r_full, "prompt_len": len(p_ids),
                "chosen_ntoks": len(c_comp), "rejected_ntoks": len(r_comp),
                "chosen_len": len(c_full), "rejected_len": len(r_full),
                "dropped_turns": dropped,
            }, None
        if len(pmsgs) > 3:
            del pmsgs[1:3]
            dropped += 1
            continue
        return None, f"over_max_seq({maxlen}>{max_seq_length})"


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def completion_logprob(model, ids, prompt_len, valid_len, pad_id, fixed_len, device):
    if len(ids) < fixed_len:
        seq = list(ids) + [pad_id] * (fixed_len - len(ids))
    else:
        seq = list(ids[:fixed_len])
    inp = torch.tensor([seq], dtype=torch.long, device=device)
    attn = torch.ones_like(inp)
    labels = inp.clone()
    labels[:, :prompt_len] = -100
    labels[:, valid_len:] = -100
    out = model(input_ids=inp, attention_mask=attn, labels=labels, use_cache=False)
    logits = out.logits[:, :-1].float()
    tgt = inp[:, 1:]
    shifted_labels = labels[:, 1:]
    mask = shifted_labels.ne(-100)
    logp = F.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    n = mask.sum().clamp(min=1)
    lp = (logp * mask.float()).sum() / n
    return lp


def log_odds(lp):
    lp = torch.clamp(lp, max=-1e-4)
    return lp - torch.log1p(-torch.exp(lp))


def choose_bucket(lengths, buckets):
    if not buckets:
        return max(lengths)
    for b in buckets:
        if b >= max(lengths):
            return b
    return max(lengths)


def orpo_loss(model, p, token_score, lam, device, pad_id=0, pad_buckets=None):
    fl = choose_bucket([p["chosen_len"], p["rejected_len"]], pad_buckets or [])
    lp_c = completion_logprob(model, p["chosen_ids"], p["prompt_len"], p["chosen_len"], pad_id, fl, device)
    lp_r = completion_logprob(model, p["rejected_ids"], p["prompt_len"], p["rejected_len"], pad_id, fl, device)
    if token_score == "sum":
        # weighted by completion token counts
        lp_c = lp_c * p["chosen_ntoks"]
        lp_r = lp_r * p["rejected_ntoks"]
    nll = -lp_c
    diff = log_odds(lp_c) - log_odds(lp_r)
    or_term = -F.logsigmoid(diff)
    loss = nll + lam * or_term
    return loss, float(diff.detach().item()), float(nll.detach().item()), float(or_term.detach().item())


@torch.no_grad()
def eval_pairs(model, pairs, token_score, lam, device, pad_id=0, pad_buckets=None):
    if not pairs:
        return None
    model.eval()
    tot = 0.0
    margins = []
    correct = 0
    for p in pairs:
        loss, diff, nll, orterm = orpo_loss(model, p, token_score, lam, device, pad_id, pad_buckets)
        tot += float(loss.detach().item())
        margins.append(diff)
        correct += int(diff > 0)
    model.train()
    return {"n": len(pairs), "loss": round(tot / len(pairs), 4), "acc": round(correct / len(pairs), 4),
            "margin_mean": round(sum(margins) / len(margins), 4)}


def build_lora_config(rank, alpha, dropout, layers):
    from peft import LoraConfig
    tm = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "in_proj_a",
          "in_proj_b", "out_proj", "gate_proj", "up_proj", "down_proj"]
    kw = dict(r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none", task_type="CAUSAL_LM",
              target_modules=tm)
    if layers:
        kw["layers_to_transform"] = layers
    return LoraConfig(**kw)


def patch_qwen35_kernels(log=print):
    """Use local FLA Triton kernels instead of slow reference conv/gated-delta-rule on Windows CUDA."""
    try:
        from fla.modules.causal_conv1d import causal_conv1d as _fla_conv
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_chunk, fused_recurrent_gated_delta_rule as _fla_rec
        import transformers.models.qwen3_5.modeling_qwen3_5 as _m

        def _conv_fn(hidden_states, weight, bias=None, activation=None, dilation=1, **kwargs):
            if dilation != 1:
                from torch.nn import functional as _F
                _, hidden_size, seq_len = hidden_states.shape
                padding = (weight.shape[-1] - 1) * dilation
                return _F.conv1d(hidden_states.to(weight.dtype), weight=weight.unsqueeze(1), bias=bias,
                                 padding=padding, groups=hidden_size, dilation=dilation)[:, :, :seq_len].to(hidden_states.dtype)
            x = hidden_states.transpose(1, 2).contiguous()
            y, _ = _fla_conv(x=x, weight=weight, bias=bias, activation=activation)
            return y.transpose(1, 2).contiguous().to(hidden_states.dtype)

        def _chunk_wrap(query, key, value, g, beta, chunk_size=64, initial_state=None,
                        output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
            return _fla_chunk(q=query, k=key, v=value, g=g, beta=beta,
                              initial_state=initial_state, output_final_state=output_final_state,
                              use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                              cu_seqlens=kwargs.get("cu_seqlens"))

        def _rec_wrap(query, key, value, g, beta, initial_state=None, output_final_state=False,
                      use_qk_l2norm_in_kernel=False, **kwargs):
            return _fla_rec(q=query, k=key, v=value, g=g, beta=beta,
                            initial_state=initial_state, output_final_state=output_final_state,
                            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)

        _m.causal_conv1d_fn = _conv_fn
        _m.torch_chunk_gated_delta_rule = _chunk_wrap
        _m.torch_recurrent_gated_delta_rule = _rec_wrap
        log("kernel patch: using local FLA causal_conv1d + chunk/recurrent gated_delta_rule")
        return True
    except Exception as e:
        log(f"kernel patch failed: {type(e).__name__}: {e}")
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--valid-pairs-file", default=None, help="optional separate valid pairs JSONL (default: split=valid in --pairs)")
    ap.add_argument("--init-adapter", default=None, help="PEFT adapter directory to warm-start (is_trainable=True)")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-pairs", type=int, default=0)
    ap.add_argument("--origins", default="", help="comma-separated origin filter (empty=all train)")
    ap.add_argument("--max-seq-length", type=int, default=1024)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lambda-orpo", type=float, default=0.1)
    ap.add_argument("--token-score", choices=["mean", "sum"], default="mean")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--layers", default="20,21,22,23")
    ap.add_argument("--num-quant-bits", type=int, default=4, choices=[0, 4, 8])
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no-grad-checkpoint", action="store_true")
    ap.add_argument("--eval-every", type=int, default=142)
    ap.add_argument("--save-every", type=int, default=142)
    ap.add_argument("--train-probe-size", type=int, default=24)
    ap.add_argument("--early-stop-patience", type=int, default=3)
    ap.add_argument("--early-stop-min-pairs", type=int, default=284)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--duty-sleep-ratio", type=float, default=0.0, help="sleep ratio of group compute time after each optimizer update to keep average GPU util <80%")
    ap.add_argument("--pad-buckets", default="512,768,1024", help="fixed padded sequence lengths for Triton kernel cache reuse; empty=pad to max length of pair")
    ap.add_argument("--log-every", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "run.log", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    t_start = time.time()
    from transformers import AutoTokenizer, AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, BitsAndBytesConfig
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    except Exception as e:
        log(f"AutoTokenizer fallback processor: {type(e).__name__}: {e}")
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
        tokenizer = getattr(proc, "tokenizer", proc)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    log(f"tokenizer loaded pad={tokenizer.pad_token_id} eos={tokenizer.eos_token_id}")
    patch_qwen35_kernels(log)

    quant_kwargs = {}
    if args.num_quant_bits in (4, 8):
        quant_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=(args.num_quant_bits == 4),
            load_in_8bit=(args.num_quant_bits == 8),
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_threshold=6.0,
        )
    model_kwargs = dict(trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="auto", attn_implementation="eager", **quant_kwargs)
    t_load = time.time()
    last_err = None
    model = None
    for cls in (AutoModelForImageTextToText, AutoModelForCausalLM):
        try:
            model = cls.from_pretrained(args.model, **model_kwargs)
            log(f"loaded with {cls.__name__} in {time.time()-t_load:.1f}s")
            break
        except Exception as e:
            last_err = e
            log(f"load {cls.__name__} failed: {type(e).__name__}: {str(e)[:240]}")
    if model is None:
        raise SystemExit(f"all loaders failed: {last_err}")
    # text decoder root for PEFT (Qwen3.5 multimodal wrapper uses model.language_model)
    if args.num_quant_bits in (4, 8):
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=not args.no_grad_checkpoint)
    if not args.no_grad_checkpoint:
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass
    if hasattr(model, "config"):
        model.config.use_cache = False

    layers = [int(x) for x in args.layers.split(",") if x.strip()] if args.layers else []
    pad_buckets = sorted([int(x) for x in str(args.pad_buckets).split(",") if x.strip()]) if args.pad_buckets else []
    log(f"pad_buckets={pad_buckets} (Triton shape cache reuse)")
    lcfg = build_lora_config(args.rank, args.alpha, args.dropout, layers)
    if args.init_adapter:
        from peft import PeftModel
        log(f"warm-start from PEFT adapter {args.init_adapter}")
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        from peft import get_peft_model
        model = get_peft_model(model, lcfg)
    model.train()
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    n_train = sum(p.numel() for _, p in trainable)
    n_all = sum(p.numel() for p in model.parameters())
    log(f"trainable params {n_train}/{n_all} ({100.0*n_train/n_all:.3f}%) tensors={len(trainable)}")
    log("trainable sample: " + ", ".join(n for n, _ in trainable[:8]))

    # data
    rows_all = load_jsonl(args.pairs)
    train_rows = [r for r in rows_all if r.get("split") == "train"]
    if args.origins:
        allow = {x.strip() for x in args.origins.split(",") if x.strip()}
        train_rows = [r for r in train_rows if str(r.get("origin")) in allow]
    if args.max_pairs and args.max_pairs > 0:
        train_rows = train_rows[: args.max_pairs]
    if args.valid_pairs_file:
        val_rows = load_jsonl(args.valid_pairs_file)
    else:
        val_rows = [r for r in rows_all if r.get("split") == "valid"]
    train_pairs, skip_tr = [], []
    for r in train_rows:
        p, why = tokenize_pair(r, tokenizer, args.max_seq_length)
        if p is None:
            skip_tr.append({"id": r.get("id"), "reason": why})
        else:
            train_pairs.append(p)
    val_pairs, skip_va = [], []
    for r in val_rows:
        p, why = tokenize_pair(r, tokenizer, args.max_seq_length)
        if p is None:
            skip_va.append({"id": r.get("id"), "reason": why})
        else:
            val_pairs.append(p)
    train_probe = sorted(train_pairs, key=lambda p: p["key"])[: args.train_probe_size] if args.train_probe_size > 0 else []
    log(f"data: train_rows={len(train_rows)} train_pairs={len(train_pairs)} skipped={len(skip_tr)} valid={len(val_pairs)} probe={len(train_probe)}")
    plan = {
        "schema": "skydive.cuda_orpo.v1", "argv": sys.argv, "model": args.model, "pairs": args.pairs,
        "origins": args.origins, "max_pairs": args.max_pairs, "epochs": args.epochs, "max_seq_length": args.max_seq_length,
        "grad_accum": args.grad_accum, "lr": args.lr, "lambda_orpo": args.lambda_orpo, "token_score": args.token_score,
        "rank": args.rank, "alpha": args.alpha, "dropout": args.dropout, "layers": layers,
        "num_quant_bits": args.num_quant_bits, "train_pairs": len(train_pairs), "n_train_rows": len(train_rows),
        "valid_pairs": len(val_pairs), "train_probe": len(train_probe), "skipped_train": skip_tr, "skipped_valid": skip_va,
        "early_stop_patience": args.early_stop_patience, "early_stop_min_pairs": args.early_stop_min_pairs,
        "seed": args.seed, "duty_sleep_ratio": args.duty_sleep_ratio, "pad_buckets": pad_buckets,
    }
    (out_dir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")

    total_steps = int(math.ceil(len(train_pairs) * args.epochs))
    total_updates = max(1, int(math.ceil(total_steps / max(1, args.grad_accum))))
    opt = torch.optim.AdamW([p for _, p in trainable], lr=args.lr, weight_decay=0.01)
    warm = 10
    min_lr_ratio = 0.1

    def lr_lambda(step_idx):
        if step_idx < warm:
            return max(1e-8, (step_idx + 1) / warm)
        prog = min(1.0, max(0.0, (step_idx - warm) / max(1, total_updates - warm)))
        return min_lr_ratio + 0.5 * (1 - min_lr_ratio) * (1 + math.cos(math.pi * prog))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    def save_adapter(path: Path):
        path.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(path), safe_serialization=True)

    t_run = time.time()
    step = 0
    update = 0
    accum = 0
    accum_loss = 0.0
    eval_loss_recent = 0.0
    last_margin = 0.0
    best = None
    best_trained = None
    no_improve = 0
    stop_reason = "epochs_complete"
    hist = []
    peak_mem = 0.0
    step_times = []
    group_compute_s = 0.0

    def run_eval(label):
        nonlocal best, best_trained, no_improve
        ev = eval_pairs(model, val_pairs, args.token_score, args.lambda_orpo, args.device, tokenizer.pad_token_id or 0, pad_buckets)
        probe = eval_pairs(model, train_probe, args.token_score, args.lambda_orpo, args.device, tokenizer.pad_token_id or 0, pad_buckets) if train_probe else None
        rec = {"pair_step": label, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "eval_valid": ev, "train_probe": probe,
               "peak_gpu_gb": round(peak_mem, 3), "elapsed_s": round(time.time() - t_run, 1)}
        hist.append(rec)
        log(f"EVAL pair_step {label}: eval_valid={ev} train_probe={probe} peak_gpu_gb={peak_mem:.2f}")
        ckpt = out_dir / f"ckpt_{label}"
        save_adapter(ckpt)
        rec["ckpt"] = str(ckpt)
        if label == 0:
            best = {"pair_step": 0, "ckpt": str(ckpt), "eval_valid": ev, "train_probe": probe, "key": [(probe or {}).get("acc", 0), (ev or {}).get("acc", 0)]}
            best_trained = None
        else:
            key = [(probe or {}).get("acc", 0), (ev or {}).get("acc", 0)]
            if best_trained is None or key > best_trained["key"]:
                best_trained = {"pair_step": label, "ckpt": str(ckpt), "eval_valid": ev, "train_probe": probe, "key": key}
                best = best_trained
                no_improve = 0
                log(f"new BEST pair_step={label} key={key}")
            else:
                no_improve += 1
                log(f"no improvement at {label} (no_improve={no_improve})")
        (out_dir / "history.json").write_text(json.dumps({"history": hist, "best": best, "best_trained": best_trained, "no_improve": no_improve}, ensure_ascii=False, indent=1), encoding="utf-8")
        return ev, probe

    if torch.cuda.is_available():
        peak_mem = torch.cuda.max_memory_allocated() / 1e9
    log(f"baseline eval...")
    e0 = run_eval(0)
    if (args.early_stop_patience > 0 and args.early_stop_min_pairs > 0 and len(train_pairs) == 0):
        log("no train pairs")
        return 2
    epoch = 0
    order = list(range(len(train_pairs)))
    while step < total_steps and epoch < 100:
        random.Random(args.seed + epoch).shuffle(order)
        for idx in order:
            if step >= total_steps:
                break
            p = train_pairs[idx]
            t_step = time.time()
            loss, diff, nll, orterm = orpo_loss(model, p, args.token_score, args.lambda_orpo, args.device, tokenizer.pad_token_id or 0, pad_buckets)
            (loss / max(1, args.grad_accum)).backward()
            accum += 1
            accum_loss += float(loss.detach().item())
            last_margin = diff
            eval_loss_recent = 0.85 * eval_loss_recent + 0.15 * float(loss.detach().item()) if eval_loss_recent else float(loss.detach().item())
            group_compute_s += (time.time() - t_step)
            step += 1
            if accum >= args.grad_accum:
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum = 0
                update += 1
                if torch.cuda.is_available():
                    peak_mem = max(peak_mem, torch.cuda.max_memory_allocated() / 1e9)
                dt_step = time.time() - t_step
                step_times.append(dt_step)
                if args.duty_sleep_ratio > 0:
                    # sleep proportionally to the whole accumulator group's compute time so average GPU utilization stays below target
                    time.sleep(max(0.0, group_compute_s * args.duty_sleep_ratio))
                group_compute_s = 0.0
            if step % args.log_every == 0:
                log(f"pair_step {step}/{total_steps}: loss {eval_loss_recent:.4f} acc(margin>0) {last_margin:.3f} updates {update} lr {sched.get_last_lr()[0]:.3e} peak {peak_mem:.3f}GB")
            if args.eval_every > 0 and step % args.eval_every == 0 and step < total_steps:
                run_eval(step)
                if (args.early_stop_patience > 0 and best_trained is not None and no_improve >= args.early_stop_patience and step >= args.early_stop_min_pairs):
                    stop_reason = f"early_stop_no_improve_{args.early_stop_patience}"
                    log(f"EARLY STOP at pair_step {step}")
                    break
            if args.save_every > 0 and step % args.save_every == 0:
                save_adapter(out_dir / f"ckpt_running_{step}")
        if stop_reason.startswith("early_stop"):
            break
        epoch += 1
    if accum > 0:
        torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True); update += 1
    if step > 0 and (not hist or hist[-1]["pair_step"] != step):
        run_eval(step)
    # save final and best copies
    save_adapter(out_dir / "final")
    best_ckpt = (best or {}).get("ckpt")
    if best_ckpt:
        import shutil
        dst = out_dir / "best"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(best_ckpt, dst)
    summary = {
        "schema": "skydive.cuda_orpo.result.v1", "stop_reason": stop_reason, "pair_steps": step, "updates": update,
        "epochs_planned": args.epochs, "epochs_done": round(step / max(1, len(train_pairs)), 3),
        "wall_s": round(time.time() - t_start, 1), "train_wall_s": round(time.time() - t_run, 1),
        "peak_gpu_gb": round(peak_mem, 3), "peak_gpu_allocated": round(torch.cuda.max_memory_allocated() / 1e9, 3) if torch.cuda.is_available() else None,
        "peak_gpu_reserved": round(torch.cuda.max_memory_reserved() / 1e9, 3) if torch.cuda.is_available() else None,
        "train_pairs": len(train_pairs), "valid_pairs": len(val_pairs), "probe_pairs": len(train_probe),
        "best": best, "best_trained": best_trained, "history": hist,
        "plan": plan, "args": vars(args),
    }
    (out_dir / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"DONE stop_reason={stop_reason} pair_steps={step} updates={update} wall={summary['wall_s']}s best={best}")
    log_f.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
