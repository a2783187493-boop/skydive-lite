#!/usr/bin/env python3
"""CUDA greedy exact-match eval aligned with train/v2/v2_common.greedy_exact_eval + train_probe pair acc.

Usage:
  python cuda_eval_exact.py --model D:/skydive_orpo/models/Qwen3.5-2B --adapter base \
    --valid-data .../valid_v2.jsonl --test-data .../test.jsonl --pairs .../preference_pairs_v3.jsonl --out .../eval_base.json
"""
from __future__ import annotations
import argparse, json, math, os, re, statistics, sys, time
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


def build_prompt(tokenizer, prompt_msgs):
    try:
        return tokenizer.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    except Exception:
        return tokenizer.apply_chat_template(prompt_msgs, add_generation_prompt=True, tokenize=False)


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def pair_key(r):
    import hashlib
    return hashlib.sha1((str(r.get("schema", "")) + "|" + json.dumps(r["prompt_messages"], ensure_ascii=False, sort_keys=True) + "|" + r["chosen"] + "|" + r["rejected"]).encode()).hexdigest()[:16]


def tok_chat_ids(tok, msgs, add_gen=False):
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=add_gen, return_dict=False)
    except TypeError:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=add_gen)
    if isinstance(ids, dict):
        ids = ids.get("input_ids")
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def completion_lp(model, ids, prompt_len, device):
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    labels = inp.clone(); labels[:, :prompt_len] = -100
    out = model(input_ids=inp, attention_mask=torch.ones_like(inp), labels=labels, use_cache=False)
    logits = out.logits[:, :-1].float()
    tgt = inp[:, 1:]
    mask = labels[:, 1:].ne(-100)
    logp = F.log_softmax(logits, dim=-1).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    lp = (logp * mask.float()).sum() / mask.sum().clamp(min=1)
    return float(lp.detach().item())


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
    ap.add_argument("--adapter", default="base")
    ap.add_argument("--valid-data", default=None)
    ap.add_argument("--test-data", default=None)
    ap.add_argument("--pairs", default=None)
    ap.add_argument("--max-seq-length", type=int, default=1024)
    ap.add_argument("--probe-size", type=int, default=24)
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-quant-bits", type=int, default=4, choices=[0, 4, 8])
    ap.add_argument("--token-score", choices=["mean", "sum"], default="mean")
    ap.add_argument("--lambda-orpo", type=float, default=0.1)
    args = ap.parse_args()
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForImageTextToText, BitsAndBytesConfig
    try:
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    except Exception:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
        tok = getattr(proc, "tokenizer", proc)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    patch_qwen35_kernels(print)
    qk = {}
    if args.num_quant_bits in (4, 8):
        qk["quantization_config"] = BitsAndBytesConfig(load_in_4bit=args.num_quant_bits == 4, load_in_8bit=args.num_quant_bits == 8,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = None; err = None
    for cls in (AutoModelForImageTextToText, AutoModelForCausalLM):
        try:
            model = cls.from_pretrained(args.model, trust_remote_code=True, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="auto", attn_implementation="eager", **qk)
            break
        except Exception as e:
            err = e
    if model is None:
        raise SystemExit(str(err))
    adapter = None if str(args.adapter).lower() in ("base", "none", "") else str(args.adapter)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    out = {"schema": "skydive.cuda_eval_exact.v1", "model": args.model, "adapter": adapter, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}

    def eval_jsonl(path, name):
        if not path or not Path(path).exists():
            return None
        rows = load_jsonl(path)
        if args.limit and args.limit > 0:
            rows = rows[: args.limit]
        res = []
        lat = []
        for i, row in enumerate(rows):
            msgs = row["messages"]
            gold_raw = msgs[-1]["content"]
            prompt = build_prompt(tok, msgs[:-1])
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            t0 = time.perf_counter()
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
            dt = round((time.perf_counter() - t0) * 1000.0, 1)
            lat.append(dt)
            new_tokens = gen[0][enc["input_ids"].shape[1]:]
            pred_raw = tok.decode(new_tokens, skip_special_tokens=True)
            pred = parse_json_obj(pred_raw)
            gold = parse_json_obj(gold_raw)
            exact = norm_act(pred) is not None and norm_act(pred) == norm_act(gold)
            res.append({"i": i, "gold": gold_raw, "pred_raw": pred_raw.strip()[:200], "pred": pred,
                        "parse_ok": pred is not None, "exact": bool(exact), "latency_ms": dt,
                        "n_msgs": len(msgs)})
        n = len(res); ex = sum(int(r["exact"]) for r in res)
        lat_s = sorted(lat)
        return {"schema": "skydive.cuda_eval_exact.set.v1", "name": name, "data": str(path), "n": n,
                "exact": ex, "exact_pct": round(100.0 * ex / n, 1) if n else 0.0,
                "parse_ok": sum(int(r["parse_ok"]) for r in res),
                "latency_ms": {"p50": lat_s[len(lat_s)//2] if lat_s else None,
                               "p95": lat_s[min(len(lat_s)-1, int(len(lat_s)*0.95))] if lat_s else None,
                               "mean": round(statistics.mean(lat), 1) if lat else None},
                "wrong_examples": [r for r in res if not r["exact"]][:10], "results": res}

    if args.valid_data:
        out["valid_legacy"] = eval_jsonl(args.valid_data, "valid_legacy")
    if args.test_data:
        out["test_legacy"] = eval_jsonl(args.test_data, "test_legacy")

    def probe_eval():
        if not args.pairs or not Path(args.pairs).exists():
            return None
        rows = [r for r in load_jsonl(args.pairs) if r.get("split") == "train"]
        pairs = []
        for r in rows:
            pmsgs = [dict(m) for m in r["prompt_messages"]]
            for drop in range(4):
                p_ids = tok_chat_ids(tok, pmsgs, True)
                c_full = tok_chat_ids(tok, pmsgs + [{"role": "assistant", "content": r["chosen"]}], False)
                r_full = tok_chat_ids(tok, pmsgs + [{"role": "assistant", "content": r["rejected"]}], False)
                if c_full[:len(p_ids)] == p_ids and r_full[:len(p_ids)] == p_ids and max(len(c_full), len(r_full)) <= args.max_seq_length:
                    pairs.append({"key": pair_key(r), "prompt_len": len(p_ids), "chosen_ids": c_full, "rejected_ids": r_full,
                                  "chosen_ntoks": len(c_full) - len(p_ids), "rejected_ntoks": len(r_full) - len(p_ids)})
                    break
                if len(pmsgs) > 3:
                    del pmsgs[1:3]
                else:
                    break
        pairs = sorted(pairs, key=lambda z: z["key"])[: args.probe_size]
        if not pairs:
            return None
        corr = 0; margins = []; losses = []
        with torch.no_grad():
            for p in pairs:
                lp_c = completion_lp(model, p["chosen_ids"], p["prompt_len"], model.device)
                lp_r = completion_lp(model, p["rejected_ids"], p["prompt_len"], model.device)
                if args.token_score == "sum":
                    lp_c *= p["chosen_ntoks"]; lp_r *= p["rejected_ntoks"]
                lc = min(lp_c, -1e-4); lr = min(lp_r, -1e-4)
                lo_c = lc - math.log1p(-math.exp(lc)); lo_r = lr - math.log1p(-math.exp(lr))
                diff = lo_c - lo_r
                margins.append(diff); corr += int(diff > 0)
                loss = -lp_c + args.lambda_orpo * (-F.logsigmoid(torch.tensor(diff)).item())
                losses.append(loss)
        return {"n": len(pairs), "acc": round(corr / len(pairs), 4), "correct": corr,
                "loss": round(sum(losses) / len(losses), 4), "margin_mean": round(sum(margins) / len(margins), 4)}

    out["train_probe"] = probe_eval()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    slim = {k: ({"n": v["n"], "exact": v["exact"], "exact_pct": v["exact_pct"], "parse_ok": v["parse_ok"], "latency_ms": v["latency_ms"]} if isinstance(v, dict) and "exact" in v else v) for k, v in out.items() if k not in ("wrong_examples",)}
    # avoid huge results in stdout
    print("WROTE", args.out)
    print(json.dumps({k: ({"n": v["n"], "exact": v["exact"], "exact_pct": v["exact_pct"], "parse_ok": v["parse_ok"]} if isinstance(v, dict) and "exact" in v else v) for k, v in out.items() if k in ("model", "adapter", "valid_legacy", "test_legacy", "train_probe")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
