#!/usr/bin/env python3
"""pure_mario.py — PURE-MODEL per-step Mario frontend runner (no CV / no game state in control).

Protocol:
  1. Real kiosk: cdp_client.launch_kiosk(own temp profile) at hard_tests/mario_rhythm/mario_ch1.html.
  2. Observe: each step grabs the current visible screen from the live stream /frame.jpg
     (existing screens.PollJpegSource, read-only), downscaled to <= --max-image-dim (default 640)
     JPEG; optional OCR of that exact image.
  3. Decide: one short prompt + screenshot -> VLM (DeepSeek V4.1 Flash via deepseek_client.py or
     local_qwen4 via the local Splash helper) -> ONE JSON action from the allowed real input set:
       key_down (optional hold_ms) | key_up | key_tap (hold_ms) | wait (ms)
     No CV, no game state, no plan/schedule, no fallback.
  4. Act: real CGEvent keys through hard_tests/mario_rhythm/bin/hard_input serve (inputs.RealInputSink).
  5. Verify: AFTER control ends and held keys are released, independent verifier reads
     the page's ground-truth state hook exactly once via CDP (see pure_verifiers.py).

Expected: very low / zero completion - VLM round-trip (~1-3 s per decision for DeepSeek, longer
locally) is far slower than the platformer's ~16 ms control cadence. Failures are reported honestly.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

try:
    from . import pure_common as pc
    from . import pure_actions as pa
    from . import pure_verifiers as pv
    from .vlm_backend import VLMClient, normalize_backend
except Exception:  # script import
    import pure_common as pc
    import pure_actions as pa
    import pure_verifiers as pv
    from vlm_backend import VLMClient, normalize_backend


MARIO_SYSTEM_PROMPT = (
    "You are playing a 2D platformer by looking at the current screenshot only. "
    "Reply ONLY one JSON action, no prose.\n"
    "Allowed actions:\n"
    '{"action":"key_down","key":"right"}   hold the key until you send key_up '
    '(optional "hold_ms": 20..1500 releases it automatically after that many ms)\n'
    '{"action":"key_up","key":"right"}\n'
    '{"action":"key_tap","key":"space","hold_ms":430}   press, hold hold_ms (20..1200), release\n'
    '{"action":"wait","ms":100}   do nothing for 0..2000 ms\n'
    "Allowed keys: left, right, up, space, enter, r. Space/up jump (longer hold = higher jump); "
    "right moves right; r retries from the last checkpoint. "
    "If the title/mission screen is visible, tap enter to start. Reach the flag at the end of the level."
)


def build_mario_user_text(step: int, held_keys, ocr_text: str | None = None) -> str:
    held = ', '.join(sorted(held_keys)) if held_keys else 'none'
    txt = f'Step {step}. Held keys: {held}.'
    if ocr_text:
        txt += f' Visible text OCR: {str(ocr_text)[:800]}'
    return txt + ' Choose the single next action JSON.'


class MarioActionExecutor:
    """Mechanical executor for validated Mario actions (real CGEvent keys via inputs sink)."""

    def __init__(self, input_sink, *, sleep_fn=time.sleep):
        self.inp = input_sink
        self.sleep_fn = sleep_fn
        self.held: set[str] = set()
        self.action_counts: dict[str, int] = {}
        self.input_counts: dict[str, int] = {}
        self.input_calls = 0
        self.cleanup_actions: list[dict] = []

    @staticmethod
    def _post_ms(r, fallback_ms=None) -> float | None:
        if isinstance(r, dict):
            if r.get('t_epoch_ns') is not None:
                try:
                    return round(float(r['t_epoch_ns']) / 1e6, 3)
                except Exception:
                    pass
            if r.get('t_epoch_ms') is not None:
                try:
                    return round(float(r['t_epoch_ms']), 3)
                except Exception:
                    pass
        return round(float(fallback_ms), 3) if fallback_ms is not None else None

    def _result(self, r, t0: float | None = None, **extra) -> dict:
        out = {'ok': bool((r or {}).get('ok', True)) if isinstance(r, dict) else True,
               'act_ms': (round((time.perf_counter() - t0) * 1000.0, 2) if t0 is not None else None),
               'post_ms': self._post_ms(r, time.time() * 1000.0)}
        out.update(extra)
        return out

    def execute(self, action: dict) -> dict:
        act = action['action']
        self.action_counts[act] = self.action_counts.get(act, 0) + 1
        t0 = time.perf_counter()
        try:
            if act == 'wait':
                ms = float(action.get('ms', 0))
                if ms > 0:
                    self.sleep_fn(ms / 1000.0)
                return {'ok': True, 'kind': 'wait', 'ms': ms,
                        'act_ms': round((time.perf_counter() - t0) * 1000.0, 2),
                        'post_ms': None, 'input_action': False}
            if act == 'key_down':
                key = action['key']
                r = self.inp.key_down(key)
                post = self._post_ms(r, time.time() * 1000.0)
                self.input_calls += 1
                self.input_counts[f'key_down:{key}'] = self.input_counts.get(f'key_down:{key}', 0) + 1
                self.held.add(key)
                if 'hold_ms' in action:
                    hold = float(action['hold_ms'])
                    if hold > 0:
                        self.sleep_fn(hold / 1000.0)
                    r2 = self.inp.key_up(key)
                    self.input_calls += 1
                    self.input_counts[f'key_up:{key}'] = self.input_counts.get(f'key_up:{key}', 0) + 1
                    self.held.discard(key)
                    return {'ok': bool(self._result(r).get('ok') and self._result(r2).get('ok')),
                            'kind': 'key_down_hold', 'key': key, 'hold_ms': hold,
                            'act_ms': round((time.perf_counter() - t0) * 1000.0, 2),
                            'post_ms': post, 'up_post_ms': self._post_ms(r2, time.time() * 1000.0),
                            'input_action': True}
                return {'ok': bool(self._result(r).get('ok')), 'kind': 'key_down', 'key': key,
                        'act_ms': round((time.perf_counter() - t0) * 1000.0, 2),
                        'post_ms': post, 'held': sorted(self.held), 'input_action': True}
            if act == 'key_up':
                key = action['key']
                r = self.inp.key_up(key)
                self.input_calls += 1
                self.input_counts[f'key_up:{key}'] = self.input_counts.get(f'key_up:{key}', 0) + 1
                self.held.discard(key)
                return {'ok': bool(self._result(r).get('ok')), 'kind': 'key_up', 'key': key,
                        'act_ms': round((time.perf_counter() - t0) * 1000.0, 2),
                        'post_ms': self._post_ms(r, time.time() * 1000.0),
                        'held': sorted(self.held), 'input_action': True}
            if act == 'key_tap':
                key = action['key']
                hold = float(action.get('hold_ms', 40.0))
                r = self.inp.key_tap(key, hold)
                self.input_calls += 1
                self.input_counts[f'key_tap:{key}'] = self.input_counts.get(f'key_tap:{key}', 0) + 1
                return {'ok': bool(self._result(r).get('ok')), 'kind': 'key_tap', 'key': key,
                        'hold_ms': hold, 'act_ms': round((time.perf_counter() - t0) * 1000.0, 2),
                        'post_ms': self._post_ms(r, time.time() * 1000.0), 'input_action': True}
            return {'ok': False, 'error': f'unsupported action {act!r}',
                    'act_ms': round((time.perf_counter() - t0) * 1000.0, 2), 'input_action': False}
        except Exception as e:  # noqa: BLE001
            return {'ok': False, 'error': pc.sanitize_public_text(f'{type(e).__name__}: {e}'),
                    'act_ms': round((time.perf_counter() - t0) * 1000.0, 2), 'input_action': False}

    def release_all(self) -> list[dict]:
        """Emergency cleanup: release any still-held keys (not a model action)."""
        out = []
        for key in sorted(self.held):
            t0 = time.perf_counter()
            try:
                r = self.inp.key_up(key)
                out.append({'key': key, 'ok': bool(self._result(r).get('ok')),
                            'post_ms': self._post_ms(r, time.time() * 1000.0),
                            'act_ms': round((time.perf_counter() - t0) * 1000.0, 2)})
                self.input_calls += 1
            except Exception as e:  # noqa: BLE001
                out.append({'key': key, 'ok': False, 'error': pc.sanitize_public_text(str(e))})
        self.held.clear()
        self.cleanup_actions.extend(out)
        return out


def _agg_usage(usages: list[dict]) -> dict:
    keys = ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_tokens', 'image_tokens', 'reasoning_tokens')
    out = {}
    for k in keys:
        vals = [u.get(k) for u in usages if isinstance(u, dict) and isinstance(u.get(k), (int, float))]
        if vals:
            out[k] = int(sum(vals))
    return out


def _artifact_refs(out_path: Path, assets_dir: Path) -> dict:
    return {
        'assets_dir': pc.rel_artifact(assets_dir, out_path.parent),
        'steps_jsonl': pc.rel_artifact(assets_dir / 'steps.jsonl', out_path.parent),
        'frames_dir': pc.rel_artifact(assets_dir / 'steps', out_path.parent),
    }


def run_episode(args, env: dict) -> dict:
    """Core per-step loop + independent verifier (UI-free; deps injected via env for tests)."""
    t_run0 = time.perf_counter()
    backend = normalize_backend(getattr(args, 'backend', env.get('backend', 'deepseek')))
    out_path = Path(env.get('out_path') or getattr(args, 'out_path'))
    assets_dir = Path(env.get('assets_dir') or (out_path.parent / (out_path.stem + '_assets')))
    (assets_dir / 'steps').mkdir(parents=True, exist_ok=True)
    steps_jsonl = assets_dir / 'steps.jsonl'
    try:
        steps_jsonl.unlink()
    except Exception:
        pass

    observer = env['observer']
    vlm = env['vlm']
    executor: MarioActionExecutor = env['executor']
    verifier_fn = env['verifier_fn']
    sleep_fn = env.get('sleep_fn', time.sleep)
    model_info = dict(env.get('model_info') or (vlm.model_info() if hasattr(vlm, 'model_info') else {}))
    model_info.setdefault('backend', backend)
    ocr_bin = env.get('ocr_bin', getattr(args, 'ocr_bin', None))
    max_steps = max(1, int(getattr(args, 'max_steps', 25)))
    max_seconds = max(0.01, float(getattr(args, 'max_seconds', 45.0)))
    max_dim = int(getattr(args, 'max_image_dim', pc.DEFAULT_MAX_IMAGE_DIM))
    jpeg_q = int(getattr(args, 'jpeg_quality', pc.DEFAULT_JPEG_QUALITY))
    use_ocr = bool(getattr(args, 'ocr', False))
    save_frames = not bool(getattr(args, 'no_save_frames', False))
    api_timeout = float(getattr(args, 'api_timeout', 45.0))
    max_tokens = int(getattr(args, 'max_tokens', 96))
    temperature = float(getattr(args, 'temperature', 0.0))
    post_settle = max(0.0, float(getattr(args, 'post_run_settle', 0.25)))
    loop_wait_ms = float(getattr(args, 'stream_wait_ms', 70.0))

    steps: list[dict] = []
    model_failure_modes: list[str] = []
    warnings: list[str] = []
    model_calls = 0
    stop_reason: str | None = None
    usages: list[dict] = []
    t_loop0 = time.perf_counter()
    t_loop_end = t_loop0
    loop_exception: str | None = None

    try:
        for step_no in range(1, max_steps + 1):
            elapsed = time.perf_counter() - t_loop0
            if elapsed >= max_seconds:
                stop_reason = 'max_seconds'
                break
            t_step0 = time.perf_counter()
            obs = observer.capture(max_dim=max_dim, quality=jpeg_q)
            if not obs.get('ok'):
                rec = {'step': step_no, 'error': 'observe_failed', 'observe_error': obs.get('error'),
                       'observe_ms': obs.get('observe_ms'), 'step_ms': round((time.perf_counter() - t_step0) * 1000.0, 2)}
                steps.append(rec)
                pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(rec))
                model_failure_modes.append('observe_failed')
                stop_reason = 'observe_failed'
                break
            frame_ref = None
            if save_frames:
                fp = assets_dir / 'steps' / f'step_{step_no:04d}.jpg'
                fp.write_bytes(obs['jpeg'])
                frame_ref = pc.rel_artifact(fp, out_path.parent)
            ocr_res = None
            ocr_ms = 0.0
            if use_ocr:
                ocr_res = pc.run_ocr(obs['jpeg'], ocr_bin)
                ocr_ms = float(ocr_res.get('wall_ms') or 0.0)
                if not ocr_res.get('ok'):
                    w = f"ocr_failed:{ocr_res.get('error')}"
                    if w not in warnings:
                        warnings.append(w)
            user_text = build_mario_user_text(step_no, executor.held, (ocr_res or {}).get('text'))
            remaining = max(0.0, max_seconds - (time.perf_counter() - t_loop0))
            req_timeout = max(1.0, min(api_timeout, remaining + 1.0))
            t_dec0 = time.perf_counter()
            resp = vlm.ask(obs['jpeg'], MARIO_SYSTEM_PROMPT, user_text,
                           max_tokens=max_tokens, timeout=req_timeout, temperature=temperature)
            decide_ms = round((time.perf_counter() - t_dec0) * 1000.0, 2)
            model_calls += 1
            if isinstance(resp.get('usage'), dict) and resp['usage']:
                usages.append(resp['usage'])
            step = {
                'step': step_no, 't_start_ms': round((t_step0 - t_loop0) * 1000.0, 2),
                'observe_ms': obs.get('observe_ms'), 'ocr_ms': round(ocr_ms, 2),
                'decide_ms': decide_ms, 'act_ms': None,
                'model_latency_ms': resp.get('latency_ms'),
                'image': {k: obs.get(k) for k in ('source', 'width', 'height', 'bytes', 'sha256', 'seq',
                                                  'frame_age_ms', 'content_age_ms', 'waited_new_frame',
                                                  'src_width', 'src_height')},
                'image_ref': frame_ref,
                'ocr': ({'ok': ocr_res.get('ok'), 'text': ocr_res.get('text'), 'error': ocr_res.get('error'),
                         'wall_ms': ocr_res.get('wall_ms')} if ocr_res is not None else None),
                'prompt': {'system_chars': len(MARIO_SYSTEM_PROMPT), 'user_chars': len(user_text),
                           'held_keys': sorted(executor.held), 'ocr_included': bool((ocr_res or {}).get('text'))},
                'model': {'ok': bool(resp.get('ok')), 'latency_ms': resp.get('latency_ms'),
                          'http_latency_ms': resp.get('http_latency_ms'), 'ttft_ms': resp.get('ttft_ms'),
                          'model': resp.get('model') or model_info.get('model'),
                          'usage': resp.get('usage') or {}, 'finish_reason': resp.get('finish_reason'),
                          'error': pc.sanitize_public_text(resp.get('error')) if resp.get('error') else None,
                          'raw_excerpt': pc.sanitize_public_text(resp.get('content') or '')[:500]},
                'action': None, 'act': None, 'error': None,
            }
            if not resp.get('ok'):
                step['error'] = 'model_call_failed'
                step['model_error'] = pc.sanitize_public_text(resp.get('error')) if resp.get('error') else 'unknown'
                step['step_ms'] = round((time.perf_counter() - t_step0) * 1000.0, 2)
                steps.append(step)
                pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(step))
                model_failure_modes.append('model_call_failed')
                stop_reason = 'model_call_failed'
                break
            obj, jerr = pc.extract_json_object(resp.get('content') or '')
            if jerr:
                step['error'] = 'invalid_model_action'
                step['parse_error'] = jerr
                step['step_ms'] = round((time.perf_counter() - t_step0) * 1000.0, 2)
                steps.append(step)
                pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(step))
                model_failure_modes.append('invalid_model_action')
                stop_reason = 'invalid_model_action'
                break
            action, aerr = pa.validate_mario_action(obj)
            if aerr:
                step['error'] = 'invalid_model_action'
                step['validation_error'] = pc.sanitize_public_text(aerr)
                step['step_ms'] = round((time.perf_counter() - t_step0) * 1000.0, 2)
                steps.append(step)
                pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(step))
                model_failure_modes.append('invalid_model_action')
                stop_reason = 'invalid_model_action'
                break
            # keep wait within remaining budget
            if action['action'] == 'wait':
                remaining_ms = max(0.0, (max_seconds - (time.perf_counter() - t_loop0)) * 1000.0)
                action = dict(action, ms=min(float(action.get('ms', 0.0)), round(remaining_ms, 2)))
            t_act0 = time.perf_counter()
            act_res = executor.execute(action)
            act_ms = round((time.perf_counter() - t_act0) * 1000.0, 2)
            step['action'] = action
            step['act'] = act_res
            step['act_ms'] = act_ms
            step['step_ms'] = round((time.perf_counter() - t_step0) * 1000.0, 2)
            if not act_res.get('ok'):
                step['error'] = 'action_execution_failed'
                model_failure_modes.append('action_execution_failed')
                stop_reason = 'action_execution_failed'
            steps.append(step)
            pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(step))
            if stop_reason:
                break
        else:
            stop_reason = 'max_steps'
    except Exception as e:  # noqa: BLE001
        loop_exception = pc.sanitize_public_text(f'{type(e).__name__}: {e}')
        model_failure_modes.append('exception')
        stop_reason = 'exception'
    finally:
        t_loop_end = time.perf_counter()
        cleanup = executor.release_all()
        if cleanup:
            try:
                pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj({'cleanup_release_actions': cleanup}))
            except Exception:
                pass
        if post_settle > 0:
            sleep_fn(post_settle)

    # ---- independent verifier step (single read, after control has ended) ----
    verifier_error = None
    try:
        verifier = verifier_fn()
    except Exception as e:  # noqa: BLE001
        verifier_error = pc.sanitize_public_text(f'{type(e).__name__}: {e}')
        verifier = {'ok': False, 'calls': 0, 'error': verifier_error, 'metrics': None}
    cls = pv.classify_mario(verifier, stop_reason=stop_reason,
                            model_failure_modes=model_failure_modes,
                            exception=(verifier_error or loop_exception))
    warnings.extend(cls['warnings'])
    try:
        if ((env.get('setup') or {}).get('focus') or {}).get('focused') is False:
            warnings.append('kiosk_focus_false')
    except Exception:
        pass
    warnings = sorted(set(warnings))
    completed = cls['completed']
    ok = bool(completed)
    wall_control_s = round(t_loop_end - t_loop0, 3)
    wall_total_s = round(time.perf_counter() - t_run0, 3)

    obs_ms = [s.get('observe_ms') for s in steps if isinstance(s.get('observe_ms'), (int, float))]
    dec_ms = [s.get('decide_ms') for s in steps if isinstance(s.get('decide_ms'), (int, float))]
    act_ms = [s.get('act_ms') for s in steps if isinstance(s.get('act_ms'), (int, float))]
    step_ms = [s.get('step_ms') for s in steps if isinstance(s.get('step_ms'), (int, float))]
    ocr_ms = [s.get('ocr_ms') for s in steps if isinstance(s.get('ocr_ms'), (int, float))]
    n_input_actions = sum(1 for s in steps if isinstance(s.get('act'), dict) and s['act'].get('input_action'))

    result = {
        'schema': 'pure-model-frontend-v1',
        'track': 'mario',
        'runner': 'pure_mario.py',
        'created_at': pc.now_iso(),
        'backend': backend,
        'model_info': model_info,
        'out': out_path.name,
        'status': stop_reason or 'unknown',
        'ok': ok,
        'exit_code': 0 if ok else 2,
        'completed': completed,
        'outcome': cls['outcome'],
        'failure_modes': cls['failure_modes'],
        'warnings': warnings,
        'protocol': {
            'observation': 'live visible stream /frame.jpg (existing screens.PollJpegSource, read-only), '
                           'downscaled JPEG <= max_image_dim; optional OCR of the same JPEG',
            'decision': 'one short prompt + screenshot -> VLM -> ONE validated JSON action per step',
            'execution': 'real CGEvent keys via hard_tests/mario_rhythm/bin/hard_input serve (inputs.RealInputSink)',
            'verification': 'independent post-run verifier: ONE CDP read of the page ground-truth state hook after keys released (pure_verifiers.py)',
            'allowed_actions': ['key_down (optional hold_ms)', 'key_up', 'key_tap (hold_ms)', 'wait (ms)'],
            'internal_game_state_reads_during_control': 0,
            'cv_used_for_decisions': False,
            'preplan_schedule_used': False,
            'procedural_fallback_used': False,
            'lead_bias_ms': 0.0,
            'model_calls_per_step': 1,
            'decision_basis': 'current screenshot only (+ own held-key state / optional OCR)',
            'emergency_key_release': 'any keys still held at loop end are released by cleanup (not model actions)',
        },
        'config': {
            'backend': backend, 'max_steps': max_steps, 'max_seconds': max_seconds,
            'max_image_dim': max_dim, 'jpeg_quality': jpeg_q, 'ocr': use_ocr,
            'max_tokens': max_tokens, 'temperature': temperature, 'api_timeout_s': api_timeout,
            'post_run_settle_s': post_settle, 'stream_wait_ms': loop_wait_ms,
            'save_frames': save_frames,
        },
        'page': env.get('page_logical'),
        'setup': env.get('setup'),
        'artifacts': _artifact_refs(out_path, assets_dir),
        'n_steps': len(steps),
        'n_model_calls': model_calls,
        'n_actions': n_input_actions,
        'n_input_actions': n_input_actions,
        'n_input_events': executor.input_calls,
        'action_counts': dict(executor.action_counts),
        'input_counts': dict(executor.input_counts),
        'cleanup_release_actions': cleanup,
        'wall_s': wall_total_s,
        'wall_control_s': wall_control_s,
        'timings': {
            'observe_ms': pc.stat_block(obs_ms),
            'ocr_ms': pc.stat_block(ocr_ms),
            'decide_ms': pc.stat_block(dec_ms),
            'act_ms': pc.stat_block(act_ms),
            'step_ms': pc.stat_block(step_ms),
            'model_latency_ms': pc.stat_block([s.get('model_latency_ms') for s in steps]),
            'totals': {
                'observe_ms': round(sum(obs_ms), 2), 'ocr_ms': round(sum(ocr_ms), 2),
                'decide_ms': round(sum(dec_ms), 2), 'act_ms': round(sum(act_ms), 2),
                'step_ms': round(sum(step_ms), 2),
            },
        },
        'usage': _agg_usage(usages),
        'steps': steps,
        'verifier': verifier,
        'verifier_metrics': cls['verifier_metrics'],
    }
    public = pc.sanitize_public_obj(result)
    pc.atomic_write_json(out_path, public)
    return public


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description='Pure-model per-step Mario runner: live screenshot -> VLM action JSON -> real CGEvent -> independent verifier.')
    ap.add_argument('--backend', choices=['deepseek', 'local_qwen4'], default='deepseek')
    ap.add_argument('--max-steps', type=int, default=25)
    ap.add_argument('--max-seconds', type=float, default=45.0)
    ap.add_argument('--out', default=None, help='result JSON path (or directory -> result.json)')
    ap.add_argument('--helpers-dir', default=None, help='existing hard_tests dir (auto-detected by default)')
    ap.add_argument('--html', default=None, help='override mario_ch1.html path')
    ap.add_argument('--helper', default=None, help='override hard_input binary path')
    ap.add_argument('--stream-host', default='127.0.0.1')
    ap.add_argument('--stream-port', type=int, default=8898)
    ap.add_argument('--stream-wait-ms', type=float, default=70.0)
    ap.add_argument('--frame-lag-ms', type=float, default=None)
    ap.add_argument('--max-image-dim', type=int, default=pc.DEFAULT_MAX_IMAGE_DIM)
    ap.add_argument('--jpeg-quality', type=int, default=pc.DEFAULT_JPEG_QUALITY)
    ap.add_argument('--ocr', action='store_true', help='append OCR text of the exact model screenshot (slow; optional)')
    ap.add_argument('--ocr-bin', default=None)
    ap.add_argument('--max-tokens', type=int, default=96)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--api-timeout', type=float, default=45.0)
    ap.add_argument('--api-retries', type=int, default=0)
    ap.add_argument('--post-run-settle', type=float, default=0.25)
    ap.add_argument('--focus-timeout', type=float, default=2.0)
    ap.add_argument('--no-save-frames', action='store_true')
    return ap


def _preflight(args, hp: dict) -> dict:
    info = json.loads(subprocess.check_output([str(hp['hard_input']), 'info'], timeout=10))
    if not info.get('ok'):
        raise RuntimeError(f'hard_input info not ok: {info}')
    if not info.get('post_event_access', False):
        raise RuntimeError('hard_input has no CGEvent post permission (post_event_access=false)')
    visible = pc.load_helper_module('visible', args.helpers_dir)
    st = visible.stream_status(args.stream_host, args.stream_port)
    st_public = {k: st.get(k) for k in ('ok', 'lag_est_ms', 'status', 'error')}
    if not st.get('ok'):
        raise RuntimeError(f'live stream unhealthy at {args.stream_host}:{args.stream_port}: {st.get("error") or st.get("status")}')
    return {
        'helper': {k: info.get(k) for k in ('ok', 'ax_trusted', 'post_event_access', 'pixel_scale')},
        'display': info.get('display'),
        'stream': st_public,
    }


def main(argv=None) -> int:
    args = build_parser().parse_args(sys.argv[1:] if argv is None else argv)
    if args.max_steps < 1:
        print('[error] --max-steps must be >= 1', file=sys.stderr)
        return 1
    if args.max_seconds <= 0:
        print('[error] --max-seconds must be > 0', file=sys.stderr)
        return 1
    try:
        pc.validate_image_dim(args.max_image_dim)
        backend = normalize_backend(args.backend)
    except Exception as e:  # noqa: BLE001
        print(f'[error] {e}', file=sys.stderr)
        return 1
    out_path, assets_dir = pc.resolve_out(args.out, 'mario', backend)
    args.out_path = str(out_path)
    t_start = time.perf_counter()
    hp = None
    sess = None
    obs = None
    inp = None
    cdp = None
    result_written = False
    try:
        hp = pc.helper_paths(args.helpers_dir)
        helper = Path(args.helper).expanduser() if args.helper else hp['hard_input']
        html = Path(args.html).expanduser() if args.html else hp['mario_html']
        if not helper.exists():
            raise RuntimeError(f'hard_input helper missing: {helper.name} (pass --helper)')
        if not html.exists():
            raise RuntimeError(f'mario_ch1.html missing: {html.name} (pass --html)')
        hp = dict(hp, hard_input=helper, mario_html=html)
        pre = _preflight(args, hp)
        cc = pc.load_helper_module('cdp_client', args.helpers_dir)
        screens = pc.load_helper_module('screens', args.helpers_dir)
        inputs_mod = pc.load_helper_module('inputs', args.helpers_dir)
        url = cc.file_url(str(html))
        print(f'[mario] launching own kiosk Chrome (temp profile) ...', flush=True)
        sess = cc.launch_kiosk(url)
        cdp = sess.cdp
        focus = pc.ensure_focus(cdp, timeout=args.focus_timeout)
        layout = cdp.evaluate('window.__layout()') or {}
        display = pre.get('display') or {'x': 0.0, 'y': 0.0, 'w': 2560.0, 'h': 1440.0}
        mapper = screens.CoordMapper(layout, display, mode='real')
        obs = pc.StreamObserver(args.stream_host, args.stream_port, helpers_dir=args.helpers_dir,
                                lag_ms_override=args.frame_lag_ms, wait_ms=args.stream_wait_ms)
        inp = inputs_mod.RealInputSink(mapper, binary=str(helper))
        executor = MarioActionExecutor(inp)
        vlm = VLMClient(backend, helpers_dir=args.helpers_dir, retries=args.api_retries)
        ocr_bin = Path(args.ocr_bin).expanduser() if args.ocr_bin else hp['ocr_bin']
        env = {
            'observer': obs, 'vlm': vlm, 'executor': executor,
            'verifier_fn': lambda: pv.verify_mario(cdp), 'ocr_bin': ocr_bin,
            'out_path': out_path, 'assets_dir': assets_dir,
            'model_info': vlm.model_info(),
            'page_logical': pc.logical_page_name(html),
        }
        setup = {'preflight': pre, 'focus': focus, 'layout': layout,
                 'mapper': mapper.describe(), 'html': pc.logical_page_name(html)}
        env['setup'] = setup
        pc.atomic_write_json(assets_dir / 'setup.json', pc.sanitize_public_obj(setup))
        result = run_episode(args, env)
        result_written = True
        print(f"[mario] steps={result['n_steps']} model_calls={result['n_model_calls']} "
              f"actions={result['n_input_actions']} wall={result['wall_s']}s "
              f"completed={result['completed']} outcome={result['outcome']} "
              f"failures={result['failure_modes']}", flush=True)
        return int(result['exit_code'])
    except Exception as e:  # noqa: BLE001
        err = pc.sanitize_public_text(f'{type(e).__name__}: {e}')
        print(f'[error] {err}', file=sys.stderr, flush=True)
        if not result_written:
            err_result = {
                'schema': 'pure-model-frontend-v1', 'track': 'mario', 'runner': 'pure_mario.py',
                'created_at': pc.now_iso(), 'backend': backend, 'status': 'error', 'ok': False,
                'exit_code': 1, 'completed': False, 'outcome': 'error', 'failure_modes': ['exception'],
                'error': err, 'wall_s': round(time.perf_counter() - t_start, 3),
                'protocol': {'internal_game_state_reads_during_control': 0, 'cv_used_for_decisions': False,
                             'preplan_schedule_used': False, 'procedural_fallback_used': False, 'lead_bias_ms': 0.0},
                'config': {'backend': backend, 'max_steps': args.max_steps, 'max_seconds': args.max_seconds},
            }
            try:
                pc.atomic_write_json(out_path, pc.sanitize_public_obj(err_result))
            except Exception:
                pass
        return 1
    finally:
        for closer in (inp, obs):
            try:
                if closer is not None:
                    closer.close()
            except Exception:
                pass
        if sess is not None:
            try:
                sess.close()
            except Exception:
                pass


if __name__ == '__main__':
    raise SystemExit(main())