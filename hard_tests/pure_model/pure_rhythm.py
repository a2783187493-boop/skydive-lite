#!/usr/bin/env python3
"""pure_rhythm.py — PURE-MODEL reactive tier for the 4-lane rhythm hard test.

Protocol (no pre-plan, no CV, no game state in control, no lead-bias cheating):
  1. Real kiosk: cdp_client.launch_kiosk(own temp profile) at hard_tests/mario_rhythm/rhythm.html.
     Startup reads page layout + static constants (lane centers, hit-line y, countdown) for
     coordinate mapping ONLY; no chart contents are read or used by the runner.
  2. Observe: each step takes the current live screenshot (/frame.jpg via screens.PollJpegSource,
     read-only), downscaled to <= --max-image-dim JPEG.
  3. Decide: one short prompt + the current screenshot -> VLM -> ONE immediate JSON action:
       start | tap lane | hold lane hold_ms | slide lane -> to_lane | wait | done
     The runner never reads a chart sheet, never pre-plans a note schedule, never runs CV note
     detection, and applies zero lead bias / timing calibration. The action is posted as soon as
     the model response arrives (so the action lands at response time + OS latency).
  4. Act: real CGEvent mouse/keys via hard_tests/mario_rhythm/bin/hard_input serve.
  5. Verify: after the loop, independent verifier reads the page ground-truth rhythm state once and
     scores the strict native windows unchanged: Perfect <= 55 ms, Great <= 110 ms, Good <= 170 ms,
     otherwise Miss. No relaxed window is used for pass/fail.

Expected: very low accuracy (VLM round-trip is much slower than the +-170 ms Good window and far
slower than the note approach time); failures are reported honestly.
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


# Geometry-only startup probe (lane centers / hit-line y / countdown); never reads chart seed or notes.
RHYTHM_GEOMETRY_JS = (
    "(() => { const C = window.__rhythmConstants || {}; "
    "return { LANE_CX: Array.from(C.LANE_CX || []), HIT_Y: C.HIT_Y, COUNTDOWN_MS: C.COUNTDOWN_MS }; })()"
)


RHYTHM_SYSTEM_PROMPT = (
    "You are playing a 4-lane rhythm game from ONE live screenshot. React to what is on screen RIGHT NOW. "
    "Reply ONLY one JSON action, no prose.\n"
    "Lanes 0,1,2,3 go left to right; notes fall toward the green hit line.\n"
    "Allowed actions:\n"
    '{"action":"start"}   when the start screen is visible\n'
    '{"action":"tap","lane":0}   click lane 0 at the hit line now\n'
    '{"action":"hold","lane":2,"hold_ms":600}   press lane 2, hold, release after hold_ms (50..3000)\n'
    '{"action":"slide","lane":1,"to_lane":3}   press lane 1 and drag to lane 3 now\n'
    '{"action":"wait"}   nothing to hit at the hit line right now\n'
    '{"action":"done"}   the results/score screen is visible\n'
    "Do not plan a future schedule; choose the single best action for the current frame only."
)


def build_rhythm_user_text(step: int) -> str:
    return f'Step {step}. Choose the single best immediate action for this frame. JSON only.'


class RhythmActionExecutor:
    """Mechanical executor for validated reactive actions (real CGEvent mouse/keys)."""

    def __init__(self, input_sink, constants: dict, *, sleep_fn=time.sleep):
        self.inp = input_sink
        self.sleep_fn = sleep_fn
        lane_cx = list((constants or {}).get('LANE_CX') or [])
        self.hit_y = float((constants or {}).get('HIT_Y', 590.0))
        if len(lane_cx) != 4 or not all(isinstance(v, (int, float)) for v in lane_cx):
            raise ValueError(f'rhythm constants must provide 4 numeric LANE_CX entries, got {lane_cx!r}')
        self.lane_cx = [float(v) for v in lane_cx]
        self.action_counts: dict[str, int] = {}
        self.input_calls = 0
        self.press_log: list[dict] = []
        self.start_actions: list[dict] = []
        self.mouse_down = False
        self.last_xy: tuple[float, float] | None = None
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

    @staticmethod
    def _ok(*rs) -> bool:
        return all((r is None) or (not isinstance(r, dict)) or bool(r.get('ok', True)) for r in rs)

    def _release_mouse(self, x: float, y: float) -> dict | None:
        if not self.mouse_down:
            return None
        try:
            r = self.inp.mouse_up(x, y)
            self.input_calls += 1
            return r
        finally:
            self.mouse_down = False

    def execute(self, action: dict, step_no: int | None = None) -> dict:
        act = action['action']
        self.action_counts[act] = self.action_counts.get(act, 0) + 1
        t0 = time.perf_counter()
        try:
            if act == 'done':
                return {'ok': True, 'kind': 'done', 'act_ms': 0.0, 'post_ms': None, 'input_action': False}
            if act == 'wait':
                ms = float(action.get('ms', 0.0))
                if ms > 0:
                    self.sleep_fn(ms / 1000.0)
                return {'ok': True, 'kind': 'wait', 'ms': ms,
                        'act_ms': round((time.perf_counter() - t0) * 1000.0, 2),
                        'post_ms': None, 'input_action': False}
            if act == 'start':
                r = self.inp.key_tap('enter', 40.0)
                self.input_calls += 1
                post = self._post_ms(r, time.time() * 1000.0)
                info = {'step': step_no, 'start_post_epoch_ms': post,
                        'start_post_epoch_ns': (int(r['t_epoch_ns']) if isinstance(r, dict) and r.get('t_epoch_ns') is not None else None),
                        'source': 'keytap:enter'}
                self.start_actions.append(info)
                return {'ok': self._ok(r), 'kind': 'start', 'act_ms': round((time.perf_counter() - t0) * 1000.0, 2),
                        'post_ms': post, 'start_info': info, 'input_action': True}
            if act == 'tap':
                lane = int(action['lane'])
                x, y = self.lane_cx[lane], self.hit_y
                hold = float(action.get('hold_ms', 12.0))
                r = self.inp.click(x, y, hold_ms=hold)
                self.input_calls += 1
                post = self._post_ms(r, time.time() * 1000.0)
                rec = {'step': step_no, 'action': 'tap', 'type': 'click', 'lane': lane, 'to_lane': None,
                       'post_ms': post, 'hold_ms': hold, 'ok': self._ok(r),
                       'act_ms': round((time.perf_counter() - t0) * 1000.0, 2)}
                self.press_log.append(rec)
                return {'ok': rec['ok'], 'kind': 'tap', 'lane': lane, 'x': x, 'y': y,
                        'act_ms': rec['act_ms'], 'post_ms': post, 'input_action': True}
            if act == 'hold':
                lane = int(action['lane'])
                hold = float(action.get('hold_ms', 500.0))
                x, y = self.lane_cx[lane], self.hit_y
                r_mv = self.inp.mouse_move(x, y)
                self.input_calls += 1
                r_dn = self.inp.mouse_down(x, y)
                self.input_calls += 1
                post = self._post_ms(r_dn, time.time() * 1000.0)
                self.mouse_down = True
                self.last_xy = (x, y)
                r_up = None
                try:
                    self.sleep_fn(hold / 1000.0)
                finally:
                    r_up = self._release_mouse(x, y)
                    self.input_calls += (1 if r_up is not None else 0)
                rec = {'step': step_no, 'action': 'hold', 'type': 'hold', 'lane': lane, 'to_lane': None,
                       'post_ms': post, 'hold_ms': hold, 'ok': self._ok(r_mv, r_dn, r_up),
                       'up_post_ms': self._post_ms(r_up), 'act_ms': round((time.perf_counter() - t0) * 1000.0, 2)}
                self.press_log.append(rec)
                return {'ok': rec['ok'], 'kind': 'hold', 'lane': lane, 'x': x, 'y': y, 'hold_ms': hold,
                        'act_ms': rec['act_ms'], 'post_ms': post, 'up_post_ms': rec['up_post_ms'], 'input_action': True}
            # slide
            lane, to_lane = int(action['lane']), int(action['to_lane'])
            x0, x1, y = self.lane_cx[lane], self.lane_cx[to_lane], self.hit_y
            r_mv = self.inp.mouse_move(x0, y)
            self.input_calls += 1
            r_dn = self.inp.mouse_down(x0, y)
            self.input_calls += 1
            post = self._post_ms(r_dn, time.time() * 1000.0)
            self.mouse_down = True
            self.last_xy = (x0, y)
            r_up = None
            drags = []
            try:
                steps = 4
                for k in range(1, steps + 1):
                    f = k / float(steps)
                    xk = x0 + (x1 - x0) * f
                    drags.append(self.inp.drag_move(xk, y))
                    self.input_calls += 1
                    self.last_xy = (xk, y)
                    if k < steps:
                        self.sleep_fn(0.004)
            finally:
                r_up = self._release_mouse(x1, y)
                self.input_calls += (1 if r_up is not None else 0)
            rec = {'step': step_no, 'action': 'slide', 'type': 'slide', 'lane': lane, 'to_lane': to_lane,
                   'post_ms': post, 'ok': self._ok(r_mv, r_dn, *drags, r_up),
                   'up_post_ms': self._post_ms(r_up), 'act_ms': round((time.perf_counter() - t0) * 1000.0, 2)}
            self.press_log.append(rec)
            return {'ok': rec['ok'], 'kind': 'slide', 'lane': lane, 'to_lane': to_lane,
                    'from_xy': [x0, y], 'to_xy': [x1, y], 'act_ms': rec['act_ms'],
                    'post_ms': post, 'up_post_ms': rec['up_post_ms'], 'input_action': True}
        except Exception as e:  # noqa: BLE001
            if self.mouse_down and self.last_xy is not None:
                try:
                    self._release_mouse(*self.last_xy)
                except Exception:
                    pass
            return {'ok': False, 'error': pc.sanitize_public_text(f'{type(e).__name__}: {e}'),
                    'act_ms': round((time.perf_counter() - t0) * 1000.0, 2), 'input_action': False}

    def release_mouse(self) -> list[dict]:
        """Safety cleanup if a press was left down by an unexpected error (not a model action)."""
        out = []
        if self.mouse_down and self.last_xy is not None:
            x, y = self.last_xy
            try:
                r = self._release_mouse(x, y)
                self.input_calls += 1
                out.append({'xy': [x, y], 'ok': self._ok(r), 'post_ms': self._post_ms(r)})
            except Exception as e:  # noqa: BLE001
                out.append({'xy': [x, y], 'ok': False, 'error': pc.sanitize_public_text(str(e))})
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


def run_episode(args, env: dict) -> dict:
    """Core reactive loop + independent verifier (UI-free; deps injected via env for tests)."""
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
    executor: RhythmActionExecutor = env['executor']
    verifier_fn = env['verifier_fn']
    constants = env.get('constants') or {}
    sleep_fn = env.get('sleep_fn', time.sleep)
    model_info = dict(env.get('model_info') or (vlm.model_info() if hasattr(vlm, 'model_info') else {}))
    model_info.setdefault('backend', backend)
    max_steps = max(1, int(getattr(args, 'max_steps', 40)))
    max_seconds = max(0.01, float(getattr(args, 'max_seconds', 75.0)))
    max_dim = int(getattr(args, 'max_image_dim', pc.DEFAULT_MAX_IMAGE_DIM))
    jpeg_q = int(getattr(args, 'jpeg_quality', pc.DEFAULT_JPEG_QUALITY))
    save_frames = not bool(getattr(args, 'no_save_frames', False))
    api_timeout = float(getattr(args, 'api_timeout', 45.0))
    max_tokens = int(getattr(args, 'max_tokens', 96))
    temperature = float(getattr(args, 'temperature', 0.0))
    post_settle = max(0.0, float(getattr(args, 'post_run_settle', 0.15)))

    steps: list[dict] = []
    model_failure_modes: list[str] = []
    model_calls = 0
    stop_reason: str | None = None
    usages: list[dict] = []
    start_info: dict = {}
    t_loop0 = time.perf_counter()
    t_loop_end = t_loop0
    cleanup: list[dict] = []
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
            user_text = build_rhythm_user_text(step_no)
            remaining = max(0.0, max_seconds - (time.perf_counter() - t_loop0))
            req_timeout = max(1.0, min(api_timeout, remaining + 1.0))
            t_dec0 = time.perf_counter()
            resp = vlm.ask(obs['jpeg'], RHYTHM_SYSTEM_PROMPT, user_text,
                           max_tokens=max_tokens, timeout=req_timeout, temperature=temperature)
            decide_ms = round((time.perf_counter() - t_dec0) * 1000.0, 2)
            model_calls += 1
            if isinstance(resp.get('usage'), dict) and resp['usage']:
                usages.append(resp['usage'])
            step = {
                'step': step_no, 't_start_ms': round((t_step0 - t_loop0) * 1000.0, 2),
                'observe_ms': obs.get('observe_ms'), 'decide_ms': decide_ms, 'act_ms': None,
                'model_latency_ms': resp.get('latency_ms'),
                'image': {k: obs.get(k) for k in ('source', 'width', 'height', 'bytes', 'sha256', 'seq',
                                                  'frame_age_ms', 'content_age_ms', 'waited_new_frame',
                                                  'src_width', 'src_height')},
                'image_ref': frame_ref,
                'prompt': {'system_chars': len(RHYTHM_SYSTEM_PROMPT), 'user_chars': len(user_text)},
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
            action, aerr = pa.validate_rhythm_action(obj)
            if aerr:
                step['error'] = 'invalid_model_action'
                step['validation_error'] = pc.sanitize_public_text(aerr)
                step['step_ms'] = round((time.perf_counter() - t_step0) * 1000.0, 2)
                steps.append(step)
                pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(step))
                model_failure_modes.append('invalid_model_action')
                stop_reason = 'invalid_model_action'
                break
            if action['action'] == 'wait':
                remaining_ms = max(0.0, (max_seconds - (time.perf_counter() - t_loop0)) * 1000.0)
                action = dict(action, ms=min(float(action.get('ms', 0.0)), round(remaining_ms, 2)))
            t_act0 = time.perf_counter()
            act_res = executor.execute(action, step_no=step_no)
            act_ms = round((time.perf_counter() - t_act0) * 1000.0, 2)
            step['action'] = action
            step['act'] = act_res
            step['act_ms'] = act_ms
            step['step_ms'] = round((time.perf_counter() - t_step0) * 1000.0, 2)
            if isinstance(act_res.get('start_info'), dict):
                start_info = dict(act_res['start_info'])
            if action['action'] == 'done':
                step['step_ms'] = round((time.perf_counter() - t_step0) * 1000.0, 2)
                steps.append(step)
                pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(step))
                stop_reason = 'model_done'
                break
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
        cleanup = executor.release_mouse()
        if post_settle > 0:
            sleep_fn(post_settle)

    # ---- independent verifier step (single read, strict native windows) ----
    verifier_error = None
    try:
        verifier = verifier_fn(press_log=executor.press_log, start_info=start_info, constants=constants)
    except Exception as e:  # noqa: BLE001
        verifier_error = pc.sanitize_public_text(f'{type(e).__name__}: {e}')
        verifier = {'ok': False, 'calls': 0, 'error': verifier_error, 'metrics': None,
                    'failure_modes': ['verifier_error']}
    cls = pv.classify_rhythm(verifier, stop_reason=stop_reason,
                             model_failure_modes=model_failure_modes,
                             exception=(verifier_error or loop_exception))
    passed = bool(cls['passed'])
    wall_control_s = round(t_loop_end - t_loop0, 3)
    wall_total_s = round(time.perf_counter() - t_run0, 3)

    obs_ms = [s.get('observe_ms') for s in steps if isinstance(s.get('observe_ms'), (int, float))]
    dec_ms = [s.get('decide_ms') for s in steps if isinstance(s.get('decide_ms'), (int, float))]
    act_ms = [s.get('act_ms') for s in steps if isinstance(s.get('act_ms'), (int, float))]
    step_ms = [s.get('step_ms') for s in steps if isinstance(s.get('step_ms'), (int, float))]
    n_input_actions = sum(1 for s in steps if isinstance(s.get('act'), dict) and s['act'].get('input_action'))

    result = {
        'schema': 'pure-model-frontend-v1',
        'track': 'rhythm',
        'runner': 'pure_rhythm.py',
        'mode': 'reactive_pure_model',
        'created_at': pc.now_iso(),
        'backend': backend,
        'model_info': model_info,
        'out': out_path.name,
        'status': stop_reason or 'unknown',
        'ok': passed,
        'exit_code': 0 if passed else 2,
        'strict_pass': bool(cls['strict_pass']),
        'passed': passed,
        'failure_modes': cls['failure_modes'],
        'warnings': sorted({'kiosk_focus_false'} if (((env.get('setup') or {}).get('focus') or {}).get('focused') is False) else set()),
        'protocol': {
            'observation': 'live visible stream /frame.jpg (existing screens.PollJpegSource, read-only), '
                           'downscaled JPEG <= max_image_dim each step',
            'decision': 'one short prompt + current screenshot -> VLM -> ONE immediate validated JSON action',
            'execution': 'real CGEvent mouse clicks/holds/drags at lane hit-line centers + Enter key for start, '
                         'via hard_tests/mario_rhythm/bin/hard_input serve (inputs.RealInputSink)',
            'verification': 'independent post-run verifier: ONE CDP read of the page ground-truth rhythm state (pure_verifiers.py); strict native '
                            'windows Perfect<=55ms, Great<=110ms, Good<=170ms, otherwise Miss; unchanged',
            'allowed_actions': ['start', 'tap lane', 'hold lane hold_ms', 'slide lane to_lane', 'wait', 'done'],
            'internal_game_state_reads_during_control': 0,
            'chart_sheet_or_schedule_used': False,
            'preplan_schedule_used': False,
            'cv_used_for_decisions': False,
            'procedural_fallback_used': False,
            'lead_bias_ms': 0.0,
            'timing_mode': 'immediate_after_model_response',
            'model_calls_per_step': 1,
            'startup_layout_constants': 'lane centers / hit-line y / countdown read once at setup for coordinate '
                                        'mapping only; no chart contents read',
            'relaxed_tier_used': False,
        },
        'config': {
            'backend': backend, 'max_steps': max_steps, 'max_seconds': max_seconds,
            'max_image_dim': max_dim, 'jpeg_quality': jpeg_q, 'max_tokens': max_tokens,
            'temperature': temperature, 'api_timeout_s': api_timeout,
            'post_run_settle_s': post_settle, 'save_frames': save_frames,
        },
        'geometry': {'lane_cx': executor.lane_cx, 'hit_y': executor.hit_y,
                     'countdown_ms': constants.get('COUNTDOWN_MS')},
        'page': env.get('page_logical'),
        'setup': env.get('setup'),
        'artifacts': {
            'assets_dir': pc.rel_artifact(assets_dir, out_path.parent),
            'steps_jsonl': pc.rel_artifact(steps_jsonl, out_path.parent),
            'frames_dir': pc.rel_artifact(assets_dir / 'steps', out_path.parent),
        },
        'n_steps': len(steps),
        'n_model_calls': model_calls,
        'n_actions': n_input_actions,
        'n_input_actions': n_input_actions,
        'n_input_events': executor.input_calls,
        'action_counts': dict(executor.action_counts),
        'press_log': executor.press_log,
        'start_info': start_info,
        'cleanup_release_actions': cleanup,
        'wall_s': wall_total_s,
        'wall_control_s': wall_control_s,
        'timings': {
            'observe_ms': pc.stat_block(obs_ms),
            'decide_ms': pc.stat_block(dec_ms),
            'act_ms': pc.stat_block(act_ms),
            'step_ms': pc.stat_block(step_ms),
            'model_latency_ms': pc.stat_block([s.get('model_latency_ms') for s in steps]),
            'totals': {
                'observe_ms': round(sum(obs_ms), 2), 'decide_ms': round(sum(dec_ms), 2),
                'act_ms': round(sum(act_ms), 2), 'step_ms': round(sum(step_ms), 2),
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
        description='Pure-model reactive rhythm runner: live screenshot -> VLM immediate action -> real CGEvent -> strict verifier.')
    ap.add_argument('--backend', choices=['deepseek', 'local_qwen4'], default='deepseek')
    ap.add_argument('--max-steps', type=int, default=40)
    ap.add_argument('--max-seconds', type=float, default=75.0)
    ap.add_argument('--out', default=None, help='result JSON path (or directory -> result.json)')
    ap.add_argument('--helpers-dir', default=None)
    ap.add_argument('--html', default=None, help='override rhythm.html path')
    ap.add_argument('--helper', default=None, help='override hard_input binary path')
    ap.add_argument('--stream-host', default='127.0.0.1')
    ap.add_argument('--stream-port', type=int, default=8898)
    ap.add_argument('--stream-wait-ms', type=float, default=70.0)
    ap.add_argument('--frame-lag-ms', type=float, default=None)
    ap.add_argument('--max-image-dim', type=int, default=pc.DEFAULT_MAX_IMAGE_DIM)
    ap.add_argument('--jpeg-quality', type=int, default=pc.DEFAULT_JPEG_QUALITY)
    ap.add_argument('--max-tokens', type=int, default=96)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--api-timeout', type=float, default=45.0)
    ap.add_argument('--api-retries', type=int, default=0)
    ap.add_argument('--post-run-settle', type=float, default=0.15)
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
    return {'helper': {k: info.get(k) for k in ('ok', 'ax_trusted', 'post_event_access', 'pixel_scale')},
            'display': info.get('display'), 'stream': st_public}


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
    out_path, assets_dir = pc.resolve_out(args.out, 'rhythm', backend)
    args.out_path = str(out_path)
    t_start = time.perf_counter()
    sess = None
    obs = None
    inp = None
    cdp = None
    result_written = False
    try:
        hp = pc.helper_paths(args.helpers_dir)
        helper = Path(args.helper).expanduser() if args.helper else hp['hard_input']
        html = Path(args.html).expanduser() if args.html else hp['rhythm_html']
        if not helper.exists():
            raise RuntimeError(f'hard_input helper missing: {helper.name} (pass --helper)')
        if not html.exists():
            raise RuntimeError(f'rhythm.html missing: {html.name} (pass --html)')
        hp = dict(hp, hard_input=helper, rhythm_html=html)
        pre = _preflight(args, hp)
        cc = pc.load_helper_module('cdp_client', args.helpers_dir)
        screens = pc.load_helper_module('screens', args.helpers_dir)
        inputs_mod = pc.load_helper_module('inputs', args.helpers_dir)
        url = cc.file_url(str(html))
        print('[rhythm] launching own kiosk Chrome (temp profile) ...', flush=True)
        sess = cc.launch_kiosk(url)
        cdp = sess.cdp
        focus = pc.ensure_focus(cdp, timeout=args.focus_timeout)
        layout = cdp.evaluate('window.__layout()') or {}
        constants = cdp.evaluate(RHYTHM_GEOMETRY_JS) or {}
        if not isinstance(constants, dict) or len(constants.get('LANE_CX') or []) != 4:
            raise RuntimeError('rhythm page constants missing LANE_CX geometry')
        geom = {'LANE_CX': list(constants['LANE_CX']), 'HIT_Y': constants.get('HIT_Y'),
                'COUNTDOWN_MS': constants.get('COUNTDOWN_MS')}
        display = pre.get('display') or {'x': 0.0, 'y': 0.0, 'w': 2560.0, 'h': 1440.0}
        mapper = screens.CoordMapper(layout, display, mode='real')
        obs = pc.StreamObserver(args.stream_host, args.stream_port, helpers_dir=args.helpers_dir,
                                lag_ms_override=args.frame_lag_ms, wait_ms=args.stream_wait_ms)
        inp = inputs_mod.RealInputSink(mapper, binary=str(helper))
        executor = RhythmActionExecutor(inp, constants)
        vlm = VLMClient(backend, helpers_dir=args.helpers_dir, retries=args.api_retries)
        env = {
            'observer': obs, 'vlm': vlm, 'executor': executor,
            'constants': constants,
            'verifier_fn': lambda **kw: pv.verify_rhythm(cdp, **kw),
            'out_path': out_path, 'assets_dir': assets_dir,
            'model_info': vlm.model_info(),
            'page_logical': pc.logical_page_name(html),
        }
        setup = {'preflight': pre, 'focus': focus, 'geometry': geom,
                 'layout_summary': {k: layout.get(k) for k in ('innerWidth', 'innerHeight', 'screenWidth',
                                                               'screenHeight', 'cssScale', 'offsetX', 'offsetY')},
                 'mapper': mapper.describe(), 'html': pc.logical_page_name(html)}
        env['setup'] = setup
        pc.atomic_write_json(assets_dir / 'setup.json', pc.sanitize_public_obj(setup))
        result = run_episode(args, env)
        result_written = True
        vm = result.get('verifier_metrics') or {}
        print(f"[rhythm] steps={result['n_steps']} model_calls={result['n_model_calls']} "
              f"actions={result['n_actions']} wall={result['wall_s']}s passed={result['passed']} "
              f"counts={vm.get('counts')} failures={result['failure_modes']}", flush=True)
        return int(result['exit_code'])
    except Exception as e:  # noqa: BLE001
        err = pc.sanitize_public_text(f'{type(e).__name__}: {e}')
        print(f'[error] {err}', file=sys.stderr, flush=True)
        if not result_written:
            err_result = {
                'schema': 'pure-model-frontend-v1', 'track': 'rhythm', 'runner': 'pure_rhythm.py',
                'mode': 'reactive_pure_model', 'created_at': pc.now_iso(), 'backend': backend,
                'status': 'error', 'ok': False, 'exit_code': 1, 'passed': False, 'strict_pass': False,
                'failure_modes': ['exception'], 'error': err,
                'wall_s': round(time.perf_counter() - t_start, 3),
                'protocol': {'internal_game_state_reads_during_control': 0, 'chart_sheet_or_schedule_used': False,
                             'preplan_schedule_used': False, 'cv_used_for_decisions': False,
                             'procedural_fallback_used': False, 'lead_bias_ms': 0.0, 'relaxed_tier_used': False},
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