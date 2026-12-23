#!/usr/bin/env python3
"""pure_drawing.py — PURE-MODEL drawing runner (stepwise per-step OR clearly-labelled one-shot).

Protocol (no procedural planner, no builtin plan, no fallback):
  * Observe: visible kiosk page pixels via CDP screenshot; model input = canvas crop (or full page)
    downscaled to <= --max-image-dim JPEG + visible prompt/requirement text read from the page
    (DOM visible text; OCR/AX equivalent). No app state/export hooks are read during control.
  * Decide (model runtime only):
      --mode stepwise : each step sends fresh screenshot+prompt (unless --no-reobserve) and the
                        model emits ONE next brush action:
                          {"action":"click","color":"...","size":N,"x":x,"y":y}
                          {"action":"stroke","color":"...","size":N,"points":[[x,y],...]}
                          {"action":"done"}
      --mode one-shot : one call emits the full plan {"items":[{"color","size","points"},...]}.
    The model's color/size/points are used verbatim (only finite numeric bounds are clamped to the
    canvas); invalid replies fail honestly and are never replaced by a procedural plan.
  * Execute mechanically with real OS input (hard_input serve): click palette swatch / size button
    (confirmed from visible UI text), then mouse move/down/drag/up over the canvas points mapped
    through layout geometry (existing layout_map.ScreenMapper), then click Finish and confirm the
    visible completion flag/status.
  * Verify independently: after Finish, detach CDP and run existing verify_draw.py as a separate
    process; it attaches to the still-open kiosk, exports PNG/state, and runs eval_draw.py.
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


DRAWING_STEP_SYSTEM_PROMPT = (
    "You paint on a 900x600 canvas (origin top-left, x right, y down) by sending ONE next brush action "
    "per screenshot. The mechanical mouse executor replays your action exactly; you choose all geometry.\n"
    f"Palette names: {pa.DRAWING_COLORS_TEXT}. Brush sizes: {pa.DRAWING_SIZES_TEXT}.\n"
    "Reply ONLY one JSON action, no prose:\n"
    '{"action":"click","color":"<name>","size":<size>,"x":x,"y":y}   one dot / click\n'
    '{"action":"stroke","color":"<name>","size":<size>,"points":[[x,y],[x,y],...]}   one continuous stroke\n'
    '{"action":"done"}\n'
    "Draw big colored fills before details; for a filled shape use one continuous zigzag polyline "
    "(rows ~0.6*size apart) inside that stroke, not many small strokes. Keep points inside 4..896 x 4..596, "
    "<= 160 points per stroke; leave the white canvas as background (do not fill the whole canvas). "
    "Call done only when the required elements are drawn."
)

DRAWING_ONESHOT_SYSTEM_PROMPT = (
    "You paint on a 900x600 canvas (origin top-left, x right, y down). Plan ALL mouse strokes now; "
    "the mechanical executor replays them exactly. You choose all geometry.\n"
    f"Palette names: {pa.DRAWING_COLORS_TEXT}. Brush sizes: {pa.DRAWING_SIZES_TEXT}.\n"
    "Reply ONLY a JSON object, no prose: "
    '{"items":[{"color":"<name>","size":<size>,"points":[[x,y],[x,y],...]}, ...]}\n'
    "Each item is ONE continuous polyline in one color/size; one point = dot. Use a single continuous "
    "zigzag polyline per filled shape (~0.6*size row spacing) instead of many tiny strokes; draw big fills "
    "first then details on top; do not fill the whole white canvas; keep points inside 4..896 x 4..596; "
    "use <= 40 strokes, <= 160 points per stroke and <= 1200 total points, and satisfy every required "
    "element with large, recognizable shapes."
)


def _prompt_lines(prompt_info: dict) -> str:
    pi = prompt_info or {}
    reqs = pi.get('requirements') or []
    lines = [f"Task: {pi.get('title') or pi.get('task_id') or ''}"]
    if pi.get('prompt'):
        lines.append(f"Prompt: {pi['prompt']}")
    if reqs:
        lines.append('Required elements: ' + ', '.join(str(r) for r in reqs))
    return '\n'.join(lines)


def build_drawing_step_user_text(prompt_info: dict, step: int, max_steps: int,
                                 recent: list[str] | None = None) -> str:
    txt = _prompt_lines(prompt_info)
    if recent:
        txt += '\nYour most recent actions: ' + '; '.join(recent[-3:])
    txt += f'\nStep {step}/{max_steps}. Current canvas is attached. Reply with the ONE next JSON action (stroke/click/done).'
    return txt


def build_drawing_oneshot_user_text(prompt_info: dict) -> str:
    return _prompt_lines(prompt_info) + '\nDraw this now as one complete JSON plan {"items":[...]}. JSON only.'


def _parse_int_text(text) -> int | None:
    try:
        t = str(text).strip()
        if not t:
            return None
        return int(t)
    except Exception:
        return None


def _parse_size_label(text, selected=None) -> int | None:
    t = str(text or '')
    for s in sorted(pa.SIZES, reverse=True):
        if f'{s} px' in t:
            return s
    if selected is not None:
        try:
            v = int(selected)
            if v in pa.SIZES:
                return v
        except Exception:
            pass
    return None


def _current_brush(vt: dict) -> tuple[str | None, int | None]:
    b = ((vt or {}).get('brush') or {})
    color = None
    for k in ('selected_color_name', 'cur_color_name', 'selected_color_label'):
        v = b.get(k)
        if not v:
            continue
        low = str(v).strip().lower()
        if low in pa.PALETTE_NAMES:
            color = low
            break
        if str(v) in pa.PALETTE_BY_LABEL:
            color = pa.PALETTE_BY_LABEL[str(v)]
            break
    size = _parse_size_label(b.get('cur_size_label'), b.get('selected_size'))
    return color, size


class BrushExecutor:
    """Mechanical palette + mouse executor for validated drawing actions (real CGInput via sink)."""

    def __init__(self, input_sink, mapper, layout: dict, visible_fn, *,
                 click_hold_ms: float = 15.0, drag_gap_ms: float = 0.0,
                 sleep_fn=time.sleep, space: str = 'screen', verify_visible: bool = True,
                 visible_timeout_s: float = 1.2, finish_timeout_s: float = 2.5,
                 stroke_visible_timeout_s: float = 0.9):
        self.inp = input_sink
        self.mapper = mapper
        self.layout = layout or {}
        self.visible_fn = visible_fn
        self.sleep_fn = sleep_fn
        self.space = space
        self.verify_visible = bool(verify_visible)
        self.click_hold_ms = float(click_hold_ms)
        self.drag_gap_ms = float(drag_gap_ms)
        self.visible_timeout_s = float(visible_timeout_s)
        self.finish_timeout_s = float(finish_timeout_s)
        self.stroke_visible_timeout_s = float(stroke_visible_timeout_s)
        self.selected_color: str | None = None
        self.selected_size: int | None = None
        self.palette_clicks: list[dict] = []
        self.stroke_rows: list[dict] = []
        self.finish_info: dict = {}
        self.input_calls = 0
        self.strokes_sent = 0
        self.points_sent = 0
        self.strokes_accepted_visible: int | None = None
        self.points_accepted_visible: int | None = None
        self.cleanup_actions: list[dict] = []
        self.mouse_down = False
        self.last_xy: tuple[float, float] | None = None
        self._refresh_selected()

    def _refresh_selected(self) -> tuple[str | None, int | None]:
        try:
            vt = self.visible_fn()
            c, s = _current_brush(vt)
        except Exception:
            c, s = None, None
        if c is not None:
            self.selected_color = c
        if s is not None:
            self.selected_size = s
        return self.selected_color, self.selected_size

    def _visible_matches(self, want_color: str | None, want_size: int | None) -> bool:
        vt = self.visible_fn()
        c, s = _current_brush(vt)
        ok_c = (want_color is None) or (c == want_color)
        ok_s = (want_size is None) or (s == want_size)
        return bool(ok_c and ok_s)

    def _click_and_verify(self, kind: str, target, rect: dict) -> None:
        if not rect:
            raise RuntimeError(f'{kind} rect missing in layout for {target!r}')
        ix, iy = self.mapper.rect_to_input(rect, self.space)
        attempts = []
        ok = False
        t_all = time.perf_counter()
        last_vt = None
        for att in range(1, 3):
            t0 = time.perf_counter()
            try:
                self.inp.click(ix, iy, hold_ms=self.click_hold_ms)
                self.input_calls += 1
                call_ok = True
            except Exception as e:  # noqa: BLE001
                call_ok = False
                attempts.append({'attempt': att, 'ok': False, 'error': pc.sanitize_public_text(str(e)),
                                 'act_ms': round((time.perf_counter() - t0) * 1000.0, 2)})
                continue
            call_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if not self.verify_visible:
                ok = call_ok
                attempts.append({'attempt': att, 'ok': ok, 'act_ms': call_ms})
                break
            deadline = time.time() + self.visible_timeout_s
            while True:
                try:
                    last_vt = self.visible_fn()
                    c, s = _current_brush(last_vt)
                except Exception:
                    c, s = None, None
                match = (c == target) if kind == 'color' else (s == target)
                if match:
                    ok = True
                    break
                if time.time() >= deadline:
                    break
                self.sleep_fn(0.008)
            attempts.append({'attempt': att, 'ok': ok, 'act_ms': call_ms, 'visible_color': c, 'visible_size': s})
            if ok:
                if kind == 'color':
                    self.selected_color = target
                else:
                    self.selected_size = target
                if c is not None:
                    self.selected_color = c
                if s is not None:
                    self.selected_size = s
                break
        act_ms = round((time.perf_counter() - t_all) * 1000.0, 2)
        entry = {'type': kind, 'target': target, 'input_xy': [round(ix, 2), round(iy, 2)],
                 'space': self.space, 'attempts': attempts, 'act_ms': act_ms, 'ok': ok}
        self.palette_clicks.append(entry)
        if not ok:
            cb = _current_brush(last_vt or {})
            raise RuntimeError(f'{kind} click for {target!r} did not update visible UI '
                               f'(visible color={cb[0]!r}, size={cb[1]!r})')

    def ensure_brush(self, color: str, size: int) -> None:
        if self.selected_color != color:
            sw = (self.layout.get('colors') or {}).get(color) or {}
            self._click_and_verify('color', color, sw.get('rect'))
        if self.selected_size != size:
            sb = (self.layout.get('sizes') or {}).get(str(size)) or {}
            self._click_and_verify('size', int(size), sb.get('rect'))

    def _read_stats(self) -> tuple[int | None, int | None]:
        try:
            vt = self.visible_fn()
            st = vt.get('status') or {}
            return _parse_int_text(st.get('stat_strokes')), _parse_int_text(st.get('stat_points'))
        except Exception:
            return None, None

    def _release_mouse(self, x: float, y: float) -> None:
        if not self.mouse_down:
            return
        try:
            self.inp.mouse_up(x, y)
            self.input_calls += 1
        finally:
            self.mouse_down = False

    def execute_stroke(self, action: dict, step_no: int | None = None) -> dict:
        """Mechanically select brush and draw one validated click/stroke. Returns execution row."""
        t_row0 = time.perf_counter()
        color = action['color']
        size = int(action['size'])
        pts = action['points']
        prev_strokes, prev_points = self._read_stats() if self.verify_visible else (None, None)
        t_brush0 = time.perf_counter()
        try:
            self.ensure_brush(color, size)
            brush_act_ms = round((time.perf_counter() - t_brush0) * 1000.0, 2)
        except Exception as e:  # noqa: BLE001
            row = {'step': step_no, 'action': action.get('action'), 'color': color, 'size': size,
                   'points': len(pts), 'ok': False, 'error': pc.sanitize_public_text(str(e)),
                   'brush_act_ms': round((time.perf_counter() - t_brush0) * 1000.0, 2),
                   'act_ms': round((time.perf_counter() - t_row0) * 1000.0, 2)}
            self.stroke_rows.append(row)
            return row

        mapped = []
        exec_clamped = 0
        screen_clamped = 0
        for (cx, cy) in pts:
            ix, iy, cclamp, sclamp = self.mapper.canvas_to_input(cx, cy, self.space)
            exec_clamped += 1 if cclamp else 0
            screen_clamped += 1 if sclamp else 0
            mapped.append((float(ix), float(iy)))

        t_s0 = time.perf_counter()
        p0 = mapped[0]
        ok = True
        err = None
        try:
            self.inp.mouse_move(p0[0], p0[1])
            self.input_calls += 1
            self.inp.mouse_down(p0[0], p0[1])
            self.input_calls += 1
            self.mouse_down = True
            self.last_xy = p0
            for k in range(1, len(mapped)):
                pk = mapped[k]
                self.inp.drag_move(pk[0], pk[1])
                self.input_calls += 1
                self.last_xy = pk
                if self.drag_gap_ms > 0:
                    self.sleep_fn(self.drag_gap_ms / 1000.0)
        except Exception as e:  # noqa: BLE001
            ok = False
            err = pc.sanitize_public_text(f'{type(e).__name__}: {e}')
        finally:
            try:
                self._release_mouse(mapped[-1][0], mapped[-1][1])
            except Exception as e:  # noqa: BLE001
                ok = False
                err = err or pc.sanitize_public_text(f'{type(e).__name__}: {e}')
        stroke_act_ms = round((time.perf_counter() - t_s0) * 1000.0, 2)

        d_strokes = d_points = dropped = None
        acc_s = acc_p = None
        if self.verify_visible:
            deadline = time.time() + self.stroke_visible_timeout_s
            expected = None if prev_strokes is None else prev_strokes + 1
            while True:
                acc_s, acc_p = self._read_stats()
                if expected is None or (acc_s is not None and acc_s >= expected) or time.time() >= deadline:
                    break
                self.sleep_fn(0.008)
            if prev_strokes is not None and acc_s is not None:
                d_strokes = acc_s - prev_strokes
            if prev_points is not None and acc_p is not None:
                d_points = acc_p - prev_points
                dropped = len(pts) - d_points
            if acc_s is not None:
                self.strokes_accepted_visible = acc_s
            if acc_p is not None:
                self.points_accepted_visible = acc_p

        row = {
            'step': step_no, 'action': action.get('action'), 'color': color, 'size': size,
            'points': len(pts), 'points_mapped': len(mapped), 'executor_clamped': exec_clamped,
            'screen_clamped': screen_clamped, 'brush_act_ms': brush_act_ms,
            'stroke_act_ms': stroke_act_ms,
            'act_ms': round((time.perf_counter() - t_row0) * 1000.0, 2),
            'accepted_strokes_delta': d_strokes, 'accepted_points_delta': d_points,
            'dropped_points': dropped, 'visible_strokes_after': acc_s, 'visible_points_after': acc_p,
            'ok': bool(ok), 'error': err,
        }
        if ok:
            self.strokes_sent += 1
            self.points_sent += len(pts)
        else:
            row['stroke_failed'] = True
        self.stroke_rows.append(row)
        return row

    def click_finish(self) -> dict:
        fin_rect = self.layout.get('finish')
        if not fin_rect:
            self.finish_info = {'clicked': False, 'completed_visible': False, 'ok': False,
                                'error': 'finish rect missing in layout'}
            return self.finish_info
        fx, fy = self.mapper.rect_to_input(fin_rect, self.space)
        attempts = []
        completed_visible = False
        flag_shown = False
        btn_text = ''
        status_text = ''
        last_vt = None
        t0 = time.perf_counter()
        for att in range(1, 3):
            t_att = time.perf_counter()
            try:
                self.inp.click(fx, fy, hold_ms=self.click_hold_ms)
                self.input_calls += 1
                call_ok = True
            except Exception as e:  # noqa: BLE001
                call_ok = False
                attempts.append({'attempt': att, 'ok': False, 'error': pc.sanitize_public_text(str(e))})
                continue
            act_ms = round((time.perf_counter() - t_att) * 1000.0, 2)
            deadline = time.time() + self.finish_timeout_s
            while True:
                try:
                    last_vt = self.visible_fn()
                    st = last_vt.get('status') or {}
                    flag_shown = bool(st.get('finish_flag_shown'))
                    btn_text = str(st.get('finish_btn_text') or '')
                    status_text = str(st.get('status_hint') or '')
                except Exception:
                    flag_shown, btn_text, status_text = False, '', ''
                completed_visible = bool(flag_shown and ('已完成' in status_text or '已保存' in btn_text))
                if completed_visible or time.time() >= deadline:
                    break
                self.sleep_fn(0.012)
            attempts.append({'attempt': att, 'ok': bool(call_ok and completed_visible), 'act_ms': act_ms,
                             'flag_shown': flag_shown, 'btn_text': btn_text, 'status_text': status_text})
            if completed_visible:
                break
        self.finish_info = {
            'clicked': True, 'click_xy': [round(fx, 2), round(fy, 2)], 'space': self.space,
            'attempts': attempts, 'completed_visible': completed_visible, 'flag_shown': flag_shown,
            'btn_text': btn_text, 'status_text': status_text,
            'act_ms': round((time.perf_counter() - t0) * 1000.0, 2),
            'ok': bool(completed_visible),
        }
        return self.finish_info

    def release_mouse(self) -> None:
        if self.mouse_down and self.last_xy is not None:
            x, y = self.last_xy
            try:
                self._release_mouse(x, y)
                self.cleanup_actions.append({'xy': [x, y], 'ok': True})
            except Exception as e:  # noqa: BLE001
                self.cleanup_actions.append({'xy': [x, y], 'ok': False, 'error': pc.sanitize_public_text(str(e))})

    def summary(self) -> dict:
        return {
            'input_calls': self.input_calls, 'strokes_sent': self.strokes_sent,
            'points_sent': self.points_sent, 'palette_clicks_count': len(self.palette_clicks),
            'strokes_accepted_visible': self.strokes_accepted_visible,
            'points_accepted_visible': self.points_accepted_visible,
            'selected_color': self.selected_color, 'selected_size': self.selected_size,
        }


def _agg_usage(usages: list[dict]) -> dict:
    keys = ('prompt_tokens', 'completion_tokens', 'total_tokens', 'cached_tokens', 'image_tokens', 'reasoning_tokens')
    out = {}
    for k in keys:
        vals = [u.get(k) for u in usages if isinstance(u, dict) and isinstance(u.get(k), (int, float))]
        if vals:
            out[k] = int(sum(vals))
    return out


def _save_obs(obs: dict, assets_dir: Path, out_dir: Path, name: str) -> str | None:
    if not obs.get('ok') or not obs.get('jpeg'):
        return None
    fp = assets_dir / 'steps' / name
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_bytes(obs['jpeg'])
    return pc.rel_artifact(fp, out_dir)


def _obs_summary(obs: dict) -> dict:
    return {k: obs.get(k) for k in ('source', 'width', 'height', 'bytes', 'sha256', 'view',
                                    'crop_px', 'crop_fallback', 'encode_ms', 'shot_ms')}


def run_episode(args, env: dict) -> dict:
    """Core stepwise/one-shot drawing loop + Finish + independent verifier callback."""
    t_run0 = time.perf_counter()
    backend = normalize_backend(getattr(args, 'backend', env.get('backend', 'deepseek')))
    mode = str(getattr(args, 'mode', 'stepwise')).lower()
    if mode not in ('stepwise', 'one-shot'):
        raise ValueError(f"unknown drawing mode {mode!r}; expected stepwise | one-shot")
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
    executor: BrushExecutor = env['executor']
    verifier_fn = env['verifier_fn']
    prompt_info = env.get('prompt_info') or {}
    verify_dir = Path(env['verify_dir']) if env.get('verify_dir') else None
    sleep_fn = env.get('sleep_fn', time.sleep)
    model_info = dict(env.get('model_info') or (vlm.model_info() if hasattr(vlm, 'model_info') else {}))
    model_info.setdefault('backend', backend)

    max_steps = max(1, int(getattr(args, 'max_steps', 10)))
    max_seconds = max(0.01, float(getattr(args, 'max_seconds', 180.0)))
    max_dim = int(getattr(args, 'max_image_dim', pc.DEFAULT_MAX_IMAGE_DIM))
    jpeg_q = int(getattr(args, 'jpeg_quality', 78))
    reobserve = not bool(getattr(args, 'no_reobserve', False))
    save_frames = not bool(getattr(args, 'no_save_frames', False))
    default_timeout = ((180.0 if backend == 'local_qwen4' else 120.0) if mode == 'one-shot'
                       else (90.0 if backend == 'local_qwen4' else 45.0))
    api_timeout = float(getattr(args, 'api_timeout', None) or default_timeout)
    max_tokens_default = 6000 if mode == 'one-shot' else 1200
    max_tokens = int(getattr(args, 'max_tokens', None) or max_tokens_default)
    temperature = float(getattr(args, 'temperature', 0.0))
    max_pts_stroke = int(getattr(args, 'max_points_per_stroke', 160))
    max_plan_strokes = int(getattr(args, 'max_strokes', 40))
    max_plan_points = int(getattr(args, 'max_points', 1200))

    steps: list[dict] = []
    execution_rows: list[dict] = []
    model_failure_modes: list[str] = []
    model_calls = 0
    stop_reason: str | None = None
    usages: list[dict] = []
    model_requested_done = False
    model_plan = None
    recent: list[str] = []
    t_loop0 = time.perf_counter()
    t_loop_end = t_loop0
    loop_exception: str | None = None

    def call_model(obs: dict, sys_prompt: str, user_text: str) -> tuple[dict, float]:
        nonlocal model_calls
        remaining = max(0.0, max_seconds - (time.perf_counter() - t_loop0))
        req_timeout = max(1.0, min(api_timeout, remaining + 2.0))
        t_dec0 = time.perf_counter()
        resp = vlm.ask(obs['jpeg'], sys_prompt, user_text, max_tokens=max_tokens,
                       timeout=req_timeout, temperature=temperature)
        decide_ms = round((time.perf_counter() - t_dec0) * 1000.0, 2)
        model_calls += 1
        if isinstance(resp.get('usage'), dict) and resp['usage']:
            usages.append(resp['usage'])
        return resp, decide_ms

    def model_block(resp: dict) -> dict:
        return {
            'ok': bool(resp.get('ok')), 'latency_ms': resp.get('latency_ms'),
            'http_latency_ms': resp.get('http_latency_ms'), 'ttft_ms': resp.get('ttft_ms'),
            'model': resp.get('model') or model_info.get('model'), 'usage': resp.get('usage') or {},
            'finish_reason': resp.get('finish_reason'),
            'error': pc.sanitize_public_text(resp.get('error')) if resp.get('error') else None,
            'raw_excerpt': pc.sanitize_public_text(resp.get('content') or '')[:600],
        }

    def observe_step(step_no: int, name: str | None = None) -> tuple[dict, str | None]:
        obs = observer.capture(max_dim=max_dim, quality=jpeg_q)
        ref = _save_obs(obs, assets_dir, out_path.parent, name or f'step_{step_no:04d}.jpg') if save_frames else None
        return obs, ref

    try:
        if mode == 'stepwise':
            cached_obs = None
            cached_ref = None
            for step_no in range(1, max_steps + 1):
                if (time.perf_counter() - t_loop0) >= max_seconds:
                    stop_reason = 'max_seconds'
                    break
                t_step0 = time.perf_counter()
                reused = False
                if (not reobserve) and cached_obs is not None:
                    obs, frame_ref, reused = cached_obs, cached_ref, True
                    obs_ms = 0.0
                else:
                    obs, frame_ref = observe_step(step_no)
                    obs_ms = obs.get('observe_ms')
                    if not obs.get('ok'):
                        rec = {'step': step_no, 'error': 'observe_failed', 'observe_error': obs.get('error'),
                               'observe_ms': obs.get('observe_ms'),
                               'step_ms': round((time.perf_counter() - t_step0) * 1000.0, 2)}
                        steps.append(rec)
                        pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(rec))
                        model_failure_modes.append('observe_failed')
                        stop_reason = 'observe_failed'
                        break
                    if not reobserve:
                        cached_obs, cached_ref = obs, frame_ref
                user_text = build_drawing_step_user_text(prompt_info, step_no, max_steps, recent)
                resp, decide_ms = call_model(obs, DRAWING_STEP_SYSTEM_PROMPT, user_text)
                step = {
                    'step': step_no, 't_start_ms': round((t_step0 - t_loop0) * 1000.0, 2),
                    'observe_ms': obs_ms, 'decide_ms': decide_ms, 'act_ms': None,
                    'observe_reused': reused,
                    'image': _obs_summary(obs), 'image_ref': frame_ref,
                    'prompt': {'system_chars': len(DRAWING_STEP_SYSTEM_PROMPT),
                               'user_chars': len(user_text), 'mode': 'stepwise',
                               'recent_actions': list(recent[-3:])},
                    'model': model_block(resp), 'action': None, 'act': None, 'error': None,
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
                action, aerr = pa.validate_drawing_step(obj, max_points_per_stroke=max_pts_stroke)
                if aerr:
                    step['error'] = 'invalid_model_action'
                    step['validation_error'] = pc.sanitize_public_text(aerr)
                    step['step_ms'] = round((time.perf_counter() - t_step0) * 1000.0, 2)
                    steps.append(step)
                    pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(step))
                    model_failure_modes.append('invalid_model_action')
                    stop_reason = 'invalid_model_action'
                    break
                if action['action'] == 'done':
                    step['action'] = action
                    step['act'] = {'ok': True, 'kind': 'done', 'input_action': False, 'act_ms': 0.0}
                    step['act_ms'] = 0.0
                    step['step_ms'] = round((time.perf_counter() - t_step0) * 1000.0, 2)
                    steps.append(step)
                    pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(step))
                    model_requested_done = True
                    stop_reason = 'model_done'
                    break
                t_act0 = time.perf_counter()
                row = executor.execute_stroke(action, step_no=step_no)
                act_ms = round((time.perf_counter() - t_act0) * 1000.0, 2)
                execution_rows.append(row)
                step['action'] = action
                step['act'] = row
                step['act_ms'] = act_ms
                step['step_ms'] = round((time.perf_counter() - t_step0) * 1000.0, 2)
                recent.append(f"step{step_no}:{action['action']} {action['color']} size={action['size']} "
                              f"points={len(action['points'])}")
                if not row.get('ok'):
                    step['error'] = 'action_execution_failed'
                    model_failure_modes.append('action_execution_failed')
                    stop_reason = 'action_execution_failed'
                steps.append(step)
                pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(step))
                if stop_reason:
                    break
            else:
                stop_reason = 'max_steps'
            if stop_reason == 'max_steps':
                model_failure_modes.append('max_steps_without_done')
            elif stop_reason == 'max_seconds':
                model_failure_modes.append('timed_out')
        else:
            # ---------------- one-shot: ONE model call -> complete plan -> mechanical replay ----------------
            t_step0 = time.perf_counter()
            obs, frame_ref = observe_step(1, 'observe_initial.jpg')
            if not obs.get('ok'):
                rec = {'step': 1, 'error': 'observe_failed', 'observe_error': obs.get('error'),
                       'observe_ms': obs.get('observe_ms'),
                       'step_ms': round((time.perf_counter() - t_step0) * 1000.0, 2)}
                steps.append(rec)
                pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(rec))
                model_failure_modes.append('observe_failed')
                stop_reason = 'observe_failed'
            else:
                user_text = build_drawing_oneshot_user_text(prompt_info)
                resp, decide_ms = call_model(obs, DRAWING_ONESHOT_SYSTEM_PROMPT, user_text)
                step = {
                    'step': 1, 'mode': 'one-shot', 't_start_ms': 0.0,
                    'observe_ms': obs.get('observe_ms'), 'decide_ms': decide_ms, 'act_ms': None,
                    'image': _obs_summary(obs), 'image_ref': frame_ref,
                    'prompt': {'system_chars': len(DRAWING_ONESHOT_SYSTEM_PROMPT),
                               'user_chars': len(user_text), 'mode': 'one-shot'},
                    'model': model_block(resp), 'action': None, 'act': None, 'error': None,
                }
                if not resp.get('ok'):
                    step['error'] = 'model_call_failed'
                    step['model_error'] = pc.sanitize_public_text(resp.get('error')) if resp.get('error') else 'unknown'
                    step['step_ms'] = round((time.perf_counter() - t_step0) * 1000.0, 2)
                    steps.append(step)
                    pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(step))
                    model_failure_modes.append('model_call_failed')
                    stop_reason = 'model_call_failed'
                else:
                    obj, jerr = pc.extract_json_object(resp.get('content') or '')
                    plan = None
                    aerr = None
                    if jerr:
                        aerr = jerr
                    else:
                        plan, aerr = pa.validate_drawing_plan(
                            obj, max_strokes=max_plan_strokes, max_points=max_plan_points,
                            max_points_per_stroke=max_pts_stroke)
                    if aerr or plan is None:
                        step['error'] = 'invalid_model_action'
                        step['parse_error' if jerr else 'validation_error'] = pc.sanitize_public_text(aerr or 'invalid plan')
                        step['step_ms'] = round((time.perf_counter() - t_step0) * 1000.0, 2)
                        steps.append(step)
                        pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(step))
                        model_failure_modes.append('invalid_model_action')
                        stop_reason = 'invalid_model_action'
                    else:
                        model_plan = plan
                        step['action'] = {'action': 'plan', 'n_strokes': plan['stats']['strokes'],
                                          'n_points': plan['stats']['points'],
                                          'colors': plan['stats']['colors'], 'sizes': plan['stats']['sizes']}
                        t_act0 = time.perf_counter()
                        rows = []
                        for idx, item in enumerate(plan['items'], 1):
                            if (time.perf_counter() - t_loop0) >= max_seconds:
                                stop_reason = 'max_seconds'
                                model_failure_modes.append('timed_out')
                                break
                            row = executor.execute_stroke(dict(item, action='stroke'), step_no=idx)
                            execution_rows.append(row)
                            rows.append(row)
                            if not row.get('ok'):
                                model_failure_modes.append('action_execution_failed')
                                stop_reason = 'action_execution_failed'
                                break
                        act_ms = round((time.perf_counter() - t_act0) * 1000.0, 2)
                        step['act'] = {'ok': all(r.get('ok') for r in rows) and len(rows) == len(plan['items']),
                                       'kind': 'plan_replay', 'strokes_executed': len(rows),
                                       'act_ms': act_ms}
                        step['act_ms'] = act_ms
                        step['step_ms'] = round((time.perf_counter() - t_step0) * 1000.0, 2)
                        steps.append(step)
                        pc.append_jsonl(steps_jsonl, pc.sanitize_public_obj(step))
                        if stop_reason is None:
                            stop_reason = 'plan_executed'
                            model_requested_done = True
    except Exception as e:  # noqa: BLE001
        loop_exception = pc.sanitize_public_text(f'{type(e).__name__}: {e}')
        model_failure_modes.append('exception')
        stop_reason = 'exception'
    finally:
        t_loop_end = time.perf_counter()
        executor.release_mouse()

    # ---- Finish click (mechanical finalization) + final visible observation ----
    finish = {}
    try:
        finish = executor.click_finish()
    except Exception as e:  # noqa: BLE001
        finish = {'clicked': False, 'completed_visible': False, 'ok': False,
                  'error': pc.sanitize_public_text(f'{type(e).__name__}: {e}')}
    final_obs = None
    final_ref = None
    try:
        fo = observer.capture(max_dim=max_dim, quality=jpeg_q)
        if fo.get('ok'):
            final_obs = _obs_summary(fo)
            final_ref = _save_obs(fo, assets_dir, out_path.parent, 'observe_final.jpg') if save_frames else None
    except Exception:
        final_obs = None
    if not finish.get('completed_visible'):
        model_failure_modes.append('finish_not_confirmed')

    wall_control_s = round(t_loop_end - t_loop0, 3)
    draw_wall_s = round(sum(float(r.get('act_ms') or 0.0) for r in execution_rows) / 1000.0, 3)

    # write run.json for the existing independent verifier (verify_draw.py)
    if verify_dir is not None:
        try:
            verify_dir.mkdir(parents=True, exist_ok=True)
            run_doc = {
                'track': 'pure_model_drawing', 'runner': 'pure_drawing.py', 'mode': mode,
                'task': prompt_info.get('task_id'), 'seed': prompt_info.get('seed'),
                'protocol': {'builtin_planner_used': False, 'procedural_fallback_used': False,
                             'state_reads_during_run': 0, 'mode': mode},
                'execution': {
                    'strokes_sent': executor.strokes_sent, 'points_sent': executor.points_sent,
                    'strokes_accepted_visible': executor.strokes_accepted_visible,
                    'points_accepted_visible': executor.points_accepted_visible,
                    'finish': {'completed_visible': bool(finish.get('completed_visible')),
                               'flag_shown': bool(finish.get('flag_shown')),
                               'btn_text': finish.get('btn_text'), 'status_text': finish.get('status_text')},
                },
                'timings': {'draw_wall_ms': round(draw_wall_s * 1000.0, 2), 'agent_wall_s': draw_wall_s},
            }
            pc.atomic_write_json(verify_dir / 'run.json', pc.sanitize_public_obj(run_doc))
        except Exception:
            pass

    # ---- independent verifier step (separate process in real runs) ----
    verifier_error = None
    try:
        verifier = verifier_fn()
    except Exception as e:  # noqa: BLE001
        verifier_error = pc.sanitize_public_text(f'{type(e).__name__}: {e}')
        verifier = {'ran': False, 'ok': False, 'error': verifier_error, 'errors': ['verifier_error']}
    if not isinstance(verifier, dict):
        verifier = {'ran': False, 'ok': False, 'error': 'verifier returned non-dict'}
    verify_ok = bool(verifier.get('ok'))

    failure_modes = list(model_failure_modes)
    if loop_exception:
        failure_modes.append('exception')
    if verifier_error:
        failure_modes.append('verifier_error')
    elif not verify_ok:
        failure_modes.append('verification_failed')
    if not finish.get('completed_visible') and 'finish_not_confirmed' not in failure_modes:
        failure_modes.append('finish_not_confirmed')
    warnings: list[str] = []
    try:
        if ((env.get('setup') or {}).get('focus') or {}).get('focused') is False:
            warnings.append('kiosk_focus_false')
    except Exception:
        pass
    if executor.strokes_accepted_visible is not None and executor.strokes_sent and \
            executor.strokes_accepted_visible != executor.strokes_sent:
        warnings.append('stroke_acceptance_mismatch')
    if any((r.get('dropped_points') not in (None, 0)) or (r.get('accepted_strokes_delta') not in (None, 1))
           for r in execution_rows):
        warnings.append('visible_stroke_stats_mismatch')
    failure_modes = sorted(set(failure_modes))
    hard_model_failures = {'model_call_failed', 'invalid_model_action', 'observe_failed',
                           'action_execution_failed', 'max_steps_without_done', 'timed_out', 'exception'}
    ok = bool(verify_ok and finish.get('completed_visible') and not loop_exception
              and not (set(failure_modes) & hard_model_failures))
    completed = bool(finish.get('completed_visible'))
    if ok:
        outcome = 'verified'
    elif loop_exception:
        outcome = 'error'
    elif any(x in failure_modes for x in ('model_call_failed', 'invalid_model_action', 'max_steps_without_done', 'timed_out')):
        outcome = 'model_failed'
    elif not verify_ok:
        outcome = 'verify_failed'
    elif not finish.get('completed_visible'):
        outcome = 'finish_failed'
    else:
        outcome = 'failed'
    wall_total_s = round(time.perf_counter() - t_run0, 3)

    obs_ms = [s.get('observe_ms') for s in steps if isinstance(s.get('observe_ms'), (int, float))]
    dec_ms = [s.get('decide_ms') for s in steps if isinstance(s.get('decide_ms'), (int, float))]
    act_ms_list = [s.get('act_ms') for s in steps if isinstance(s.get('act_ms'), (int, float))]
    step_ms = [s.get('step_ms') for s in steps if isinstance(s.get('step_ms'), (int, float))]
    stroke_act_ms = [r.get('act_ms') for r in execution_rows if isinstance(r.get('act_ms'), (int, float))]
    brush_act_ms = [r.get('brush_act_ms') for r in execution_rows if isinstance(r.get('brush_act_ms'), (int, float))]
    if mode == 'one-shot':
        total_act = sum(stroke_act_ms)
    else:
        total_act = sum(act_ms_list)
    n_actions = len([r for r in execution_rows if r.get('ok')])

    result = {
        'schema': 'pure-model-frontend-v1',
        'track': 'drawing',
        'runner': 'pure_drawing.py',
        'mode': mode,
        'mode_label': ('stepwise: one brush action per model step, re-observe each step' if mode == 'stepwise'
                       else 'one-shot: one model reply plans the complete stroke list'),
        'one_shot': mode == 'one-shot',
        'stepwise': mode == 'stepwise',
        'reobserve': bool(reobserve) if mode == 'stepwise' else False,
        'created_at': pc.now_iso(),
        'backend': backend,
        'model_info': model_info,
        'out': out_path.name,
        'status': stop_reason or 'unknown',
        'model_requested_done': bool(model_requested_done),
        'ok': ok,
        'exit_code': 0 if ok else 2,
        'completed': completed,
        'outcome': outcome,
        'failure_modes': failure_modes,
        'warnings': warnings,
        'protocol': {
            'observation': 'visible kiosk page screenshot via CDP, cropped to canvas (or full page) and downscaled '
                           'to <= max_image_dim JPEG, plus visible prompt/requirement text (DOM visible text)',
            'decision': (('runtime VLM emits ONE next brush action (click/stroke/done) per step; '
                          + ('fresh screenshot re-observed each step' if reobserve else 'initial screenshot reused (no re-observe)'))
                         if mode == 'stepwise' else
                         'runtime VLM emits the complete stroke plan once; no per-step re-observation'),
            'execution': 'mechanical real OS input via hard_tests/mario_rhythm/bin/hard_input serve: palette/size '
                         'clicks verified from visible UI text, then mouse move/down/drag/up per stroke, then Finish',
            'verification': 'independent separate process verify_draw.py after Finish: attaches to still-open kiosk, '
                            'exports PNG via visible export hook, reads state ONCE, runs eval_draw.py; runner control '
                            'code never reads state/export hooks',
            'allowed_stepwise_actions': ['click (color,size,x,y)', 'stroke (color,size,points)', 'done'],
            'allowed_oneshot_schema': '{"items":[{"color","size","points"},...]}',
            'internal_game_state_reads_during_control': 0,
            'export_reads_during_control': 0,
            'procedural_planner_used': False,
            'procedural_fallback_used': False,
            'model_calls_per_step': 1,
            'reobserve_enabled': bool(reobserve) if mode == 'stepwise' else False,
            'clamping': 'finite model coordinates outside the 900x600 canvas are clamped to 4..896 x 4..596 only',
        },
        'config': {
            'backend': backend, 'mode': mode, 'max_steps': max_steps, 'max_seconds': max_seconds,
            'max_image_dim': max_dim, 'jpeg_quality': jpeg_q, 'max_tokens': max_tokens,
            'temperature': temperature, 'api_timeout_s': api_timeout,
            'max_points_per_stroke': max_pts_stroke, 'max_strokes_oneshot': max_plan_strokes,
            'max_points_oneshot': max_plan_points, 'reobserve': bool(reobserve) if mode == 'stepwise' else False,
            'save_frames': save_frames,
        },
        'task_info': {
            'task_id': prompt_info.get('task_id'), 'seed': prompt_info.get('seed'),
            'title': prompt_info.get('title'), 'prompt': prompt_info.get('prompt'),
            'requirements': prompt_info.get('requirements') or [],
        },
        'page': env.get('page_logical'),
        'setup': env.get('setup'),
        'artifacts': {
            'assets_dir': pc.rel_artifact(assets_dir, out_path.parent),
            'steps_jsonl': pc.rel_artifact(steps_jsonl, out_path.parent),
            'frames_dir': pc.rel_artifact(assets_dir / 'steps', out_path.parent),
            'verify_dir': (pc.rel_artifact(verify_dir, out_path.parent) if verify_dir is not None else None),
            'final_observation': final_ref,
        },
        'n_steps': len(steps),
        'n_model_calls': model_calls,
        'n_actions': n_actions,
        'strokes_sent': executor.strokes_sent,
        'points_sent': executor.points_sent,
        'action_counts': {k: sum(1 for r in execution_rows if r.get('action') == k)
                          for k in sorted({r.get('action') for r in execution_rows}) if k},
        'palette_clicks': executor.palette_clicks,
        'palette_clicks_count': len(executor.palette_clicks),
        'cleanup_release_actions': executor.cleanup_actions,
        'wall_s': wall_total_s,
        'wall_control_s': wall_control_s,
        'draw_wall_s': draw_wall_s,
        'timings': {
            'observe_ms': pc.stat_block(obs_ms),
            'decide_ms': pc.stat_block(dec_ms),
            'act_ms': pc.stat_block(act_ms_list),
            'step_ms': pc.stat_block(step_ms),
            'stroke_act_ms': pc.stat_block(stroke_act_ms),
            'brush_act_ms': pc.stat_block(brush_act_ms),
            'model_latency_ms': pc.stat_block([s.get('model', {}).get('latency_ms') for s in steps
                                               if isinstance(s.get('model'), dict)]),
            'totals': {
                'observe_ms': round(sum(obs_ms), 2), 'decide_ms': round(sum(dec_ms), 2),
                'act_ms': round(total_act, 2), 'step_ms': round(sum(step_ms), 2),
            },
        },
        'usage': _agg_usage(usages),
        'steps': steps,
        'execution_rows': execution_rows,
        'model_plan': model_plan,
        'final_observation': final_obs,
        'finish': finish,
        'verifier': verifier,
        'verifier_ok': verify_ok,
        'eval': (verifier.get('eval') if isinstance(verifier, dict) else None),
    }
    public = pc.sanitize_public_obj(result)
    pc.atomic_write_json(out_path, public)
    return public


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description='Pure-model drawing runner (stepwise/one-shot): screenshot+prompt -> VLM brush actions -> real CGEvent -> independent verify/eval.')
    ap.add_argument('--backend', choices=['deepseek', 'local_qwen4'], default='deepseek')
    ap.add_argument('--mode', choices=['stepwise', 'one-shot'], default='stepwise',
                    help='stepwise = ONE next brush action per step (re-observe by default); one-shot = ONE full plan reply')
    ap.add_argument('--task', default='house', choices=['house', 'cat', 'sailboat', 'car', 'flower', 'dog', 'rocket'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-steps', type=int, default=10)
    ap.add_argument('--max-seconds', type=float, default=180.0)
    ap.add_argument('--out', default=None, help='result JSON path (or directory -> result.json)')
    ap.add_argument('--helpers-dir', default=None)
    ap.add_argument('--html', default=None, help='override draw.html path')
    ap.add_argument('--helper', default=None, help='override hard_input binary path')
    ap.add_argument('--observe-view', choices=['canvas', 'page'], default='canvas')
    ap.add_argument('--max-image-dim', type=int, default=pc.DEFAULT_MAX_IMAGE_DIM)
    ap.add_argument('--jpeg-quality', type=int, default=78)
    ap.add_argument('--no-reobserve', action='store_true',
                    help='stepwise only: reuse the initial screenshot for every step (default re-observes each step)')
    ap.add_argument('--max-tokens', type=int, default=None)
    ap.add_argument('--temperature', type=float, default=0.0)
    ap.add_argument('--api-timeout', type=float, default=None)
    ap.add_argument('--api-retries', type=int, default=0)
    ap.add_argument('--max-points-per-stroke', type=int, default=160)
    ap.add_argument('--max-strokes', type=int, default=40, help='one-shot plan stroke limit')
    ap.add_argument('--max-points', type=int, default=1200, help='one-shot plan total point limit')
    ap.add_argument('--click-hold-ms', type=float, default=15.0)
    ap.add_argument('--drag-gap-ms', type=float, default=0.0)
    ap.add_argument('--vlm', choices=['off', 'auto', 'on'], default='off',
                    help='passed to existing verify_draw.py eval_draw.py VLM judge (default off = deterministic heuristic only)')
    ap.add_argument('--focus-timeout', type=float, default=2.0)
    ap.add_argument('--no-save-frames', action='store_true')
    return ap


def _preflight(args, hp: dict) -> dict:
    info = json.loads(subprocess.check_output([str(hp['hard_input']), 'info'], timeout=10))
    if not info.get('ok'):
        raise RuntimeError(f'hard_input info not ok: {info}')
    if not info.get('post_event_access', False):
        raise RuntimeError('hard_input has no CGEvent post permission (post_event_access=false)')
    return {'helper': {k: info.get(k) for k in ('ok', 'ax_trusted', 'post_event_access', 'pixel_scale')},
            'display': info.get('display')}


READY_JS = ("document.readyState === 'complete' && document.querySelectorAll('.swatch').length > 0 "
            "&& !!document.getElementById('canvas') && !!document.getElementById('finish-btn') "
            "&& (document.getElementById('task-title')?.textContent || '').trim().length > 0 "
            "&& (document.getElementById('task-prompt')?.textContent || '').trim().length > 0")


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
    if args.api_timeout is None:
        args.api_timeout = ((180.0 if backend == 'local_qwen4' else 120.0) if args.mode == 'one-shot'
                            else (90.0 if backend == 'local_qwen4' else 45.0))
    out_path, assets_dir = pc.resolve_out(args.out, 'drawing', backend)
    args.out_path = str(out_path)
    verify_dir = assets_dir / 'verify'
    verify_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    sess = None
    obs = None
    inp = None
    cdp = None
    result_written = False
    try:
        hp = pc.helper_paths(args.helpers_dir)
        helper = Path(args.helper).expanduser() if args.helper else hp['hard_input']
        html = Path(args.html).expanduser() if args.html else hp['draw_html']
        verify_script = hp['verify_draw']
        if not helper.exists():
            raise RuntimeError(f'hard_input helper missing: {helper.name} (pass --helper)')
        if not html.exists():
            raise RuntimeError(f'draw.html missing: {html.name} (pass --html)')
        if not verify_script.exists():
            raise RuntimeError(f'verify_draw.py missing: {verify_script.name}')
        hp = dict(hp, hard_input=helper, draw_html=html)
        pre = _preflight(args, hp)
        cc = pc.load_helper_module('cdp_client', args.helpers_dir)
        lm = pc.load_helper_module('layout_map', args.helpers_dir)
        inputs_mod = pc.load_helper_module('inputs', args.helpers_dir)
        url = cc.file_url(str(html)) + f'?task={args.task}&seed={int(args.seed)}'
        print('[drawing] launching own kiosk Chrome (temp profile) ...', flush=True)
        sess = cc.launch_kiosk(url, timeout=30.0)
        cdp = sess.cdp
        t_ready = time.time()
        while time.time() - t_ready < 15.0:
            try:
                if cdp.evaluate(READY_JS):
                    break
            except Exception:
                pass
            time.sleep(0.08)
        focus = pc.ensure_focus(cdp, timeout=args.focus_timeout)
        layout = lm.get_layout(cdp)
        visible_text = lm.get_visible_text(cdp)
        probs = lm.layout_problems(layout)
        if probs:
            raise RuntimeError('page layout problems: ' + '; '.join(probs))
        pal_probs = lm.palette_sync_problems(layout)
        if pal_probs:
            raise RuntimeError('palette drift vs documented palette: ' + '; '.join(pal_probs))
        task_vis = visible_text.get('task') or {}
        if task_vis.get('hdr_task_id') != args.task:
            raise RuntimeError(f"page task mismatch: page shows {task_vis.get('hdr_task_id')!r}, expected {args.task!r}")
        if not task_vis.get('prompt') or not task_vis.get('requirements'):
            raise RuntimeError('visible task prompt/requirements not found on page')
        display = pre.get('display') or {'x': 0.0, 'y': 0.0, 'w': 2560.0, 'h': 1440.0}
        mapper = lm.ScreenMapper(layout, display, mode='real')
        obs = pc.CdpCanvasObserver(cdp, layout, view=args.observe_view)
        inp = inputs_mod.RealInputSink(lm.IdentityMapper(), binary=str(helper))
        executor = BrushExecutor(inp, mapper, layout, lambda: lm.get_visible_text(cdp),
                                 click_hold_ms=args.click_hold_ms, drag_gap_ms=args.drag_gap_ms,
                                 space='screen')
        vlm = VLMClient(backend, helpers_dir=args.helpers_dir, retries=args.api_retries)
        prompt_info = {
            'task_id': args.task, 'seed': int(args.seed),
            'title': task_vis.get('title') or task_vis.get('hdr_title'),
            'prompt': task_vis.get('prompt'),
            'requirements': task_vis.get('requirements') or [],
        }
        pc.atomic_write_json(verify_dir / 'session.json', {
            'port': sess.port, 'page': pc.logical_page_name(html), 'task': args.task,
            'seed': int(args.seed), 'mode': 'real', 'attached': False,
        })

        def verify_fn():
            # detach our websocket (do NOT close browser): independent verifier attaches fresh
            try:
                cdp.close()
            except Exception:
                pass
            res = pv.run_drawing_verifier(verify_script, verify_dir, task=args.task, seed=int(args.seed),
                                          vlm=args.vlm, timeout=260.0, base_dir=out_path.parent)
            # scrub personal absolute paths from verifier-written JSON artifacts in the run dir
            for name in ('verify.json', 'eval.json', 'state.json', 'run.json', 'session.json'):
                fp = verify_dir / name
                if fp.exists():
                    try:
                        obj = json.loads(fp.read_text(encoding='utf-8'))
                        pc.atomic_write_json(fp, pc.sanitize_public_obj(obj))
                    except Exception:
                        pass
            return res

        env = {
            'observer': obs, 'vlm': vlm, 'executor': executor, 'verifier_fn': verify_fn,
            'prompt_info': prompt_info, 'verify_dir': verify_dir,
            'out_path': out_path, 'assets_dir': assets_dir,
            'model_info': vlm.model_info(), 'page_logical': pc.logical_page_name(html),
        }
        setup = {'preflight': pre, 'focus': focus, 'html': pc.logical_page_name(html),
                 'task_info': prompt_info, 'observe_view': args.observe_view,
                 'layout_summary': {k: layout.get(k) for k in ('viewport', 'screen', 'canvas', 'finish', 'cards')},
                 'mapper': mapper.describe(), 'visible_text_initial': visible_text}
        env['setup'] = setup
        pc.atomic_write_json(assets_dir / 'setup.json', pc.sanitize_public_obj(setup))
        result = run_episode(args, env)
        result_written = True
        ev = result.get('eval') or {}
        print(f"[drawing] mode={args.mode} steps={result['n_steps']} model_calls={result['n_model_calls']} "
              f"strokes={result['strokes_sent']} points={result['points_sent']} wall={result['wall_s']}s "
              f"ok={result['ok']} outcome={result['outcome']} score={ev.get('score')} "
              f"failures={result['failure_modes']}", flush=True)
        return int(result['exit_code'])
    except Exception as e:  # noqa: BLE001
        err = pc.sanitize_public_text(f'{type(e).__name__}: {e}')
        print(f'[error] {err}', file=sys.stderr, flush=True)
        if not result_written:
            err_result = {
                'schema': 'pure-model-frontend-v1', 'track': 'drawing', 'runner': 'pure_drawing.py',
                'mode': args.mode, 'one_shot': args.mode == 'one-shot', 'stepwise': args.mode == 'stepwise',
                'created_at': pc.now_iso(), 'backend': backend, 'status': 'error', 'ok': False,
                'exit_code': 1, 'completed': False, 'outcome': 'error', 'failure_modes': ['exception'],
                'error': err, 'wall_s': round(time.perf_counter() - t_start, 3),
                'protocol': {'internal_game_state_reads_during_control': 0, 'export_reads_during_control': 0,
                             'procedural_planner_used': False, 'procedural_fallback_used': False},
                'config': {'backend': backend, 'mode': args.mode, 'max_steps': args.max_steps,
                           'max_seconds': args.max_seconds},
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