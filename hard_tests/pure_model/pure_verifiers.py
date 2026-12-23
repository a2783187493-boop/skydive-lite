"""pure_verifiers.py — independent post-run verifiers for the pure-model frontend runners.

This is the ONLY pure_model module that reads the pages' ground-truth state hooks, and only AFTER
the runner has stopped controlling the page (after keys/buttons are released):
  * Mario:   ONE CDP evaluate of window.__gameState()
  * Rhythm:  ONE CDP evaluate of window.__rhythmState() + performance.timeOrigin
  * Drawing: an independent subprocess (existing hard_tests/skydive_frontend/drawing/verify_draw.py)
             attaches to the still-open kiosk, exports PNG/state, and runs eval_draw.py.

Rhythm judging is strictly the page's native windows, unchanged:
    Perfect <= 55 ms, Great <= 110 ms, Good <= 170 ms, otherwise Miss.
No relaxed window is used for pass/fail, and no lead-bias / calibration adjustment is applied.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

try:  # package import
    from . import pure_common as pc
except Exception:  # script import
    import pure_common as pc

STRICT_WINDOWS_MS = {'perfect': 55, 'great': 110, 'good': 170}
STRICT_HIT_JUDGMENTS = ('Perfect', 'Great', 'Good')


# ---------------------------------------------------------------------------
# Mario __gameState() verifier (single call, after run)
# ---------------------------------------------------------------------------
def extract_mario_metrics(state: dict) -> dict:
    st = state or {}
    stats = st.get('stats') or {}
    enemies = st.get('enemies') or []
    key = st.get('key') or {}
    gate = st.get('gate') or {}
    return {
        'completed': bool(st.get('levelComplete') or st.get('finished')),
        'levelComplete': bool(st.get('levelComplete')),
        'finished': bool(st.get('finished')),
        'started': bool(st.get('started')),
        'dead': bool(st.get('dead')),
        'time_s': st.get('time'),
        'timeMs': st.get('timeMs'),
        'deaths': st.get('deaths'),
        'coins': st.get('coins'),
        'coinTotal': stats.get('coinTotal'),
        'checkpoint': st.get('checkpoint'),
        'checkpointX': st.get('checkpointX'),
        'hasKey': bool(st.get('hasKey')),
        'keyCollected': bool(st.get('keyCollected')),
        'progress': st.get('progress'),
        'score': st.get('score'),
        'x': st.get('x'),
        'y': st.get('y'),
        'flagX': st.get('flagX'),
        'alive_enemies': sum(1 for e in enemies if e.get('alive')),
        'stomped_enemies': sum(1 for e in enemies if e.get('stomped')),
        'n_enemies': len(enemies),
        'jumps': stats.get('jumps'),
        'stomps': stats.get('stomps'),
        'frames': stats.get('frames'),
        'key': {'x': key.get('x'), 'y': key.get('y'), 'collected': bool(key.get('collected'))} if key else None,
        'gate': {'x1': gate.get('x1'), 'x2': gate.get('x2'), 'open': bool(gate.get('open'))} if gate else None,
    }


def verify_mario(cdp, timeout: float = 5.0) -> dict:
    """Independent post-run Mario verifier: exactly ONE read of window.__gameState()."""
    rec = {
        'independent_step': True, 'called_after_run': True,
        'method': "CDP Runtime.evaluate('window.__gameState()')",
        'calls': 0, 'ok': False, 'error': None,
        'read_at': pc.now_iso(), 'read_epoch_ms': round(time.time() * 1000.0, 1),
        'state': None, 'metrics': None,
    }
    try:
        st = cdp.evaluate('window.__gameState()', timeout=timeout)
        rec['calls'] = 1
        if not isinstance(st, dict):
            raise ValueError(f'__gameState() returned non-dict: {type(st).__name__}')
        rec['ok'] = True
        rec['state'] = st
        rec['metrics'] = extract_mario_metrics(st)
    except Exception as e:  # noqa: BLE001
        rec['calls'] = 1
        rec['error'] = pc.sanitize_public_text(f'{type(e).__name__}: {e}')
    return rec


def classify_mario(verifier: dict | None, *, stop_reason: str | None = None,
                   model_failure_modes: list[str] | None = None,
                   exception: str | None = None) -> dict:
    v = verifier or {}
    vm = (v.get('metrics') or {}) if v.get('ok') else None
    completed = bool(vm and vm.get('completed'))
    fm: list[str] = list(model_failure_modes or [])
    warnings: list[str] = []
    if exception:
        fm.append('exception:' + str(exception)[:160])
    if not v:
        fm.append('verifier_missing')
    elif not v.get('ok'):
        fm.append('verifier_error')
    if stop_reason == 'max_seconds' and not completed:
        fm.append('timed_out')
    if stop_reason == 'model_call_failed' and 'model_call_failed' not in fm:
        fm.append('model_call_failed')
    if stop_reason == 'invalid_model_action' and 'invalid_model_action' not in fm:
        fm.append('invalid_model_action')
    if stop_reason == 'observe_failed' and 'observe_failed' not in fm:
        fm.append('observe_failed')
    if not completed and v and v.get('ok') and 'not_completed' not in fm:
        fm.append('not_completed')
    if completed and vm and int(vm.get('deaths') or 0) > 0:
        warnings.append('completed_with_deaths')
    if completed:
        outcome = 'completed_with_deaths' if int(vm.get('deaths') or 0) > 0 else 'completed_clean'
    elif exception:
        outcome = 'error'
    elif stop_reason in ('model_call_failed', 'invalid_model_action'):
        outcome = 'model_failed'
    else:
        outcome = 'failed'
    return {
        'completed': completed, 'outcome': outcome,
        'failure_modes': sorted(set(fm)), 'warnings': warnings,
        'verifier_metrics': vm,
    }


# ---------------------------------------------------------------------------
# Rhythm __rhythmState() verifier (single call, strict native windows only)
# ---------------------------------------------------------------------------
def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _note_error_for_press(p: dict, row: dict) -> bool:
    """Loose type/lane compatibility for pairing a press-log entry with a chart note."""
    ptype = str(p.get('type') or p.get('note_type') or 'click').lower()
    rtype = str(row.get('type') or '').lower()
    if ptype != rtype:
        return False
    if ptype == 'slide':
        return p.get('lane') == row.get('start_lane')
    return p.get('lane') == row.get('lane')


def verify_rhythm(cdp, *, press_log: list[dict] | None = None, start_info: dict | None = None,
                  constants: dict | None = None, timeout: float = 5.0) -> dict:
    """Independent post-run rhythm verifier: ONE read of __rhythmState(), strict native windows."""
    rec = {
        'independent_step': True, 'called_after_run': True,
        'method': "CDP Runtime.evaluate('window.__rhythmState() + performance.timeOrigin')",
        'calls': 0, 'ok': False, 'error': None,
        'read_at': pc.now_iso(), 'read_epoch_ms': round(time.time() * 1000.0, 1),
        'strict_windows_ms': dict(STRICT_WINDOWS_MS),
        'relaxed_tier_used': False, 'lead_bias_ms': 0.0,
    }
    try:
        raw = cdp.evaluate("(() => ({ state: window.__rhythmState(), timeOrigin: performance.timeOrigin }))()",
                           timeout=timeout)
        rec['calls'] = 1
        if not isinstance(raw, dict) or not isinstance(raw.get('state'), dict):
            raise ValueError('__rhythmState() returned unexpected shape')
        st = raw['state']
        time_origin = raw.get('timeOrigin')
        countdown_ms = float((constants or {}).get('COUNTDOWN_MS', 1800.0))
        chart = st.get('chart') or []
        rts = st.get('notes') or []
        total = int(st.get('totalNotes')) if _num(st.get('totalNotes')) else len(chart)
        counts_raw = st.get('counts') if isinstance(st.get('counts'), dict) else {}
        counts = {k: int(counts_raw.get(k) or 0) for k in ('perfect', 'great', 'good', 'miss')}
        hits = counts['perfect'] + counts['great'] + counts['good']
        misses = max(0, total - hits)
        judged = int(st.get('judged')) if _num(st.get('judged')) else None
        finished = bool(st.get('finished'))

        si = st.get('startInput') if isinstance(st.get('startInput'), dict) else {}
        song_start = None
        if _num(si.get('clickPerf')):
            if _num(time_origin):
                song_start = float(time_origin) + float(si['clickPerf']) + countdown_ms
            elif _num(si.get('eventEpochMs')):
                song_start = float(si['eventEpochMs']) + (float(si['clickPerf']) - float(si.get('perfMs') or 0.0)) + countdown_ms

        rows = []
        for i, rt in enumerate(rts):
            cn = chart[i] if i < len(chart) else {}
            typ = rt.get('type') or cn.get('type')
            row = {
                'id': rt.get('id', cn.get('id', i)), 'i': i, 'type': typ,
                'lane': rt.get('lane'), 'start_lane': rt.get('startLane', cn.get('startLane')),
                'end_lane': rt.get('endLane', cn.get('endLane')),
                'timeMs': rt.get('timeMs', cn.get('timeMs')),
                'durationMs': rt.get('durationMs') or cn.get('durationMs') or 0,
                'judgment': rt.get('judgment'), 'weight': rt.get('weight'),
                'signed_error_ms': rt.get('signedErrorMs'), 'abs_error_ms': rt.get('absErrorMs'),
                'source': rt.get('source'), 'armedAtMs': rt.get('armedAtMs'),
                'pressEpochMs': round(float(rt['pressEpochMs']), 3) if _num(rt.get('pressEpochMs')) else None,
                'judgeEpochMs': round(float(rt['judgeEpochMs']), 3) if _num(rt.get('judgeEpochMs')) else None,
                'inputToJudgeMs': rt.get('inputToJudgeMs'), 'dragMs': rt.get('dragMs'),
            }
            if song_start is not None and _num(row['timeMs']):
                row['true_target_epoch_ms'] = round(song_start + float(row['timeMs']), 3)
                if row['pressEpochMs'] is not None:
                    row['press_vs_true_target_ms'] = round(row['pressEpochMs'] - row['true_target_epoch_ms'], 3)
            rows.append(row)

        # Pair hits (and missed notes) with the runner's own real-input press timestamps.
        presses = []
        for j, p in enumerate(press_log or []):
            if not isinstance(p, dict) or not _num(p.get('post_ms')):
                continue
            presses.append(dict(p, _idx=j))
        presses.sort(key=lambda p: float(p['post_ms']))
        used = set()
        for row in rows:
            want_hit = row['judgment'] in STRICT_HIT_JUDGMENTS
            target = row.get('true_target_epoch_ms')
            if target is None and row.get('pressEpochMs') is not None and _num(row.get('signed_error_ms')):
                target = float(row['pressEpochMs']) - float(row['signed_error_ms'])
            best = None
            for p in presses:
                if p['_idx'] in used:
                    continue
                if not _note_error_for_press(p, row):
                    continue
                ref = float(p['post_ms'])
                cmp_target = target if target is not None else (row.get('pressEpochMs') or ref)
                d = abs(ref - float(cmp_target))
                window = 650.0 if want_hit else 450.0
                if d <= window and (best is None or d < best[0]):
                    best = (d, p)
            if best is None:
                continue
            p = best[1]
            used.add(p['_idx'])
            row['post_ms'] = round(float(p['post_ms']), 3)
            row['post_to_target_ms'] = round(float(p['post_ms']) - target, 3) if target is not None else None
            if row.get('pressEpochMs') is not None:
                row['post_to_press_ms'] = round(float(row['pressEpochMs']) - float(p['post_ms']), 3)
            row['press_action'] = p.get('action')
            row['press_step'] = p.get('step')
        hit_rows = [r for r in rows if r['judgment'] in STRICT_HIT_JUDGMENTS]
        signed_vals = [r['signed_error_ms'] for r in hit_rows if _num(r.get('signed_error_ms'))]
        abs_vals = [abs(float(r['abs_error_ms'])) for r in hit_rows if _num(r.get('abs_error_ms'))]
        signed_stat = pc.stat_block(signed_vals)
        by_type = {}
        for typ in ('click', 'slide', 'hold'):
            nt = [r for r in rows if r['type'] == typ]
            by_type[typ] = {
                'count': len(nt),
                'judgments': {j: sum(1 for r in nt if r['judgment'] == j) for j in ('Perfect', 'Great', 'Good', 'Miss')},
                'abs_error_ms': pc.stat_block([r.get('abs_error_ms') for r in nt if _num(r.get('abs_error_ms'))]),
                'signed_error_ms': pc.stat_block([r.get('signed_error_ms') for r in nt if _num(r.get('signed_error_ms'))]),
            }
        counts_sum = sum(counts.values())
        strict_pass = bool(finished and total > 0 and hits == total and counts['miss'] == 0
                           and (judged is None or judged >= total))
        failure_modes = []
        if not finished:
            failure_modes.append('run_not_finished')
        if misses:
            failure_modes.append(f'misses_{misses}')
        if counts_sum != total:
            failure_modes.append('page_counts_inconsistent_with_total')
            strict_pass = False
        if judged is not None and judged < total:
            failure_modes.append('not_all_notes_judged')
            strict_pass = False
        if hits and signed_stat.get('mean') is not None and abs(signed_stat['mean']) > STRICT_WINDOWS_MS['perfect']:
            failure_modes.append('systematic_timing_bias_over_perfect_window')
        metrics = {
            'finished': finished, 'phase': st.get('phase'), 'strict_pass': strict_pass,
            'score': st.get('score'), 'accuracy_pct': st.get('accuracy'), 'rank': st.get('rank'),
            'counts': counts, 'hits': hits, 'miss': misses, 'judged': judged, 'totalNotes': total,
            'counts_sum_matches_total': counts_sum == total,
            'combo': st.get('combo'), 'maxCombo': st.get('maxCombo'),
            'meanAbsErrorMs': st.get('meanAbsErrorMs'), 'p95AbsErrorMs': st.get('p95AbsErrorMs'),
            'meanInputToJudgeMs': st.get('meanInputToJudgeMs'), 'p95InputToJudgeMs': st.get('p95InputToJudgeMs'),
            'meanDragMs': st.get('meanDragMs'),
            'accuracy_strict_pct': round(100.0 * hits / total, 2) if total else None,
            'all_perfect': bool(total > 0 and counts['perfect'] == total),
            'signed_error_ms': signed_stat,
            'abs_error_ms': pc.stat_block(abs_vals),
            'press_vs_true_target_ms': pc.stat_block(
                [r.get('press_vs_true_target_ms') for r in hit_rows if _num(r.get('press_vs_true_target_ms'))]),
            'post_to_target_ms': pc.stat_block(
                [r.get('post_to_target_ms') for r in hit_rows if _num(r.get('post_to_target_ms'))]),
            'post_to_press_ms': pc.stat_block(
                [r.get('post_to_press_ms') for r in hit_rows if _num(r.get('post_to_press_ms'))]),
            'by_type': by_type, 'n_press_actions': len(press_log or []),
            'n_matched_hits': sum(1 for r in hit_rows if r.get('post_ms') is not None),
        }
        rec.update({
            'ok': True, 'state_summary': {
                k: st.get(k) for k in (
                    'phase', 'started', 'finished', 'score', 'combo', 'maxCombo', 'counts', 'judged',
                    'totalNotes', 'accuracy', 'rank', 'songTimeMs', 'chartDurationMs', 'chartEndMs',
                    'meanAbsErrorMs', 'p95AbsErrorMs', 'meanInputToJudgeMs', 'p95InputToJudgeMs',
                    'meanDragMs', 'lastJudgment', 'startInput', 'seed')},
            'metrics': metrics, 'rows': rows,
            'strict': {
                'windows_ms': dict(STRICT_WINDOWS_MS), 'judging': 'native rhythm page judgment (unchanged)',
                'hits': hits, 'miss': misses, 'total': total, 'passed_all_hits': strict_pass,
                'relaxed_tier_used': False, 'lead_bias_ms': 0.0,
            },
            'failure_modes': failure_modes,
            'timing': {
                'countdown_ms': countdown_ms, 'true_song_start_epoch_ms': round(song_start, 3) if song_start else None,
                'start_info': start_info or {},
                'start_post_to_event_ms': (round(float(si['eventEpochMs']) - float(start_info['start_post_epoch_ms']), 3)
                                           if (start_info or {}).get('start_post_epoch_ms') is not None
                                           and _num(si.get('eventEpochMs')) else None),
            },
        })
    except Exception as e:  # noqa: BLE001
        rec['calls'] = 1
        rec['error'] = pc.sanitize_public_text(f'{type(e).__name__}: {e}')
        rec['failure_modes'] = ['verifier_error']
    return rec


def classify_rhythm(verifier: dict | None, *, stop_reason: str | None = None,
                    model_failure_modes: list[str] | None = None, exception: str | None = None) -> dict:
    v = verifier or {}
    vm = (v.get('metrics') or {}) if v.get('ok') else None
    fm: list[str] = []
    for x in (model_failure_modes or []):
        if x and x not in fm:
            fm.append(x)
    if exception:
        fm.append('exception:' + str(exception)[:160])
    if not v:
        fm.append('verifier_missing')
    elif not v.get('ok'):
        fm.append('verifier_error')
    for x in (v.get('failure_modes') or []):
        if x not in fm:
            fm.append(x)
    if stop_reason == 'max_seconds' and not (vm and vm.get('finished')):
        if 'timed_out' not in fm:
            fm.append('timed_out')
    strict_pass = bool(vm and vm.get('strict_pass'))
    if stop_reason in ('model_call_failed', 'invalid_model_action', 'observe_failed',
                       'action_execution_failed') and not strict_pass:
        if stop_reason not in fm:
            fm.append(stop_reason)
    passed = bool(strict_pass and not exception and not any(x in fm for x in (
        'run_not_finished', 'verifier_error', 'page_counts_inconsistent_with_total',
        'systematic_timing_bias_over_perfect_window', 'model_call_failed', 'invalid_model_action',
        'observe_failed', 'action_execution_failed')) and not any(x.startswith('misses_') for x in fm))
    return {
        'passed': passed, 'strict_pass': strict_pass, 'failure_modes': sorted(set(fm)),
        'verifier_metrics': vm,
    }


# ---------------------------------------------------------------------------
# Drawing verifier (separate process: existing verify_draw.py + eval_draw.py)
# ---------------------------------------------------------------------------
def _pick_eval(ev: dict | None) -> dict:
    ev = ev if isinstance(ev, dict) else {}
    return {
        'ok': bool(ev.get('score') is not None),
        'score': ev.get('score'), 'heuristic_score': ev.get('heuristic_score'),
        'base_score': ev.get('base_score'), 'rubric_score': ev.get('rubric_score'),
        'evaluator': ev.get('evaluator'),
        'subscores': {k: (v.get('score') if isinstance(v, dict) else v) for k, v in (ev.get('subscores') or {}).items()},
        'rubric_items': {k: (v.get('score') if isinstance(v, dict) else v)
                         for k, v in ((ev.get('rubric') or {}).get('items') or {}).items()},
        'strokes': ev.get('strokes'), 'points': ev.get('points'),
        'elapsed_s': ev.get('elapsed_s'), 'agent_wall_s': ev.get('agent_wall_s'),
        'image_sha256': ev.get('image_sha256'),
    }


def summarize_drawing_verify(verify_dir, base_dir=None) -> dict:
    """Read verify.json / eval.json produced by verify_draw.py and return a public-safe summary."""
    vd = Path(verify_dir)
    base = Path(base_dir) if base_dir is not None else vd
    out = {
        'ran': True, 'ok': False, 'independent_process': True,
        'verifier': 'verify_draw.py', 'verify_json': rel_artifact(vd / 'verify.json', base),
        'eval_json': rel_artifact(vd / 'eval.json', base),
        'canvas_png': rel_artifact(vd / 'canvas.png', base),
        'checks_failed': [], 'errors': [], 'eval': None, 'scores': None,
    }
    vp = vd / 'verify.json'
    if not vp.exists():
        out['error'] = 'verify.json missing'
        out['errors'] = ['verify.json missing']
        return out
    try:
        vj = json.loads(vp.read_text(encoding='utf-8'))
    except Exception as e:  # noqa: BLE001
        out['error'] = f'could not parse verify.json: {e}'
        out['errors'] = [out['error']]
        return out
    out['verifier_reported_ok'] = bool(vj.get('ok'))
    out['checks_failed'] = list(vj.get('checks_failed') or [])
    out['errors'] = [pc.sanitize_public_text(str(e)) for e in (vj.get('errors') or [])]
    exp = vj.get('export') or {}
    out['export'] = {k: exp.get(k) for k in ('ok', 'bytes', 'width', 'height', 'sha256', 'png_signature_ok', 'size_ok')}
    out['state_summary'] = vj.get('state_summary')
    out['verifier_checks'] = [{'name': c.get('name'), 'ok': bool(c.get('ok'))} for c in (vj.get('checks') or [])]
    evp = vd / 'eval.json'
    if evp.exists():
        try:
            ev = json.loads(evp.read_text(encoding='utf-8'))
            out['eval'] = _pick_eval(ev)
            out['scores'] = {'heuristic': out['eval']}
        except Exception as e:  # noqa: BLE001
            out['errors'].append(f'could not parse eval.json: {e}')
    else:
        # verify.json carries a compact eval block as well
        vres_eval = vj.get('eval') or {}
        if isinstance(vres_eval, dict) and vres_eval.get('ok'):
            out['eval'] = _pick_eval(vres_eval)
            out['scores'] = {'heuristic': out['eval']}
        else:
            out['errors'].append('eval.json missing')
    if out['eval'] is None:
        out['ok'] = False
        return out
    critical_checks = {'export_png_ok', 'state_read_ok', 'state_completed_true', 'state_saved_png_true',
                       'task_seed_match', 'eval_ok', 'eval_image_sha_matches_export', 'finish_completed_visible'}
    state_completed = bool((out.get('state_summary') or {}).get('completed'))
    critical_failed = sorted(set(out['checks_failed']) & critical_checks)
    out['critical_checks_failed'] = critical_failed
    out['ok'] = bool(out['verifier_reported_ok'] and (exp.get('ok') is True) and state_completed
                     and out['eval'].get('ok') and not critical_failed)
    return out


def run_drawing_verifier(verify_script, verify_dir, *, task: str, seed: int,
                         vlm: str = 'off', timeout: float = 260.0,
                         python_exe: str | None = None, base_dir=None) -> dict:
    """Run existing verify_draw.py in a separate process and summarize its output."""
    script = Path(verify_script)
    if not script.exists():
        return {'ran': False, 'ok': False, 'error': f'verify script missing: {script.name}',
                'errors': ['verify_script_missing']}
    py = python_exe or sys.executable
    cmd = [py, str(script), '--out', str(verify_dir), '--task', str(task), '--seed', str(int(seed)),
           '--mode', 'real', '--vlm', str(vlm), '--timeout', '15']
    t0 = time.time()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        rc, stdout, stderr = p.returncode, p.stdout or '', p.stderr or ''
    except subprocess.TimeoutExpired:
        return {'ran': True, 'ok': False, 'exit_code': None, 'error': f'verifier timeout after {timeout}s',
                'errors': ['verifier_timeout'],
                'elapsed_ms': round((time.time() - t0) * 1000.0, 2)}
    except Exception as e:  # noqa: BLE001
        return {'ran': True, 'ok': False, 'exit_code': None,
                'error': pc.sanitize_public_text(f'verifier launch failed: {type(e).__name__}: {e}'),
                'errors': ['verifier_launch_failed'],
                'elapsed_ms': round((time.time() - t0) * 1000.0, 2)}
    summary = summarize_drawing_verify(verify_dir, base_dir=base_dir)
    summary.update({
        'exit_code': rc, 'elapsed_ms': round((time.time() - t0) * 1000.0, 2),
        'stdout_tail': pc.sanitize_public_text(stdout)[-1000:],
        'stderr_tail': pc.sanitize_public_text(stderr)[-800:],
    })
    if rc != 0:
        summary['ok'] = False
        if not summary.get('errors'):
            summary['errors'] = [f'verify_draw.py exited {rc}']
    return summary


def rel_artifact(path, base: Path) -> str:
    return pc.rel_artifact(path, base)