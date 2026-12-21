#!/usr/bin/env python3
"""Generate charts/system.svg for skydive-lite (hand-written SVG, no external deps)."""
import os

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'charts')
os.makedirs(OUT, exist_ok=True)


def esc(s):
    return str(s).replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def T(x, y, s, size=12, anchor='start', weight='normal', fill='#1a1a1a'):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{fill}">{esc(s)}</text>')


W, H = 1040, 676
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
       '<defs><marker id="ar" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">'
       '<path d="M0,0 L8,3 L0,6 z" fill="#555"/></marker></defs>',
       f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
       T(24, 34, 'skydive-lite — an open-source, local-first GUI agent stack', 20, weight='700'),
       T(24, 55, '7 tracks · 8 repos · small models (0.8B–2B grounders, local Qwen4 planners) · everything reproducible', 12, fill='#555'),
       ]


def band(y0, h, label, color='#2563eb'):
    return [f'<rect x="20" y="{y0}" width="{W-40}" height="{h}" rx="10" fill="#f8fafc" stroke="#e2e8f0"/>',
            T(34, y0 + 16, label, 11, weight='700', fill=color)]


def box(x, y, w, h, title, lines=(), fill='#eef4fb', stroke='#4C78A8', title_size=12.5, line_size=9.5):
    o = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>',
         T(x + w / 2, y + 19, title, title_size, anchor='middle', weight='700')]
    for i, ln in enumerate(lines):
        o.append(T(x + w / 2, y + 35 + i * 13, ln, line_size, anchor='middle', fill='#555'))
    return o


def arrow(x1, y1, x2, y2):
    return f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" stroke="#555" stroke-width="1.8" marker-end="url(#ar)"/>'


# ---- Row 1: intent ----
out += band(66, 88, '1 · INTENT — voice or text input')
out += box(40, 92, 470, 54, 'skydive-voice — cascade voice loop',
           ['Silero VAD → SenseVoice-Small ASR → Qwen4 LLM → MeloTTS',
            'speech-end → first audio 1.05 s (median) · speculative-prefill bench (target ≤ 0.65 s)'],
           fill='#fef3c7', stroke='#d97706')
out += box(530, 92, 470, 54, 'instruction text  —  e.g. "Click the Save button"',
           ['plain text intent from the user or the agent planner'],
           fill='#f1f5f9', stroke='#94a3b8')
out += [arrow(512, 119, 528, 119), arrow(765, 147, 765, 180)]

# ---- Row 2: perception / streaming ----
out += band(160, 96, '2 · PERCEPTION & STREAMING · skydive-peek')
steps = [('ScreenCaptureKit frame cache', ['30 fps stream cache', 'shot 4.3 ms (was 35.4)']),
         ('AX tree first', ['258–351 ms vs OCR 467–580', 'falls back to OCR']),
         ('wait_change +', ['incremental OCR', 'static screen → 0 OCR']),
         ('StreamingSession', ['see→click 59–125 ms', 'vs 326 ms baseline'])]
for i, (ttl, ls) in enumerate(steps):
    x = 40 + i * 240
    out += box(x, 182, 222, 62, ttl, ls, title_size=11.5)
    if i < 3:
        out += [arrow(x + 222, 213, x + 238, 213)]
out += [arrow(765, 245, 765, 292)]

# ---- Row 3: grounder ----
out += band(276, 118, '3 · GROUNDER · skydive-grounder  (+ gui-style-drift: instruction-paraphrase robustness study)')
out += box(40, 296, 470, 82, 'UI-Venus-1.5-2B + recipe → 67.68% SS-Pro full · 93.95% SSv2 full',
           ['pass-1 full image → pass-2 zoom 0.40× around the point (lp1, lp2)',
            'winner-stays: accept zoom iff lp2 − lp1 > −0.10 · refusal-retry on infeasible answers',
            'no fine-tuning · Apache-2.0 base · eval scripts + results in repo'],
           fill='#eef4fb', stroke='#2563eb', title_size=11.5)
out += box(530, 296, 470, 82, 'Solfan v1 0.8B + sys prompt, gated zoom → 61.23% SS-Pro full',
           ['0.8B model · lp_thresh −0.20, zoom 0.40 · SSv2 desktop 96.11% (gated)',
            'PointerBench Pro 500: .618 gated · UI-Venus PB single .626',
            'gui-style-drift: paraphrase drift costs −9 to −11 pp'],
           fill='#ecfdf5', stroke='#059669', title_size=11.5)
out += [arrow(275, 378, 275, 406), arrow(765, 378, 765, 406)]

# ---- Row 4: agent loop ----
out += band(392, 116, '4 · MULTI-STEP AGENT LOOP · skydive-agent  (MockOS · MockOS-Hard · OSWorld harness)')
out += box(40, 412, 306, 82, 'MockOS — headless multi-app mock OS',
           ['51 tasks · best 50/51 (98.0%) · N=9: 98.5%', 'ablation: verify-done +3.9 pt',
            'planner: local Qwen4 via OpenAI-compatible API'],
           fill='#eef4fb', stroke='#4C78A8', title_size=11.5)
out += box(358, 412, 306, 82, 'MockOS-Hard — 16 hard tasks',
           ['cross-app · long chains · recovery · restraint',
            'baseline 187/192 → guard bugs fixed → 192/192 (100%)', 'small planner (Qwen3.5-0.8B): 0/16'],
           fill='#eef4fb', stroke='#4C78A8', title_size=11.5)
out += box(676, 412, 324, 82, 'OSWorld small39 harness',
           ['adapter + loop guard (osworld/)',
            'baseline 9/39 · fix1–3 = 1/26 → line stopped', 'vtplanner (glm-5.4): 0/26 — documented negative'],
           fill='#f1f5f9', stroke='#94a3b8', title_size=11.5)
out += ['<path d="M 984 213 L 1012 213 L 1012 453 L 1004 453" fill="none" stroke="#555" stroke-width="1.8" marker-end="url(#ar)"/>',
        T(1006, 333, 'action → screen change', 9, fill='#777', anchor='middle', ).replace('x="1006.0"', 'x="1006.0" transform="rotate(90 1006 333)"')]

# ---- Row 5: fleet + train ----
out += band(516, 146, '5 · FLEET & TRAINING — the machinery behind the numbers')
out += box(40, 536, 470, 112, 'skydive-fleet — orchestration & compute',
           ['7 Basalt Qwen4 endpoints on 8–12 GB consumer GPUs behind ssh tunnels',
            'basalt_watchdog (300 s): health → SYSTEM task restart + tunnel rebuild',
            'vectide_router: per-request Vectide ↔ token-plan failover · 20 s probe',
            'dashboard (fleet util, subagent tok/s) · autopilot / heartbeat / rescan · audit'],
           fill='#f5f3ff', stroke='#7c3aed', title_size=11.5)
out += box(530, 536, 470, 112, 'skydive-train — GP-relational data pipeline',
           ['v1 pilot SUCCESS → v2 PARTIAL → v3f NULL → anchor NO-GAIN → v3 STOP → UIV-LoRA NULL',
            'clean185 single: 18.92 → 28.11 (v1) / 25.41 (v2) / 21.62 (v3) / 24.32 → 29.73 (UIV-LoRA)',
            'paraphrase QA 94.2% all-3-ok · every verdict shipped as a negative result',
            'LoRA trainers + paraphrase/QA scripts + prereg/verdict docs in repo'],
           fill='#fdf2f8', stroke='#be185d', title_size=11.5)

out.append(f'<text x="24" y="{H-10}" font-size="10" fill="#6b7280">github.com/a2783187493-boop/skydive-lite · MIT · numbers are self-reported on full public splits (see each repo for protocol &amp; caveats)</text>')
out.append('</svg>')
open(os.path.join(OUT, 'system.svg'), 'w').write('\n'.join(o for o in out if o))
print('wrote charts/system.svg')