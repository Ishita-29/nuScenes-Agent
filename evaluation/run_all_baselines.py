#!/usr/bin/env python3
"""
Run all baselines across Protocols A/B and produce the paper comparison table.

Baselines (in order):
  1. single_cam_front    — only CAM_FRONT, no model (lower bound)
  2. random_2cam         — random 2-camera subset (random baseline)
  3. det_cam+mini (A)    — deterministic cameras, GPT-4o-mini, Protocol A
  4. det_cam+mini (B)    — deterministic cameras, GPT-4o-mini, Protocol B (oracle cams)
  5. gpt4o_direct (A)    — all 6 cameras → GPT-4o one-shot, no tools
  6. gpt4o_direct (B)    — oracle cameras → GPT-4o one-shot, no tools
  7. gpt4o_react  (A)    — GPT-4o drives ReAct loop with 9 tools (our agent variant)

Usage:
    export OPENAI_API_KEY="sk-..."
    python run_all_baselines.py \
        --dataset .../processed/neurips/nuscenes_agent_neurips_val.json \
        --nuscenes /path/to/nuscenes/data \
        --max_samples 200
"""

import os, sys, json, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.evaluate_neurips import (
    NeurIPSEvaluator,
    SingleCamFrontBaseline, Random2CamBaseline,
    DeterministicCamBaseline, GPT4oDirectBaseline, GPT4oReActBaseline,
)


def fmt(v):
    if v is None:
        return '  N/A'
    return f'{v:5.1f}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',      required=True,  help='Path to val/test JSON')
    parser.add_argument('--nuscenes',     required=True,  help='nuScenes dataroot')
    parser.add_argument('--nuscenes_ver', default='v1.0-trainval')
    parser.add_argument('--max_samples',  type=int, default=200)
    parser.add_argument('--out_dir',      default='results/neurips')
    parser.add_argument('--skip_react',   action='store_true',
                        help='Skip gpt4o_react (slow/costly) for quick runs')
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ev = NeurIPSEvaluator(args.dataset, args.nuscenes, args.nuscenes_ver)

    key = os.environ.get('OPENAI_API_KEY')
    client = None
    if key:
        from openai import OpenAI
        client = OpenAI(api_key=key)
    else:
        print("WARNING: OPENAI_API_KEY not set — GPT-4o baselines will be skipped.")

    # ── Define all baseline/protocol pairs ───────────────────────────────────
    runs = [
        # (display_name, baseline_obj, protocol)
        ('single_cam_front',    SingleCamFrontBaseline(openai_client=client),    'A'),
        ('random_2cam',         Random2CamBaseline(openai_client=client),        'A'),
        ('det_cam+mini  (A)',   DeterministicCamBaseline(openai_client=client),  'A'),
        ('det_cam+mini  (B)',   DeterministicCamBaseline(openai_client=client),  'B'),
        ('gpt4o_direct  (A)',   GPT4oDirectBaseline(openai_client=client) if client else None, 'A'),
        ('gpt4o_direct  (B)',   GPT4oDirectBaseline(openai_client=client) if client else None, 'B'),
    ]
    if not args.skip_react and client:
        runs.append(
            ('gpt4o_react   (A)', GPT4oReActBaseline(openai_client=client, nusc=ev.nusc), 'A'),
        )

    # ── Run each baseline ─────────────────────────────────────────────────────
    all_metrics = {}
    for name, baseline, protocol in runs:
        if baseline is None:
            print(f"\nSkipping {name} — no OpenAI key.")
            continue
        m = ev.run(
            baseline,
            protocol=protocol,
            max_samples=args.max_samples,
            out_path=str(out_dir / f'{name.replace(" ", "_").replace("(","").replace(")","")}.json'),
        )
        all_metrics[name] = (m, protocol)

    # ── Print comparison table ────────────────────────────────────────────────
    print('\n' + '=' * 90)
    print('  nuScenes-Agent — BASELINE COMPARISON TABLE')
    print('=' * 90)
    header = (
        f"{'Baseline':<22} {'P':>2} {'Acc%':>6} {'Safety%':>8} {'Blind%':>7} "
        f"{'FNR%':>6} {'CAR%':>6} {'CamCov':>7} {'ToolF1':>7} {'Lat(s)':>7}"
    )
    print(header)
    print('-' * 90)

    for name, (m, proto) in all_metrics.items():
        cov = m.get('camera_coverage')
        tf1 = m.get('tool_f1')
        row = (
            f"{name:<22} {proto:>2} "
            f"{fmt(m.get('overall_acc')):>6} "
            f"{fmt(m.get('safety_acc')):>8} "
            f"{fmt(m.get('blind_acc')):>7} "
            f"{fmt(m.get('fnr')):>6} "
            f"{fmt(m.get('car')):>6} "
            f"{fmt(cov * 100 if cov is not None else None):>7} "
            f"{fmt(tf1 * 100 if tf1 is not None else None):>7} "
            f"{fmt(m.get('avg_latency_s')):>7}"
        )
        print(row)

    print('=' * 90)

    # ── Key deltas ────────────────────────────────────────────────────────────
    def acc(name):
        return (all_metrics.get(name, ({}, ''))[0] or {}).get('overall_acc')

    if acc('gpt4o_direct  (A)') and acc('gpt4o_direct  (B)'):
        delta = acc('gpt4o_direct  (B)') - acc('gpt4o_direct  (A)')
        print(f"\n  Camera-selection gap (GPT-4o direct A→B) : {delta:+.1f}%")

    if acc('gpt4o_direct  (A)') and acc('gpt4o_react   (A)'):
        delta = acc('gpt4o_react   (A)') - acc('gpt4o_direct  (A)')
        print(f"  Tool-calling gain  (direct→react, Proto A): {delta:+.1f}%")

    if acc('det_cam+mini  (A)') and acc('det_cam+mini  (B)'):
        delta = acc('det_cam+mini  (B)') - acc('det_cam+mini  (A)')
        print(f"  Camera-selection gap (det_cam+mini A→B)   : {delta:+.1f}%")

    # ── Save summary ──────────────────────────────────────────────────────────
    summary = {name: m for name, (m, _) in all_metrics.items()}
    summary_path = out_dir / 'baseline_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\nFull results → {summary_path}')


if __name__ == '__main__':
    main()
