#!/usr/bin/env python3
"""
Run all baselines across Protocols A/B and produce a comparison table.

Usage:
    export OPENAI_API_KEY="sk-..."
    python run_all_baselines.py \
        --dataset .../processed/neurips/nuscenes_agent_neurips_val.json \
        --nuscenes .../data \
        --max_samples 200
"""

import os, sys, json, argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.evaluate_neurips import (
    NeurIPSEvaluator,
    SingleCamFrontBaseline, Random2CamBaseline, DeterministicCamBaseline
)


def fmt(v):
    if v is None: return '  N/A'
    return f'{v:5.1f}'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset',     required=True)
    parser.add_argument('--nuscenes',    required=True)
    parser.add_argument('--nuscenes_ver',default='v1.0-trainval')
    parser.add_argument('--max_samples', type=int, default=200)
    parser.add_argument('--out_dir',     default='results/neurips')
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ev = NeurIPSEvaluator(args.dataset, args.nuscenes, args.nuscenes_ver)

    client = None
    key = os.environ.get('OPENAI_API_KEY')
    if key:
        from openai import OpenAI
        client = OpenAI(api_key=key)

    baselines = [
        ('single_cam_front',   SingleCamFrontBaseline()),
        ('random_2cam',        Random2CamBaseline()),
        ('deterministic_cam_A', DeterministicCamBaseline(openai_client=client)),
        ('deterministic_cam_B', DeterministicCamBaseline(openai_client=client)),
    ]

    protocols = {
        'single_cam_front':    'A',
        'random_2cam':         'A',
        'deterministic_cam_A': 'A',
        'deterministic_cam_B': 'B',   # oracle cameras — shows delta
    }

    all_metrics = {}
    for name, bl in baselines:
        protocol = protocols[name]
        m = ev.run(
            bl,
            protocol=protocol,
            max_samples=args.max_samples,
            out_path=str(out_dir / f'{name}.json'),
        )
        all_metrics[name] = m

    # ── Print comparison table ────────────────────────────────────────────────
    print('\n' + '='*80)
    print('BASELINE COMPARISON TABLE')
    print('='*80)
    header = f"{'Baseline':<28} {'Proto':>5} {'Acc':>6} {'Safety':>7} {'Blind':>6} {'FNR':>5} {'CAR':>5} {'CovR':>5} {'ToolF1':>7} {'Lat':>5}"
    print(header)
    print('-'*80)

    for name, m in all_metrics.items():
        proto = protocols[name]
        row = (
            f"{name:<28} {proto:>5} "
            f"{fmt(m.get('overall_acc')):>6} "
            f"{fmt(m.get('safety_acc')):>7} "
            f"{fmt(m.get('blind_acc')):>6} "
            f"{fmt(m.get('fnr')):>5} "
            f"{fmt(m.get('car')):>5} "
            f"{fmt(m.get('camera_coverage', 0) * 100):>5} "
            f"{fmt(m.get('tool_f1', 0) * 100):>7} "
            f"{fmt(m.get('avg_latency_s')):>5}"
        )
        print(row)

    # Compute det_cam delta (Protocol A → B)
    if 'deterministic_cam_A' in all_metrics and 'deterministic_cam_B' in all_metrics:
        delta = (all_metrics['deterministic_cam_B']['overall_acc'] or 0) - \
                (all_metrics['deterministic_cam_A']['overall_acc'] or 0)
        print(f"\n  det_cam ΔA→B = {delta:+.1f}% (camera-selection gap for deterministic strategy)")

    summary_path = out_dir / 'baseline_summary.json'
    with open(summary_path, 'w') as f:
        json.dump(all_metrics, f, indent=2)
    print(f'\nSummary → {summary_path}')


if __name__ == '__main__':
    main()
