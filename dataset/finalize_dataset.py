#!/usr/bin/env python3
"""
Finalize the nuScenes-Agent dataset from checkpoint.jsonl.

Caps each category to its open/closed target, producing exactly 5,000 balanced
samples with 50/50 open/closed. Assigns scene-disjoint splits, then writes the
train/val/test/full JSON files.

Usage:
    python3 finalize_dataset.py [--check]
        --check : show counts only, don't write files
"""

import json, argparse, random
from pathlib import Path
from collections import defaultdict, Counter

CKPT  = Path('/data/ishita_workspace/nuscenes-project/nuscenes-agent-dataset/processed/neurips/checkpoint.jsonl')
OUT   = Path('/data/ishita_workspace/nuscenes-project/nuscenes-agent-dataset/processed/neurips')

CATEGORY_TARGETS = {
    'Lane Change Safety':         {'open': 375, 'closed': 375},
    'Blind Spot Detection':       {'open': 375, 'closed': 375},
    'Intersection Navigation':    {'open': 350, 'closed': 350},
    '360° Situational Awareness': {'open': 350, 'closed': 350},
    'Parking Maneuvers':          {'open': 350, 'closed': 350},
    'Emergency Response':         {'open': 350, 'closed': 350},
    'Weather/Edge Cases':         {'open': 350, 'closed': 350},
}

SPLIT_RATIOS = {'train': 0.70, 'val': 0.15, 'test': 0.15}


def load_checkpoint():
    samples = []
    with open(CKPT) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return samples


def cap_samples(samples):
    """Select up to target count per category/type, prefer higher quality scores."""
    buckets = defaultdict(list)
    for s in samples:
        buckets[(s['category'], s['question_type'])].append(s)

    selected = []
    for (cat, qt), tgt in [(k, CATEGORY_TARGETS[k[0]][k[1]])
                            for k in buckets]:
        pool = buckets[(cat, qt)]
        pool.sort(key=lambda s: s.get('quality_score', 0), reverse=True)
        selected.extend(pool[:tgt])
    return selected


def reassign_splits(samples):
    """Scene-disjoint split: group by scene, then stratify by location."""
    scene_to_samples = defaultdict(list)
    for s in samples:
        scene_to_samples[s['scene_name']].append(s)

    scenes = list(scene_to_samples.keys())
    random.seed(42)
    random.shuffle(scenes)

    # Stratify by location
    loc_scenes = defaultdict(list)
    for sc in scenes:
        loc = scene_to_samples[sc][0]['location']
        loc_scenes[loc].append(sc)

    train_scenes, val_scenes, test_scenes = set(), set(), set()
    for loc, sc_list in loc_scenes.items():
        n = len(sc_list)
        n_val  = max(1, round(n * SPLIT_RATIOS['val']))
        n_test = max(1, round(n * SPLIT_RATIOS['test']))
        n_train = n - n_val - n_test
        train_scenes.update(sc_list[:n_train])
        val_scenes.update(sc_list[n_train:n_train + n_val])
        test_scenes.update(sc_list[n_train + n_val:])

    for s in samples:
        sc = s['scene_name']
        if sc in train_scenes:
            s['split'] = 'train'
        elif sc in val_scenes:
            s['split'] = 'val'
        else:
            s['split'] = 'test'

    return samples


def save(samples):
    from collections import Counter as C
    splits = defaultdict(list)
    for s in samples:
        splits[s['split']].append(s)

    cats  = C(s['category'] for s in samples)
    locs  = C(s['location'] for s in samples)
    conds = C(s.get('scene_condition', 'clear') for s in samples)
    qtypes = C(s['question_type'] for s in samples)
    avg_tools = sum(len(s['tool_sequence']) for s in samples) / max(1, len(samples))
    avg_cams  = sum(len(s['required_cameras']) for s in samples) / max(1, len(samples))
    avg_qs    = sum(s['quality_score'] for s in samples) / max(1, len(samples))

    base_meta = {
        'dataset': 'nuScenes-Agent',
        'version': '1.0.0',
        'source': 'nuScenes v1.0-trainval',
        'split_method': 'scene-disjoint, geographically stratified',
        'locations': dict(locs),
        'conditions': dict(conds),
        'question_type_distribution': dict(qtypes),
        'avg_tools_per_sample': round(avg_tools, 2),
        'avg_cameras_per_sample': round(avg_cams, 2),
        'avg_quality_score': round(avg_qs, 3),
        'category_distribution': dict(cats),
        'split_distribution': {sp: len(sl) for sp, sl in splits.items()},
    }

    full_path = OUT / 'nuscenes_agent_neurips_full.json'
    with open(full_path, 'w') as f:
        json.dump({'metadata': {**base_meta, 'total_samples': len(samples), 'split': 'all'},
                   'samples': samples}, f, indent=2)
    print(f"  Written: {full_path} ({len(samples)} samples)")

    for sp_name, sp_samples in splits.items():
        path = OUT / f'nuscenes_agent_neurips_{sp_name}.json'
        with open(path, 'w') as f:
            json.dump({'metadata': {**base_meta, 'total_samples': len(sp_samples), 'split': sp_name},
                       'samples': sp_samples}, f, indent=2)
        print(f"  Written: {path} ({len(sp_samples)} samples)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check', action='store_true', help='Show counts only, do not write files')
    args = parser.parse_args()

    samples = load_checkpoint()
    print(f"Checkpoint: {len(samples)} samples")

    # Show current counts vs targets
    buckets = defaultdict(lambda: defaultdict(int))
    for s in samples:
        buckets[s['category']][s['question_type']] += 1

    total_gap = 0
    print(f"\n{'Category':<30} {'Open':>6} {'Closed':>8} {'O-Tgt':>7} {'C-Tgt':>7} {'O-Gap':>7} {'C-Gap':>7}")
    print("-" * 75)
    for cat, tgts in CATEGORY_TARGETS.items():
        o = buckets[cat]['open']
        c = buckets[cat]['closed']
        og = tgts['open'] - o
        cg = tgts['closed'] - c
        total_gap += max(0, og) + max(0, cg)
        print(f"{cat:<30} {o:>6} {c:>8} {tgts['open']:>7} {tgts['closed']:>7} {og:>+7} {cg:>+7}")
    print("-" * 75)
    print(f"Still needed: {total_gap} samples")

    if total_gap > 0:
        print(f"\nWARNING: {total_gap} samples still below target — run generation first.")
        if not args.check:
            print("Run with --check to inspect only, or fix generation deficit first.")

    if args.check:
        return

    # Cap to targets (prefer higher quality_score)
    selected = cap_samples(samples)
    print(f"\nAfter capping: {len(selected)} samples")

    qt = Counter(s['question_type'] for s in selected)
    print(f"  open={qt['open']}, closed={qt['closed']}")

    # Reassign scene-disjoint splits
    selected = reassign_splits(selected)
    sp = Counter(s['split'] for s in selected)
    print(f"  train={sp['train']}, val={sp['val']}, test={sp['test']}")

    # Save
    save(selected)
    print("\nDone.")


if __name__ == '__main__':
    main()
