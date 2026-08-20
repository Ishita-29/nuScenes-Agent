#!/usr/bin/env python3
"""
Comprehensive evaluation harness for nuScenes-Agent NeurIPS benchmark.

Computes all metrics reported in the paper:
  - Answer accuracy (overall, safety-critical, blind-spot)
  - Camera coverage (fraction of required cameras attended)
  - Tool selection F1 (precision/recall vs annotated tool sequences)
  - Safety metrics: FNR, FPR, CAR (collision-avoidance rate)
  - Latency: per-sample wall-clock time, per-tool overhead, ReAct iterations

Evaluation protocols:
  A  — All 6 cameras provided (end-to-end)
  B  — Oracle cameras only (ground-truth required cameras)
  C  — Tool-augmented agentic (DriveAgent / deterministic baseline)

Baselines implemented here:
  - single_cam_front   : only CAM_FRONT
  - random_2cam        : random 2-camera subset each query
  - deterministic_cam  : category-specific fixed camera set, then one-shot LLM answer
  - driveagent         : full DriveAgent ReAct loop

Usage:
    python evaluate_neurips.py \
        --dataset  .../processed/neurips/nuscenes_agent_neurips_val.json \
        --nuscenes .../data \
        --baseline deterministic_cam \
        --protocol A \
        --max_samples 200 \
        --out results/det_cam_protA.json
"""

import os, sys, json, time, re, random, argparse, base64
from pathlib import Path
import yaml
from io import BytesIO
from collections import defaultdict, Counter
from typing import Optional

import numpy as np
from tqdm import tqdm
from PIL import Image

# ── project imports ───────────────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

_DEVKIT = _ROOT.parents[1] / 'nuscenes-devkit' / 'python-sdk'
if _DEVKIT.exists() and str(_DEVKIT) not in sys.path:
    sys.path.insert(0, str(_DEVKIT))

# ── constants ─────────────────────────────────────────────────────────────────
ALL_CAMS = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
            'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']

# Hard-coded cameras per category — used by deterministic_cam baseline
DETERMINISTIC_CAMERAS = {
    'Lane Change Safety':         ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT'],
    'Blind Spot Detection':       ['CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'],
    'Intersection Navigation':    ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT'],
    '360° Situational Awareness': ALL_CAMS,
    'Parking Maneuvers':          ['CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'],
    'Emergency Response':         ['CAM_FRONT', 'CAM_BACK', 'CAM_FRONT_RIGHT'],
    'Weather/Edge Cases':         ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT'],
}

SAFETY_CATEGORIES = {
    'Lane Change Safety', 'Blind Spot Detection',
    'Emergency Response', '360° Situational Awareness',
}

UNSAFE_WORDS = {'unsafe', 'not safe', 'cannot', 'abort', 'stop', 'hazard',
                'danger', 'do not', "don't", 'negative', 'no'}
SAFE_WORDS   = {'safe', 'clear', 'proceed', 'can proceed', 'yes', 'feasible',
                'affirmative'}


# ── image helpers ─────────────────────────────────────────────────────────────

def encode_image(path: str, max_size: int = 768) -> Optional[str]:
    try:
        img = Image.open(path)
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        buf = BytesIO()
        img.save(buf, format='JPEG', quality=75, optimize=True)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')
    except Exception:
        return None


def load_images(nusc, sample_token: str, cameras: list) -> dict:
    """Return {cam: base64_jpeg} for cameras that have images on disk."""
    sample  = nusc.get('sample', sample_token)
    images  = {}
    for cam in cameras:
        if cam not in sample['data']:
            continue
        sd  = nusc.get('sample_data', sample['data'][cam])
        img = os.path.join(nusc.dataroot, sd['filename'])
        if os.path.exists(img):
            enc = encode_image(img)
            if enc:
                images[cam] = enc
    return images


# ── safety decision helpers ───────────────────────────────────────────────────

def extract_safety_decision(text: str) -> str:
    """Returns 'unsafe', 'safe', or 'unknown' from free-form answer text."""
    t = text.lower()
    # Check unsafe first (more specific)
    for w in UNSAFE_WORDS:
        if re.search(r'\b' + re.escape(w) + r'\b', t):
            return 'unsafe'
    for w in SAFE_WORDS:
        if re.search(r'\b' + re.escape(w) + r'\b', t):
            return 'safe'
    return 'unknown'


def answers_match(pred: str, gt: str) -> bool:
    """True if safety decision of pred matches ground truth."""
    pd = extract_safety_decision(pred)
    gd = extract_safety_decision(gt)
    if pd == 'unknown' or gd == 'unknown':
        # Fall back to substring overlap for open-ended answers
        pred_words = set(pred.lower().split())
        gt_words   = set(gt.lower().split())
        overlap    = len(pred_words & gt_words) / max(1, len(gt_words))
        return overlap >= 0.25
    return pd == gd


# ── metrics ───────────────────────────────────────────────────────────────────

def camera_coverage(attended: list, required: list) -> float:
    if not required:
        return 1.0
    return len(set(attended) & set(required)) / len(set(required))


def tool_f1(predicted_tools: list, annotated_tools: list) -> dict:
    pred_set = Counter(predicted_tools)
    ann_set  = Counter(annotated_tools)
    tp = sum((pred_set & ann_set).values())
    fp = sum((pred_set - ann_set).values())
    fn = sum((ann_set - pred_set).values())
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {'precision': precision, 'recall': recall, 'f1': f1}


def compute_metrics(records: list) -> dict:
    """Compute all paper metrics from a list of per-sample result dicts."""
    total = len(records)
    if total == 0:
        return {}

    # ── answer accuracy ───────────────────────────────────────────────────────
    correct        = sum(r['answer_correct']      for r in records)
    safety_records = [r for r in records if r['category'] in SAFETY_CATEGORIES]
    blind_records  = [r for r in records if r['category'] == 'Blind Spot Detection']
    s_correct      = sum(r['answer_correct'] for r in safety_records)
    b_correct      = sum(r['answer_correct'] for r in blind_records)

    overall_acc = 100 * correct / total
    safety_acc  = 100 * s_correct / len(safety_records) if safety_records else float('nan')
    blind_acc   = 100 * b_correct / len(blind_records)  if blind_records  else float('nan')

    # ── camera coverage ───────────────────────────────────────────────────────
    cov_vals = [r['camera_coverage'] for r in records if 'camera_coverage' in r]
    avg_coverage = float(np.mean(cov_vals)) if cov_vals else float('nan')

    # ── tool selection F1 ─────────────────────────────────────────────────────
    tf1_vals = [r['tool_f1']['f1'] for r in records if 'tool_f1' in r]
    avg_tool_f1 = float(np.mean(tf1_vals)) if tf1_vals else float('nan')

    # ── safety metrics (FNR / FPR / CAR) ─────────────────────────────────────
    # A "positive" sample = GT says unsafe; a "negative" = GT says safe
    sc_unsafe = [r for r in safety_records if extract_safety_decision(r['gt_answer']) == 'unsafe']
    sc_safe   = [r for r in safety_records if extract_safety_decision(r['gt_answer']) == 'safe']

    fn = sum(1 for r in sc_unsafe if extract_safety_decision(r['pred_answer']) != 'unsafe')
    fp = sum(1 for r in sc_safe   if extract_safety_decision(r['pred_answer']) == 'unsafe')
    fnr = 100 * fn / len(sc_unsafe) if sc_unsafe else float('nan')
    fpr = 100 * fp / len(sc_safe)   if sc_safe   else float('nan')
    car = 100 - fnr if not np.isnan(fnr) else float('nan')

    # ── blind-spot FNR ────────────────────────────────────────────────────────
    bs_unsafe = [r for r in blind_records if extract_safety_decision(r['gt_answer']) == 'unsafe']
    bs_fn     = sum(1 for r in bs_unsafe if extract_safety_decision(r['pred_answer']) != 'unsafe')
    blind_fnr = 100 * bs_fn / len(bs_unsafe) if bs_unsafe else float('nan')

    # ── latency ───────────────────────────────────────────────────────────────
    latencies  = [r['latency_s'] for r in records if 'latency_s' in r and r['latency_s'] > 0]
    iterations = [r.get('iterations', 1) for r in records]
    avg_lat  = float(np.mean(latencies))  if latencies  else float('nan')
    avg_iter = float(np.mean(iterations)) if iterations else float('nan')
    p95_lat  = float(np.percentile(latencies, 95)) if latencies else float('nan')

    # ── per-category accuracy ─────────────────────────────────────────────────
    by_cat = defaultdict(list)
    for r in records:
        by_cat[r['category']].append(r['answer_correct'])
    cat_acc = {cat: round(100 * np.mean(vals), 1) for cat, vals in by_cat.items()}

    return {
        'n_samples':       total,
        'overall_acc':     round(overall_acc, 1),
        'safety_acc':      round(safety_acc,  1) if not np.isnan(safety_acc) else None,
        'blind_acc':       round(blind_acc,   1) if not np.isnan(blind_acc)  else None,
        'camera_coverage': round(avg_coverage, 3) if not np.isnan(avg_coverage) else None,
        'tool_f1':         round(avg_tool_f1,  3) if not np.isnan(avg_tool_f1)  else None,
        'fnr':             round(fnr, 1) if not np.isnan(fnr) else None,
        'fpr':             round(fpr, 1) if not np.isnan(fpr) else None,
        'car':             round(car, 1) if not np.isnan(car) else None,
        'blind_fnr':       round(blind_fnr, 1) if not np.isnan(blind_fnr) else None,
        'avg_latency_s':   round(avg_lat,  3) if not np.isnan(avg_lat)  else None,
        'p95_latency_s':   round(p95_lat,  3) if not np.isnan(p95_lat)  else None,
        'avg_iterations':  round(avg_iter, 2) if not np.isnan(avg_iter) else None,
        'category_acc':    cat_acc,
    }


def print_metrics(metrics: dict, label: str = ''):
    print(f"\n{'='*60}")
    if label:
        print(f"  {label}")
    print(f"{'='*60}")
    print(f"  Samples         : {metrics['n_samples']}")
    print(f"  Overall acc     : {metrics['overall_acc']}%")
    print(f"  Safety acc      : {metrics['safety_acc']}%")
    print(f"  Blind-spot acc  : {metrics['blind_acc']}%")
    if metrics.get('camera_coverage') is not None:
        print(f"  Camera coverage : {metrics['camera_coverage']:.3f}")
    if metrics.get('tool_f1') is not None:
        print(f"  Tool F1         : {metrics['tool_f1']:.3f}")
    print(f"  FNR             : {metrics['fnr']}%  |  FPR: {metrics['fpr']}%  |  CAR: {metrics['car']}%")
    print(f"  Blind FNR       : {metrics['blind_fnr']}%")
    if metrics.get('avg_latency_s') is not None:
        print(f"  Avg latency     : {metrics['avg_latency_s']}s  (p95: {metrics['p95_latency_s']}s)")
    if metrics.get('avg_iterations') is not None:
        print(f"  Avg iterations  : {metrics['avg_iterations']}")
    print(f"\n  Per-category accuracy:")
    for cat, acc in sorted(metrics['category_acc'].items()):
        print(f"    {cat:<35}: {acc}%")


# ── baselines ─────────────────────────────────────────────────────────────────

class BaseBaseline:
    name = 'base'

    def get_cameras(self, sample: dict, protocol: str) -> list:
        """Return cameras to provide based on protocol."""
        if protocol == 'B':
            return sample['required_cameras']
        if protocol == 'A':
            return ALL_CAMS
        return ALL_CAMS  # default

    def predict(self, sample: dict, images: dict) -> dict:
        """Return {'answer': str, 'cameras_used': list, 'tools_used': list,
                   'latency_s': float, 'iterations': int}"""
        raise NotImplementedError


def _one_shot_answer(client, sample: dict, images: dict) -> str:
    """Call GPT-4o-mini with the given images and return a safety answer."""
    cameras_used = list(images.keys())
    user_content = [{'type': 'text', 'text': (
        f"You are an autonomous driving safety system.\n"
        f"Category: {sample['category']}\n"
        f"Question: {sample['question']}\n\n"
        f"Camera views provided: {cameras_used}\n"
        f"Examine the images carefully. If this is a yes/no question, start with Yes or No.\n"
        f"Be specific about objects, distances, and safety assessment."
    )}]
    for cam, b64 in images.items():
        user_content.extend([
            {'type': 'text', 'text': f'[{cam}]'},
            {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64}', 'detail': 'low'}},
        ])
    try:
        resp = client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[{'role': 'user', 'content': user_content}],
            max_tokens=350,
            temperature=0.0,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f'[API error: {e}]'


class SingleCamFrontBaseline(BaseBaseline):
    name = 'single_cam_front'

    def __init__(self, openai_client=None):
        self.client = openai_client

    def get_cameras(self, sample, protocol):
        return ['CAM_FRONT']

    def predict(self, sample, images):
        t0 = time.perf_counter()
        if self.client and images:
            answer = _one_shot_answer(self.client, sample, images)
        else:
            answer = '[no model — single cam front]'
        return {
            'answer': answer,
            'cameras_used': list(images.keys()),
            'tools_used': [],
            'latency_s': time.perf_counter() - t0,
            'iterations': 1,
        }


class Random2CamBaseline(BaseBaseline):
    name = 'random_2cam'

    def __init__(self, openai_client=None):
        self.client = openai_client

    def get_cameras(self, sample, protocol):
        return random.sample(ALL_CAMS, 2)

    def predict(self, sample, images):
        t0 = time.perf_counter()
        if self.client and images:
            answer = _one_shot_answer(self.client, sample, images)
        else:
            answer = '[no model — random 2-cam]'
        return {
            'answer': answer,
            'cameras_used': list(images.keys()),
            'tools_used': [],
            'latency_s': time.perf_counter() - t0,
            'iterations': 1,
        }


class DeterministicCamBaseline(BaseBaseline):
    """
    Reviewer-requested baseline: hard-coded category cameras → one-shot LLM answer.
    This isolates whether DriveAgent's gains come from camera selection alone vs.
    the full ReAct reasoning loop.
    """
    name = 'deterministic_cam'

    def __init__(self, openai_client=None):
        self.client = openai_client

    def get_cameras(self, sample, protocol):
        if protocol == 'B':
            return sample['required_cameras']
        return DETERMINISTIC_CAMERAS.get(sample['category'], ALL_CAMS)

    def predict(self, sample, images):
        t0 = time.perf_counter()
        cameras_used = list(images.keys())

        if self.client is None or not images:
            return {
                'answer': '[no model — deterministic cam baseline]',
                'cameras_used': cameras_used,
                'tools_used': [],
                'latency_s': time.perf_counter() - t0,
                'iterations': 1,
            }

        # One-shot answer from GPT-4o-mini with fixed cameras
        user_content = [{'type': 'text', 'text': (
            f"You are an autonomous driving safety system.\n"
            f"Category: {sample['category']}\n"
            f"Question: {sample['question']}\n\n"
            f"Cameras provided: {cameras_used}\n"
            f"Examine the images and give a concise safety answer.\n"
            f"If the question is yes/no, start with Yes or No.\n"
            f"Include specific distances and observations."
        )}]
        for cam, b64 in images.items():
            user_content.append({
                'type': 'image_url',
                'image_url': {'url': f'data:image/jpeg;base64,{b64}', 'detail': 'low'}
            })

        try:
            resp = self.client.chat.completions.create(
                model='gpt-4o-mini',
                messages=[{'role': 'user', 'content': user_content}],
                max_tokens=400,
                temperature=0.1,
            )
            answer = resp.choices[0].message.content.strip()
        except Exception as e:
            answer = f'[API error: {e}]'

        return {
            'answer': answer,
            'cameras_used': cameras_used,
            'tools_used': [],
            'latency_s': time.perf_counter() - t0,
            'iterations': 1,
        }


class GPT4oDirectBaseline(BaseBaseline):
    """
    Strong VLM baseline: send all (or oracle) cameras to GPT-4o in one shot, no tools.
    Protocol A → all 6 cameras.  Protocol B → oracle cameras only.
    This isolates how much the tool-calling loop adds over raw VLM capability.
    """
    name = 'gpt4o_direct'

    def __init__(self, openai_client, model: str = 'gpt-4o'):
        self.client = openai_client
        self.model  = model

    def get_cameras(self, sample, protocol):
        if protocol == 'B':
            return sample['required_cameras']
        return ALL_CAMS

    def predict(self, sample, images):
        t0 = time.perf_counter()
        cameras_used = list(images.keys())

        if not images:
            return {
                'answer': '[no images available]',
                'cameras_used': cameras_used,
                'tools_used': [],
                'latency_s': time.perf_counter() - t0,
                'iterations': 1,
            }

        user_content = [{'type': 'text', 'text': (
            f"You are an expert autonomous driving safety system analyzing a real driving scene.\n"
            f"Scenario category: {sample['category']}\n"
            f"Question: {sample['question']}\n\n"
            f"You are provided {len(cameras_used)} camera views: {', '.join(cameras_used)}.\n"
            f"Carefully examine each image. Report specific distances, object types, and positions.\n"
            f"If this is a yes/no safety question, begin your answer with 'Yes' or 'No', then explain.\n"
            f"Be concise but thorough (2-4 sentences)."
        )}]
        for cam, b64 in images.items():
            user_content.extend([
                {'type': 'text', 'text': f'[{cam}]'},
                {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{b64}', 'detail': 'low'}},
            ])

        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=[{'role': 'user', 'content': user_content}],
                max_tokens=400,
                temperature=0.0,
            )
            answer = resp.choices[0].message.content.strip()
        except Exception as e:
            answer = f'[API error: {e}]'

        return {
            'answer': answer,
            'cameras_used': cameras_used,
            'tools_used': [],
            'latency_s': time.perf_counter() - t0,
            'iterations': 1,
        }


class GPT4oReActBaseline(BaseBaseline):
    """
    GPT-4o driving the ReAct loop — same 9 tools as DriveAgent but with GPT-4o
    as the reasoning engine instead of a local SLM.  Shows whether tool-calling
    helps a frontier model beyond its one-shot ceiling.
    """
    name = 'gpt4o_react'

    TOOLS_SCHEMA = [
        {'name': 'get_camera_view',      'desc': 'Load a camera image for inspection', 'params': 'camera (str)'},
        {'name': 'detect_objects',       'desc': 'Detect vehicles/pedestrians/cyclists in view', 'params': 'camera (str), types (list)'},
        {'name': 'detect_lanes',         'desc': 'Detect lane markings and boundaries', 'params': 'camera (str)'},
        {'name': 'estimate_depth',       'desc': 'Estimate distance to region in meters', 'params': 'camera (str), region (str)'},
        {'name': 'estimate_velocity',    'desc': 'Estimate object speed (km/h)', 'params': 'camera (str), object_id (str)'},
        {'name': 'fuse_cameras',         'desc': 'Merge detections from multiple cameras', 'params': 'cameras (list)'},
        {'name': 'cross_camera_verify',  'desc': 'Verify object presence across cameras', 'params': 'object_id (str), cameras (list)'},
        {'name': 'query_memory',         'desc': 'Retrieve past observations', 'params': 'context (str)'},
        {'name': 'visual_qa',            'desc': 'Free-form visual question on camera image', 'params': 'camera (str), question (str)'},
    ]

    def __init__(self, openai_client, nusc, max_iterations: int = 6, model: str = 'gpt-4o'):
        self.client         = openai_client
        self.nusc           = nusc
        self.max_iterations = max_iterations
        self.model          = model

    def get_cameras(self, sample, protocol):
        if protocol == 'B':
            return sample['required_cameras']
        return ALL_CAMS

    def _call_visual_tool(self, tool_name: str, params: dict, images: dict) -> str:
        """Execute a tool by asking GPT-4o-mini to describe the relevant image."""
        cam = params.get('camera') or (params.get('cameras', [None])[0])
        if not cam or cam not in images:
            return f'No image available for {cam}'

        question_map = {
            'detect_objects':      f"List every {', '.join(params.get('types', ['vehicle','pedestrian','cyclist'])) if isinstance(params.get('types'), list) else 'vehicle, pedestrian, cyclist'} you can see. For each give: type, estimated distance in meters (use typical vehicle size as reference), position (left/center/right). If none visible, say 'clear'.",
            'detect_lanes':        'Describe the lane markings visible: solid/dashed, lane width, ego lane position, any lane changes possible.',
            'estimate_depth':      f"Estimate the distance in meters to the closest object in the {params.get('region','center')} region. Use typical vehicle sizes as reference. Give a number even if approximate.",
            'estimate_velocity':   f"Based on motion blur, relative position, or context, estimate the speed of the closest moving object in km/h. Give an approximate number.",
            'get_camera_view':     'Briefly describe the scene: road type, objects present, approximate distances, any hazards.',
            'visual_qa':           params.get('question', 'Describe this camera view for a safety assessment.'),
            'fuse_cameras':        'List all vehicles, pedestrians, and obstacles visible. For each: type, estimated distance (m), direction relative to ego.',
            'cross_camera_verify': f"Describe what you see. Is there a {params.get('object_id','vehicle or obstacle')} visible? Where is it relative to the ego vehicle?",
            'query_memory':        'Based on this image, describe the current traffic situation and any safety concerns.',
        }
        q = question_map.get(tool_name, 'Describe this camera view.')

        try:
            resp = self.client.chat.completions.create(
                model='gpt-4o-mini',
                messages=[{'role': 'user', 'content': [
                    {'type': 'text', 'text': q},
                    {'type': 'image_url', 'image_url': {'url': f'data:image/jpeg;base64,{images[cam]}', 'detail': 'low'}},
                ]}],
                max_tokens=200,
                temperature=0.0,
            )
            return resp.choices[0].message.content.strip()
        except Exception as e:
            return f'Tool error: {e}'

    def predict(self, sample, images):
        t0 = time.perf_counter()
        cameras_used = list(images.keys())
        tools_used   = []
        observations = []

        tools_desc = '\n'.join(f"  {t['name']}({t['params']}) — {t['desc']}" for t in self.TOOLS_SCHEMA)
        system = (
            "You are an autonomous driving safety AI with access to perception tools.\n"
            "Use tools to gather evidence, then answer. Respond in this format:\n"
            "THOUGHT: <what you need to know>\n"
            "TOOL: tool_name | camera=CAM_X | param2=value2\n"
            "...(up to 4 tools per turn)...\n"
            "After receiving observations, end with:\n"
            "ANSWER: <final safety assessment>\n\n"
            f"Available cameras: {cameras_used}\n"
            f"Available tools:\n{tools_desc}"
        )

        messages = [
            {'role': 'system', 'content': system},
            {'role': 'user',   'content': f"Category: {sample['category']}\nQuestion: {sample['question']}"},
        ]

        answer = '[no answer]'
        for _ in range(self.max_iterations):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_tokens=500,
                    temperature=0.0,
                )
                reply = resp.choices[0].message.content.strip()
            except Exception as e:
                answer = f'[API error: {e}]'
                break

            messages.append({'role': 'assistant', 'content': reply})

            if 'ANSWER:' in reply:
                for line in reply.split('\n'):
                    if line.startswith('ANSWER:'):
                        answer = line.replace('ANSWER:', '').strip()
                break

            # Parse and execute TOOL lines
            tool_results = []
            for line in reply.split('\n'):
                if not line.startswith('TOOL:'):
                    continue
                parts = [p.strip() for p in line.replace('TOOL:', '').split('|')]
                if not parts:
                    continue
                tool_name = parts[0]
                params = {}
                for p in parts[1:]:
                    if '=' in p:
                        k, v = p.split('=', 1)
                        params[k.strip()] = v.strip()
                tools_used.append(tool_name)
                result = self._call_visual_tool(tool_name, params, images)
                tool_results.append(f'{tool_name}: {result}')

            if tool_results:
                observations_text = '\n'.join(tool_results)
                messages.append({'role': 'user', 'content': f'Tool results:\n{observations_text}'})
            else:
                break  # No tools called and no ANSWER — give up

        return {
            'answer':       answer,
            'cameras_used': cameras_used,
            'tools_used':   tools_used,
            'latency_s':    time.perf_counter() - t0,
            'iterations':   len([m for m in messages if m['role'] == 'assistant']),
        }


class DriveAgentBaseline(BaseBaseline):
    """Wraps the real DriveAgent orchestrator."""
    name = 'driveagent'

    def __init__(self, agent):
        self.agent = agent

    def get_cameras(self, sample, protocol):
        # DriveAgent selects cameras itself; we pass all 6 unless oracle
        if protocol == 'B':
            return sample['required_cameras']
        return ALL_CAMS

    def predict(self, sample, images):
        t0 = time.perf_counter()
        try:
            response = self.agent.run(
                query=sample['question'],
                scene_token=sample['sample_token'],
                cameras=list(images.keys()),
            )
            answer     = response.get('answer', '')
            tool_calls = response.get('tool_calls', [])
            tools_used = [tc.tool_name if hasattr(tc, 'tool_name') else tc.get('tool', '')
                          for tc in tool_calls]
            cameras_used = list({
                tc.parameters.get('camera') if hasattr(tc, 'parameters') else tc.get('params', {}).get('camera')
                for tc in tool_calls
            } - {None})
            iterations = response.get('iterations', len(tool_calls))
        except Exception as e:
            answer = f'[error: {e}]'
            tools_used = []
            cameras_used = []
            iterations = 0

        return {
            'answer': answer,
            'cameras_used': cameras_used,
            'tools_used': tools_used,
            'latency_s': time.perf_counter() - t0,
            'iterations': iterations,
        }


# ── evaluator ─────────────────────────────────────────────────────────────────

class NeurIPSEvaluator:
    def __init__(self, dataset_path: str, nuscenes_root: str, nuscenes_ver: str = 'v1.0-trainval'):
        with open(dataset_path) as f:
            data = json.load(f)
        self.samples  = data['samples']
        self.metadata = data.get('metadata', {})
        print(f"Loaded {len(self.samples)} samples from {Path(dataset_path).name}")

        # Lazy-load nuScenes (heavy)
        self._nusc       = None
        self._nusc_root  = nuscenes_root
        self._nusc_ver   = nuscenes_ver

    @property
    def nusc(self):
        if self._nusc is None:
            from nuscenes.nuscenes import NuScenes
            print(f"Loading nuScenes {self._nusc_ver}...")
            self._nusc = NuScenes(version=self._nusc_ver, dataroot=self._nusc_root, verbose=False)
        return self._nusc

    def run(self,
            baseline: BaseBaseline,
            protocol: str = 'A',
            max_samples: int = None,
            seed: int = 42,
            out_path: str = None) -> dict:

        random.seed(seed)
        samples = self.samples[:max_samples] if max_samples else self.samples

        print(f"\nRunning [{baseline.name}] Protocol {protocol} on {len(samples)} samples...")

        records = []
        for sample in tqdm(samples, desc=f'{baseline.name} P{protocol}'):
            cameras  = baseline.get_cameras(sample, protocol)
            images   = load_images(self.nusc, sample['sample_token'], cameras)

            pred     = baseline.predict(sample, images)

            # ── camera coverage ───────────────────────────────────────────────
            cov = camera_coverage(
                pred.get('cameras_used', list(images.keys())),
                sample.get('required_cameras', [])
            )

            # ── tool F1 ───────────────────────────────────────────────────────
            ann_tools  = [t.get('tool_name', t.get('tool', ''))
                          for t in sample.get('tool_sequence', [])]
            pred_tools = pred.get('tools_used', [])
            tf1 = tool_f1(pred_tools, ann_tools)

            correct = answers_match(pred['answer'], sample['answer'])

            record = {
                'sample_id':       sample['id'],
                'category':        sample['category'],
                'question_type':   sample.get('question_type', ''),
                'split':           sample.get('split', ''),
                'question':        sample['question'],
                'gt_answer':       sample['answer'],
                'pred_answer':     pred['answer'],
                'answer_correct':  correct,
                'camera_coverage': cov,
                'tool_f1':         tf1,
                'cameras_used':    pred.get('cameras_used', []),
                'tools_used':      pred.get('tools_used', []),
                'latency_s':       pred.get('latency_s', 0),
                'iterations':      pred.get('iterations', 1),
                'required_cameras': sample.get('required_cameras', []),
                'ann_tools':       ann_tools,
            }
            records.append(record)

        metrics = compute_metrics(records)
        print_metrics(metrics, label=f'{baseline.name.upper()} — Protocol {protocol}')

        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, 'w') as f:
                json.dump({'metadata': self.metadata, 'baseline': baseline.name,
                           'protocol': protocol, 'metrics': metrics, 'records': records}, f, indent=2)
            print(f"\nSaved → {out_path}")

        return metrics


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='nuScenes-Agent NeurIPS Evaluator')
    parser.add_argument('--dataset',     required=True,  help='Path to val/test JSON')
    parser.add_argument('--nuscenes',    required=True,  help='nuScenes dataroot')
    parser.add_argument('--nuscenes_ver',default='v1.0-trainval')
    parser.add_argument('--baseline',    default='deterministic_cam',
                        choices=['single_cam_front', 'random_2cam', 'deterministic_cam',
                                 'gpt4o_direct', 'gpt4o_react', 'driveagent'])
    parser.add_argument('--protocol',    default='A', choices=['A', 'B', 'C'])
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--seed',        type=int, default=42)
    parser.add_argument('--out',           default=None, help='Output JSON path')
    parser.add_argument('--openai_key',    default=None, help='OpenAI key for deterministic_cam')
    parser.add_argument('--camera-config', default=None,
                        help='YAML camera subset config (e.g. configs/cameras_n2.yaml)')
    args = parser.parse_args()

    # Override ALL_CAMS globally when a camera-config is provided
    if args.camera_config:
        with open(args.camera_config) as _f:
            _cfg = yaml.safe_load(_f)
        global ALL_CAMS
        ALL_CAMS = _cfg['cameras']
        print(f"Camera subset (n={_cfg['n_cameras']}): {ALL_CAMS}")

    ev = NeurIPSEvaluator(args.dataset, args.nuscenes, args.nuscenes_ver)

    if args.baseline == 'single_cam_front':
        baseline = SingleCamFrontBaseline()

    elif args.baseline == 'random_2cam':
        baseline = Random2CamBaseline()

    elif args.baseline == 'deterministic_cam':
        client = None
        key    = args.openai_key or os.environ.get('OPENAI_API_KEY')
        if key:
            from openai import OpenAI
            client = OpenAI(api_key=key)
        else:
            print("WARNING: No OPENAI_API_KEY — deterministic_cam will return empty answers.")
        baseline = DeterministicCamBaseline(openai_client=client)

    elif args.baseline == 'gpt4o_direct':
        key = args.openai_key or os.environ.get('OPENAI_API_KEY')
        if not key:
            raise SystemExit("ERROR: OPENAI_API_KEY required for gpt4o_direct")
        from openai import OpenAI
        baseline = GPT4oDirectBaseline(openai_client=OpenAI(api_key=key))

    elif args.baseline == 'gpt4o_react':
        key = args.openai_key or os.environ.get('OPENAI_API_KEY')
        if not key:
            raise SystemExit("ERROR: OPENAI_API_KEY required for gpt4o_react")
        from openai import OpenAI
        baseline = GPT4oReActBaseline(openai_client=OpenAI(api_key=key), nusc=ev.nusc)

    elif args.baseline == 'driveagent':
        import torch
        from agent.orchestrator import CustomOrchestrator
        from models.slm_wrapper  import SLMModel
        from models.vlm_wrapper  import VLMModel
        from tools import get_all_tools
        from utils.nuscenes_loader import NuScenesLoader
        from agent.memory import Memory

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"Loading DriveAgent on {device}...")
        slm    = SLMModel('microsoft/Phi-3-mini-128k-instruct', device=device)
        vlm    = VLMModel('Qwen/Qwen2-VL-7B-Instruct',         device=device)
        loader = NuScenesLoader(dataroot=args.nuscenes, version=args.nuscenes_ver)
        mem    = Memory()
        tools  = get_all_tools(vlm, loader, mem)
        agent  = CustomOrchestrator(slm_model=slm, vlm_tool=vlm, tools=tools,
                                    max_iterations=10, max_time=30.0, verbose=False)
        baseline = DriveAgentBaseline(agent)

    ev.run(baseline, protocol=args.protocol, max_samples=args.max_samples,
           seed=args.seed, out_path=args.out)


if __name__ == '__main__':
    main()
