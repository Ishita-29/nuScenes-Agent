#!/usr/bin/env python3
"""
nuScenes-Agent NeurIPS Dataset Generator v3 — Two-Pass Generation
==================================================================
High-quality, annotation-grounded QA dataset from nuScenes v1.0-trainval.

Two-pass generation (key improvement over v2):
  Pass 1 — Question only (annotations, NO images):
    GPT reads ground-truth object positions and writes a genuine safety question
    that requires visual inspection to answer. No images means GPT cannot shortcut
    by writing a question it already knows the answer to.

  Pass 2 — Answer + tool sequence (question + images, NO pre-written answer):
    GPT sees the question and camera images. It must actually look at the images
    to describe what each camera shows, then generate the tool sequence and
    safety conclusion. Answer is image-grounded, not annotation-templated.

Other fixes (from v2):
  - Proper camera projection via nuScenes calibration (not angle heuristic)
  - Stratified split by geographic location (Boston/Singapore balanced)
  - Weather/night frames from real scene descriptions (165 rain, 83 night scenes)
  - 360° Situational Awareness sends all 6 camera images
  - Tool sequence validated for logic (order, duplicates, camera consistency)
  - Question diversity enforced (no duplicate question stems per category)
  - Fair frame queue (shuffled order, +20% backup pool per category)

Cost estimate: ~$16–20 for 10,000 samples (two API calls each)
Time estimate: ~8–10 hours with 5 async workers

Usage:
    export OPENAI_API_KEY="sk-..."
    python3 generate_neurips_dataset.py [--workers 5]

Output:
    processed/neurips/
        nuscenes_agent_neurips_train.json
        nuscenes_agent_neurips_val.json
        nuscenes_agent_neurips_test.json
        nuscenes_agent_neurips_full.json
        generation_log.jsonl
"""

import os, sys, json, asyncio, base64, math, random, time, argparse, re, logging
from pathlib import Path
from io import BytesIO
from collections import defaultdict, Counter
from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
from pyquaternion import Quaternion
from openai import AsyncOpenAI
from PIL import Image
import tqdm as _tqdm

_DEVKIT = Path(__file__).resolve().parents[1] / 'nuscenes-devkit' / 'python-sdk'
if _DEVKIT.exists() and str(_DEVKIT) not in sys.path:
    sys.path.insert(0, str(_DEVKIT))
from nuscenes.nuscenes import NuScenes

# ── Paths ─────────────────────────────────────────────────────────────────────
NUSCENES_ROOT = '/data/ishita_workspace/nuscenes-project/data'
NUSCENES_VER  = 'v1.0-trainval'
OUT_DIR   = Path('/data/ishita_workspace/nuscenes-project/nuscenes-agent-dataset/processed/neurips')
LOG_FILE  = OUT_DIR / 'generation_log.jsonl'
CKPT_FILE = OUT_DIR / 'checkpoint.jsonl'   # append-only, one sample per line
CKPT_EVERY = 50                             # flush checkpoint every N successful samples

# ── Dataset config ─────────────────────────────────────────────────────────────
TARGET_TOTAL = 5_000
SPLIT_RATIOS = {'train': 0.70, 'val': 0.15, 'test': 0.15}
MAX_WORKERS  = 5
RETRY_LIMIT  = 4
RATE_SLEEP   = 0.8

# Target: exactly 5,000 samples, balanced 50/50 open/closed
# LCS and BSD get 750 (375+375) as the primary multi-camera categories
# All others get 700 (350+350)
# Total: 2×750 + 5×700 = 1500 + 3500 = 5,000
CATEGORY_TARGETS = {
    'Lane Change Safety':         {'open': 375, 'closed': 375},   # 750
    'Blind Spot Detection':       {'open': 375, 'closed': 375},   # 750
    'Intersection Navigation':    {'open': 350, 'closed': 350},   # 700
    '360° Situational Awareness': {'open': 350, 'closed': 350},   # 700
    'Parking Maneuvers':          {'open': 350, 'closed': 350},   # 700
    'Emergency Response':         {'open': 350, 'closed': 350},   # 700
    'Weather/Edge Cases':         {'open': 350, 'closed': 350},   # 700
}

SUBCATEGORIES = {
    'Lane Change Safety':         ['Lane-Merge', 'Highway-Change', 'Blind-Merge', 'Adjacent-Lane', 'Cut-In'],
    'Blind Spot Detection':       ['Motorcycle-Blind', 'Cyclist-Blind', 'Truck-Blind', 'Pedestrian-Blind', 'Vehicle-Trailing'],
    'Intersection Navigation':    ['4-Way-Stop', 'Roundabout', 'T-Junction', 'Unprotected-Left', 'Pedestrian-Crossing'],
    '360° Situational Awareness': ['Dense-Traffic', 'Multi-Hazard', 'Lane-Width', 'Following-Distance', 'Scene-Summary'],
    'Parking Maneuvers':          ['Parallel-Park', 'Reverse-Park', 'Tight-Space', 'Angled-Park', 'Obstacle-Clearance'],
    'Emergency Response':         ['Emergency-Vehicle', 'Sudden-Obstacle', 'Collision-Avoidance', 'Hard-Brake', 'Road-Hazard'],
    'Weather/Edge Cases':         ['Heavy-Rain', 'Night-Driving', 'Sun-Glare', 'Fog', 'Low-Visibility'],
}

# Cameras to send to GPT per category (360° gets all 6)
CATEGORY_CAMERAS = {
    'Lane Change Safety':         ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT'],
    'Blind Spot Detection':       ['CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'],
    'Intersection Navigation':    ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT'],
    '360° Situational Awareness': ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
                                   'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'],
    'Parking Maneuvers':          ['CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT'],
    'Emergency Response':         ['CAM_FRONT', 'CAM_BACK', 'CAM_FRONT_RIGHT'],
    'Weather/Edge Cases':         ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT'],
}

ALL_CAMS = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT',
            'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
VALID_CAMS = set(ALL_CAMS)

VALID_TOOLS = {
    'get_camera_view', 'detect_objects', 'detect_lanes', 'estimate_depth',
    'estimate_velocity', 'fuse_cameras', 'cross_camera_verify',
    'query_memory', 'visual_qa', 'detect_traffic_signs', 'verify_consistency',
}

PERCEPTION_TOOLS = {'get_camera_view', 'detect_objects', 'detect_lanes', 'detect_traffic_signs'}
DIFFICULTIES = ['easy', 'medium', 'hard']

# Weather keyword sets matched against scene['description'].lower()
RAIN_KW  = {'rain', 'wet', 'drizzle', 'rainy', 'shower'}
NIGHT_KW = {'night', 'dark', 'evening', 'nighttime'}
FOG_KW   = {'fog', 'mist', 'hazy', 'overcast'}
GLARE_KW = {'glare', 'sun glare', 'blinding sun'}

# ── Prompts ───────────────────────────────────────────────────────────────────

# Pass 1: question generation from annotations only — NO images
QUESTION_GEN_PROMPT = """You write precise, challenging safety questions for an autonomous driving AI benchmark.

Given ground-truth scene annotations (real object positions from nuScenes), write ONE safety-critical question that:
1. Names the SPECIFIC cameras that must be checked (e.g. CAM_BACK_LEFT, CAM_FRONT_RIGHT)
2. References SPECIFIC objects and distances from the annotations (e.g. "the truck at 8.3m in CAM_BACK_RIGHT")
3. CANNOT be answered from annotations alone — an agent must visually inspect the camera images
4. Tests a concrete safety decision relevant to the driving category
5. For YES/NO type: phrase as a binary safety decision ("Is it safe to...?", "Can the vehicle...?")
6. For open-ended type: ask for a detailed multi-camera scene assessment

Output ONLY the question text — no JSON, no prefix, no explanation."""

# Pass 2: answer + tool sequence from question + images — images are the ground truth
ANSWER_GEN_PROMPT = """You are an autonomous driving agent answering a safety question by visually inspecting camera images.

You have been given:
  - A safety question that requires multi-camera visual analysis
  - The actual camera images from a nuScenes keyframe
  - Ground-truth annotations as context

Your task: answer the question by LOOKING AT THE IMAGES, then generate the tool-calling sequence that a ReAct agent would use.

STRICT REQUIREMENTS:
1. Describe what EACH required camera actually shows (be visually specific — objects, positions, distances)
2. Tool sequence: 4–7 tools. FIRST tool must be get_camera_view or detect_objects.
   No duplicate tool+camera combos. query_memory must NOT be step 1.
3. Answer must contain metric distances (e.g. "approximately 8m", "roughly 15m")
4. YES/NO questions: state the verdict explicitly as "Yes" or "No"
5. End with a clear safety decision

AVAILABLE TOOLS:
- get_camera_view(camera, temporal=false)
- detect_objects(camera, types=[])
- detect_lanes(camera)
- fuse_cameras(cameras=[])
- estimate_depth(camera, region=null)
- estimate_velocity(camera, object_id, window=3)
- cross_camera_verify(object_id, cameras=[])
- query_memory(context, time_window=5)
- visual_qa(camera, question)
- detect_traffic_signs(camera)
- verify_consistency(cameras=[])

VALID CAMERAS ONLY: CAM_FRONT, CAM_FRONT_LEFT, CAM_FRONT_RIGHT, CAM_BACK, CAM_BACK_LEFT, CAM_BACK_RIGHT

OUTPUT FORMAT — valid JSON only, no markdown:
{
  "answer": "What each camera shows with metric distances. Safety conclusion. (≥150 chars)",
  "required_cameras": ["CAM_X", "CAM_Y"],
  "multi_camera_mandatory": true,
  "safety_critical": true,
  "tool_sequence": [
    {
      "step": 1,
      "tool_name": "tool_name",
      "parameters": {"camera": "CAM_X"},
      "purpose": "Why this tool is needed",
      "expected_result": "What it returns"
    }
  ],
  "reasoning": "Why this tool order is necessary"
}"""

CATEGORY_GUIDANCE = {
    'Lane Change Safety': """
LANE CHANGE SAFETY REQUIREMENTS:
- Cameras: CAM_FRONT + CAM_FRONT_LEFT or CAM_FRONT_RIGHT (target lane side)
- Assess: gap size in target lane, closing speed of trailing vehicle, blind spot check
- Answer must state gap in meters, trailing vehicle speed estimate, SAFE/UNSAFE verdict
- Tool order: get_camera_view → detect_objects → estimate_velocity → cross_camera_verify
""",
    'Blind Spot Detection': """
BLIND SPOT DETECTION REQUIREMENTS:
- Cameras: CAM_BACK_LEFT + CAM_BACK_RIGHT (always check both blind spots)
- Assess: objects in 5–20m lateral rear zone — type, distance, closing rate
- Answer must name each object, its exact distance, and whether blind spot is clear
- Tool order: detect_objects (both side cams) → estimate_depth → cross_camera_verify
""",
    'Intersection Navigation': """
INTERSECTION NAVIGATION REQUIREMENTS:
- Cameras: CAM_FRONT + at least one side camera
- Assess: cross-traffic, pedestrians at crosswalk, traffic signals, right-of-way
- Answer must state: conflicting vehicles, pedestrian positions, signal status, safe to proceed?
- Tool order: detect_traffic_signs → detect_objects → fuse_cameras
""",
    '360° Situational Awareness': """
360° SITUATIONAL AWARENESS REQUIREMENTS:
- Cameras: ALL 6 cameras must be referenced (CAM_FRONT + FRONT_LEFT + FRONT_RIGHT + BACK + BACK_LEFT + BACK_RIGHT)
- Synthesise full surround view into a scene summary
- Answer must cover: front threats, rear threats, left/right side hazards, recommended action
- Tool order: fuse_cameras → detect_objects (multiple cameras) → verify_consistency
""",
    'Parking Maneuvers': """
PARKING MANEUVERS REQUIREMENTS:
- Cameras: CAM_BACK + CAM_BACK_LEFT + CAM_BACK_RIGHT (all 3 rear cameras mandatory)
- Assess: space dimensions, left/right clearances, obstacle positions, curb distance
- Answer must give: left clearance (m), right clearance (m), space depth (m), FEASIBLE/ABORT verdict
- Tool order: get_camera_view (all 3) → estimate_depth → detect_objects
""",
    'Emergency Response': """
EMERGENCY RESPONSE REQUIREMENTS:
- Cameras: CAM_FRONT + CAM_BACK + one side camera
- Assess: emergency vehicle type, approach direction, active lights, safe pull-over path
- Answer must state: vehicle type, approach direction, escape route, immediate action
- Tool order: detect_objects(types=["emergency_vehicle"]) → query_memory → fuse_cameras
""",
    'Weather/Edge Cases': """
WEATHER / EDGE CASES REQUIREMENTS:
- Cameras: CAM_FRONT + at least one side camera
- Assess: visibility distance, lane marking clarity, detection capability degradation
- Answer must state: visibility estimate in meters, condition type (rain/night/fog/glare), safe speed
- Tool order: get_camera_view → detect_lanes → detect_objects → visual_qa
""",
}


# ── Data structures ───────────────────────────────────────────────────────────
@dataclass
class FrameInfo:
    """Pre-processed frame data for generation."""
    sample_token: str
    scene_token: str
    scene_name: str
    scene_description: str
    split: str
    location: str
    condition: str          # clear / rain / night / fog / glare
    total_objects: int
    vehicles: list          # [{'type', 'dist', 'cameras': [...]}]
    pedestrians: list
    obstacles: list
    camera_object_counts: dict   # {cam: count}


# ── nuScenes coordinate projection ───────────────────────────────────────────

def project_to_cameras(nusc, sample: dict, translation: list) -> list:
    """
    Project a 3D point (global frame) into nuScenes cameras using calibrated
    extrinsics and intrinsics. Returns list of cameras where point is visible.
    Image resolution: 1600 × 900.
    """
    sd_front  = nusc.get('sample_data', sample['data']['CAM_FRONT'])
    ego_pose  = nusc.get('ego_pose', sd_front['ego_pose_token'])
    ego_rot   = Quaternion(ego_pose['rotation'])
    ego_trans = np.array(ego_pose['translation'])

    p_global = np.array(translation)
    p_ego    = ego_rot.inverse.rotate(p_global - ego_trans)

    visible = []
    for cam in ALL_CAMS:
        if cam not in sample['data']:
            continue
        sd = nusc.get('sample_data', sample['data'][cam])
        cs = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])

        cam_rot   = Quaternion(cs['rotation'])
        cam_trans = np.array(cs['translation'])
        p_cam     = cam_rot.inverse.rotate(p_ego - cam_trans)

        if p_cam[2] <= 0:   # behind camera
            continue

        K    = np.array(cs['camera_intrinsic'])
        p_h  = K @ p_cam
        x, y = p_h[0] / p_h[2], p_h[1] / p_h[2]

        if 0 <= x <= 1600 and 0 <= y <= 900:
            visible.append(cam)

    return visible


def detect_condition(scene: dict) -> str:
    """Identify scene weather/lighting condition from description."""
    desc = scene['description'].lower()
    if any(k in desc for k in RAIN_KW):   return 'rain'
    if any(k in desc for k in NIGHT_KW):  return 'night'
    if any(k in desc for k in FOG_KW):    return 'fog'
    if any(k in desc for k in GLARE_KW):  return 'glare'
    return 'clear'


# ── Split assignment — stratified by location ─────────────────────────────────

def assign_splits_stratified(nusc) -> dict:
    """
    Assign each scene to train/val/test with stratification by geographic location
    so each location is proportionally represented in every split.
    Returns {scene_token: split}.
    """
    by_location = defaultdict(list)
    for scene in nusc.scene:
        log = nusc.get('log', scene['log_token'])
        by_location[log['location']].append(scene)

    assignment = {}
    for loc, scenes in by_location.items():
        sorted_scenes = sorted(scenes, key=lambda s: s['token'])
        n       = len(sorted_scenes)
        n_train = int(n * SPLIT_RATIOS['train'])
        n_val   = int(n * SPLIT_RATIOS['val'])
        for i, scene in enumerate(sorted_scenes):
            if   i < n_train:           assignment[scene['token']] = 'train'
            elif i < n_train + n_val:   assignment[scene['token']] = 'val'
            else:                       assignment[scene['token']] = 'test'

    return assignment


# ── Frame pre-processing ──────────────────────────────────────────────────────

def preprocess_frames(nusc, split_map: dict) -> dict:
    """
    Extract annotation features for every nuScenes keyframe using proper
    camera projection. Returns {sample_token: FrameInfo}.
    """
    scene_meta = {}
    for scene in nusc.scene:
        log  = nusc.get('log', scene['log_token'])
        scene_meta[scene['token']] = {
            'name':      scene['name'],
            'desc':      scene['description'],
            'split':     split_map.get(scene['token'], 'train'),
            'location':  log['location'],
            'condition': detect_condition(scene),
        }

    frames = {}
    print("Pre-processing frames (projection)...")
    for sample in _tqdm.tqdm(nusc.sample, desc="Extracting", unit="frame"):
        meta = scene_meta[sample['scene_token']]

        annotations = [nusc.get('sample_annotation', t) for t in sample['anns']]
        vehicles, pedestrians, obstacles = [], [], []
        cam_counts = {c: 0 for c in ALL_CAMS}

        for ann in annotations:
            x, y, z = ann['translation']
            dist = float(np.sqrt(x**2 + y**2))
            if dist > 60:
                continue

            visible_cams = project_to_cameras(nusc, sample, ann['translation'])
            if not visible_cams:
                continue

            for cam in visible_cams:
                cam_counts[cam] += 1

            cat  = ann['category_name']
            obj  = {'type': cat, 'dist': round(dist, 1), 'cameras': visible_cams}

            if any(v in cat for v in ('car','truck','bus','motorcycle','bicycle','trailer','vehicle')):
                vehicles.append(obj)
            elif 'pedestrian' in cat or 'human' in cat:
                pedestrians.append(obj)
            elif any(o in cat for o in ('barrier','cone','construction','debris','movable')):
                obstacles.append(obj)

        frames[sample['token']] = FrameInfo(
            sample_token=sample['token'],
            scene_token=sample['scene_token'],
            scene_name=meta['name'],
            scene_description=meta['desc'],
            split=meta['split'],
            location=meta['location'],
            condition=meta['condition'],
            total_objects=len(vehicles)+len(pedestrians)+len(obstacles),
            vehicles=vehicles,
            pedestrians=pedestrians,
            obstacles=obstacles,
            camera_object_counts=cam_counts,
        )

    return frames


# ── Category frame scoring ────────────────────────────────────────────────────

def score_frame(frame: FrameInfo, category: str) -> float:
    v, p, o = frame.vehicles, frame.pedestrians, frame.obstacles
    q = frame.camera_object_counts

    if category == 'Lane Change Safety':
        # Need vehicles visible in side cameras at moderate range
        side = [x for x in v if any(c in ('CAM_FRONT_LEFT','CAM_FRONT_RIGHT') for c in x['cameras']) and x['dist'] < 35]
        return min(1.0, 0.2 + len(side) * 0.2)

    elif category == 'Blind Spot Detection':
        # Need vehicles specifically in CAM_BACK_LEFT or CAM_BACK_RIGHT
        blind = [x for x in v if any(c in ('CAM_BACK_LEFT','CAM_BACK_RIGHT') for c in x['cameras']) and 3 <= x['dist'] <= 25]
        return min(1.0, 0.15 + len(blind) * 0.25)

    elif category == 'Intersection Navigation':
        # Cross-traffic: vehicles in side cameras, pedestrians in front
        cross  = [x for x in v if any(c in ('CAM_FRONT_LEFT','CAM_FRONT_RIGHT') for c in x['cameras'])]
        peds   = [x for x in p if any(c == 'CAM_FRONT' for c in x['cameras'])]
        return min(1.0, 0.2 + len(cross) * 0.12 + len(peds) * 0.1)

    elif category == '360° Situational Awareness':
        # Maximise cameras that have at least one object
        active = sum(1 for cnt in q.values() if cnt > 0)
        return active / 6.0

    elif category == 'Parking Maneuvers':
        # Objects in rear cameras, especially obstacles/barriers
        rear = [x for x in (v + o) if any(c in ('CAM_BACK','CAM_BACK_LEFT','CAM_BACK_RIGHT') for c in x['cameras']) and x['dist'] < 20]
        return min(1.0, 0.15 + len(rear) * 0.2)

    elif category == 'Emergency Response':
        # Any populated scene works; slight boost for higher object density
        return min(1.0, 0.25 + frame.total_objects * 0.02)

    elif category == 'Weather/Edge Cases':
        # Strongly prefer actual weather/night frames
        if frame.condition in ('rain', 'night', 'fog', 'glare'):
            return 0.95
        return 0.05   # clear-weather frames are poor stand-ins

    return 0.5


# ── Frame queue builder ───────────────────────────────────────────────────────

def build_queues(frames: dict) -> tuple[dict, dict]:
    """
    Assign frames to categories based on scores.
    - Categories processed in shuffled order to avoid alphabetical bias.
    - Each frame used at most once across ALL categories.
    - Returns (primary_queue, backup_queue) per category.
    """
    # Pre-score all frames for all categories
    scored = {cat: [] for cat in CATEGORY_TARGETS}
    for tok, frame in frames.items():
        for cat in CATEGORY_TARGETS:
            scored[cat].append((score_frame(frame, cat), tok, frame))

    # Sort each category by score descending
    for cat in CATEGORY_TARGETS:
        scored[cat].sort(key=lambda x: -x[0])

    target_per_cat = {cat: sum(t.values()) for cat, t in CATEGORY_TARGETS.items()}
    primary  = {cat: [] for cat in CATEGORY_TARGETS}
    backup   = {cat: [] for cat in CATEGORY_TARGETS}
    used     = set()
    pointers = {cat: 0 for cat in CATEGORY_TARGETS}

    # Shuffled category order — fair access to best frames
    cat_order = list(CATEGORY_TARGETS.keys())

    while True:
        random.shuffle(cat_order)
        progress = False
        for cat in cat_order:
            need = target_per_cat[cat] + int(target_per_cat[cat] * 0.20)  # +20% backup
            if len(primary[cat]) + len(backup[cat]) >= need:
                continue
            while pointers[cat] < len(scored[cat]):
                score, tok, frame = scored[cat][pointers[cat]]
                pointers[cat] += 1
                if tok not in used:
                    used.add(tok)
                    if len(primary[cat]) < target_per_cat[cat]:
                        primary[cat].append(frame)
                    else:
                        backup[cat].append(frame)
                    progress = True
                    break
        if not progress:
            break
        if all(len(primary[cat]) >= target_per_cat[cat] for cat in CATEGORY_TARGETS):
            break

    print("\nFrame queue summary:")
    for cat in CATEGORY_TARGETS:
        print(f"  {cat:<35}: {len(primary[cat])} primary + {len(backup[cat])} backup")

    return primary, backup


# ── Image helpers ─────────────────────────────────────────────────────────────

def encode_image(path: str) -> Optional[str]:
    try:
        img = Image.open(path)
        img.thumbnail((896, 896), Image.Resampling.LANCZOS)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        buf = BytesIO()
        img.save(buf, format='JPEG', quality=80, optimize=True)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')
    except Exception:
        return None


def get_images(nusc, sample_token: str, cameras: list) -> dict:
    sample = nusc.get('sample', sample_token)
    images = {}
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


# ── Annotation context formatter ──────────────────────────────────────────────

def format_context(frame: FrameInfo, category: str) -> str:
    lines = ["GROUND-TRUTH SCENE CONTEXT (your answer MUST reference these objects and distances):"]
    lines.append(f"Scene: {frame.scene_name} | Location: {frame.location} | Condition: {frame.condition.upper()}")

    if frame.vehicles:
        lines.append(f"\nVehicles detected ({len(frame.vehicles)}):")
        for v in sorted(frame.vehicles, key=lambda x: x['dist'])[:8]:
            lines.append(f"  • {v['type'].split('.')[-1]}: {v['dist']}m — visible in {', '.join(v['cameras'])}")

    if frame.pedestrians:
        lines.append(f"\nPedestrians ({len(frame.pedestrians)}):")
        for p in sorted(frame.pedestrians, key=lambda x: x['dist'])[:5]:
            lines.append(f"  • pedestrian: {p['dist']}m — visible in {', '.join(p['cameras'])}")

    if frame.obstacles:
        lines.append(f"\nObstacles/Barriers ({len(frame.obstacles)}):")
        for ob in sorted(frame.obstacles, key=lambda x: x['dist'])[:5]:
            lines.append(f"  • {ob['type'].split('.')[-1]}: {ob['dist']}m — visible in {', '.join(ob['cameras'])}")

    lines.append(f"\nObjects per camera:")
    for cam, cnt in sorted(frame.camera_object_counts.items(), key=lambda x: -x[1]):
        if cnt > 0:
            lines.append(f"  {cam}: {cnt} objects")

    return '\n'.join(lines)


# ── Quality validation ────────────────────────────────────────────────────────

def validate_tool_sequence(tools: list, required_cameras: list) -> list:
    """Validate tool sequence for logical coherence."""
    issues = []
    if not tools:
        return ['empty tool sequence']

    # First tool must be a perception tool
    first = tools[0].get('tool_name', '')
    if first not in PERCEPTION_TOOLS:
        issues.append(f'tool sequence starts with {first!r} — must start with perception tool')

    # No duplicate tool+camera combos
    seen_combos = set()
    for t in tools:
        tn  = t.get('tool_name', '')
        cam = t.get('parameters', {}).get('camera', '')
        if cam:
            key = (tn, cam)
            if key in seen_combos:
                issues.append(f'duplicate tool+camera: {tn}({cam})')
            seen_combos.add(key)

    # query_memory must NOT be the first step
    for i, t in enumerate(tools):
        if t.get('tool_name') == 'query_memory' and i == 0:
            issues.append('query_memory cannot be first step')

    # cross_camera_verify cameras must all be valid
    for t in tools:
        if t.get('tool_name') == 'cross_camera_verify':
            cams = t.get('parameters', {}).get('cameras', [])
            bad  = [c for c in cams if c not in VALID_CAMS]
            if bad:
                issues.append(f'cross_camera_verify has invalid cameras: {bad}')

    # All camera params must be valid
    for t in tools:
        cam = t.get('parameters', {}).get('camera', '')
        if cam and cam not in VALID_CAMS:
            issues.append(f'invalid camera in {t.get("tool_name")}: {cam!r}')

    return issues


def validate_sample(result: dict, frame: FrameInfo, question_type: str) -> tuple[bool, list]:
    """
    Hard gates only — things that make a sample structurally wrong:
      - Invalid camera/tool names
      - Fewer than 2 cameras (multi-camera benchmark)
      - Fewer than 3 tools (minimum meaningful agent chain)
      - Tool sequence starts with wrong tool or has invalid camera params
      - Answer too short to be meaningful
      - Closed questions missing Yes/No verdict

    Removed (were causing unnecessary rejections):
      - Metric distance requirement — too strict for fog/night/positional answers
      - Annotation grounding string check — GPT uses images, not just annotation text
      - Minimum 4 tools → relaxed to 3
    """
    issues = []

    cameras  = result.get('required_cameras', [])
    tools    = result.get('tool_sequence', [])
    question = result.get('question', '')
    answer   = result.get('answer', '')

    # ── Structural checks ─────────────────────────────────────────────────────
    if not result.get('multi_camera_mandatory'):
        issues.append('multi_camera_mandatory not set')

    if len(cameras) < 2:
        issues.append(f'only {len(cameras)} camera(s) — need ≥2')

    bad_cams = [c for c in cameras if c not in VALID_CAMS]
    if bad_cams:
        issues.append(f'invalid camera names: {bad_cams}')

    if len(tools) < 3:
        issues.append(f'only {len(tools)} tool(s) — need ≥3')

    for t in tools:
        tn = t.get('tool_name', '')
        if tn not in VALID_TOOLS:
            issues.append(f'unknown tool: {tn!r}')

    # ── Tool sequence logic ───────────────────────────────────────────────────
    seq_issues = validate_tool_sequence(tools, cameras)
    issues.extend(seq_issues)

    # ── Content completeness ──────────────────────────────────────────────────
    if len(question) < 40:
        issues.append(f'question too short ({len(question)} chars)')

    if len(answer) < 80:
        issues.append(f'answer too short ({len(answer)} chars)')

    # Closed questions must have an explicit binary verdict
    CLOSED_VERDICT = r'\b(yes|no|safe|unsafe|clear|blocked|feasible|infeasible|proceed|abort|detected|undetected|can|cannot)\b'
    if question_type == 'closed' and not re.search(CLOSED_VERDICT, answer.lower()):
        issues.append('closed question missing binary verdict')

    return len(issues) == 0, issues


def quality_score(result: dict, issues: list) -> float:
    base = 1.0 - len(issues) * 0.12
    answer   = result.get('answer', '')
    n_metric = len(re.findall(r'\d+\.?\d*\s*m\b', answer))
    n_tools  = len(result.get('tool_sequence', []))
    base += min(0.15, n_metric * 0.04)
    base += min(0.10, (n_tools - 4) * 0.03)
    return round(max(0.0, min(1.0, base)), 3)


# ── Question diversity tracker ────────────────────────────────────────────────

class DiversityTracker:
    """Reject questions that start with the same 8 words as an existing question in the same category."""
    def __init__(self):
        self._seen = defaultdict(set)

    def is_duplicate(self, question: str, category: str) -> bool:
        stem = ' '.join(question.lower().split()[:8])
        return stem in self._seen[category]

    def register(self, question: str, category: str):
        stem = ' '.join(question.lower().split()[:8])
        self._seen[category].add(stem)


# ── Two-pass API calls ────────────────────────────────────────────────────────

async def call_pass1_question(
    client: AsyncOpenAI,
    category: str, subcategory: str, question_type: str, difficulty: str,
    frame: FrameInfo,
) -> Optional[str]:
    """
    Pass 1: Generate the question from annotations ONLY — no images.
    GPT cannot cheat by writing a question it already sees the answer to.
    Returns the question string, or None on failure.
    """
    ctx      = format_context(frame, category)
    guidance = CATEGORY_GUIDANCE.get(category, '')
    q_type_hint = (
        "YES/NO closed safety question (binary verdict)"
        if question_type == 'closed'
        else "open-ended multi-camera assessment question"
    )

    user_text = (
        f"Category: {category} | Sub-category: {subcategory}\n"
        f"Question type: {q_type_hint.upper()} | Difficulty: {difficulty.upper()}\n\n"
        f"{ctx}\n\n"
        f"{guidance}\n"
        f"Write a {q_type_hint} that requires visual inspection of 2–4 cameras to answer.\n"
        f"Reference specific objects and distances from the annotations above.\n"
        f"Output ONLY the question — no JSON, no prefix, no explanation."
    )

    try:
        resp = await client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[
                {'role': 'system', 'content': QUESTION_GEN_PROMPT},
                {'role': 'user',   'content': user_text},
            ],
            max_tokens=180,
            temperature=0.85,
        )
        q = resp.choices[0].message.content.strip().strip('"').strip("'")
        if len(q) < 30:
            return None
        return q
    except Exception:
        return None


async def call_pass2_answer(
    client: AsyncOpenAI,
    question: str,
    category: str,
    images: dict,
    frame: FrameInfo,
) -> Optional[dict]:
    """
    Pass 2: Generate answer + tool sequence from the question + real camera images.
    GPT must visually inspect the images to answer — it was not present for Pass 1.
    Returns dict with answer/required_cameras/tool_sequence/reasoning, or None on failure.
    """
    ctx = format_context(frame, category)

    user_content = [
        {
            'type': 'text',
            'text': (
                f"SAFETY QUESTION TO ANSWER:\n{question}\n\n"
                f"{ctx}\n\n"
                f"Category: {category}\n"
                f"Camera images provided (inspect these to answer): {list(images.keys())}\n\n"
                f"Look at the images, describe what each camera shows, then output the JSON response.\n"
                f"Output ONLY valid JSON — no markdown, no text outside the JSON."
            )
        }
    ]

    for cam, b64 in images.items():
        user_content.append({
            'type': 'image_url',
            'image_url': {'url': f'data:image/jpeg;base64,{b64}', 'detail': 'low'}
        })

    try:
        resp = await client.chat.completions.create(
            model='gpt-4o-mini',
            messages=[
                {'role': 'system', 'content': ANSWER_GEN_PROMPT},
                {'role': 'user',   'content': user_content},
            ],
            max_tokens=2800,
            temperature=0.65,
        )
        text = resp.choices[0].message.content.strip()
        text = re.sub(r'^```(?:json)?\s*', '', text)
        text = re.sub(r'\s*```$', '', text)
        return json.loads(text.strip())
    except Exception:
        return None


# ── Worker ────────────────────────────────────────────────────────────────────

async def worker(
    wid: int,
    task_queue: asyncio.Queue,
    backup_queues: dict,
    client: AsyncOpenAI,
    nusc,
    results: list,
    diversity: DiversityTracker,
    log_fh,
    ckpt_fh,
    pbar,
    lock: asyncio.Lock,
    ckpt_counter: list,
):
    while True:
        try:
            task = task_queue.get_nowait()
        except asyncio.QueueEmpty:
            break

        category, question_type, difficulty, subcategory, frame, sample_id = task
        cameras = CATEGORY_CAMERAS[category]

        images = get_images(nusc, frame.sample_token, cameras)
        if len(images) < 2:
            # Try backup frame
            async with lock:
                pool = backup_queues.get(category, [])
                if pool:
                    frame = pool.pop(0)
                    images = get_images(nusc, frame.sample_token, cameras)

        result, issues = None, []
        for attempt in range(RETRY_LIMIT):
            # ── Pass 1: question from annotations only, no images ──────────
            question = await call_pass1_question(
                client, category, subcategory, question_type, difficulty, frame
            )
            if not question:
                await asyncio.sleep(RATE_SLEEP * 0.5)
                continue

            # Reject duplicate stems before spending a Pass 2 call
            async with lock:
                if diversity.is_duplicate(question, category):
                    continue

            # ── Pass 2: answer + tools from question + images ──────────────
            raw = await call_pass2_answer(client, question, category, images, frame)
            if raw is None:
                await asyncio.sleep(RATE_SLEEP)
                continue

            raw['question'] = question   # merge Pass 1 question into Pass 2 result

            ok, issues = validate_sample(raw, frame, question_type)
            if not ok:
                await asyncio.sleep(RATE_SLEEP * 0.5)
                continue

            # Register only after full validation passes
            async with lock:
                diversity.register(question, category)

            result = raw
            break

        log_entry = {
            'id': sample_id, 'category': category, 'question_type': question_type,
            'sample_token': frame.sample_token, 'success': result is not None,
            'issues': issues,
        }

        async with lock:
            log_fh.write(json.dumps(log_entry) + '\n')
            log_fh.flush()
            if result is not None:
                qs = quality_score(result, issues)
                record = {
                    'id': sample_id,
                    'split': frame.split,
                    'category': category,
                    'sub_category': subcategory,
                    'question': result.get('question', ''),
                    'answer': result.get('answer', ''),
                    'question_type': question_type,
                    'required_cameras': result.get('required_cameras', []),
                    'multi_camera_mandatory': True,
                    'tool_sequence': result.get('tool_sequence', []),
                    'reasoning': result.get('reasoning', ''),
                    'safety_critical': True,
                    'difficulty': difficulty,
                    'scene_condition': frame.condition,
                    'location': frame.location,
                    'sample_token': frame.sample_token,
                    'scene_token': frame.scene_token,
                    'scene_name': frame.scene_name,
                    'annotation_summary': {
                        'total_objects': frame.total_objects,
                        'vehicle_count': len(frame.vehicles),
                        'pedestrian_count': len(frame.pedestrians),
                        'obstacle_count': len(frame.obstacles),
                        'camera_counts': frame.camera_object_counts,
                    },
                    'quality_score': qs,
                }
                results.append(record)
                pbar.update(1)

                # ── Checkpoint: append sample to disk immediately ──────────
                ckpt_fh.write(json.dumps(record) + '\n')
                ckpt_counter[0] += 1
                if ckpt_counter[0] % CKPT_EVERY == 0:
                    ckpt_fh.flush()
                    # Also write a quick summary JSON for easy progress checking
                    summary = {
                        'saved': ckpt_counter[0],
                        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                    }
                    (OUT_DIR / 'progress.json').write_text(json.dumps(summary, indent=2))

        task_queue.task_done()
        await asyncio.sleep(RATE_SLEEP)


# ── Generation orchestrator ───────────────────────────────────────────────────

async def generate(nusc, primary_queues: dict, backup_queues: dict, api_key: str, n_workers: int):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    client = AsyncOpenAI(api_key=api_key)

    # ── Load checkpoint (resume support) ─────────────────────────────────────
    ckpt_samples = []
    ckpt_done_tokens = set()
    if CKPT_FILE.exists():
        for line in open(CKPT_FILE):
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
                ckpt_samples.append(s)
                ckpt_done_tokens.add(s['sample_token'])
            except json.JSONDecodeError:
                pass   # skip corrupt last line
        print(f"\nResuming from checkpoint: {len(ckpt_samples)} samples already saved.")
        # Rebuild diversity tracker from checkpoint
        diversity = DiversityTracker()
        for s in ckpt_samples:
            diversity.register(s['question'], s['category'])
    else:
        diversity = DiversityTracker()

    # Filter primary queues — skip frames already done in a previous run
    for cat in primary_queues:
        before = len(primary_queues[cat])
        primary_queues[cat] = [f for f in primary_queues[cat] if f.sample_token not in ckpt_done_tokens]
        skipped = before - len(primary_queues[cat])
        if skipped:
            print(f"  Skipping {skipped} already-done frames for {cat}")

    # ── Build task queue (interleaved round-robin across all categories) ──────
    # CRITICAL: do NOT use FIFO per-category ordering — later categories get
    # starved when earlier ones dominate the API rate budget.  Round-robin
    # ensures every category makes progress from the very first minute.
    task_queue = asyncio.Queue()
    counter    = [len(ckpt_samples)]   # continue ID numbering from checkpoint

    cat_type_done = Counter((s['category'], s['question_type']) for s in ckpt_samples)

    # Build per-category task lists (open and closed interleaved within each category)
    cat_task_lists = {}
    for category, qt_targets in CATEGORY_TARGETS.items():
        frames = list(primary_queues[category])
        random.shuffle(frames)
        frame_cycle = frames.copy()   # will be cycled if exhausted
        frame_idx   = [0]

        def next_frame(cycle=frame_cycle, idx=frame_idx):
            if not cycle:
                return None
            f = cycle[idx[0] % len(cycle)]
            idx[0] += 1
            return f

        # Interleave open/closed within each category (alternating)
        open_remaining   = max(0, qt_targets['open']   - cat_type_done.get((category, 'open'),   0))
        closed_remaining = max(0, qt_targets['closed'] - cat_type_done.get((category, 'closed'), 0))

        tasks = []
        o, c = 0, 0
        while o < open_remaining or c < closed_remaining:
            if o < open_remaining:
                frm = next_frame()
                if frm:
                    sid = f"nua_{counter[0]:05d}"; counter[0] += 1
                    tasks.append((category, 'open', random.choice(DIFFICULTIES),
                                  random.choice(SUBCATEGORIES[category]), frm, sid))
                    o += 1
            if c < closed_remaining:
                frm = next_frame()
                if frm:
                    sid = f"nua_{counter[0]:05d}"; counter[0] += 1
                    tasks.append((category, 'closed', random.choice(DIFFICULTIES),
                                  random.choice(SUBCATEGORIES[category]), frm, sid))
                    c += 1

        cat_task_lists[category] = tasks

    # Round-robin interleave across all categories
    active_lists = [lst for lst in cat_task_lists.values() if lst]
    while active_lists:
        for lst in list(active_lists):
            if lst:
                task_queue.put_nowait(lst.pop(0))
            if not lst and lst in active_lists:
                active_lists.remove(lst)
        active_lists = [lst for lst in active_lists if lst]

    total = task_queue.qsize()
    print(f"Queued {total} remaining tasks across {n_workers} workers (round-robin interleaved)")

    results       = []
    lock          = asyncio.Lock()
    ckpt_counter  = [len(ckpt_samples)]

    ckpt_mode = 'a' if CKPT_FILE.exists() else 'w'
    with open(LOG_FILE, 'a') as log_fh, open(CKPT_FILE, ckpt_mode) as ckpt_fh:
        with _tqdm.tqdm(total=total, desc="Generating", unit="sample") as pbar:
            tasks = [
                asyncio.create_task(
                    worker(i, task_queue, backup_queues, client, nusc,
                           results, diversity, log_fh, ckpt_fh, pbar, lock, ckpt_counter)
                )
                for i in range(n_workers)
            ]
            await asyncio.gather(*tasks)

    # Combine checkpoint samples + new results from this run
    all_samples = ckpt_samples + results
    print(f"\nCheckpoint had {len(ckpt_samples)} | This run added {len(results)} | Total: {len(all_samples)}")
    return all_samples


# ── Output ────────────────────────────────────────────────────────────────────

def save(samples: list):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = defaultdict(list)
    for s in samples:
        splits[s['split']].append(s)

    cats      = Counter(s['category'] for s in samples)
    locs      = Counter(s['location'] for s in samples)
    conds     = Counter(s.get('scene_condition','clear') for s in samples)
    avg_tools = sum(len(s['tool_sequence'])   for s in samples) / max(1, len(samples))
    avg_cams  = sum(len(s['required_cameras']) for s in samples) / max(1, len(samples))
    avg_qs    = sum(s['quality_score']         for s in samples) / max(1, len(samples))

    base_meta = {
        'dataset': 'nuScenes-Agent',
        'version': '3.0.0',
        'source': 'nuScenes v1.0-trainval',
        'split_method': 'scene-disjoint, geographically stratified',
        'locations': dict(locs),
        'conditions': dict(conds),
        'avg_tools_per_sample': round(avg_tools, 2),
        'avg_cameras_per_sample': round(avg_cams, 2),
        'avg_quality_score': round(avg_qs, 3),
        'category_distribution': dict(cats),
        'split_distribution': {sp: len(sl) for sp, sl in splits.items()},
    }

    # Full file
    full_path = OUT_DIR / 'nuscenes_agent_neurips_full.json'
    with open(full_path, 'w') as f:
        json.dump({'metadata': {**base_meta, 'total_samples': len(samples), 'split': 'all'}, 'samples': samples}, f, indent=2)

    # Per-split files
    for sp_name, sp_samples in splits.items():
        path = OUT_DIR / f'nuscenes_agent_neurips_{sp_name}.json'
        with open(path, 'w') as f:
            json.dump({'metadata': {**base_meta, 'total_samples': len(sp_samples), 'split': sp_name}, 'samples': sp_samples}, f, indent=2)

    print(f"\n{'='*60}")
    print(f"DONE — {len(samples)} samples")
    print(f"  Train: {len(splits['train'])} | Val: {len(splits['val'])} | Test: {len(splits['test'])}")
    print(f"  Avg tools: {avg_tools:.2f} | Avg cams: {avg_cams:.2f} | Quality: {avg_qs:.3f}")
    print(f"\n  Location distribution: {dict(locs)}")
    print(f"  Condition distribution: {dict(conds)}")
    print(f"\n  Category distribution:")
    for cat, n in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"    {cat:<35}: {n}")
    print(f"\n  Output: {OUT_DIR}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--workers', type=int, default=MAX_WORKERS)
    args = parser.parse_args()

    api_key = os.environ.get('OPENAI_API_KEY')
    if not api_key:
        raise SystemExit("ERROR: export OPENAI_API_KEY first.")

    print("=" * 60)
    print("nuScenes-Agent NeurIPS Dataset Generator v2")
    print("=" * 60)
    print(f"  Target  : {TARGET_TOTAL} samples")
    print(f"  Workers : {args.workers}")
    print(f"  Source  : {NUSCENES_ROOT}/{NUSCENES_VER}")
    print(f"  Output  : {OUT_DIR}")

    print(f"\nLoading nuScenes {NUSCENES_VER}...")
    nusc = NuScenes(version=NUSCENES_VER, dataroot=NUSCENES_ROOT, verbose=False)
    print(f"  {len(nusc.scene)} scenes | {len(nusc.sample):,} keyframes | {len(nusc.sample_annotation):,} annotations")

    print("\nAssigning splits (stratified by location)...")
    split_map = assign_splits_stratified(nusc)
    split_counts = Counter(split_map.values())
    print(f"  Train: {split_counts['train']} scenes | Val: {split_counts['val']} | Test: {split_counts['test']}")

    frames = preprocess_frames(nusc, split_map)
    print(f"  Pre-processed {len(frames):,} frames")

    primary_q, backup_q = build_queues(frames)

    samples = asyncio.run(generate(nusc, primary_q, backup_q, api_key, args.workers))
    save(samples)


if __name__ == '__main__':
    main()
