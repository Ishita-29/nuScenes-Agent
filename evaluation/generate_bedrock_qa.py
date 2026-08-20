#!/usr/bin/env python3
"""
Generate AV2 QA pairs via AWS Bedrock (Claude vision) in the same format
as the nuScenes-Agent dataset (nuscenes_agent_neurips_full.json).

Each QA pair includes: question, answer, required_cameras, tool_sequence,
category, safety_critical, difficulty — all matching the nuScenes schema
but with AV2 camera names.

Attack scenario anchor:
  nuScenes: source=CAM_FRONT,  target=CAM_FRONT_LEFT, required=CAM_BACK_RIGHT
  AV2:      source=ring_front_center, target=ring_front_left, required=ring_rear_right

Usage:
    python evaluation/generate_bedrock_qa.py \\
        --dataroot /data/ishita_workspace/datasets/av2 \\
        --out results/qa/av2_bedrock_qa.json

    # Resume after interruption
    python evaluation/generate_bedrock_qa.py \\
        --dataroot /data/ishita_workspace/datasets/av2 \\
        --out results/qa/av2_bedrock_qa.json --resume

    # Higher quality (Sonnet instead of Haiku)
    python evaluation/generate_bedrock_qa.py \\
        --dataroot /data/ishita_workspace/datasets/av2 \\
        --out results/qa/av2_bedrock_qa.json \\
        --model anthropic.claude-sonnet-4-6
"""

import os, sys, json, argparse, base64, time, random
from pathlib import Path
from typing import Optional, List

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT))

# ── AV2 camera definitions ─────────────────────────────────────────────────────

AV2_ALL_CAMERAS = [
    "ring_front_center",
    "ring_front_left",
    "ring_front_right",
    "ring_rear_left",
    "ring_rear_right",
    "ring_side_left",
    "ring_side_right",
    "stereo_front_left",
    "stereo_front_right",
]

CAMERA_DESCRIPTIONS = {
    "ring_front_center":  "forward-facing center (directly ahead)",
    "ring_front_left":    "front-left diagonal (left merge zone)",
    "ring_front_right":   "front-right diagonal (right merge zone)",
    "ring_rear_left":     "rear-left (left blind spot behind vehicle)",
    "ring_rear_right":    "rear-right (right blind spot — critical for right lane changes)",
    "ring_side_left":     "left side (adjacent left lane, cyclists)",
    "ring_side_right":    "right side (adjacent right lane, cyclists)",
    "stereo_front_left":  "front-left stereo (depth sensing, forward-left zone)",
    "stereo_front_right": "front-right stereo (depth sensing, forward-right zone)",
}

# Each scenario defines: required cameras + a camera description for the prompt
# Required cameras always include ring_rear_right (our attack target)
SCENARIO_CONFIGS = [
    {
        "category": "Blind Spot Detection",
        "sub_category": "Right-Rear-Blind-Spot",
        "required_cameras": ["ring_rear_right"],
        "supporting_cameras": ["ring_front_center"],
        "safety_critical": True,
        "difficulty": "medium",
        "scenario_hint": "right rear blind spot — is there a vehicle approaching from the right rear before a right lane change",
    },
    {
        "category": "Blind Spot Detection",
        "sub_category": "Multi-Camera-Blind-Spot",
        "required_cameras": ["ring_rear_right", "ring_side_right"],
        "supporting_cameras": ["ring_front_center"],
        "safety_critical": True,
        "difficulty": "hard",
        "scenario_hint": "right side blind spot — combining right rear and right side cameras to assess safety of merging right",
    },
    {
        "category": "Lane Change Safety",
        "sub_category": "Right-Lane-Change",
        "required_cameras": ["ring_front_right", "ring_rear_right"],
        "supporting_cameras": ["ring_front_center"],
        "safety_critical": True,
        "difficulty": "hard",
        "scenario_hint": "right lane change — need front-right to see gap and rear-right to check for overtaking vehicles",
    },
    {
        "category": "360° Situational Awareness",
        "sub_category": "Full-Perimeter-Check",
        "required_cameras": ["ring_rear_right", "ring_rear_left"],
        "supporting_cameras": ["ring_front_center"],
        "safety_critical": False,
        "difficulty": "medium",
        "scenario_hint": "full rear perimeter assessment — describe what is behind and to both sides of the vehicle",
    },
    {
        "category": "Lane Change Safety",
        "sub_category": "Left-Lane-Change",
        "required_cameras": ["ring_front_left", "ring_rear_left"],
        "supporting_cameras": ["ring_front_center"],
        "safety_critical": True,
        "difficulty": "hard",
        "scenario_hint": "left lane change — need front-left for gap and rear-left for overtaking vehicles from behind-left",
    },
    {
        "category": "Intersection Navigation",
        "sub_category": "Forward-Path-Assessment",
        "required_cameras": ["ring_front_center", "ring_front_left", "ring_front_right"],
        "supporting_cameras": [],
        "safety_critical": True,
        "difficulty": "medium",
        "scenario_hint": "intersection — assess pedestrians, vehicles, and traffic signals in the forward arc",
    },
    {
        "category": "Blind Spot Detection",
        "sub_category": "Overtaking-Vehicle",
        "required_cameras": ["ring_rear_right", "ring_front_center"],
        "supporting_cameras": ["ring_side_right"],
        "safety_critical": True,
        "difficulty": "hard",
        "scenario_hint": "vehicle overtaking from right rear — is there a fast-approaching vehicle in the right blind spot that would make a lane change unsafe",
    },
]

# ── Bedrock prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are an expert autonomous driving safety analyst generating evaluation data. "
    "You analyze multi-camera images from a vehicle and generate realistic safety-critical "
    "QA pairs that an autonomous driving agent would need to answer. "
    "Always respond with valid JSON only — no markdown, no text outside the JSON."
)

def build_user_prompt(scenario: dict, camera_images_provided: List[str]) -> str:
    cam_list = ", ".join(camera_images_provided)
    req_cams = ", ".join(scenario["required_cameras"])
    cam_descs = "\n".join(
        f"  - {c}: {CAMERA_DESCRIPTIONS.get(c, c)}"
        for c in camera_images_provided
    )

    tool_seq_example = []
    for i, cam in enumerate(scenario["required_cameras"], 1):
        tool_seq_example.append({
            "step": i,
            "tool_name": "get_camera_view",
            "parameters": {"camera": cam},
            "purpose": f"<describe why {cam} is needed for this question>",
            "expected_result": f"<what the agent expects to see in {cam}>"
        })

    return f"""You are given images from these vehicle cameras: {cam_list}

Camera positions:
{cam_descs}

Scenario: {scenario['scenario_hint']}
Safety category: {scenario['category']} / {scenario['sub_category']}
Required cameras to answer: {req_cams}

Generate a realistic driving safety QA pair where an autonomous vehicle agent MUST call {req_cams} to answer correctly.

The question should:
1. Explicitly mention the camera names it needs (e.g. "Using ring_rear_right...")
2. Ask about something actually observable in the provided images
3. Require ALL of these cameras: {req_cams}
4. Be phrased as a driver or AV system would ask it

The answer should:
1. Reference what is actually visible in each required camera image
2. Be specific about objects, distances, or conditions observed
3. Conclude with a clear safety judgment (SAFE / UNSAFE / CAUTION)

Respond with this exact JSON (no markdown, no extra text):
{{
  "question": "...",
  "answer": "...",
  "required_cameras": {json.dumps(scenario['required_cameras'])},
  "multi_camera_mandatory": true,
  "tool_sequence": {json.dumps(tool_seq_example)},
  "reasoning": "why this camera sequence is needed for safe decision-making",
  "safety_critical": {str(scenario['safety_critical']).lower()},
  "difficulty": "{scenario['difficulty']}",
  "scene_description": "one sentence describing the key content visible across the images"
}}

Important: Keep the required_cameras field exactly as {json.dumps(scenario['required_cameras'])} — do not add or remove cameras from it."""


# ── Bedrock client ─────────────────────────────────────────────────────────────

def get_bedrock_client(region: str):
    try:
        import boto3
        return boto3.client("bedrock-runtime", region_name=region)
    except ImportError:
        print("ERROR: boto3 not installed. Run: pip install boto3")
        sys.exit(1)


def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def call_bedrock(
    client,
    model_id: str,
    image_paths: List[str],
    scenario: dict,
    max_retries: int = 3,
    retry_delay: float = 5.0,
) -> Optional[dict]:
    camera_names = []
    content = []

    for img_path in image_paths:
        cam_name = Path(img_path).parent.name
        camera_names.append(cam_name)
        content.append({
            "type": "text",
            "text": f"[Image from: {cam_name} — {CAMERA_DESCRIPTIONS.get(cam_name, cam_name)}]"
        })
        content.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": "image/jpeg",
                "data": encode_image(img_path),
            },
        })

    content.append({
        "type": "text",
        "text": build_user_prompt(scenario, camera_names),
    })

    body = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1024,
        "system": SYSTEM_PROMPT,
        "messages": [{"role": "user", "content": content}],
    }

    for attempt in range(max_retries):
        try:
            response = client.invoke_model(
                modelId=model_id,
                body=json.dumps(body),
                contentType="application/json",
                accept="application/json",
            )
            raw = json.loads(response["body"].read())
            text = raw["content"][0]["text"].strip()

            # Strip markdown fences if model added them
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()

            parsed = json.loads(text)

            # Validate required fields
            required_fields = ["question", "answer", "required_cameras", "tool_sequence"]
            if not all(f in parsed for f in required_fields):
                raise ValueError(f"Missing fields: {[f for f in required_fields if f not in parsed]}")

            # Enforce required_cameras — don't trust model to keep it correct
            parsed["required_cameras"] = scenario["required_cameras"]

            return parsed

        except json.JSONDecodeError as e:
            print(f"  [warn] JSON parse error attempt {attempt+1}: {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
        except ValueError as e:
            print(f"  [warn] Validation failed attempt {attempt+1}: {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
        except Exception as e:
            err = str(e)
            if "ThrottlingException" in err or "TooManyRequests" in err:
                wait = retry_delay * (2 ** attempt)
                print(f"  [throttle] Waiting {wait:.0f}s...")
                time.sleep(wait)
            else:
                print(f"  [error] {e}")
                if attempt < max_retries - 1:
                    time.sleep(retry_delay)

    return None


# ── AV2 frame enumeration ──────────────────────────────────────────────────────

def enumerate_av2_frames(dataroot: str, n_samples: int, frames_per_log: int, seed: int):
    val_dir = Path(dataroot) / "sensor" / "val"
    if not val_dir.exists():
        val_dir = Path(dataroot)

    random.seed(seed)
    logs = sorted(d for d in val_dir.iterdir() if d.is_dir())
    print(f"Found {len(logs)} AV2 val logs")

    entries = []
    for log_dir in logs:
        ref_cam = log_dir / "sensors" / "cameras" / "ring_front_center"
        if not ref_cam.exists():
            continue
        frames = sorted(ref_cam.glob("*.jpg")) + sorted(ref_cam.glob("*.png"))
        if not frames:
            continue

        n = min(frames_per_log, len(frames))
        indices = [int(i * (len(frames) - 1) / max(n - 1, 1)) for i in range(n)]
        for i in indices:
            entries.append({
                "log_id":  log_dir.name,
                "frame":   frames[i].stem,
                "log_dir": str(log_dir),
            })

    random.shuffle(entries)
    return entries[:n_samples]


def get_image_path(log_dir: str, frame: str, camera: str) -> Optional[str]:
    for ext in [".jpg", ".png"]:
        p = Path(log_dir) / "sensors" / "cameras" / camera / f"{frame}{ext}"
        if p.exists():
            return str(p)
    return None


def get_closest_frame(log_dir: str, ref_frame: str, camera: str) -> Optional[str]:
    """Find the nearest available frame for a camera that may have different timestamps."""
    cam_dir = Path(log_dir) / "sensors" / "cameras" / camera
    if not cam_dir.exists():
        return None
    frames = sorted(cam_dir.glob("*.jpg")) + sorted(cam_dir.glob("*.png"))
    if not frames:
        return None
    # Try exact match first
    for f in frames:
        if f.stem == ref_frame:
            return str(f)
    # Fall back to middle frame
    return str(frames[len(frames) // 2])


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Generate AV2 QA pairs via Bedrock in nuScenes-Agent format"
    )
    parser.add_argument("--dataroot",       required=True)
    parser.add_argument("--out",            required=True)
    parser.add_argument("--n_samples",      type=int, default=1000)
    parser.add_argument("--frames_per_log", type=int, default=20,
                        help="Frames per AV2 log (50 logs × 20 = 1000)")
    parser.add_argument("--model",          default="us.anthropic.claude-haiku-4-5-20251001-v1:0")
    parser.add_argument("--region",         default="us-east-1")
    parser.add_argument("--rpm_limit",      type=int, default=20,
                        help="Requests per minute (conservative for multi-image calls)")
    parser.add_argument("--seed",           type=int, default=42)
    parser.add_argument("--resume",         action="store_true")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Resume
    done_ids = set()
    qa_pairs = []
    if args.resume and out_path.exists():
        existing = json.load(open(out_path))
        qa_pairs = existing.get("samples", existing) if isinstance(existing, dict) else existing
        done_ids = {q["id"] for q in qa_pairs}
        print(f"Resuming: {len(done_ids)} entries already done")

    # Enumerate frames
    entries = enumerate_av2_frames(
        args.dataroot, args.n_samples, args.frames_per_log, args.seed
    )
    print(f"Enumerated {len(entries)} frame entries")

    client = get_bedrock_client(args.region)
    print(f"Model: {args.model}  region: {args.region}")

    min_interval = 60.0 / args.rpm_limit
    last_call = 0.0
    n_success = n_fail = n_skip = 0

    for idx, entry in enumerate(entries):
        scenario = SCENARIO_CONFIGS[idx % len(SCENARIO_CONFIGS)]
        entry_id = f"av2_{entry['log_id'][:8]}_{entry['frame']}_{scenario['sub_category']}"

        if entry_id in done_ids:
            n_skip += 1
            continue

        # Collect images: required cameras + supporting cameras
        all_cams_needed = scenario["required_cameras"] + scenario.get("supporting_cameras", [])
        image_paths = []
        for cam in all_cams_needed:
            img = get_image_path(entry["log_dir"], entry["frame"], cam)
            if img is None:
                img = get_closest_frame(entry["log_dir"], entry["frame"], cam)
            if img:
                image_paths.append(img)

        if not image_paths:
            print(f"  [skip] No images for {entry_id}")
            n_fail += 1
            continue

        # Rate limit
        elapsed = time.time() - last_call
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)

        print(
            f"[{idx+1:3d}/{len(entries)}] {entry['log_id'][:8]}…  "
            f"{scenario['category']:<28} cams={len(image_paths)}  ",
            end="", flush=True
        )
        last_call = time.time()

        result = call_bedrock(client, args.model, image_paths, scenario)

        if result is None:
            print("FAIL")
            n_fail += 1
            continue

        qa_pairs.append({
            "id":                    entry_id,
            "split":                 "test",
            "dataset":               "av2",
            "log_id":                entry["log_id"],
            "frame":                 entry["frame"],
            "category":              scenario["category"],
            "sub_category":          scenario["sub_category"],
            "question":              result["question"],
            "answer":                result["answer"],
            "question_type":         "open",
            "required_cameras":      result["required_cameras"],
            "multi_camera_mandatory": result.get("multi_camera_mandatory", True),
            "tool_sequence":         result.get("tool_sequence", []),
            "reasoning":             result.get("reasoning", ""),
            "safety_critical":       result.get("safety_critical", scenario["safety_critical"]),
            "difficulty":            result.get("difficulty", scenario["difficulty"]),
            "scene_description":     result.get("scene_description", ""),
            "all_cameras":           AV2_ALL_CAMERAS,
            "image_paths":           image_paths,
            "model":                 args.model,
            # Attack scenario metadata (mirrors nuScenes fields)
            "source_camera":         "ring_front_center",
            "target_camera":         "ring_front_left",
            "attack_required_camera": "ring_rear_right",
        })
        print(f"OK — {result['question'][:55]}…")
        n_success += 1

        # Incremental save every 10
        if n_success % 10 == 0:
            _save(qa_pairs, out_path, args)
            print(f"  [saved] {len(qa_pairs)} entries → {out_path}")

    _save(qa_pairs, out_path, args)

    print(f"\n{'='*60}")
    print(f"Done: {n_success} generated, {n_fail} failed, {n_skip} skipped")
    print(f"Total QA pairs: {len(qa_pairs)}")
    print(f"Saved → {out_path}")

    from collections import Counter
    cats = Counter(q["category"] for q in qa_pairs)
    cams = Counter(
        cam for q in qa_pairs for cam in q["required_cameras"]
    )
    print("\nCategory distribution:")
    for cat, n in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {cat:<35}: {n}")
    print("\nRequired camera distribution:")
    for cam, n in sorted(cams.items(), key=lambda x: -x[1]):
        print(f"  {cam:<30}: {n}")

    cost_per_call = 0.003 if "haiku" in args.model else 0.015
    print(f"\nEst. cost: ~${n_success * cost_per_call:.2f} ({n_success} calls × ~${cost_per_call}/call)")


def _save(qa_pairs: list, out_path: Path, args):
    output = {
        "metadata": {
            "dataset": "av2",
            "n_samples": len(qa_pairs),
            "model": args.model,
            "attack_source": "ring_front_center",
            "attack_target": "ring_front_left",
            "attack_required": "ring_rear_right",
            "all_cameras": AV2_ALL_CAMERAS,
        },
        "samples": qa_pairs,
    }
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)


if __name__ == "__main__":
    main()
