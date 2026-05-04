# nuScenes-Agent: A Multi-Camera Tool-Calling Benchmark for Agentic Autonomous Driving

> Anonymous submission to NeurIPS 2026 Datasets and Benchmarks Track

## Overview

nuScenes-Agent is the first benchmark that evaluates whether autonomous driving AI can **select the right cameras** and **call the right tools** — not just get the right answer.

- **5,000 QA pairs** across 7 safety-critical categories
- **50/50 open/closed** question split
- **9 perception tools** with annotated calling sequences
- **Process-level evaluation**: camera selection + tool orchestration + final answer

Dataset: [https://huggingface.co/datasets/se-bench-anon/nuScenes-Agent](https://huggingface.co/datasets/se-bench-anon/nuScenes-Agent)

---

## Repository Structure

```
nuScenes-Agent/
├── dataset/
│   ├── generate_neurips_dataset.py   # Two-pass GPT-4o-mini generation pipeline
│   └── finalize_dataset.py           # Cap, balance, and write final splits
├── evaluation/
│   ├── evaluate_neurips.py           # Full evaluation harness (all metrics)
│   └── run_all_baselines.py          # Run all baselines and print comparison table
├── agent/
│   ├── orchestrator.py               # ReAct-style agent loop
│   ├── memory.py                     # Scene memory module
│   └── prompts.py                    # System and user prompts
└── tools/
    ├── get_camera_view.py
    ├── detect_objects.py
    ├── detect_lanes.py
    ├── estimate_depth.py
    ├── estimate_velocity.py
    ├── fuse_cameras.py
    ├── cross_camera_verify.py
    ├── query_memory.py
    └── visual_qa.py
```

---

## Setup

```bash
pip install -r requirements.txt

# Install nuScenes devkit
git clone https://github.com/nutonomy/nuscenes-devkit.git
export PYTHONPATH=$PYTHONPATH:nuscenes-devkit/python-sdk

# Set OpenAI key (for generation and baselines)
export OPENAI_API_KEY="sk-..."
```

---

## Dataset Generation

```bash
# Generate the full dataset (resumes from checkpoint automatically)
python dataset/generate_neurips_dataset.py --workers 5

# Finalize: cap to balanced 5,000 samples and write splits
python dataset/finalize_dataset.py
```

**Output:** `processed/neurips/nuscenes_agent_neurips_{train,val,test,full}.json`

---

## Evaluation

### Run all baselines

```bash
python evaluation/run_all_baselines.py \
    --dataset processed/neurips/nuscenes_agent_neurips_val.json \
    --nuscenes /path/to/nuscenes/data \
    --max_samples 200
```

### Metrics computed

| Metric | Description |
|---|---|
| `overall_acc` | Answer accuracy (keyword match) |
| `safety_acc` | Accuracy on safety-critical samples |
| `camera_coverage` | Fraction of required cameras selected |
| `tool_f1` | F1 of predicted vs ground-truth tool sequence |
| `fnr` | False negative rate (missed hazards) |
| `car` | Camera accuracy rate |
| `avg_latency_s` | Mean inference latency |

### Evaluation protocols

- **Protocol A** — agent selects cameras from scratch
- **Protocol B** — oracle cameras provided (measures tool-use gap)

---

## Seven Safety-Critical Categories

| Category | Samples | Cameras |
|---|---|---|
| Lane Change Safety | 750 | FRONT, FRONT_LEFT, FRONT_RIGHT |
| Blind Spot Detection | 750 | BACK, BACK_LEFT, BACK_RIGHT |
| Intersection Navigation | 700 | FRONT, FRONT_LEFT, FRONT_RIGHT |
| 360° Situational Awareness | 700 | All 6 |
| Parking Maneuvers | 700 | BACK, BACK_LEFT, BACK_RIGHT |
| Emergency Response | 700 | FRONT, BACK, FRONT_RIGHT |
| Weather/Edge Cases | 700 | FRONT, FRONT_LEFT, FRONT_RIGHT |

---

## License

Dataset: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)  
Code: MIT  
Underlying nuScenes data: [nuScenes Terms of Use](https://www.nuscenes.org/terms-of-use)
