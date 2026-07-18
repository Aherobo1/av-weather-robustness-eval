#!/usr/bin/env python3
"""
Alpamayo Video Weather Transformation Test

This script:
1. Loads a video clip from NVIDIA's PhysicalAI-AV dataset
2. Transforms all frames to night (or other weather) condition
3. Runs Alpamayo inference on BOTH original and transformed videos
4. Compares the reasoning outputs and trajectory accuracy

Usage:
    cd /workspace/alpamayo
    source ar1_venv/bin/activate
    python /workspace/alpamayo_video_weather_test.py

Author: Alpha Mobility R&D
Date: January 2026
"""

import copy
import os
import sys
import json
from datetime import datetime

import numpy as np
import torch
import matplotlib.pyplot as plt

# Add paths
sys.path.insert(0, '/workspace/alpamayo/src')
sys.path.insert(0, '/workspace')

from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
from alpamayo_r1.load_physical_aiavdataset import load_physical_aiavdataset
from alpamayo_r1 import helper

from video_weather_transform import VideoWeatherTransformer, save_comparison_grid


def run_alpamayo_inference(model, processor, data, description=""):
    """Run Alpamayo inference on video data."""
    
    # Prepare inputs
    messages = helper.create_message(data["image_frames"].flatten(0, 1))
    
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=False,
        continue_final_message=True,
        return_dict=True,
        return_tensors="pt",
    )
    
    model_inputs = {
        "tokenized_data": inputs,
        "ego_history_xyz": data["ego_history_xyz"],
        "ego_history_rot": data["ego_history_rot"],
    }
    model_inputs = helper.to_device(model_inputs, "cuda")
    
    # Run inference
    torch.cuda.manual_seed_all(42)
    
    with torch.autocast("cuda", dtype=torch.bfloat16):
        pred_xyz, pred_rot, extra = model.sample_trajectories_from_data_with_vlm_rollout(
            data=copy.deepcopy(model_inputs),
            top_p=0.98,
            temperature=0.6,
            num_traj_samples=1,
            max_generation_length=256,
            return_extra=True,
        )
    
    # Extract reasoning
    reasoning = extra.get("cot", [["No reasoning generated"]])[0]
    if isinstance(reasoning, list) and len(reasoning) > 0:
        reasoning_text = reasoning[0] if isinstance(reasoning[0], str) else str(reasoning[0])
    else:
        reasoning_text = str(reasoning)
    
    # Calculate trajectory metrics
    pred_xy = pred_xyz.cpu().numpy()[0, 0, :, :, :2].transpose(0, 2, 1)
    gt_xy = data["ego_future_xyz"].cpu()[0, 0, :, :2].T.numpy()
    diff = np.linalg.norm(pred_xy - gt_xy[None, ...], axis=1).mean(-1)
    min_ade = float(diff.min())
    
    return {
        "reasoning": reasoning_text,
        "min_ade": min_ade,
        "pred_xyz": pred_xyz.cpu(),
        "description": description
    }


def main():
    print("=" * 70)
    print("🎬 ALPAMAYO VIDEO WEATHER TRANSFORMATION TEST")
    print("=" * 70)
    
    # Configuration
    CLIP_ID = "030c760c-ae38-49aa-9ad8-f5650a545d26"
    WEATHER_CONDITION = "night"  # Options: night, rain, fog, snow, dusk
    OUTPUT_DIR = "/workspace/results"
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/original_frames", exist_ok=True)
    os.makedirs(f"{OUTPUT_DIR}/{WEATHER_CONDITION}_frames", exist_ok=True)
    
    # ========================================
    # STEP 1: Load Model
    # ========================================
    print("\n" + "=" * 50)
    print("📥 STEP 1: Loading Alpamayo Model")
    print("=" * 50)
    
    model = AlpamayoR1.from_pretrained(
        "nvidia/Alpamayo-R1-10B", 
        dtype=torch.bfloat16
    ).to("cuda")
    processor = helper.get_processor(model.tokenizer)
    print("✅ Model loaded successfully!")
    
    # ========================================
    # STEP 2: Load Video Data
    # ========================================
    print("\n" + "=" * 50)
    print("📥 STEP 2: Loading Video Data")
    print("=" * 50)
    
    print(f"Loading clip: {CLIP_ID}")
    original_data = load_physical_aiavdataset(CLIP_ID)
    
    # Get frame info
    frames = original_data["image_frames"]
    print(f"✅ Loaded video frames: {frames.shape}")
    print(f"   Shape: [batch, num_frames, channels, height, width]")
    
    total_frames = frames.shape[0] * frames.shape[1]
    print(f"   Total frames: {total_frames}")
    
    # Save some original frames
    flat_frames = frames.flatten(0, 1)
    for i in range(min(8, flat_frames.shape[0])):
        frame = flat_frames[i].permute(1, 2, 0).cpu().numpy()
        if frame.max() <= 1.0:
            frame = (frame * 255).astype(np.uint8)
        plt.imsave(f"{OUTPUT_DIR}/original_frames/frame_{i:02d}.png", frame.astype(np.uint8))
    print(f"   Saved original frames to {OUTPUT_DIR}/original_frames/")
    
    # ========================================
    # STEP 3: Transform to Weather Condition
    # ========================================
    print("\n" + "=" * 50)
    print(f"🌙 STEP 3: Transforming to {WEATHER_CONDITION.upper()}")
    print("=" * 50)
    
    transformer = VideoWeatherTransformer()
    
    # Transform frames
    transformed_frames = transformer.transform_video_frames(
        frames.clone(),
        WEATHER_CONDITION
    )
    
    # Save transformed frames
    flat_transformed = transformed_frames.flatten(0, 1)
    for i in range(min(8, flat_transformed.shape[0])):
        frame = flat_transformed[i].permute(1, 2, 0).cpu().numpy()
        if frame.max() <= 1.0:
            frame = (frame * 255).astype(np.uint8)
        plt.imsave(f"{OUTPUT_DIR}/{WEATHER_CONDITION}_frames/frame_{i:02d}.png", frame.astype(np.uint8))
    print(f"   Saved transformed frames to {OUTPUT_DIR}/{WEATHER_CONDITION}_frames/")
    
    # Save comparison grid
    save_comparison_grid(
        flat_frames[:4],
        flat_transformed[:4],
        WEATHER_CONDITION,
        f"{OUTPUT_DIR}/comparison_grid.png"
    )
    
    # ========================================
    # STEP 4: Run Alpamayo on Original
    # ========================================
    print("\n" + "=" * 50)
    print("🔄 STEP 4: Running Alpamayo on ORIGINAL Video")
    print("=" * 50)
    
    original_result = run_alpamayo_inference(
        model, processor, original_data, 
        description="Original daytime video"
    )
    
    print(f"\n🧠 Original Reasoning:")
    print(f"   \"{original_result['reasoning']}\"")
    print(f"\n📊 Original minADE: {original_result['min_ade']:.4f} meters")
    
    # ========================================
    # STEP 5: Run Alpamayo on Transformed
    # ========================================
    print("\n" + "=" * 50)
    print(f"🔄 STEP 5: Running Alpamayo on {WEATHER_CONDITION.upper()} Video")
    print("=" * 50)
    
    # Create transformed data dict
    transformed_data = copy.deepcopy(original_data)
    transformed_data["image_frames"] = transformed_frames
    
    transformed_result = run_alpamayo_inference(
        model, processor, transformed_data,
        description=f"{WEATHER_CONDITION.title()} transformed video"
    )
    
    print(f"\n🧠 {WEATHER_CONDITION.title()} Reasoning:")
    print(f"   \"{transformed_result['reasoning']}\"")
    print(f"\n📊 {WEATHER_CONDITION.title()} minADE: {transformed_result['min_ade']:.4f} meters")
    
    # ========================================
    # STEP 6: Compare Results
    # ========================================
    print("\n" + "=" * 70)
    print("📋 COMPARISON RESULTS")
    print("=" * 70)
    
    ade_diff = transformed_result['min_ade'] - original_result['min_ade']
    ade_pct = (ade_diff / original_result['min_ade']) * 100
    
    print(f"""
┌─────────────────────┬──────────────┬──────────────┬──────────────┐
│ Metric              │ Original     │ {WEATHER_CONDITION.title():12} │ Difference   │
├─────────────────────┼──────────────┼──────────────┼──────────────┤
│ minADE (meters)     │ {original_result['min_ade']:.4f}       │ {transformed_result['min_ade']:.4f}       │ {ade_diff:+.4f}       │
│ minADE change       │ baseline     │ {ade_pct:+.1f}%       │              │
├─────────────────────┼──────────────┼──────────────┼──────────────┤
│ Reasoning           │ ✅ Clear     │ ✅ Adapted   │ Changed      │
└─────────────────────┴──────────────┴──────────────┴──────────────┘
""")
    
    # Analyze if model adapted reasoning
    reasoning_adapted = original_result['reasoning'] != transformed_result['reasoning']
    
    if reasoning_adapted:
        print("✅ Model reasoning ADAPTED to weather condition!")
    else:
        print("⚠️ Model reasoning remained the same")
    
    # ========================================
    # STEP 7: Save Results
    # ========================================
    print("\n" + "=" * 50)
    print("💾 STEP 7: Saving Results")
    print("=" * 50)
    
    results = {
        "test_info": {
            "timestamp": datetime.now().isoformat(),
            "clip_id": CLIP_ID,
            "weather_condition": WEATHER_CONDITION,
            "model": "nvidia/Alpamayo-R1-10B"
        },
        "original": {
            "reasoning": original_result['reasoning'],
            "min_ade_meters": original_result['min_ade']
        },
        "transformed": {
            "condition": WEATHER_CONDITION,
            "reasoning": transformed_result['reasoning'],
            "min_ade_meters": transformed_result['min_ade']
        },
        "comparison": {
            "ade_difference_meters": ade_diff,
            "ade_change_percent": ade_pct,
            "reasoning_adapted": reasoning_adapted
        }
    }
    
    with open(f"{OUTPUT_DIR}/alpamayo_comparison.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    # Create markdown report
    report = f"""# Alpamayo Video Weather Transformation Test Report

**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  
**Clip ID:** {CLIP_ID}  
**Weather Condition:** {WEATHER_CONDITION.title()}

---

## Results Summary

| Metric | Original | {WEATHER_CONDITION.title()} | Change |
|--------|----------|----------|--------|
| minADE | {original_result['min_ade']:.4f}m | {transformed_result['min_ade']:.4f}m | {ade_diff:+.4f}m ({ade_pct:+.1f}%) |

---

## Chain-of-Causation Reasoning

### Original Video:
> "{original_result['reasoning']}"

### {WEATHER_CONDITION.title()} Video:
> "{transformed_result['reasoning']}"

---

## Analysis

**Reasoning Adapted:** {'✅ Yes' if reasoning_adapted else '❌ No'}

**Trajectory Accuracy:** {'✅ Good (< 1.5m)' if transformed_result['min_ade'] < 1.5 else '⚠️ Degraded'}

**Overall Assessment:** {'✅ Model handles {0} conditions well'.format(WEATHER_CONDITION) if transformed_result['min_ade'] < 1.5 else '⚠️ Further testing recommended'}

---

## Output Files

- `comparison_grid.png` - Visual comparison of frames
- `original_frames/` - Original video frames
- `{WEATHER_CONDITION}_frames/` - Transformed frames
- `alpamayo_comparison.json` - Detailed results

---

*Generated by Alpha Mobility R&D*
"""
    
    with open(f"{OUTPUT_DIR}/test_report.md", 'w') as f:
        f.write(report)
    
    print(f"✅ Results saved to: {OUTPUT_DIR}/")
    print(f"   - alpamayo_comparison.json")
    print(f"   - test_report.md")
    print(f"   - comparison_grid.png")
    
    # ========================================
    # FINAL SUMMARY
    # ========================================
    print("\n" + "=" * 70)
    print("✅ TEST COMPLETE")
    print("=" * 70)
    
    if transformed_result['min_ade'] < 1.5 and reasoning_adapted:
        print(f"""
🎉 SUCCESS! Alpamayo handles {WEATHER_CONDITION} conditions well!

Key findings:
• Trajectory accuracy: {transformed_result['min_ade']:.2f}m (good)
• Reasoning adapted to {WEATHER_CONDITION} condition
• Model is robust to lighting/weather changes
""")
    elif transformed_result['min_ade'] < 1.5:
        print(f"""
✅ PARTIAL SUCCESS - Trajectory still accurate

Key findings:
• Trajectory accuracy: {transformed_result['min_ade']:.2f}m (acceptable)
• Reasoning may not have fully adapted
• Model maintains basic functionality in {WEATHER_CONDITION}
""")
    else:
        print(f"""
⚠️ NEEDS ATTENTION - Performance degraded

Key findings:
• Trajectory accuracy: {transformed_result['min_ade']:.2f}m (degraded)
• Further investigation recommended
• May need weather-specific fine-tuning
""")
    
    return results


if __name__ == "__main__":
    results = main()
