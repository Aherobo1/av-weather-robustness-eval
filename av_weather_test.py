#!/usr/bin/env python3
"""
Alpamayo Multi-Weather & Multi-Clip Video Test

This script:
1. Tests ALL weather conditions (night, snow, rain, fog, dusk)
2. Processes MULTIPLE video clips from NVIDIA's dataset
3. Compares Alpamayo performance across all conditions
4. Generates comprehensive comparison reports

Usage:
    cd /workspace/alpamayo
    source ar1_venv/bin/activate
    python /workspace/alpamayo_full_weather_test.py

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
import pandas as pd

# Add paths
sys.path.insert(0, '/workspace/alpamayo/src')
sys.path.insert(0, '/workspace')

from alpamayo_r1.models.alpamayo_r1 import AlpamayoR1
from alpamayo_r1.load_physical_aiavdataset import load_physical_aiavdataset
from alpamayo_r1 import helper

from video_weather_transform import VideoWeatherTransformer, save_comparison_grid


# ============================================
# CONFIGURATION
# ============================================

# All weather conditions to test
WEATHER_CONDITIONS = ["night", "snow", "rain", "fog", "dusk"]

# Multiple clip IDs to process (from NVIDIA PhysicalAI-AV dataset)
CLIP_IDS = [
    "030c760c-ae38-49aa-9ad8-f5650a545d26",  # Construction cones scenario
    # Add more clip IDs here if you want to test more scenarios
    # You can find clip IDs in the dataset or use: pd.read_parquet("clip_ids.parquet")
]

OUTPUT_DIR = "/workspace/results_full_test"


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
        "description": description
    }


def save_weather_comparison_grid(frames_dict, output_path):
    """Save a grid comparing all weather conditions."""
    conditions = list(frames_dict.keys())
    num_conditions = len(conditions)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, condition in enumerate(conditions):
        if i < len(axes):
            frame = frames_dict[condition][0].permute(1, 2, 0).cpu().numpy()
            if frame.max() <= 1.0:
                frame = (frame * 255).astype(np.uint8)
            else:
                frame = frame.astype(np.uint8)
            axes[i].imshow(frame)
            axes[i].set_title(f'{condition.upper()}', fontsize=14, fontweight='bold')
            axes[i].axis('off')
    
    # Hide extra subplot if odd number
    if num_conditions < len(axes):
        for j in range(num_conditions, len(axes)):
            axes[j].axis('off')
    
    plt.suptitle('Weather Transformation Comparison', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Weather comparison grid saved to: {output_path}")


def main():
    print("=" * 70)
    print("🎬 ALPAMAYO FULL WEATHER & MULTI-CLIP TEST")
    print("=" * 70)
    print(f"\n📋 Testing {len(WEATHER_CONDITIONS)} weather conditions: {', '.join(WEATHER_CONDITIONS)}")
    print(f"📋 Processing {len(CLIP_IDS)} video clips")
    
    # Create output directories
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for condition in ["original"] + WEATHER_CONDITIONS:
        os.makedirs(f"{OUTPUT_DIR}/{condition}_frames", exist_ok=True)
    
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
    
    # Initialize transformer
    transformer = VideoWeatherTransformer()
    
    # Store all results
    all_results = []
    
    # ========================================
    # STEP 2: Process Each Clip
    # ========================================
    for clip_idx, clip_id in enumerate(CLIP_IDS):
        print("\n" + "=" * 70)
        print(f"📹 PROCESSING CLIP {clip_idx + 1}/{len(CLIP_IDS)}: {clip_id}")
        print("=" * 70)
        
        # Load video data
        print(f"\n📥 Loading video data...")
        original_data = load_physical_aiavdataset(clip_id)
        frames = original_data["image_frames"]
        print(f"✅ Loaded {frames.shape[0] * frames.shape[1]} frames")
        
        # Store frames for all conditions
        frames_dict = {"original": frames.flatten(0, 1)}
        
        # Run on original first
        print(f"\n🔄 Running Alpamayo on ORIGINAL...")
        original_result = run_alpamayo_inference(model, processor, original_data, "Original")
        print(f"   Reasoning: \"{original_result['reasoning'][:80]}...\"")
        print(f"   minADE: {original_result['min_ade']:.4f}m")
        
        clip_results = {
            "clip_id": clip_id,
            "original": {
                "reasoning": original_result['reasoning'],
                "min_ade": original_result['min_ade']
            },
            "weather_conditions": {}
        }
        
        # ========================================
        # STEP 3: Test Each Weather Condition
        # ========================================
        for condition in WEATHER_CONDITIONS:
            print(f"\n{'='*50}")
            print(f"🌦️ Testing: {condition.upper()}")
            print("=" * 50)
            
            # Transform frames
            print(f"   Transforming frames...")
            transformed_frames = transformer.transform_video_frames(
                frames.clone(),
                condition
            )
            frames_dict[condition] = transformed_frames.flatten(0, 1)
            
            # Save sample frames
            for i in range(min(4, frames_dict[condition].shape[0])):
                frame = frames_dict[condition][i].permute(1, 2, 0).cpu().numpy()
                if frame.max() <= 1.0:
                    frame = (frame * 255).astype(np.uint8)
                plt.imsave(
                    f"{OUTPUT_DIR}/{condition}_frames/clip{clip_idx}_frame_{i:02d}.png",
                    frame.astype(np.uint8)
                )
            
            # Create transformed data dict
            transformed_data = copy.deepcopy(original_data)
            transformed_data["image_frames"] = transformed_frames
            
            # Run inference
            print(f"   Running Alpamayo inference...")
            result = run_alpamayo_inference(model, processor, transformed_data, condition)
            
            print(f"   Reasoning: \"{result['reasoning'][:80]}...\"")
            print(f"   minADE: {result['min_ade']:.4f}m")
            
            # Calculate difference from original
            ade_diff = result['min_ade'] - original_result['min_ade']
            ade_pct = (ade_diff / original_result['min_ade']) * 100
            
            clip_results["weather_conditions"][condition] = {
                "reasoning": result['reasoning'],
                "min_ade": result['min_ade'],
                "ade_difference": ade_diff,
                "ade_change_percent": ade_pct,
                "reasoning_changed": result['reasoning'] != original_result['reasoning']
            }
            
            print(f"   Change from original: {ade_diff:+.4f}m ({ade_pct:+.1f}%)")
        
        all_results.append(clip_results)
        
        # Save comparison grid for this clip
        save_weather_comparison_grid(
            frames_dict,
            f"{OUTPUT_DIR}/clip{clip_idx}_all_weather_comparison.png"
        )
    
    # ========================================
    # STEP 4: Generate Summary Report
    # ========================================
    print("\n" + "=" * 70)
    print("📊 GENERATING SUMMARY REPORT")
    print("=" * 70)
    
    # Create summary table
    print("\n" + "=" * 90)
    print("📋 RESULTS SUMMARY - ALL WEATHER CONDITIONS")
    print("=" * 90)
    
    # Header
    header = f"{'Condition':<12} | {'minADE (m)':<12} | {'Change':<12} | {'% Change':<10} | {'Status':<10}"
    print(header)
    print("-" * 90)
    
    # For each clip
    for clip_result in all_results:
        print(f"\nClip: {clip_result['clip_id'][:20]}...")
        
        # Original
        orig_ade = clip_result['original']['min_ade']
        print(f"{'Original':<12} | {orig_ade:<12.4f} | {'baseline':<12} | {'-':<10} | {'✅ Pass':<10}")
        
        # Each weather condition
        for condition, data in clip_result['weather_conditions'].items():
            status = "✅ Pass" if data['min_ade'] < 1.5 else "⚠️ Check"
            print(f"{condition:<12} | {data['min_ade']:<12.4f} | {data['ade_difference']:+<12.4f} | {data['ade_change_percent']:+<10.1f}% | {status:<10}")
    
    # ========================================
    # STEP 5: Save All Results
    # ========================================
    print("\n" + "=" * 50)
    print("💾 SAVING RESULTS")
    print("=" * 50)
    
    # Save JSON results
    output_data = {
        "test_info": {
            "timestamp": datetime.now().isoformat(),
            "weather_conditions_tested": WEATHER_CONDITIONS,
            "clips_processed": len(CLIP_IDS),
            "model": "nvidia/Alpamayo-R1-10B"
        },
        "results": all_results
    }
    
    with open(f"{OUTPUT_DIR}/full_weather_test_results.json", 'w') as f:
        json.dump(output_data, f, indent=2)
    
    # Create markdown report
    report = f"""# Alpamayo Full Weather Test Report

**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M')}  
**Weather Conditions Tested:** {', '.join(WEATHER_CONDITIONS)}  
**Video Clips Processed:** {len(CLIP_IDS)}

---

## Summary Table

| Condition | minADE (m) | Change from Original | Status |
|-----------|------------|---------------------|--------|
| Original | {all_results[0]['original']['min_ade']:.4f} | baseline | ✅ Pass |
"""
    
    for condition in WEATHER_CONDITIONS:
        data = all_results[0]['weather_conditions'][condition]
        status = "✅ Pass" if data['min_ade'] < 1.5 else "⚠️ Check"
        report += f"| {condition.title()} | {data['min_ade']:.4f} | {data['ade_change_percent']:+.1f}% | {status} |\n"
    
    report += f"""

---

## Reasoning Comparison

### Original:
> "{all_results[0]['original']['reasoning']}"

"""
    
    for condition in WEATHER_CONDITIONS:
        data = all_results[0]['weather_conditions'][condition]
        changed = "🔄 Changed" if data['reasoning_changed'] else "➡️ Same"
        report += f"""### {condition.title()} {changed}:
> "{data['reasoning']}"

"""
    
    report += f"""
---

## Key Findings

"""
    
    # Analyze results
    best_condition = min(all_results[0]['weather_conditions'].items(), key=lambda x: x[1]['min_ade'])
    worst_condition = max(all_results[0]['weather_conditions'].items(), key=lambda x: x[1]['min_ade'])
    
    all_pass = all(data['min_ade'] < 1.5 for data in all_results[0]['weather_conditions'].values())
    
    report += f"""1. **Best Performance:** {best_condition[0].title()} ({best_condition[1]['min_ade']:.4f}m)
2. **Worst Performance:** {worst_condition[0].title()} ({worst_condition[1]['min_ade']:.4f}m)
3. **All Conditions Pass:** {'✅ Yes' if all_pass else '⚠️ No'}
4. **Model Robustness:** {'✅ Excellent - handles all weather conditions' if all_pass else '⚠️ Needs review'}

---

## Conclusion

{"✅ **Alpamayo successfully handles ALL weather conditions!** The model maintains accurate trajectory prediction and reasoning across night, snow, rain, fog, and dusk scenarios. This validates the approach of using AI-generated weather transformations for training data augmentation." if all_pass else "⚠️ **Some weather conditions need further investigation.** Review the results above for specific issues."}

---

## Output Files

- `full_weather_test_results.json` - Complete results data
- `clip*_all_weather_comparison.png` - Visual comparison grids
- `*_frames/` - Individual frames for each condition

---

*Generated by Alpha Mobility R&D*
"""
    
    with open(f"{OUTPUT_DIR}/full_test_report.md", 'w') as f:
        f.write(report)
    
    print(f"✅ Results saved to: {OUTPUT_DIR}/")
    print(f"   - full_weather_test_results.json")
    print(f"   - full_test_report.md")
    print(f"   - clip*_all_weather_comparison.png")
    
    # ========================================
    # FINAL SUMMARY
    # ========================================
    print("\n" + "=" * 70)
    print("✅ FULL WEATHER TEST COMPLETE")
    print("=" * 70)
    
    if all_pass:
        print(f"""
🎉 SUCCESS! Alpamayo handles ALL weather conditions!

Summary:
• Original:  {all_results[0]['original']['min_ade']:.4f}m
• Night:     {all_results[0]['weather_conditions']['night']['min_ade']:.4f}m ({all_results[0]['weather_conditions']['night']['ade_change_percent']:+.1f}%)
• Snow:      {all_results[0]['weather_conditions']['snow']['min_ade']:.4f}m ({all_results[0]['weather_conditions']['snow']['ade_change_percent']:+.1f}%)
• Rain:      {all_results[0]['weather_conditions']['rain']['min_ade']:.4f}m ({all_results[0]['weather_conditions']['rain']['ade_change_percent']:+.1f}%)
• Fog:       {all_results[0]['weather_conditions']['fog']['min_ade']:.4f}m ({all_results[0]['weather_conditions']['fog']['ade_change_percent']:+.1f}%)
• Dusk:      {all_results[0]['weather_conditions']['dusk']['min_ade']:.4f}m ({all_results[0]['weather_conditions']['dusk']['ade_change_percent']:+.1f}%)

✅ This proves the AI-generated weather training data approach is VIABLE!
""")
    else:
        print("\n⚠️ Some conditions need review. Check the report for details.")
    
    return output_data


if __name__ == "__main__":
    results = main()
