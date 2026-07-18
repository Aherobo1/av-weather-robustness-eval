# AV Weather Robustness Eval

This repository contains Alpha Mobility's Alpamayo weather-robustness experiments, synthetic weather transformation utilities, test notebooks, and the generated reports/results from those runs.

## What’s in this repo

The codebase is centered on three pieces:

1. Weather transformation utilities that modify video frames into night, rain, fog, snow, and dusk.
2. Alpamayo inference scripts that evaluate the NVIDIA `nvidia/Alpamayo-R1-10B` model on original and transformed driving clips.
3. Generated reports, comparison grids, and JSON outputs that summarize trajectory accuracy and reasoning consistency.

## Project Structure

```text
AV Weather Robustness Eval/
├── README.md
├── av_full_weather_test.py
├── av__video_weather_test.py
├── av_weather_inference.py
├── video_weather_transform.py
├── av_weather_test.ipynb
├── inference.ipynb
├── weather_transformation.ipynb
├── NVIDIA_Av_Weather_Research_Report.md
├── Alpamayo_Av_Weather_Test_Summary.md
├── Final_Weather_Test_Results_Summary.md
├── RunPod_Complete_Setup_Guide.md
├── weather_comparison.png
├── av_weather_results/
│   └── av_weather_demo_results.json
├── results/
│   ├── av_weather_comparison.json
│   ├── test_report.md
│   ├── night_frames/
│   └── original_frames/
├── results_full_test/
│   ├── full_test_report.md
│   ├── full_weather_test_results.json
│   ├── dusk_frames/
│   ├── fog_frames/
│   ├── night_frames/
│   ├── rain_frames/
│   └── snow_frames/
└── synthetic_weather_data/
```

This layout separates the reusable code from generated artifacts so it is easy to find the test scripts, the weather transform utilities, and the saved results.

## Repository Index

### Core scripts

- `video_weather_transform.py` - Frame-level weather transformation utilities and comparison-grid generation.
- `av_video_weather_test.py` - Single-clip test that compares original vs transformed video.
- `av_full_weather_test.py` - Multi-weather and multi-clip evaluation pipeline.
- `av_weather_inference.py` - Placeholder / currently empty file.

### Notebooks

- `av_weather_test.ipynb` - Notebook for av testing and experimentation.
- `inference.ipynb` - Notebook for inference experiments.
- `weather_transformation.ipynb` - Notebook for weather transformation work.

### Reports and summaries

- `NVIDIA_Av__Weather_Research_Report.md` - Technical research and GPU requirements.
- `av_Weather_Test_Summary.md` - Empty placeholder summary file.
- `Client_Summary_Av_Weather_Test.md` - Client-facing summary.
- `Final_Weather_Test_Results_Summary.md` - Final consolidated results and conclusions.
- `Boss_Response_Av_Weather_Video.md` - Internal response summary for the video test.

### Generated outputs

- `results/` - Single-run outputs, including comparison JSON, markdown report, and frame exports.
- `results_full_test/` - Full multi-weather test outputs, including JSON results and report.
- `av_weather_results/` - Demo result artifacts.
- `synthetic_weather_data/` - Synthetic weather image assets.
- `weather_comparison.png` - Overall visual comparison asset.

## Typical workflow

### 1. Transform video frames

`video_weather_transform.py` provides the `VideoWeatherTransformer` class, which can apply the following conditions:

- `night`
- `rain`
- `fog`
- `snow`
- `dusk`

### 2. Run Alpamayo evaluation

The two main evaluation scripts follow the same pattern:

- Load a clip from the NVIDIA PhysicalAI-AV dataset.
- Load `nvidia/Alpamayo-R1-10B`.
- Run inference on original and transformed frames.
- Compute minADE and compare reasoning outputs.
- Save PNG grids, JSON summaries, and markdown reports.

### 3. Review outputs

The generated reports in `results/` and `results_full_test/` provide the clearest summary of model performance across weather conditions.

## Expected outputs

Running the scripts typically produces:

- `comparison_grid.png`
- `*_all_weather_comparison.png`
- `alpamayo_comparison.json`
- `full_weather_test_results.json`
- `test_report.md`
- `full_test_report.md`
- Per-condition frame folders such as `original_frames/`, `night_frames/`, `rain_frames/`, `fog_frames/`, `snow_frames/`, and `dusk_frames/`

## Requirements

These scripts assume an Alpamayo runtime environment with:

- Python 3
- PyTorch with CUDA support
- `torch`, `numpy`, `matplotlib`, `pandas`, `Pillow`, and `opencv-python`
- NVIDIA Alpamayo source and helpers available at the paths referenced in the scripts
- A GPU with enough VRAM for `nvidia/Alpamayo-R1-10B` inference

The research report in `NVIDIA_Alpamayo_Research_Report.md` states that 24 GB VRAM is the minimum practical GPU target and that 80 GB of disk space is recommended.

## Notes

- Several scripts use absolute paths such as `/workspace/alpamayo/src` and `/workspace/results`. Those paths match the original RunPod environment and may need to be adjusted for local execution.
- The generated reports indicate that the model maintained trajectory accuracy across all tested weather conditions, with minADE remaining under the stated threshold.
- This README is an index of the current repository contents; it does not reproduce the full experiment reports.
# av-weather-robustness-eval
# av-weather-robustness-eval
# av-weather-robustness-eval
# av-weather-robustness-eval
