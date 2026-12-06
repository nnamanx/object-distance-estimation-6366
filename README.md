# Object Distance Estimation Using Neural Networks

**Course:** CSCI 4/6366: Neural Networks & Deep Learning

## Project Summary
Combines **YOLO11x** object detection and **MiDaS** (`DPT_Large` and `MiDaS_small`) monocular depth estimation with classical stereo geometry (`OpenCV StereoSGBM` + WLS filtering) and known-object-size heuristics across indoor and outdoor scenes.

## Team Members
* **Ilaha Behbudova** - `@ibehbudova7711` (Data & Stereo Geometry)
* **Nijat Jafarov** - `@nijatjafarov` (Neural Depth / MiDaS Integration)
* **Laman Khudadatzada** - `@nnamanx` (Object Detection & Distance Aggregation)
* **Aysu Sarkarova** - `@<aysu-github-username>` (Evaluation, Metrics & Visualizations)

## Datasets
* **KITTI 2015 Stereo / Scene Flow Dataset:** https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php
* **Custom Indoor Stereo Pairs & OpenCV Calibration Reference:** https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html

## Repository Structure
* `stereo/` - Sample stereo pairs and calibration data
* `src/distance_utils.py` - Stereo depth, perspective size, and MiDaS scaling helpers
* `notebooks/01_initial_pipeline.ipynb` - StereoSGBM baseline and MiDaS comparison
* `notebooks/02_object_distance.ipynb` - YOLO11x detection and 3-way distance estimation
* `notebooks/03_evaluation_analysis.ipynb` - Evaluation and cross-method comparison
* `requirements.txt` - Python dependencies

## Roadmap Status
- [x] Project setup, datasets, and StereoSGBM baseline
- [x] MiDaS monocular depth comparison
- [x] YOLO11x detection and distance estimation
- [x] Utility helpers and evaluation notebook
- [ ] Final presentation slides, architecture diagram, and demo polish
