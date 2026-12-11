# -*- coding: utf-8 -*-
"""Central path configuration for the TAMFuse/IR-visible fusion experiments.

Dataset images and checkpoints are intentionally not redistributed. Set the
environment variables below or place datasets under ``datasets/``.
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("TAMFUSE_ROOT", Path(__file__).resolve().parents[1]))
CODE = ROOT / "code"
DATA = ROOT / "data"
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
BASELINES = ROOT / "baselines"
METRICS = ROOT / "metrics"
FIGURES = ROOT / "figures"
REPORT = ROOT / "report"

TNO_ROOT = Path(os.environ.get(
    "TNO_ROOT", ROOT / "datasets" / "TNO_Image_Fusion_Dataset"
))
ROAD_ROOT = Path(os.environ.get(
    "ROADSCENE_ROOT", ROOT / "datasets" / "RoadScene-master"
))
ROAD_IR = ROAD_ROOT / "infrared"
ROAD_VIS = ROAD_ROOT / "crop_HR_visible"

IMG_SIZE = (256, 256)
SEED = 42
ROAD_TRAIN_N = 181
