"""
Configuration loader for demo data generation parameters.
"""
import json
import os
from copy import deepcopy
from typing import Any, Dict, Optional

DEFAULT_PARAMS: Dict[str, Any] = {
    "gpu": {
        "loop_interval_seconds": 5,
        "mock": {
            "name": "NVIDIA A100 (Mock)",
            "uuid": "mock-uuid-001",
            "memory_total_gb": 40,
            "utilization_gpu": {"min": 40, "max": 95},
            "utilization_memory": {"min": 50, "max": 90},
            "temperature": {"min": 45, "max": 75},
            "power_usage": {"min": 200, "max": 300},
            "power_limit": 400,
            "clock_graphics": {"min": 1000, "max": 1400},
            "clock_memory": {"min": 1200, "max": 1600},
        },
    },
    "jobs": {
        "queue_max": 5,
        "loop_interval_seconds": 2,
        "data_size_mb": {"min": 100, "max": 500, "step": 100},
        "inference": {
            "model_load_seconds": 0.1,
            "data_load_seconds": 0.2,
            "compute_seconds": {"min": 1.0, "max": 5.0},
            "postprocess_seconds": 0.1,
            "gpu_utilization": {"min": 80, "max": 95},
        },
        "training": {
            "setup_seconds": 0.2,
            "epochs": 10,
            "epoch_seconds": {"min": 0.5, "max": 1.5},
            "loss": {"min": 0.1, "max": 0.5},
            "accuracy": {"min": 0.85, "max": 0.99},
            "final_loss": {"min": 0.05, "max": 0.2},
            "final_accuracy": {"min": 0.90, "max": 0.99},
        },
        "preprocessing": {
            "normalize_seconds": 0.3,
            "filter_seconds": 0.2,
            "transform_seconds": 0.4,
            "processed_samples": {"min": 10000, "max": 100000},
        },
        "generic": {"duration_seconds": {"min": 0.5, "max": 2.0}},
    },
    "seismic": {
        "loop_interval_seconds": 10,
        "data_size_mb": {"min": 500, "max": 1500, "step": 500},
        "chunks": {"min": 10, "max": 19},
        "ingestion_seconds": {"min": 0.5, "max": 2.0},
        "validation_seconds": 0.1,
        "transform_seconds": {"min": 0.2, "max": 0.8},
        "analysis_seconds": {"min": 0.3, "max": 1.0},
        "quality_score": {"min": 85, "max": 99},
        "storage_seconds": {"min": 0.1, "max": 0.5},
        "patterns_found": {"min": 5, "max": 20},
    },
}

_CACHED_PARAMS: Optional[Dict[str, Any]] = None


def _merge(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            base[key] = _merge(base.get(key, {}), value)
        else:
            base[key] = value
    return base


def _load_overrides() -> Dict[str, Any]:
    params_path = os.getenv(
        "NVIDIA_MONITORING_PARAMS_PATH",
        os.path.join(os.path.dirname(__file__), "data_params.json"),
    )
    try:
        with open(params_path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return {}
    except Exception:
        return {}


def get_params() -> Dict[str, Any]:
    global _CACHED_PARAMS
    if _CACHED_PARAMS is not None:
        return _CACHED_PARAMS
    params = deepcopy(DEFAULT_PARAMS)
    overrides = _load_overrides()
    _CACHED_PARAMS = _merge(params, overrides)
    return _CACHED_PARAMS


def get_range(params: Dict[str, Any], path: list[str], default_min: float, default_max: float) -> tuple[float, float]:
    current = params
    for key in path:
        if not isinstance(current, dict) or key not in current:
            return default_min, default_max
        current = current[key]
    if not isinstance(current, dict):
        return default_min, default_max
    min_val = current.get("min", default_min)
    max_val = current.get("max", default_max)
    try:
        min_val = float(min_val)
        max_val = float(max_val)
    except Exception:
        return default_min, default_max
    if min_val > max_val:
        return default_min, default_max
    return min_val, max_val
