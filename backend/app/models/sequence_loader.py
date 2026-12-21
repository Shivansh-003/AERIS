"""AERIS Baseline Sequence Loader and Deterministic Flattening Engine.

Loads 30-day multivariate sequence tensors (N, 30, 82) and performs
deterministic, leak-free flattening into 2,460-dimensional tabular matrices
(N, 2460) for tree-based GBDT baselines (XGBoost and LightGBM).
"""

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

logger = logging.getLogger("aeris.models.sequence_loader")


@dataclass
class BaselineDataset:
    """Container for flattened tabular baseline dataset and sample metadata."""

    X_flat: np.ndarray  # Shape: (N, 2460)
    y: np.ndarray  # Shape: (N,) - continuous unscaled AQI
    y_scaled: np.ndarray  # Shape: (N,) - scaled AQI target
    metadata: List[Dict[str, Any]]
    split_name: str
    original_shape: Tuple[int, int, int]  # (N, 30, 82)


def generate_flattened_feature_names(
    feature_names: List[str],
    lookback_window: int = 30,
) -> List[str]:
    """Generate deterministic flattened feature column names.

    Convention:
        Step index 0 (earliest day) -> "t-29__{feature}"
        Step index 29 (current day)  -> "t-0__{feature}"

    Args:
        feature_names: List of 82 base engineered feature names.
        lookback_window: Number of consecutive days in lookback window (default: 30).

    Returns:
        List of lookback_window * len(feature_names) unique, deterministic column names.
    """
    flat_names: List[str] = []
    for step in range(lookback_window):
        lag_label = f"t-{lookback_window - 1 - step}"
        for feat in feature_names:
            flat_names.append(f"{lag_label}__{feat}")
    return flat_names


def flatten_sequences(
    X_3d: np.ndarray,
    feature_names: List[str],
    lookback_window: int = 30,
) -> Tuple[np.ndarray, List[str]]:
    """Deterministically flatten 3D sequence tensor (N, 30, D) into 2D tabular matrix.

    Args:
        X_3d: 3D sequence array with shape (N, lookback_window, num_features).
        feature_names: List of base feature names corresponding to the 3rd dimension.
        lookback_window: Expected sequence length (default: 30).

    Returns:
        Tuple of (X_flat, flattened_feature_names) where X_flat has shape (N, 30 * D).

    Raises:
        ValueError: If array dimensions or feature count do not match expected shapes.
    """
    if X_3d.ndim != 3:
        raise ValueError(
            f"Expected 3D array (N, {lookback_window}, D), got ndim={X_3d.ndim}"
        )

    n_samples, seq_len, num_feats = X_3d.shape
    if seq_len != lookback_window:
        raise ValueError(
            f"Expected lookback window {lookback_window}, got seq_len={seq_len}"
        )
    if num_feats != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: 3D tensor has {num_feats} features, "
            f"but {len(feature_names)} feature names were provided."
        )

    # Deterministic C-contiguous flattening: step 0 features, then step 1 features, ...
    X_flat = np.ascontiguousarray(
        X_3d.reshape(n_samples, seq_len * num_feats), dtype=np.float32
    )
    flat_names = generate_flattened_feature_names(
        feature_names=feature_names,
        lookback_window=lookback_window,
    )

    return X_flat, flat_names


def load_baseline_sequences(
    sequences_dir: Union[str, Path] = "data/processed/sequences",
    metadata_path: Union[str, Path] = "data/artifacts/sequences/sequence_metadata.json",
    preferred_format: str = "pt",
) -> Tuple[Dict[str, BaselineDataset], List[str], List[str]]:
    """Load train, val, and test sequence datasets and produce flattened matrices.

    Args:
        sequences_dir: Path to directory containing saved sequence files.
        metadata_path: Path to sequence metadata JSON file.
        preferred_format: Preferred storage format to read ('pt' or 'npz').

    Returns:
        Tuple of (datasets_dict, base_feature_names, flattened_feature_names).

    Raises:
        FileNotFoundError: If sequence files or metadata cannot be found.
        ValueError: If array shapes or metadata counts are inconsistent.
    """
    seq_dir = Path(sequences_dir)
    meta_p = Path(metadata_path)

    if not seq_dir.exists():
        raise FileNotFoundError(f"Sequences directory not found: {seq_dir}")

    # Load feature names from metadata or artifact JSON
    feature_names: List[str] = []
    if meta_p.exists():
        with open(meta_p, "r", encoding="utf-8") as f:
            meta_json = json.load(f)
            feature_names = meta_json.get("feature_names", [])

    if not feature_names:
        feat_json_path = (
            seq_dir.parent.parent / "artifacts" / "sequences" / "sequence_features.json"
        )
        if feat_json_path.exists():
            with open(feat_json_path, "r", encoding="utf-8") as f:
                feat_json = json.load(f)
                feature_names = feat_json.get("feature_names", [])

    datasets: Dict[str, BaselineDataset] = {}

    for split in ["train", "val", "test"]:
        pt_file = seq_dir / f"{split}_sequences.pt"
        npz_file = seq_dir / f"{split}_sequences.npz"

        x_arr: Optional[np.ndarray] = None
        y_arr: Optional[np.ndarray] = None
        ys_arr: Optional[np.ndarray] = None
        meta_list: List[Dict[str, Any]] = []

        if preferred_format == "pt" and pt_file.exists():
            import torch

            bundle = torch.load(pt_file, weights_only=False)
            x_arr = bundle["X"].numpy()
            y_arr = bundle["y"].numpy()
            ys_arr = bundle["y_scaled"].numpy()
            meta_list = bundle.get("metadata", [])
            if not feature_names and "feature_names" in bundle:
                feature_names = bundle["feature_names"]

        elif npz_file.exists():
            npz_data = np.load(npz_file, allow_pickle=True)
            x_arr = npz_data["X"]
            y_arr = npz_data["y"]
            ys_arr = npz_data["y_scaled"]
        elif pt_file.exists():
            import torch

            bundle = torch.load(pt_file, weights_only=False)
            x_arr = bundle["X"].numpy()
            y_arr = bundle["y"].numpy()
            ys_arr = bundle["y_scaled"].numpy()
            meta_list = bundle.get("metadata", [])
            if not feature_names and "feature_names" in bundle:
                feature_names = bundle["feature_names"]
        else:
            raise FileNotFoundError(
                f"Missing sequence file for '{split}' in {seq_dir} (checked .pt/.npz)"
            )

        if not feature_names:
            raise ValueError(
                f"Feature names could not be resolved for '{split}'"
            )

        # Flatten sequence tensor
        orig_shape = x_arr.shape
        x_flat, flat_names = flatten_sequences(
            X_3d=x_arr,
            feature_names=feature_names,
            lookback_window=30,
        )

        datasets[split] = BaselineDataset(
            X_flat=x_flat,
            y=y_arr,
            y_scaled=ys_arr,
            metadata=meta_list,
            split_name=split,
            original_shape=orig_shape,
        )
        logger.info(
            f"Loaded {split} split: {orig_shape} -> flattened to {x_flat.shape}, "
            f"targets={len(y_arr)}"
        )

    flat_feature_names = generate_flattened_feature_names(
        feature_names=feature_names,
        lookback_window=30,
    )

    return datasets, feature_names, flat_feature_names
