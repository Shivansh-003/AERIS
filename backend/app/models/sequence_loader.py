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


def _load_npz_metadata(
    npz_data: Any, seq_dir: Path, split: str
) -> List[Dict[str, Any]]:
    """Extract sample metadata from an .npz bundle or sidecar JSON if available."""
    if "metadata" in npz_data.files:
        raw_meta = npz_data["metadata"]
        if isinstance(raw_meta, np.ndarray) and raw_meta.ndim == 0:
            raw_val = raw_meta.item()
            if isinstance(raw_val, (str, bytes)):
                decoded = json.loads(raw_val)
                if isinstance(decoded, list):
                    return decoded
            elif isinstance(raw_val, list):
                return raw_val
        elif isinstance(raw_meta, np.ndarray):
            items = raw_meta.tolist()
            if items and isinstance(items[0], (str, bytes)):
                return [json.loads(item) for item in items]
            return items

    sidecar_path = seq_dir / f"{split}_metadata.json"
    if sidecar_path.exists():
        with open(sidecar_path, "r", encoding="utf-8") as f:
            decoded = json.load(f)
            if isinstance(decoded, list):
                return decoded

    logger.warning(
        f"Metadata unavailable for '{split}' loaded via .npz fallback in {seq_dir}. "
        "City and date fields will be empty unless metadata is supplied."
    )
    return []


def _validate_loaded_split(
    split: str,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    ys_arr: np.ndarray,
    meta_list: List[Dict[str, Any]],
    expected_lookback: Optional[int],
    expected_feature_count: Optional[int],
    expected_shape: Optional[List[int]],
) -> None:
    """Validate shapes, sample alignment, metadata consistency, and finiteness."""
    if x_arr.ndim != 3:
        raise ValueError(
            f"Split '{split}' X must be a 3D tensor (N, T, D), got shape {x_arr.shape}."
        )
    if y_arr.ndim != 1:
        raise ValueError(
            f"Split '{split}' y must be a 1D array (N,), got shape {y_arr.shape}."
        )
    if ys_arr.ndim != 1:
        raise ValueError(
            f"Split '{split}' y_scaled must be 1D (N,), got shape {ys_arr.shape}."
        )

    n_samples, seq_len, num_feats = x_arr.shape
    if not (n_samples == len(y_arr) == len(ys_arr)):
        raise ValueError(
            f"Sample count mismatch in split '{split}': "
            f"X={n_samples}, y={len(y_arr)}, y_scaled={len(ys_arr)}."
        )
    if meta_list and len(meta_list) != n_samples:
        raise ValueError(
            f"Metadata count mismatch in split '{split}': "
            f"metadata={len(meta_list)} vs X={n_samples}."
        )
    if expected_lookback is not None and seq_len != expected_lookback:
        raise ValueError(
            f"Lookback window mismatch in split '{split}': "
            f"tensor has T={seq_len}, metadata expects T={expected_lookback}."
        )
    if expected_feature_count is not None and num_feats != expected_feature_count:
        raise ValueError(
            f"Feature count mismatch in split '{split}': "
            f"tensor has D={num_feats}, metadata expects D={expected_feature_count}."
        )
    if expected_shape is not None and list(x_arr.shape) != list(expected_shape):
        raise ValueError(
            f"Tensor shape mismatch in split '{split}': "
            f"got {list(x_arr.shape)}, metadata expects {list(expected_shape)}."
        )

    for arr_name, arr in (("X", x_arr), ("y", y_arr), ("y_scaled", ys_arr)):
        if np.isnan(arr).any():
            nan_cnt = int(np.isnan(arr).sum())
            raise ValueError(
                f"NaN values detected in split '{split}' array '{arr_name}': {nan_cnt}."
            )
        if np.isinf(arr).any():
            inf_cnt = int(np.isinf(arr).sum())
            raise ValueError(
                f"Infinite values detected in split '{split}' '{arr_name}': {inf_cnt}."
            )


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
        ValueError: If array shapes, finiteness, or metadata counts are inconsistent.
    """
    seq_dir = Path(sequences_dir)
    meta_p = Path(metadata_path)

    if not seq_dir.exists():
        raise FileNotFoundError(f"Sequences directory not found: {seq_dir}")

    # Load feature names and sequence contract from metadata JSON
    feature_names: List[str] = []
    meta_lookback: Optional[int] = None
    meta_feature_count: Optional[int] = None
    meta_tensor_shapes: Dict[str, Dict[str, List[int]]] = {}

    if meta_p.exists():
        with open(meta_p, "r", encoding="utf-8") as f:
            meta_json = json.load(f)
        inner_meta = meta_json.get("metadata", {}) or {}
        config_meta = meta_json.get("config", {}) or {}

        feature_names = meta_json.get("feature_names") or inner_meta.get(
            "feature_names", []
        )
        meta_lookback = inner_meta.get(
            "lookback_window",
            meta_json.get("lookback_window", config_meta.get("lookback_window")),
        )
        meta_feature_count = meta_json.get(
            "feature_count",
            inner_meta.get("feature_count_per_timestep"),
        )
        meta_tensor_shapes = inner_meta.get("tensor_shapes", {}) or {}

    if not feature_names:
        feat_json_path = (
            seq_dir.parent.parent / "artifacts" / "sequences" / "sequence_features.json"
        )
        if feat_json_path.exists():
            with open(feat_json_path, "r", encoding="utf-8") as f:
                feat_json = json.load(f)
                feature_names = feat_json.get("feature_names", [])
                if meta_feature_count is None:
                    meta_feature_count = feat_json.get("feature_count")

    datasets: Dict[str, BaselineDataset] = {}
    resolved_lookback: Optional[int] = (
        int(meta_lookback) if meta_lookback is not None else None
    )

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
            x_arr = bundle["X"].detach().cpu().numpy()
            y_arr = bundle["y"].detach().cpu().numpy()
            ys_arr = bundle["y_scaled"].detach().cpu().numpy()
            meta_list = bundle.get("metadata", [])
            if not feature_names and "feature_names" in bundle:
                feature_names = bundle["feature_names"]

        elif npz_file.exists():
            with np.load(npz_file, allow_pickle=True) as npz_data:
                x_arr = npz_data["X"]
                y_arr = npz_data["y"]
                ys_arr = npz_data["y_scaled"]
                meta_list = _load_npz_metadata(npz_data, seq_dir, split)
        elif pt_file.exists():
            import torch

            bundle = torch.load(pt_file, weights_only=False)
            x_arr = bundle["X"].detach().cpu().numpy()
            y_arr = bundle["y"].detach().cpu().numpy()
            ys_arr = bundle["y_scaled"].detach().cpu().numpy()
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

        if resolved_lookback is None and x_arr.ndim == 3:
            resolved_lookback = int(x_arr.shape[1])
            logger.warning(
                f"Lookback window not found in metadata; inferred "
                f"lookback_window={resolved_lookback} from split '{split}'."
            )

        expected_shape = (
            meta_tensor_shapes.get(split, {}).get("X")
            if isinstance(meta_tensor_shapes, dict)
            else None
        )
        _validate_loaded_split(
            split=split,
            x_arr=x_arr,
            y_arr=y_arr,
            ys_arr=ys_arr,
            meta_list=meta_list,
            expected_lookback=resolved_lookback,
            expected_feature_count=(
                int(meta_feature_count)
                if meta_feature_count is not None
                else len(feature_names)
            ),
            expected_shape=expected_shape,
        )

        # Flatten sequence tensor
        orig_shape = x_arr.shape
        x_flat, _ = flatten_sequences(
            X_3d=x_arr,
            feature_names=feature_names,
            lookback_window=resolved_lookback,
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

    final_lookback = resolved_lookback if resolved_lookback is not None else 30
    flat_feature_names = generate_flattened_feature_names(
        feature_names=feature_names,
        lookback_window=final_lookback,
    )

    return datasets, feature_names, flat_feature_names
