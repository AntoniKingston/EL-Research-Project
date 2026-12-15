from pathlib import Path

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split

from .domain import DatasetSplits


class DatasetService:
    @staticmethod
    def get_nested_splits(
        X,
        y: np.ndarray,
        n_splits: int = 5,
        is_classification: bool = True,
        seed: int = 42,
        max_train: int | None = None,
    ) -> list[DatasetSplits]:
        """Deterministic outer folds, each with a single 80/20 inner train/val split.

        With `max_train`, each outer training partition is first subsampled to `max_train`
        rows (stratified for classification, seed `seed + fold`); the inner split is drawn from
        the subsample and the outer test fold keeps its full size.
        """
        if is_classification:
            outer_cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        else:
            outer_cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = []
        for fold, (outer_train_idx, outer_test_idx) in enumerate(outer_cv.split(X, y)):
            if max_train is not None and len(outer_train_idx) > max_train:
                outer_train_idx, _ = train_test_split(
                    outer_train_idx,
                    train_size=max_train,
                    shuffle=True,
                    random_state=seed + fold,
                    stratify=y[outer_train_idx] if is_classification else None,
                )
                outer_train_idx = np.sort(outer_train_idx)
            y_outer_train = y[outer_train_idx] if is_classification else None
            inner_train_rel, inner_val_rel = train_test_split(
                np.arange(len(outer_train_idx)),
                test_size=0.20,
                shuffle=True,
                random_state=seed,
                stratify=y_outer_train,
            )
            splits.append(
                DatasetSplits(
                    fold=fold,
                    outer_train_idx=outer_train_idx,
                    outer_test_idx=outer_test_idx,
                    inner_train_idx=outer_train_idx[inner_train_rel],
                    inner_val_idx=outer_train_idx[inner_val_rel],
                )
            )
        return splits

    @staticmethod
    def inner_split(
        outer_train_idx: np.ndarray, y: np.ndarray, is_classification: bool, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """An additional 80/20 inner train/validation split of an outer training partition
        (repeated inner validation)."""
        train_rel, val_rel = train_test_split(
            np.arange(len(outer_train_idx)),
            test_size=0.20,
            shuffle=True,
            random_state=seed,
            stratify=y[outer_train_idx] if is_classification else None,
        )
        return outer_train_idx[train_rel], outer_train_idx[val_rel]

    @staticmethod
    def save_splits(path: str | Path, splits: list[DatasetSplits]) -> None:
        """Stores the split indices for the record (they are recomputed, never read back)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for s in splits:
            for part in ("outer_train_idx", "outer_test_idx", "inner_train_idx", "inner_val_idx"):
                arrays[f"fold{s.fold}_{part}"] = getattr(s, part)
        np.savez_compressed(path, **arrays)
