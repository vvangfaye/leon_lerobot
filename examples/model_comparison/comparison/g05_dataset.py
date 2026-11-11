"""Keep an explicit episode split when using G0.5's native data pipeline."""

from pathlib import Path

from g05.data.base_lerobot_datasetV3 import BaseLerobotDatasetV3


class NeroG05Dataset(BaseLerobotDatasetV3):
    def __init__(self, dataset_dirs: list[str], is_training_set: bool = True, **kwargs) -> None:
        split = "train" if is_training_set else "val"
        roots = [str(Path(root) / split) for root in dataset_dirs]
        if any(not (Path(root) / "meta/info.json").is_file() for root in roots):
            raise ValueError(f"Prepared {split} split is missing; supply an explicit train/validation split")
        # The directories already implement the shared episode split. Never split frames again.
        kwargs.pop("val_set_proportion", None)
        super().__init__(roots, is_training_set=is_training_set, val_set_proportion=0.0, **kwargs)
