"""Use XR-1's native loader while masking the unobserved robot parts."""

from mibot.data.datasets.json_dataset import JsonDataset


class NeroXRDataset(JsonDataset):
    def _samples(self) -> list[dict]:
        samples = [
            {"file": path, "frame_index": frame}
            for path in self.files
            for frame in range(int(self._read_json(path)["num_frames"]))
        ]
        if not samples:
            raise ValueError("Training data has no frames")
        # A short step budget must not silently drop later demonstration episodes.
        if self.max_samples <= len(samples):
            return samples
        repeats, remainder = divmod(self.max_samples, len(samples))
        return samples * repeats + samples[:remainder]

    def __getitem__(self, index: int) -> dict:
        result = super().__getitem__(index)
        for key in ("action_mask", "vlm_action_mask"):
            result[key][:, :8] = 0
            result[key][:, 15:] = 0
        return result


def register_datamodule() -> None:
    from copy import deepcopy

    from mibot.data.datamodule.base_datamodule import BaseDataModule
    from mmengine import DATASETS
    from torch.utils.data import DistributedSampler
    from torchdata.stateful_dataloader import StatefulDataLoader

    @DATASETS.register_module(name="NeroDataModule", force=True)
    class NeroDataModule(BaseDataModule):
        def setup(self, stage: str | None = None) -> None:
            if stage in (None, "fit") and self.train_set is None:
                self.train_set = NeroXRDataset(deepcopy(self.params))

        def train_dataloader(self) -> StatefulDataLoader:
            if self.train_set is None:
                self.setup("fit")
            # Lightning's single-GPU strategy does not initialize torch.distributed.
            sampler = DistributedSampler(
                self.train_set,
                num_replicas=self.trainer.world_size,
                rank=self.trainer.global_rank,
                shuffle=True,
                seed=42,
            )
            return StatefulDataLoader(
                self.train_set,
                batch_size=self.batch_size,
                sampler=sampler,
                num_workers=2,
                prefetch_factor=2,
                collate_fn=self.collate_fn,
                persistent_workers=True,
                pin_memory=True,
            )
