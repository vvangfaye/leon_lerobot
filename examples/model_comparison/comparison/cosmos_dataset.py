"""Reuse Cosmos's sampling/latent-frame code with NERO episodes and task text."""

from __future__ import annotations

import pickle
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
from cosmos_policy.datasets.aloha_dataset import ALOHADataset
from cosmos_policy.datasets.dataset_common import compute_monte_carlo_returns

from .dataset import Archive, Video, read_json

_DECODERS: OrderedDict[str, cv2.VideoCapture] = OrderedDict()


class VideoFrames:
    """Decode requested frames without keeping every demonstration in RAM."""

    def __init__(self, video: Video, length: int, size: int) -> None:
        self.video, self.length, self.size = video, length, size

    def __len__(self) -> int:
        return self.length

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        return state

    def __getitem__(self, index: int) -> np.ndarray:
        if not 0 <= index < self.length:
            raise IndexError(index)
        path = str(self.video.path)
        if path not in _DECODERS:
            _DECODERS[path] = cv2.VideoCapture(path)
            if len(_DECODERS) > 8:
                _, oldest = _DECODERS.popitem(last=False)
                oldest.release()
        _DECODERS.move_to_end(path)
        capture = _DECODERS[path]
        absolute = self.video.start_frame + index
        capture.set(cv2.CAP_PROP_POS_FRAMES, absolute)
        ok, bgr = capture.read()
        if not ok:
            raise ValueError(f"Failed to decode {self.video.path}, frame {absolute}")
        return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (self.size, self.size))

    def close(self) -> None:
        capture = _DECODERS.pop(str(self.video.path), None)
        if capture is not None:
            capture.release()


class NeroCosmosDataset(ALOHADataset):
    """Only the storage/initialization layer changes; sampling remains upstream."""

    def __init__(
        self,
        bundle: str,
        is_train: bool = True,
        chunk_size: int = 50,
        final_image_size: int = 224,
        t5_text_embeddings_path: str = "",
        use_image_aug: bool = True,
        use_stronger_image_aug: bool = True,
    ) -> None:
        root = Path(bundle)
        archive = Archive(root / "lerobot" / ("train" if is_train else "val"))
        self.data_dir = str(root / "cosmos")
        self.chunk_size, self.final_image_size = chunk_size, final_image_size
        self.use_image_aug, self.use_stronger_image_aug = use_image_aug, use_stronger_image_aug
        self.normalize_images = False
        self.normalize_actions = self.normalize_proprio = self.use_proprio = True
        self.num_duplicates_per_image = 4
        self.num_history_indices, self.history_spacing_factor = 0, 1
        self.return_value_function_returns = True
        self.gamma = 0.998
        self.debug = self.debug2 = False
        self.demonstration_sampling_prob = self.success_rollout_sampling_prob = 0.5
        self.dataset_stats = read_json(root / "cosmos/dataset_statistics.json")
        self.unique_commands = {row["tasks"][0] for row in archive.rows}
        self.data = {}
        self.num_steps = 0
        for i in range(len(archive.rows)):
            episode = archive.episode(i)
            frames = {
                camera: VideoFrames(video, len(episode.state), final_image_size)
                for camera, video in episode.videos.items()
            }
            values = {}
            for key, array in (("actions", episode.action), ("proprio", episode.state)):
                lo = np.asarray(self.dataset_stats[f"{key}_min"], dtype=np.float32)
                hi = np.asarray(self.dataset_stats[f"{key}_max"], dtype=np.float32)
                values[key] = np.where(hi > lo, 2 * (array - lo) / np.maximum(hi - lo, 1e-6) - 1, 0)
            self.data[i] = {
                **values,
                "command": episode.task,
                "num_steps": len(episode.state),
                "images": frames["head"],
                "left_wrist_images": frames["left"],
                "right_wrist_images": frames["right"],
                "is_lazy_video": False,
                "returns": compute_monte_carlo_returns(len(episode.state), 1.0, self.gamma),
                "success": True,
                "file_path": str(archive.root),
            }
            self.num_steps += len(episode.state)
        self.num_episodes = len(self.data)
        self._build_step_index_mapping()
        self.rollout_data = {i: dict(episode) for i, episode in self.data.items()}
        self.rollout_episode_metadata = {}
        self.rollout_num_episodes, self.rollout_num_steps = self.num_episodes, self.num_steps
        self._build_rollout_step_index_mapping()
        self._calculate_epoch_structure()
        self.t5_text_embeddings_path = t5_text_embeddings_path or str(root / "cosmos/t5_embeddings.pkl")
        self.t5_text_embeddings = {}
        if Path(self.t5_text_embeddings_path).is_file():
            # Locally generated official T5 cache; never load arbitrary network payloads.
            with open(self.t5_text_embeddings_path, "rb") as file:
                self.t5_text_embeddings = pickle.load(file)
        missing = self.unique_commands - self.t5_text_embeddings.keys()
        if missing:
            raise ValueError("Generate the official T5 embeddings before loading Cosmos training samples")
        for task in self.unique_commands:
            embedding = self.t5_text_embeddings[task]
            if not isinstance(embedding, torch.Tensor) or embedding.shape not in [
                (512, 1024),
                (1, 512, 1024),
            ]:
                raise ValueError("Unexpected Cosmos T5 embedding shape")
