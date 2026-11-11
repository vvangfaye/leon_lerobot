"""Native Cosmos config entry, selected by comparison.native_worker."""

import copy
import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def defer_unused_checkpoints():
    from cosmos_policy._src.imaginaire.utils import checkpoint_db

    original = checkpoint_db.get_checkpoint_path
    # Registry imports must not download unselected experiments' checkpoints.
    checkpoint_db.get_checkpoint_path = lambda uri, *args, **kwargs: uri
    try:
        yield
    finally:
        checkpoint_db.get_checkpoint_path = original


def nero_dataloader(bundle: str, batch_size: int):
    from cosmos_policy._src.imaginaire.lazy_config import LazyCall, LazyDict

    from comparison.cosmos_dataset import NeroCosmosDataset

    return LazyDict(
        {
            "dataset": LazyCall(NeroCosmosDataset)(bundle=bundle, chunk_size=50, is_train=True),
            "batch_size": batch_size,
            "num_workers": 0,
            "persistent_workers": False,
            "pin_memory": True,
            "drop_last": True,
            "timeout": 0,
            "pin_memory_device": "",
        }
    )


def make_config():
    import cosmos_policy.constants as constants

    constants.ACTION_DIM = constants.PROPRIO_DIM = 8
    constants.NUM_ACTIONS_CHUNK = 50
    from cosmos_policy._src.imaginaire.lazy_config import LazyDict
    from hydra.core.config_store import ConfigStore

    with defer_unused_checkpoints():
        from cosmos_policy.config.config_v2 import make_config_v2
        from cosmos_policy.config.experiment import cosmos_policy_experiment_configs as experiments

        cfg = make_config_v2()
    name = "cosmos_predict2_2b_480p_aloha_185_demos_4_tasks_mixture_foldshirt15_candiesinbowl45_candyinbag45_eggplantchickenonplate80"
    if os.environ.get("NERO_OPERATION") == "predict":
        name += "__inference_only"
    recipe = copy.deepcopy(getattr(experiments, name))
    # The released recipe targets eight GPUs. Match the actually launched group.
    recipe.setdefault("model", LazyDict({})).setdefault("config", {})["fsdp_shard_size"] = int(
        os.environ.get("WORLD_SIZE", "1")
    )
    bundle = Path(os.environ["NERO_BUNDLE"])
    recipe["dataloader_train"] = nero_dataloader(str(bundle), int(os.environ.get("NERO_BATCH", "1")))
    recipe["trainer"] = LazyDict(
        {
            "max_iter": int(os.environ.get("NERO_STEPS", "10000")),
            "run_validation": False,
            "logging_iter": 1,
        }
    )
    recipe["trainer"]["callbacks"] = {
        "checkpoint_retention": {"_target_": "comparison.cosmos_callbacks.CheckpointRetention"}
    }
    if os.environ.get("NERO_SCO_MONITOR") == "1":
        recipe["trainer"]["callbacks"]["native_progress"] = {
            "_target_": "comparison.remaining_cosmos.NativeProgress"
        }
    if os.environ.get("NERO_WEIGHTS_ONLY") == "1":
        recipe["trainer"]["callbacks"]["weights_only"] = {
            "_target_": "comparison.cosmos_callbacks.WeightsOnlyCheckpoint"
        }
    recipe["scheduler"] = LazyDict(
        {
            "warm_up_steps": [min(1000, max(1, int(os.environ.get("NERO_STEPS", "10000")) // 10)), 0],
        }
    )
    recipe["job"] = LazyDict(
        {
            "project": "nero",
            "group": "comparison",
            "name": Path(os.environ["NERO_OUTPUT"]).name,
            "wandb_mode": "disabled",
        }
    )
    recipe["checkpoint"] = LazyDict(
        {
            "load_path": os.environ["NERO_CHECKPOINT"],
            "load_training_state": os.environ.get("NERO_RESUME") == "1",
            "save_iter": int(os.environ.get("NERO_SAVE_EVERY", os.environ.get("NERO_STEPS", "10000"))),
        }
    )
    if os.environ.get("NERO_SCO_BENCHMARK") == "1":
        from cosmos_policy._src.imaginaire.lazy_config import LazyCall

        from .remaining_cosmos import BenchmarkCheckpointer

        recipe["checkpoint"]["type"] = LazyCall(BenchmarkCheckpointer)()
    if os.environ.get("NERO_VAE"):
        recipe.setdefault("model", LazyDict({})).setdefault("config", {}).setdefault("tokenizer", {})[
            "vae_pth"
        ] = os.environ["NERO_VAE"]
    ConfigStore.instance().store(group="experiment", name="nero_comparison", node=recipe, package="_global_")
    return cfg
