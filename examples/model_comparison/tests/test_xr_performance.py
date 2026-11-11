import json

import extend_sco_xiaomi
import pytest
from comparison.xr_performance import PRESETS, selected_performance
from optimize_sco_xiaomi import choose_preset, validate_measurement


def test_all_presets_keep_four_gpu_effective_batch_and_require_known_name(monkeypatch):
    fixed = [tuning for name, tuning in PRESETS.items() if not name.startswith("capacity")]
    assert all(tuning.batch * tuning.accumulation * 4 == 8 for tuning in fixed)
    assert PRESETS["capacity4"].batch * 4 == 16
    assert PRESETS["capacity8"].batch * 4 == 32
    monkeypatch.delenv("NERO_XR_PRESET", raising=False)
    assert selected_performance() is None
    monkeypatch.setenv("NERO_XR_PRESET", "no_ffn")
    assert selected_performance()[1].ffn_checkpointing is False
    monkeypatch.setenv("NERO_XR_PRESET", "typo")
    with pytest.raises(ValueError, match="Unknown"):
        selected_performance()


def test_select_only_meaningful_improvement_with_same_trainable_parameters():
    base = {
        "state": "passed",
        "seconds_per_update": 1.2,
        "max_memory_reserved": 50 * 2**30,
        "parameters": {"trainable": 4724},
    }
    results = {
        "baseline": base,
        "fast": {**base, "seconds_per_update": 0.7},
        "frozen": {**base, "seconds_per_update": 0.2, "parameters": {"trainable": 100}},
        "too_large": {**base, "seconds_per_update": 0.1, "max_memory_reserved": 79 * 2**30},
    }
    assert choose_preset(results) == "fast"
    assert choose_preset({"baseline": base, "fast": {**base, "seconds_per_update": 1.19}}) == "baseline"


def test_measurement_rejects_rank_that_did_not_restore_optimizer(tmp_path):
    for rank in range(4):
        (tmp_path / f"throughput_rank_{rank}.json").write_text(
            json.dumps(
                {
                    "rank": rank,
                    "world_size": 4,
                    "run_id": "trial",
                    "started_from_step": 30500,
                    "measured_updates": 60,
                    "optimizer_step": 30580,
                    "loss": 0.2,
                    "seconds_per_update": 1.2,
                    "max_memory_reserved": 50 * 2**30,
                    "parameters": {"trainable": 4724},
                }
            )
        )
        (tmp_path / f"resume_rank_{rank}.json").write_text(
            json.dumps(
                {
                    "optimizer_state_steps": [0 if rank == 3 else 30500],
                    "scheduler_steps": [30500],
                    "effective_batch": 8,
                }
            )
        )
    with pytest.raises(ValueError, match="all four training states"):
        validate_measurement(tmp_path, 30500, "trial")


@pytest.mark.parametrize(
    "results,expected",
    [
        ({}, False),
        ({"capacity8": {"state": "failed"}}, True),
        ({"capacity8": {"state": "passed", "max_memory_reserved": 74 * 2**30}}, False),
        ({"capacity8": {"state": "passed", "max_memory_reserved": 78 * 2**30}}, True),
        ({"capacity8": {"state": "failed"}, "capacity8_checkpoint": {"state": "failed"}}, False),
    ],
)
def test_memory_fallback_is_bounded_and_only_retries_unsafe_capacity(tmp_path, monkeypatch, results, expected):
    monkeypatch.setattr(extend_sco_xiaomi, "TUNING", tmp_path)
    (tmp_path / "optimization_status.json").write_text(json.dumps({"results": results}))
    assert extend_sco_xiaomi.needs_memory_fallback() is expected
