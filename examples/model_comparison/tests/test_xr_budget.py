from comparison.xr_budget import resumed_budget


def test_larger_batches_keep_the_original_sample_budget():
    for batch, expected_end in [(8, 100000), (16, 65250), (32, 47875)]:
        budget = resumed_budget(30500, batch)
        assert budget.target_step == expected_end
        assert budget.samples_at(budget.target_step) == 800000
        assert budget.schedule_step(30500) == 30500
        assert budget.schedule_step(budget.target_step) == 100000


def test_another_resume_retains_consumed_samples_and_schedule_position():
    original = resumed_budget(30500, 32)
    same_batch = resumed_budget(31000, 32, original.metadata())
    assert same_batch.target_step == original.target_step
    assert same_batch.anchor_samples == 260000
    assert same_batch.schedule_step(31000) == original.schedule_step(31000)
    changed_batch = resumed_budget(31000, 16, original.metadata())
    assert changed_batch.samples_at(changed_batch.target_step) == 800000
    assert changed_batch.schedule_step(31000) == original.schedule_step(31000)
