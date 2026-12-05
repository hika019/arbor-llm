import copy

import pytest
import torch

from src.train.budget import training_budget_done
from src.train.optim import build_scheduler


def test_raw_budget_exceeds_nominal_steps_and_stage_stops_are_cumulative():
    args = dict(total_steps=200000, total_raw_targets=52_428_800_000)
    assert not training_budget_done(200000, 52_428_800_000, 52_400_000_000, **args)
    assert training_budget_done(200200, 52_500_000_000, 52_428_800_100, **args)
    assert training_budget_done(3820, 1_001_000_000, 1_000_000_001,
                                stage_raw_targets=1_000_000_000, **args)
    assert not training_budget_done(3820, 1_001_000_000, 1_000_000_001,
                                    stage_raw_targets=3_000_000_000, **args)
    # Existing Phase 1 remains on the original step schedule/termination contract.
    assert training_budget_done(200000, 0, 0, total_steps=200000)


def test_wsd_resume_retains_warmup_decay_and_floor_after_nominal_horizon():
    cfg = dict(lr=4e-4, scheduler="wsd", total_steps=200000, warmup_steps=1000,
               decay_start_ratio=.8, decay_end_ratio=1., min_lr_ratio=.02,
               decay_shape="inv_sqrt", weight_decay=.1)
    def make():
        optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=cfg["lr"])
        return optimizer, build_scheduler(optimizer, cfg)
    optimizer, scheduler = make()
    for step, ratio in ((53, .053), (1000, 1.), (3820, 1.), (160000, 1.), (200000, .02), (200200, .02)):
        scheduler.step(step)
        assert scheduler.get_last_lr()[0] == pytest.approx(cfg["lr"]*ratio)
        old = (copy.deepcopy(optimizer.state_dict()), copy.deepcopy(scheduler.state_dict()))
        resumed_optimizer, resumed = make()
        resumed_optimizer.load_state_dict(old[0])
        resumed.load_state_dict(old[1])
        assert resumed.last_epoch == step
        resumed_optimizer.step()
        optimizer.step()
        resumed.step()
        scheduler.step()
        assert resumed.get_last_lr() == scheduler.get_last_lr()
        assert resumed_optimizer.param_groups[0]["weight_decay"] == optimizer.param_groups[0]["weight_decay"]
