"""Termination clocks are explicit; scheduler and stage checkpoints never reset them."""


def training_budget_done(step, consumed_bytes, raw_targets, *, total_steps=None,
                         total_bytes=None, total_raw_targets=None, stage_raw_targets=None):
    if stage_raw_targets is not None and raw_targets >= stage_raw_targets:
        return True
    if total_raw_targets is not None:
        # Explicit raw budget overrides the nominal step stop. A step-clock WSD
        # still finishes decay at total_steps and stays at its floor afterwards.
        return raw_targets >= total_raw_targets
    if total_steps is not None:
        return step >= total_steps
    return consumed_bytes >= total_bytes
