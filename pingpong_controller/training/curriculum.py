"""Shared advancement policy and resumable consecutive-window hold counting."""

from __future__ import annotations


CURRICULUM_GATE_RULE_VERSION = 1


CURRICULUM_POLICY = {
    "advance_mode": "converged",
    "allow_unconverged_advance": False,
    "advance_validation_mode": "off",
    "transactional_main_metric_guard": False,
    "stage_metric_warmup_updates": 0,
    "min_stage_updates": 0,
}


def consecutive_gate_hold(history: list[dict[str, object]], passed: bool, required: int) -> int:
    """Count consecutive window passes, including the current unstamped row.

    Missing/invalid evidence and gaps in update numbers reset the streak.
    Reconstruct from persisted rows so resume and process restarts agree.
    """
    if not passed or not history:
        return 0
    count = 1
    current_update = int(float(history[-1]["stage_update"]))
    for row in reversed(history[:-1]):
        if count >= max(1, required):
            break
        try:
            prior_update = float(row["stage_update"])
            prior_passed = float(row["convergence/base_stage_converged"])
            prior_rule = float(row["convergence/gate_rule_version"])
        except (KeyError, TypeError, ValueError, OverflowError):
            break
        if (prior_passed != 1.0 or prior_update != current_update - 1
                or prior_rule != CURRICULUM_GATE_RULE_VERSION):
            break
        count += 1
        current_update -= 1
    return count
