"""
Temperature Target Schedules
=============================

The control target is specified as a 5-tuple:
    [T_low, T_high, T_hard_low, T_hard_high, T_cap_high]

Where:
    T_low / T_high — soft target band (°C)
    T_hard_low / T_hard_high — hard constraint band (°C)
    T_cap_high — absolute cap (°C)

The schedule is defined by growth stage (day from transplant) and
time of day.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass
class TargetScheduleConfig:
    """Configuration for the day/hour-based temperature target schedule.

    Parameters
    ----------
    stages : list of (int, dict), optional
        List of (start_day, hour_schedule) pairs.
        Each hour_schedule is a list of 5 (hour, target_5tuple).
        Replaces the default hard-coded schedule.
    """

    stages: List[Tuple[int, List[Tuple[int, List[float]]]]] = None


# Default 5-stage schedule matching the paper
_DEFAULT_SCHEDULE: List[Tuple[int, List[Tuple[int, List[float]]]]] = [
    # Stage 1: days 0-13
    (
        0,
        [
            (0, [8, 15, 5, 30, 30]),
            (6, [8, 15, 5, 30, 30]),
            (10, [15, 22, 5, 30, 30]),
            (11, [18, 28, 5, 30, 30]),
            (15, [15, 22, 5, 30, 30]),
            (18, [8, 15, 5, 30, 30]),
        ],
    ),
    # Stage 2: days 14-34
    (
        14,
        [
            (0, [5, 10, 5, 25, 30]),
            (6, [5, 10, 5, 25, 30]),
            (10, [15, 20, 5, 25, 30]),
            (11, [18, 25, 5, 25, 30]),
            (15, [15, 20, 5, 25, 30]),
            (18, [5, 10, 5, 25, 30]),
        ],
    ),
    # Stage 3: days 35-48
    (
        35,
        [
            (0, [8, 12, 5, 28, 30]),
            (6, [8, 12, 5, 28, 30]),
            (10, [18, 20, 5, 28, 30]),
            (11, [22, 28, 5, 28, 30]),
            (15, [18, 22, 5, 28, 30]),
            (18, [8, 12, 5, 28, 30]),
        ],
    ),
    # Stage 4: days 49-83
    (
        49,
        [
            (0, [8, 10, 10, 28, 32]),
            (6, [8, 10, 10, 28, 32]),
            (10, [22, 25, 10, 28, 32]),
            (11, [22, 28, 10, 28, 32]),
            (15, [20, 25, 10, 28, 32]),
            (18, [8, 10, 10, 28, 32]),
        ],
    ),
    # Stage 5: days 84+
    (
        84,
        [
            (0, [5, 10, 10, 30, 30]),
            (6, [5, 10, 10, 30, 30]),
            (10, [20, 25, 10, 30, 30]),
            (11, [20, 25, 10, 30, 30]),
            (15, [20, 25, 10, 30, 30]),
            (18, [5, 10, 10, 30, 30]),
        ],
    ),
]


def target_schedule(time_seconds: float, config: TargetScheduleConfig = None) -> List[float]:
    """Get temperature target for a given time.

    Parameters
    ----------
    time_seconds : float
        Elapsed time from simulation start (seconds).
    config : TargetScheduleConfig, optional
        Schedule configuration. Uses the default 5-stage schedule
        if not provided.

    Returns
    -------
    list of 5 floats
        [T_low, T_high, T_hard_low, T_hard_high, T_cap_high]
    """
    schedule = _DEFAULT_SCHEDULE if config is None else config.stages
    if schedule is None:
        return [18, 28, 5, 30, 30]

    day = int(time_seconds // (3600 * 24))
    hour = (time_seconds / 3600.0) % 24.0

    # Find the active growth stage
    active_stage = schedule[-1]  # default to last
    for stage_start, hour_schedule in schedule:
        if day >= stage_start:
            active_stage = (stage_start, hour_schedule)
        else:
            break

    hour_schedule = active_stage[1]

    # Find the active hour block
    active_target = hour_schedule[-1][1]  # default to last
    for hr, target in hour_schedule:
        if hour >= hr:
            active_target = target
        else:
            break

    return active_target


# Convenience lookup table for the default schedule
SCHEDULE_LOOKUP: Dict[str, List[float]] = {
    "stage1_night": [8, 15, 5, 30, 30],
    "stage1_morning": [8, 15, 5, 30, 30],
    "stage1_transition": [15, 22, 5, 30, 30],
    "stage1_day": [18, 28, 5, 30, 30],
    "stage1_evening": [15, 22, 5, 30, 30],
    "stage2_night": [5, 10, 5, 25, 30],
    "stage2_day": [18, 25, 5, 25, 30],
    "stage3_night": [8, 12, 5, 28, 30],
    "stage3_day": [22, 28, 5, 28, 30],
    "stage4_night": [8, 10, 10, 28, 32],
    "stage4_day": [22, 28, 10, 28, 32],
    "stage5_night": [5, 10, 10, 30, 30],
    "stage5_day": [20, 25, 10, 30, 30],
}
