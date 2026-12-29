"""Illustrative compute budgets. All durations are in minutes unless specified."""


import math


def estimate(train_counts, validation_counts, epochs, *, batch, step_seconds, inference_per_second,
             startup, preparation, handoff, shutdown, selection, segments=1):
    if min(epochs, batch, step_seconds, inference_per_second, segments) <= 0:
        raise ValueError("Positive timing inputs required")
    if len(train_counts) != len(validation_counts) or not train_counts:
        raise ValueError("Expected paired workloads")
    if min(startup, preparation, handoff, shutdown, selection) < 0:
        raise ValueError("Overheads must be nonnegative")
    runs = len(train_counts)
    train = sum(math.ceil(n/batch) for n in train_counts) * step_seconds * epochs / 60
    validate = sum(validation_counts) / inference_per_second * epochs / 60
    overhead = runs * ((startup + preparation + shutdown)*segments + handoff*epochs + selection)
    return dict(train=train, validation=validate, overhead=overhead,
                total_hours=(train+validate+overhead)/60)
