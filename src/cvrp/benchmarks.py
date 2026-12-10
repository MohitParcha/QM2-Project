"""Post-solution benchmark reference lookup (never used as solver input)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.cvrp.models import CVRPInstance, SolveResult


@dataclass(frozen=True)
class BenchmarkReference:
    """Instructor-provided best-known reference objective (not proven optimal)."""

    label: str
    customers: int
    capacity: int
    total_demand: int
    reference_objective: int
    note: str = "Best-known reference objective (optimality not proven)"


# Strictly used for post-solution comparison in reporting/UI; never passed to solve_cvrp.
_BENCHMARK_REFERENCES: tuple[BenchmarkReference, ...] = (
    BenchmarkReference(
        label="Instance_1",
        customers=400,
        capacity=745,
        total_demand=21275,
        reference_objective=66154,
    ),
    BenchmarkReference(
        label="Instance_2",
        customers=410,
        capacity=216,
        total_demand=3901,
        reference_objective=19712,
    ),
    BenchmarkReference(
        label="Instance_3",
        customers=428,
        capacity=536,
        total_demand=32261,
        reference_objective=65449,
    ),
)


def get_benchmark_reference(instance: CVRPInstance) -> Optional[BenchmarkReference]:
    """Return matching best-known benchmark reference if instance structure matches, else None."""
    for ref in _BENCHMARK_REFERENCES:
        if (
            instance.num_customers == ref.customers
            and instance.capacity == ref.capacity
            and instance.total_demand == ref.total_demand
        ):
            return ref
    return None


def compute_gap_metrics(
    instance: CVRPInstance,
    result: SolveResult,
) -> Optional[dict[str, float | int | str]]:
    """Compute post-solution gap against reference ONLY for validated feasible benchmark runs."""
    if not result.feasible or result.total_distance is None or result.max_vehicles_limit is not None:
        return None
    ref = get_benchmark_reference(instance)
    if ref is None:
        return None

    abs_diff = result.total_distance - ref.reference_objective
    pct_gap = (abs_diff / ref.reference_objective) * 100.0
    return {
        "reference_label": ref.label,
        "reference_objective": ref.reference_objective,
        "achieved_objective": result.total_distance,
        "absolute_difference": abs_diff,
        "percentage_gap": pct_gap,
        "status_note": ref.note,
    }
