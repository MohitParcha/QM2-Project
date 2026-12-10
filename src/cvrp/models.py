"""Domain data structures for the CVRP decision-support system."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass(frozen=True)
class CVRPInstance:
    """Immutable representation of a single-depot CVRP problem instance."""

    name: str
    dimension: int
    edge_weight_type: str
    capacity: int
    depot_id: int
    node_ids: tuple[int, ...]
    coords: dict[int, tuple[float, float]]
    demands: dict[int, int]

    @property
    def customer_ids(self) -> tuple[int, ...]:
        """Return ordered tuple of non-depot customer node IDs."""
        return tuple(nid for nid in self.node_ids if nid != self.depot_id)

    @property
    def num_customers(self) -> int:
        """Return number of customers (excluding the depot)."""
        return len(self.node_ids) - 1

    @property
    def total_demand(self) -> int:
        """Return total customer demand across the instance."""
        return sum(self.demands[nid] for nid in self.node_ids if nid != self.depot_id)

    @property
    def max_customer_demand(self) -> int:
        """Return maximum single-customer demand."""
        customers = [self.demands[nid] for nid in self.node_ids if nid != self.depot_id]
        return max(customers) if customers else 0

    def with_capacity(self, new_capacity: int, name_suffix: str = "") -> CVRPInstance:
        """Return a copy of the instance with an alternative vehicle capacity."""
        if new_capacity <= 0:
            raise ValueError("Vehicle capacity must be a positive integer.")
        new_name = f"{self.name}{name_suffix}" if name_suffix else self.name
        return CVRPInstance(
            name=new_name,
            dimension=self.dimension,
            edge_weight_type=self.edge_weight_type,
            capacity=new_capacity,
            depot_id=self.depot_id,
            node_ids=self.node_ids,
            coords=self.coords,
            demands=self.demands,
        )

    def with_scaled_demands(self, demand_multiplier: float, name_suffix: str = "") -> CVRPInstance:
        """Return a copy of the instance with uniformly scaled integer demands."""
        if demand_multiplier <= 0:
            raise ValueError("Demand multiplier must be positive.")
        new_demands: dict[int, int] = {}
        for nid in self.node_ids:
            if nid == self.depot_id:
                new_demands[nid] = 0
            else:
                orig = self.demands[nid]
                new_demands[nid] = max(1, int(round(orig * demand_multiplier))) if orig > 0 else 0
        new_name = f"{self.name}{name_suffix}" if name_suffix else self.name
        return CVRPInstance(
            name=new_name,
            dimension=self.dimension,
            edge_weight_type=self.edge_weight_type,
            capacity=self.capacity,
            depot_id=self.depot_id,
            node_ids=self.node_ids,
            coords=self.coords,
            demands=new_demands,
        )


@dataclass(frozen=True)
class RouteDetails:
    """Detailed metrics for a single vehicle route."""

    vehicle_number: int
    node_sequence: tuple[int, ...]
    customer_sequence: tuple[int, ...]
    distance: int
    load: int
    capacity: int
    utilization: float
    num_customers: int


@dataclass(frozen=True)
class ValidationResult:
    """Independent verification outcome for a candidate CVRP solution."""

    is_feasible: bool
    errors: tuple[str, ...]
    recalculated_total_distance: int
    recalculated_routes: tuple[RouteDetails, ...]
    customers_visited_count: int
    vehicles_used: int


@dataclass(frozen=True)
class SolveProgress:
    """Live telemetry snapshot emitted during optimization."""

    elapsed_seconds: float
    best_distance: Optional[int]
    initial_distance: Optional[int]
    construction_attempts: int
    moves_accepted: int
    iterations: int
    stage: str


@dataclass(frozen=True)
class SolveResult:
    """Complete output of a CVRP optimization run."""

    instance_name: str
    feasible: bool
    routes: tuple[tuple[int, ...], ...]
    route_details: tuple[RouteDetails, ...]
    total_distance: Optional[int]
    initial_distance: Optional[int]
    initial_vehicles: int
    vehicles_used: int
    elapsed_seconds: float
    time_to_best_seconds: Optional[float]
    time_limit_seconds: float
    seed: int
    iterations: int
    moves_accepted: int
    restarts: int
    validation: ValidationResult
    construction_attempts: int = 1
    history: tuple[tuple[float, int, str], ...] = field(default_factory=tuple)
    status_message: str = ""
    max_vehicles_limit: Optional[int] = None


@dataclass(frozen=True)
class ScenarioConfig:
    """Explicit operational assumptions for what-if scenario evaluation."""

    label: str
    vehicle_capacity: int
    max_vehicles: Optional[int] = None
    demand_multiplier: float = 1.0
    cost_per_distance_unit: Optional[float] = None
    fixed_cost_per_vehicle: Optional[float] = None
    time_limit_seconds: float = 30.0
    seed: int = 42


@dataclass(frozen=True)
class ScenarioComparison:
    """Side-by-side comparison between baseline benchmark and scenario run."""

    config: ScenarioConfig
    baseline_result: SolveResult
    scenario_result: SolveResult
    distance_delta: Optional[int]
    distance_pct_change: Optional[float]
    vehicles_delta: Optional[int]
    avg_utilization_baseline: float
    avg_utilization_scenario: float
    baseline_estimated_cost: Optional[float]
    scenario_estimated_cost: Optional[float]
    cost_delta: Optional[float]
    warnings: tuple[str, ...]
