"""Command-line entry point invoking the same CVRP solver and defaults as Streamlit."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

from src.cvrp.benchmarks import compute_gap_metrics
from src.cvrp.parser import VRPParseError, parse_vrp_file
from src.cvrp.solver import DEFAULT_SEED, DEFAULT_TIME_LIMIT_SECONDS, solve_cvrp


def build_arg_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Solve a standard single-depot EUC_2D CVRP (.vrp) instance."
    )
    parser.add_argument(
        "vrp_path",
        type=Path,
        help="Path to a TSPLIB-format CVRP .vrp file.",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=DEFAULT_TIME_LIMIT_SECONDS,
        help=f"Maximum optimization wall-clock seconds (default: {DEFAULT_TIME_LIMIT_SECONDS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed for reproducible optimization (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--max-vehicles",
        type=int,
        default=None,
        help="Optional fleet size limit (for scenario testing; omit for default benchmark mode).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON summary and routes.",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="Optional path to write vehicle-wise route assignment CSV.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run CVRP solver from CLI and print verified summary and complete routes."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        instance = parse_vrp_file(args.vrp_path)
    except VRPParseError as exc:
        print(f"Parse error: {exc}", file=sys.stderr)
        return 2

    result = solve_cvrp(
        instance,
        time_limit_seconds=args.time_limit,
        seed=args.seed,
        max_vehicles=args.max_vehicles,
    )

    print(f"Instance          : {instance.name}")
    print(f"Customers         : {instance.num_customers} (Depot ID: {instance.depot_id})")
    print(f"Capacity          : {instance.capacity} | Total Demand: {instance.total_demand}")
    print(f"Feasible          : {result.feasible}")
    print(f"Initial Distance  : {result.initial_distance} ({result.initial_vehicles} vehicles)")
    print(f"Final Distance    : {result.total_distance} ({result.vehicles_used} vehicles)")
    print(f"Elapsed Time (s)  : {result.elapsed_seconds:.3f} / {result.time_limit_seconds:.2f}")
    print(f"Time to Best (s)  : {result.time_to_best_seconds:.3f}" if result.time_to_best_seconds is not None else "Time to Best (s)  : N/A")
    print(
        f"Constructions     : {result.construction_attempts} | Iterations: {result.iterations} | "
        f"Moves: {result.moves_accepted} | Restarts: {result.restarts}"
    )
    print(f"Validation        : {'PASSED' if result.validation.is_feasible else 'FAILED'}")
    gap_info = compute_gap_metrics(instance, result)
    if gap_info is not None:
        print(
            f"Best-Known Ref    : {gap_info['reference_objective']} (NOT PROVEN OPTIMAL) | "
            f"Diff: {gap_info['absolute_difference']:+d} | Gap: {gap_info['percentage_gap']:+.2f}%"
        )
    if result.validation.errors:
        for err in result.validation.errors:
            print(f"  - {err}")

    print("\nRoutes:")
    for rd in result.route_details:
        seq_str = " -> ".join(str(nid) for nid in rd.node_sequence)
        print(
            f"  Vehicle {rd.vehicle_number:02d} | Dist={rd.distance:5d} | "
            f"Load={rd.load:4d}/{rd.capacity} ({rd.utilization * 100:5.1f}%) | {seq_str}"
        )

    if args.json_out is not None:
        payload = {
            "instance_name": result.instance_name,
            "customers": instance.num_customers,
            "capacity": instance.capacity,
            "total_demand": instance.total_demand,
            "feasible": result.feasible,
            "initial_distance": result.initial_distance,
            "total_distance": result.total_distance,
            "vehicles_used": result.vehicles_used,
            "elapsed_seconds": round(result.elapsed_seconds, 4),
            "time_to_best_seconds": round(result.time_to_best_seconds, 4) if result.time_to_best_seconds is not None else None,
            "seed": result.seed,
            "iterations": result.iterations,
            "moves_accepted": result.moves_accepted,
            "restarts": result.restarts,
            "validation_errors": list(result.validation.errors),
            "routes": [list(r) for r in result.routes],
            "improvement_history": [
                {"elapsed_seconds": round(t, 4), "distance": d, "phase": p}
                for t, d, p in result.history
            ],
        }
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.csv_out is not None:
        with args.csv_out.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["vehicle_number", "num_customers", "route_distance", "route_load", "capacity", "utilization_pct", "visit_sequence"]
            )
            for rd in result.route_details:
                writer.writerow(
                    [
                        rd.vehicle_number,
                        rd.num_customers,
                        rd.distance,
                        rd.load,
                        rd.capacity,
                        round(rd.utilization * 100, 2),
                        " -> ".join(str(n) for n in rd.node_sequence),
                    ]
                )

    return 0 if result.feasible else 1


if __name__ == "__main__":
    raise SystemExit(main())
