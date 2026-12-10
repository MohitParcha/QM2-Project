"""Core Capacitated Vehicle Routing Problem (CVRP) optimization package."""

from src.cvrp.distance import build_distance_matrix, compute_route_distance, euc_2d_distance
from src.cvrp.models import CVRPInstance, RouteDetails, ScenarioConfig, ScenarioComparison, SolveResult, ValidationResult
from src.cvrp.parser import VRPParseError, parse_vrp_bytes, parse_vrp_file, parse_vrp_text
from src.cvrp.scenarios import run_scenario_analysis
from src.cvrp.solver import DEFAULT_SEED, DEFAULT_TIME_LIMIT_SECONDS, solve_cvrp
from src.cvrp.validator import validate_solution

__all__ = [
    "CVRPInstance",
    "DEFAULT_SEED",
    "DEFAULT_TIME_LIMIT_SECONDS",
    "RouteDetails",
    "ScenarioComparison",
    "ScenarioConfig",
    "SolveResult",
    "VRPParseError",
    "ValidationResult",
    "build_distance_matrix",
    "compute_route_distance",
    "euc_2d_distance",
    "parse_vrp_bytes",
    "parse_vrp_file",
    "parse_vrp_text",
    "run_scenario_analysis",
    "solve_cvrp",
    "validate_solution",
]
