"""Strict TSPLIB-compatible CVRP (.vrp) parser operating in memory or from disk."""

from __future__ import annotations

from pathlib import Path
from typing import Union

from src.cvrp.models import CVRPInstance


class VRPParseError(ValueError):
    """Raised when a .vrp input file is malformed or unsupported."""


_SECTION_KEYWORDS = {
    "NODE_COORD_SECTION",
    "DEMAND_SECTION",
    "DEPOT_SECTION",
    "EOF",
}


def _parse_header_kv(line: str) -> tuple[str, str] | None:
    """Split a TSPLIB header line 'KEY : VALUE' if present."""
    if ":" not in line:
        return None
    key, value = line.split(":", 1)
    return key.strip().upper(), value.strip()


def parse_vrp_text(text: str, fallback_name: str = "Uploaded_Instance") -> CVRPInstance:
    """Parse CVRP instance text in TSPLIB .vrp format.

    Supports arbitrary whitespace/tab separation and validates headers,
    coordinates, demands, and single-depot constraints.
    """
    if not text or not text.strip():
        raise VRPParseError("The uploaded .vrp file is empty.")

    lines = text.splitlines()
    headers: dict[str, str] = {}
    coords: dict[int, tuple[float, float]] = {}
    demands: dict[int, int] = {}
    node_order: list[int] = []
    depot_ids: list[int] = []

    section: str | None = None
    saw_coord_section = False
    saw_demand_section = False
    saw_depot_section = False
    depot_terminated = False

    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        upper_token = stripped.split()[0].upper()
        if upper_token in _SECTION_KEYWORDS and ":" not in stripped:
            if upper_token == "EOF":
                break
            section = upper_token
            if section == "NODE_COORD_SECTION":
                saw_coord_section = True
            elif section == "DEMAND_SECTION":
                saw_demand_section = True
            elif section == "DEPOT_SECTION":
                saw_depot_section = True
            continue

        if section is None:
            kv = _parse_header_kv(stripped)
            if kv is None:
                raise VRPParseError(
                    f"Line {line_no}: Unrecognized header syntax '{stripped}'. Expected 'KEY : VALUE'."
                )
            key, value = kv
            headers[key] = value
            continue

        parts = stripped.split()

        if section == "NODE_COORD_SECTION":
            if len(parts) < 3:
                raise VRPParseError(
                    f"Line {line_no}: Expected '<node_id> <x> <y>' in NODE_COORD_SECTION, got '{stripped}'."
                )
            try:
                node_id = int(parts[0])
                x_val = float(parts[1])
                y_val = float(parts[2])
            except ValueError as exc:
                raise VRPParseError(
                    f"Line {line_no}: Invalid numeric coordinate entry '{stripped}'."
                ) from exc
            if node_id in coords:
                raise VRPParseError(f"Line {line_no}: Duplicate node ID {node_id} in NODE_COORD_SECTION.")
            coords[node_id] = (x_val, y_val)
            node_order.append(node_id)

        elif section == "DEMAND_SECTION":
            if len(parts) < 2:
                raise VRPParseError(
                    f"Line {line_no}: Expected '<node_id> <demand>' in DEMAND_SECTION, got '{stripped}'."
                )
            try:
                node_id = int(parts[0])
                demand_val = int(parts[1])
            except ValueError as exc:
                raise VRPParseError(
                    f"Line {line_no}: Invalid integer demand entry '{stripped}'."
                ) from exc
            if demand_val < 0:
                raise VRPParseError(f"Line {line_no}: Negative demand ({demand_val}) for node {node_id}.")
            if node_id in demands:
                raise VRPParseError(f"Line {line_no}: Duplicate node ID {node_id} in DEMAND_SECTION.")
            demands[node_id] = demand_val

        elif section == "DEPOT_SECTION":
            if depot_terminated:
                continue
            try:
                val = int(parts[0])
            except ValueError as exc:
                raise VRPParseError(
                    f"Line {line_no}: Invalid depot entry '{stripped}' in DEPOT_SECTION."
                ) from exc
            if val == -1:
                depot_terminated = True
            else:
                depot_ids.append(val)

    # Validate required headers
    problem_type = headers.get("TYPE", "").upper()
    if problem_type != "CVRP":
        raise VRPParseError(f"Unsupported or missing TYPE '{headers.get('TYPE', '')}'. Expected 'CVRP'.")

    edge_weight_type = headers.get("EDGE_WEIGHT_TYPE", "").upper()
    if edge_weight_type != "EUC_2D":
        raise VRPParseError(
            f"Unsupported or missing EDGE_WEIGHT_TYPE '{headers.get('EDGE_WEIGHT_TYPE', '')}'. Expected 'EUC_2D'."
        )

    if "DIMENSION" not in headers:
        raise VRPParseError("Missing required header 'DIMENSION'.")
    try:
        dimension = int(headers["DIMENSION"])
    except ValueError as exc:
        raise VRPParseError(f"Invalid DIMENSION '{headers['DIMENSION']}'. Must be an integer.") from exc
    if dimension < 2:
        raise VRPParseError(f"DIMENSION must be at least 2 (depot + 1 customer), got {dimension}.")

    if "CAPACITY" not in headers:
        raise VRPParseError("Missing required header 'CAPACITY'.")
    try:
        capacity = int(headers["CAPACITY"])
    except ValueError as exc:
        raise VRPParseError(f"Invalid CAPACITY '{headers['CAPACITY']}'. Must be an integer.") from exc
    if capacity <= 0:
        raise VRPParseError(f"CAPACITY must be positive, got {capacity}.")

    # Validate sections presence & consistency
    if not saw_coord_section:
        raise VRPParseError("Missing required section 'NODE_COORD_SECTION'.")
    if not saw_demand_section:
        raise VRPParseError("Missing required section 'DEMAND_SECTION'.")
    if not saw_depot_section:
        raise VRPParseError("Missing required section 'DEPOT_SECTION'.")

    if len(coords) != dimension:
        raise VRPParseError(
            f"DIMENSION is {dimension}, but NODE_COORD_SECTION contains {len(coords)} nodes."
        )
    if len(demands) != dimension:
        raise VRPParseError(
            f"DIMENSION is {dimension}, but DEMAND_SECTION contains {len(demands)} nodes."
        )
    if set(coords.keys()) != set(demands.keys()):
        missing_dem = sorted(set(coords.keys()) - set(demands.keys()))[:5]
        extra_dem = sorted(set(demands.keys()) - set(coords.keys()))[:5]
        raise VRPParseError(
            f"Node ID mismatch between NODE_COORD_SECTION and DEMAND_SECTION "
            f"(missing demands: {missing_dem}, extra demands: {extra_dem})."
        )

    if len(depot_ids) == 0:
        raise VRPParseError("DEPOT_SECTION does not specify a depot node ID.")
    if len(depot_ids) > 1:
        raise VRPParseError(
            f"Only single-depot CVRP is supported; found {len(depot_ids)} depots: {depot_ids}."
        )
    depot_id = depot_ids[0]
    if depot_id not in coords:
        raise VRPParseError(f"Depot node ID {depot_id} does not exist in NODE_COORD_SECTION.")
    if demands[depot_id] != 0:
        raise VRPParseError(f"Depot node {depot_id} must have demand 0, got {demands[depot_id]}.")

    name = headers.get("NAME", "").strip() or fallback_name

    return CVRPInstance(
        name=name,
        dimension=dimension,
        edge_weight_type=edge_weight_type,
        capacity=capacity,
        depot_id=depot_id,
        node_ids=tuple(node_order),
        coords=coords,
        demands=demands,
    )


def parse_vrp_bytes(data: bytes, fallback_name: str = "Uploaded_Instance") -> CVRPInstance:
    """Decode raw bytes from an uploaded .vrp file and parse into a CVRPInstance."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            text = data.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise VRPParseError("Unable to decode .vrp file as UTF-8 or Latin-1 text.") from exc
    return parse_vrp_text(text, fallback_name=fallback_name)


def parse_vrp_file(path: Union[str, Path]) -> CVRPInstance:
    """Read and parse a .vrp file from a filesystem path."""
    file_path = Path(path)
    if not file_path.is_file():
        raise VRPParseError(f"Input file not found: {file_path}")
    return parse_vrp_bytes(file_path.read_bytes(), fallback_name=file_path.stem)
