# RouteCore CVRP — Vehicle Routing Decision-Support System

An interactive Operations Research decision-support system for the single-depot **Capacitated Vehicle Routing Problem (CVRP)** built with Python, NumPy, Pandas, Plotly, and Streamlit.

## Key Capabilities

- **In-Memory TSPLIB `.vrp` Parsing & Validation**: Session-isolated upload handling with strict validation of `CVRP` headers, `EUC_2D` edge weight type, coordinates, integer demands, and single-depot structure.
- **Exact `EUC_2D` Integer Distance Engine**: Implements $d(i, j) = \lfloor \sqrt{(x_i - x_j)^2 + (y_i - y_j)^2} + 0.5 \rfloor$ per edge, summed across all customer legs and depot return legs.
- **From-Scratch Optimization Solver**:
  - **Construction**: Parallel Clarke–Wright Savings algorithm.
  - **Local Search (VND with Don't-Look-Bit Pruning)**: Intra-route `2-opt`, intra-route `Or-opt`, and granular inter-route `Relocate (1-0)`, `Swap (1-1)`, and `2-opt*`.
  - **Metaheuristic Diversification**: Iterated Local Search combining radial/string Ruin-and-Recreate with Regret-2 insertion and parametric Clarke–Wright restarts.
  - **Strict Deadline Control**: Enforces a monotonic 30-second wall-clock budget covering distance-matrix construction, preprocessing, construction, local search, and restarts.
- **Independent Solution Validator**: Independently verifies customer coverage (exactly once, no duplicates/omissions), depot start/end, non-empty routes, vehicle capacity, and exact edge-recalculated distances from original inputs.
- **Decision-Support UI & Exports**: Interactive coordinate-based route map, convergence timeline, capacity utilization and distance outlier diagnostics, vehicle-by-vehicle stop manifests, CSV/JSON exports, and an isolated What-If Scenario Analysis workspace.

## Project Structure

```text
├── app.py                     # Streamlit UI entry point
├── cli.py                     # Headless CLI entry point sharing solver defaults
├── requirements.txt           # Python dependencies
├── .streamlit/config.toml       # Streamlit light enterprise theme configuration
├── src/
│   ├── cvrp/
│   │   ├── models.py          # Immutable domain dataclasses
│   │   ├── parser.py          # TSPLIB .vrp parser (bytes/text/file)
│   │   ├── distance.py        # Exact EUC_2D integer distance helpers
│   │   ├── clarke_wright.py   # Parallel Clarke–Wright Savings algorithm
│   │   ├── local_search.py    # VND local search & ruin-and-recreate
│   │   ├── solver.py          # Monotonic time-bounded solver orchestrator
│   │   ├── validator.py       # Independent solution feasibility verifier
│   │   └── scenarios.py       # Isolated scenario analysis runner
│   └── ui/
│       ├── plots.py           # Plotly coordinate maps & diagnostic charts
│       └── tables.py          # Vehicle summaries, flags, CSV/JSON exporters
└── tests/                     # Pytest unit & Streamlit AppTest smoke suite
```

## Local Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Local Execution

### 1. Run the Streamlit Web Application

```powershell
streamlit run app.py
```

### 2. Run the Headless CLI Solver

Uses the exact same solver code and benchmark defaults as the web application (`30.0s` monotonic limit, `seed=42`, original capacity, unrestricted fleet):

```powershell
python cli.py path/to/instance.vrp --json-out summary.json --csv-out routes.csv
```

### 3. Run Automated Tests

```powershell
pytest -v
```

## Default Benchmark Configuration

- **Problem Type**: Single-depot classical CVRP
- **Distance Metric**: Exact `EUC_2D` integer rounding per edge
- **Capacity & Fleet**: Original `.vrp` vehicle capacity, homogeneous unrestricted fleet
- **Time Budget**: `30.0` seconds monotonic wall-clock limit (including distance-matrix build)
- **Random Seed**: `42` (reproducible deterministic baseline + seeded diversification)

## Limitations

- The solver is a heuristic/metaheuristic engine and does **not** produce a mathematical certificate of global optimality.
- Optimization stops cleanly at the 30-second monotonic deadline and returns the best verified feasible solution found up to that point.
- Supports single-depot `CVRP` files with `EDGE_WEIGHT_TYPE: EUC_2D`; multi-depot, time-window, and asymmetric distance matrices are rejected with explicit error messages.
- Scenario Analysis uses separate user-supplied parameters (alternative capacity, fleet limit, demand scaling, and optional explicit unit costs) and never alters or mixes with Benchmark Mode outputs.
