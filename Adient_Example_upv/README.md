# UPV container-pooling model in Python

The built-in example uses the 16-plant dataset supplied by UPV for the Adient pilot modelling. The package contains the inputs used by the model, including the network topology, full-container demand by route, candidate empty-return links, transit times and distances. Outgoing full-container demand specifies loading at each origin. At the destination, arrivals are unloaded and release empty containers after the route's transit time.

The Python modules support static flow optimisation, daily simulation with transit delays, model predictive control (MPC), network and trajectory plots, and freight cost calculation.

## Run the UPV example

Use Python 3.10 or later. Install the package once from this folder.

```text
python -m pip install .
```

### Open and run the example

Open [UPV_example.py](UPV_example.py) in your Python editor and run the file. In Spyder, press **F5**. The script displays the figures and saves them with the daily freight-cost CSV in the `results` folder beside the script. You can install the package from Spyder's IPython Console by running `%pip install .` from this folder.

### Run from a terminal

```text
python -m upv.upv_example --output-dir results
```

The example runs for 20 days and saves three network figures, a trajectory figure and `daily_transport_cost.csv`. It starts with 100 containers at each plant and steady arrivals already in transit. The default run reports a static minimum fleet of 2,635 containers, a simulated fleet of 4,235 and an estimated freight cost of €33,210 per day. Add `--mpc` to run the feedback controller, `--days N` to change the duration, or `--show` to open the figures.

## Define and run a custom network

Pass the site IDs and route tables to `define_production_distribution_network`.

| Input | Format and units |
| --- | --- |
| `plants` | One unique numeric ID per site, in inventory row order. |
| `demand_routes` | `[from, to, rate]`, `[from, to, rate, transit_days]`, or `[from, to, min_rate, max_rate, transit_days]`. Rates are full containers per day. A three-column row inherits the delay of its matching directed return route. |
| `return_routes` | `[from, to, transit_days]` for each permitted empty-container movement. |
| `route_distances` | `[from, to, kilometres]` for each directed route used in freight costing. |
| `inventory_bounds` | `[lower, upper]` in containers per plant. Supply one shared row or one row per plant. The built-in UPV case uses `[0, 500]` for every plant. |

This example starts with 100 RTIs across two plants and simulates eight days of demand within an interval.

```python
from upv import (
    calculate_transport_cost,
    define_production_distribution_network,
    make_production_distribution_mpc,
    production_distribution_dynamics,
    simulate_production_distribution_network,
    solve_static_flows,
)

network = define_production_distribution_network(
    plants=[10, 20],
    demand_routes=[[10, 20, 8, 12, 2]],
    return_routes=[[20, 10, 3]],
    route_distances=[[10, 20, 100], [20, 10, 120]],
    inventory_bounds=[[0, 80], [0, 40]],
)
static = solve_static_flows(network)
model = production_distribution_dynamics(network)
controller = make_production_distribution_mpc(model, horizon=4, return_capacity=12)

daily_demand = [[8, 12, 9, 11, 12, 8, 10, 12]]
result = simulate_production_distribution_network(
    model, controller, days=8, initial_stock=[70, 30], demand=daily_demand,
)
cost = calculate_transport_cost(network, result)
print(f"Initial RTI fleet = {result.fleet[0]:g}")
print(f"Minimum fleet at nominal demand = {static.minimum_fleet:g}")
print(f"Inventory feasible = {result.feasible}")
print(f"Average freight cost = EUR {cost.average_daily_cost:.2f}/day")
```

### Connect the simulator to another component

- Build the dynamics model once and pass it to the controller and simulator. The simulator accepts either an empty-dispatch matrix or a callback `controller(state, day)`. Days passed to the callback start at 1.
- Dispatch and realised demand matrices have one row per route and one column per day. Match the rows to `network.return_routes` and `network.demand_routes`. The constructors order routes by origin and then destination in `network.plants` order. `network.demand` stores both bounds per route and `network.nominal_demand` gives their midpoints. Set `constant_demand=True` to fix each interval at its midpoint.
- Set the starting RTI fleet through `initial_stock` and any `initial_empty_arrivals` or `initial_full_arrivals`. Each arrivals matrix has one row per route, with its first column due on day 1. Use `steady_pipeline(rates, transit_days)` to initialise arrivals from constant dispatches already in transit. `result.fleet[0]` gives the total initial RTI count.
- Read daily plant stock from `result.inventory`, including day 0. Dispatch and arrival arrays start on day 1. `result.shortage`, `result.overflow` and `result.feasible` report inventory-bound violations. `cost.daily` gives empty and full truck trips, truck-kilometres and freight costs by day.
- Static flow uses nominal demand. MPC checks both plant inventory bounds for independent demand variation over its finite prediction window. Freight costing charges for whole trucks per route and day, using default capacities of 192 empty or 64 full containers and €1 per truck-kilometre.

## MATLAB and Python files

The network definition, dynamics, solver, simulator, MPC, network plotter and cost calculator use the same function names as MATLAB, with Python keyword and result fields in `snake_case`. `plotTrajectories.m` becomes `plot_trajectories.py` and `UPV_example.m` becomes `upv_example.py`.
