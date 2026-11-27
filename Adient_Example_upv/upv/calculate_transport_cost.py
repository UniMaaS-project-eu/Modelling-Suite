"""Daily empty and full freight costs from static or simulated dispatches."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .define_production_distribution_network import Network
from .simulate_production_distribution_network import SimulationResult
from .solve_static_flows import StaticFlows


@dataclass(frozen=True)
class TransportCost:
    daily: NDArray
    empty_cost: float
    full_cost: float
    total_cost: float
    average_daily_cost: float


def calculate_transport_cost(
    network: Network,
    result: StaticFlows | SimulationResult,
    *,
    cost_per_truck_km: float = 1.0,
    empty_truck_capacity: int = 192,
    full_truck_capacity: int = 64,
    static_flow: str = "minimum_delay_flow",
) -> TransportCost:
    """Charge whole trucks per route per day, separately for empty and full loads.

    A static solution represents one day. Choose ``minimum_delay_flow`` or
    ``minimum_flow``. Costs use the supplied rate, with a default of EUR 1/km.
    ``daily`` is a named NumPy table of trips, truck-km, and cost by load type.
    """
    if not np.isfinite(cost_per_truck_km) or cost_per_truck_km < 0:
        raise ValueError("cost_per_truck_km must be finite and nonnegative.")
    for capacity in (empty_truck_capacity, full_truck_capacity):
        if not np.isfinite(capacity) or capacity < 1 or capacity != int(capacity):
            raise ValueError("Truck capacities must be positive whole numbers.")
    if static_flow not in {"minimum_delay_flow", "minimum_flow"}:
        raise ValueError("static_flow must be minimum_delay_flow or minimum_flow.")

    if isinstance(result, StaticFlows):
        if not np.array_equal(result.return_routes, network.return_routes):
            raise ValueError("The static flows use different return routes from the network.")
        empty = getattr(result, static_flow)[:, None]
        full = network.nominal_demand[:, None]
        days = np.array([1])
    elif isinstance(result, SimulationResult):
        if not (np.array_equal(result.empty_routes, network.return_routes)
                and np.array_equal(result.full_routes, network.demand_routes)):
            raise ValueError("The simulation uses different routes from the network.")
        empty, full, days = result.empty_dispatched, result.full_dispatched, result.shipment_days
    else:
        raise TypeError("Supply a static flow solution or simulation result.")
    if empty.shape != (len(network.return_routes), len(days)) or full.shape != (len(network.demand_routes), len(days)):
        raise ValueError("Dispatches must have one row per route and one column per day.")

    empty_trips, empty_km = _trips_and_distance(
        empty, network.return_distance_km, empty_truck_capacity, network.return_routes, "empty",
    )
    full_trips, full_km = _trips_and_distance(
        full, network.demand_distance_km, full_truck_capacity, network.demand_routes, "full",
    )
    empty_cost = cost_per_truck_km * empty_km
    full_cost = cost_per_truck_km * full_km
    total = empty_cost + full_cost
    daily = np.rec.fromarrays(
        (days, empty_trips, full_trips, empty_km, full_km, empty_cost, full_cost, total),
        names="day,empty_trips,full_trips,empty_truck_km,full_truck_km,empty_cost,full_cost,total_cost",
    )
    return TransportCost(daily, float(empty_cost.sum()), float(full_cost.sum()), float(total.sum()), float(total.mean()))


def _trips_and_distance(dispatch, distance, capacity, routes, route_type):
    if not np.isfinite(dispatch).all() or (dispatch < -1e-7).any():
        raise ValueError("Dispatches must be finite and nonnegative.")
    trips = np.ceil(np.maximum(dispatch - 1e-7, 0) / capacity).astype(np.int64)
    missing = ~np.isfinite(distance)
    missing_active = routes[missing & (trips > 0).any(axis=1)]
    if len(missing_active):
        source, target = missing_active[0]
        raise ValueError(f"Missing distance for active {route_type} route {source:g} to {target:g}. Supply route_distances.")
    km = np.where(missing, 0, distance) @ trips
    return trips.sum(axis=0), km
