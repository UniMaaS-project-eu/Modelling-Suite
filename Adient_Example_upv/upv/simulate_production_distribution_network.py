"""Simulate dispatches, delayed arrivals, and bounded on-site inventory."""

from collections.abc import Callable
from dataclasses import dataclass
from operator import index

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .production_distribution_dynamics import Dynamics


@dataclass(frozen=True)
class SimulationState:
    inventory: NDArray
    empty_pipeline: NDArray
    full_pipeline: NDArray
    x: NDArray


@dataclass(frozen=True)
class SimulationResult:
    days: NDArray
    shipment_days: NDArray
    plants: NDArray
    empty_routes: NDArray
    full_routes: NDArray
    inventory: NDArray
    empty_dispatched: NDArray
    full_dispatched: NDArray
    empty_arrived: NDArray
    full_arrived: NDArray
    empty_in_transit: NDArray
    full_in_transit: NDArray
    fleet: NDArray
    shortage: NDArray
    overflow: NDArray
    feasible: bool


Controller = Callable[[SimulationState, int], ArrayLike]


def simulate_production_distribution_network(
    model: Dynamics,
    control: ArrayLike | Controller,
    *,
    initial_stock: ArrayLike,
    days: int | None = None,
    demand: ArrayLike | None = None,
    initial_empty_arrivals: ArrayLike | None = None,
    initial_full_arrivals: ArrayLike | None = None,
    plot: bool = False,
) -> SimulationResult:
    """Use a prebuilt model and a route-by-day plan or feedback callback.

    ``control(state, day)`` receives stock and known arrivals before the
    day's realised demand. Its first day is 1. The first pipeline column is
    due that day. A callback requires ``days``. Plan matrices and realised
    demand have routes as rows and days as columns. Demand defaults to the
    nominal rate. Initial stock is required and follows plant order.

    Inventory matrices include day zero. Shipments start on day one.
    Shortages and overflows are reported for the requested dispatches.
    """
    if not isinstance(model, Dynamics):
        raise TypeError("Pass a model built with production_distribution_dynamics(network).")
    network = model.network
    n = len(network.plants)
    m, q = len(network.return_routes), len(network.demand_routes)
    feedback = callable(control)
    if feedback:
        duration = _positive_days(days)
    else:
        plan = _route_matrix(control, m, "control")
        duration = _positive_days(plan.shape[1])
        if days is not None and _positive_days(days) != duration:
            raise ValueError("days must equal the number of columns in the control plan.")

    full_dispatch = (
        np.repeat(network.nominal_demand[:, None], duration, axis=1)
        if demand is None else _route_matrix(demand, q, "demand")
    )
    if full_dispatch.shape != (q, duration):
        raise ValueError("Demand must have one row per full route and one column per simulation day.")
    if ((full_dispatch < network.demand_min[:, None]) | (full_dispatch > network.demand_max[:, None])).any():
        raise ValueError("Demand must lie within the configured bounds for every route and day.")

    initial = np.asarray(initial_stock, dtype=float)
    if initial.shape != (n,) or not np.isfinite(initial).all() or (initial < 0).any():
        raise ValueError("initial_stock must have one finite, nonnegative value per plant.")
    x = np.zeros(model.A.shape[0])
    x[model.stock] = initial
    x[model.empty_pipeline] = _initial_pipeline(initial_empty_arrivals, model.empty_pipeline, network.return_delay)
    x[model.full_pipeline] = _initial_pipeline(initial_full_arrivals, model.full_pipeline, network.demand_delay)

    inventory = np.zeros((n, duration + 1))
    empty_transit = np.zeros((m, duration + 1))
    full_transit = np.zeros((q, duration + 1))
    empty_arrived = np.zeros((m, duration))
    full_arrived = np.zeros((q, duration))
    empty_dispatch = np.zeros((m, duration))
    for period in range(duration + 1):
        empty_pipe, full_pipe = x[model.empty_pipeline], x[model.full_pipeline]
        inventory[:, period] = x[model.stock]
        empty_transit[:, period] = empty_pipe.sum(axis=1)
        full_transit[:, period] = full_pipe.sum(axis=1)
        if period == duration:
            break
        empty_arrived[:, period] = empty_pipe[:, 0]
        full_arrived[:, period] = full_pipe[:, 0]
        if feedback:
            state = SimulationState(x[model.stock], empty_pipe, full_pipe, x.copy())
            dispatch = _route_matrix(control(state, period + 1), m, "controller output")
            if dispatch.shape != (m, 1):
                raise ValueError("A controller must return one dispatch quantity per return route.")
            empty_dispatch[:, period] = dispatch[:, 0]
        else:
            empty_dispatch[:, period] = plan[:, period]
        x = model.A @ x + model.B @ empty_dispatch[:, period] + model.demand_map @ full_dispatch[:, period]

    shortage = np.maximum(network.inventory_bounds[:, :1] - inventory, 0)
    overflow = np.maximum(inventory - network.inventory_bounds[:, 1:], 0)
    shortage[shortage < 1e-7] = 0
    overflow[overflow < 1e-7] = 0
    result = SimulationResult(
        np.arange(duration + 1), np.arange(1, duration + 1), network.plants,
        network.return_routes, network.demand_routes, inventory, empty_dispatch, full_dispatch,
        empty_arrived, full_arrived, empty_transit, full_transit,
        inventory.sum(axis=0) + empty_transit.sum(axis=0) + full_transit.sum(axis=0),
        shortage, overflow, not (shortage.any() or overflow.any()),
    )
    if plot:
        from .plot_trajectories import plot_trajectories

        plot_trajectories(result)
    return result


def _positive_days(days):
    try:
        count = index(days)
    except TypeError as exc:
        raise ValueError("Specify days as a positive integer when using feedback.") from exc
    if count < 1:
        raise ValueError("The simulation must have at least one day.")
    return count


def _route_matrix(values, route_count, name):
    data = np.asarray(values, dtype=float)
    if data.ndim <= 1:
        data = data.reshape(1, -1) if route_count == 1 else data.reshape(-1, 1)
    if data.ndim != 2 or data.shape[0] != route_count or not np.isfinite(data).all() or (data < 0).any():
        raise ValueError(f"{name} must have one row per route with finite, nonnegative quantities.")
    return data


def _initial_pipeline(arrivals, slots, delays):
    pipeline = np.zeros(slots.shape)
    if arrivals is None:
        return pipeline
    arrivals = _route_matrix(arrivals, len(delays), "initial arrivals")
    arriving_days = np.arange(1, arrivals.shape[1] + 1)
    if arrivals.shape[1] > slots.shape[1] or (arrivals[arriving_days > delays[:, None]] > 0).any():
        raise ValueError("Initial arrivals must fit the individual route delays.")
    pipeline[:, : arrivals.shape[1]] = arrivals
    return pipeline
