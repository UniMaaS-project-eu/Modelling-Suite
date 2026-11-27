"""Receding-horizon linear MPC with fixed or interval full-container demand."""

from operator import index

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack, kron

from .production_distribution_dynamics import Dynamics
from .simulate_production_distribution_network import Controller, SimulationState
from .solve_static_flows import solve_static_flows


class MPCInfeasibleError(RuntimeError):
    """The configured inventory or transport limits admit no feasible MPC plan."""


def make_production_distribution_mpc(
    model: Dynamics,
    *,
    horizon: int = 7,
    return_cost=1.0,
    inventory_cost=0.05,
    return_capacity=np.inf,
) -> Controller:
    """Build a feedback controller using the same prebuilt model as the simulator.

    The objective uses nominal demand and model weights. The inventory
    constraints cover independent demand values within each route's bounds at
    each prediction step. A nominal steady return plan forms the fixed-input
    tail. Return weights and capacities are scalar or per route. Inventory
    weights are scalar or per plant.
    """
    if not isinstance(model, Dynamics):
        raise TypeError("Pass a model built with production_distribution_dynamics(network).")
    horizon = index(horizon)
    if horizon < 1:
        raise ValueError("horizon must be a positive integer.")
    network = model.network
    state_count, route_count = model.B.shape
    n = len(network.plants)
    return_cost = _weights(return_cost, route_count, "return_cost")
    stock_cost = _weights(inventory_cost, n, "inventory_cost")
    capacity = _weights(return_capacity, route_count, "return_capacity", allow_infinite=True)

    steady = solve_static_flows(network).minimum_delay_flow
    if (steady > capacity).any():
        res = linprog(
            network.return_delay, A_eq=network.B_c, b_eq=-(network.B_u @ network.nominal_demand),
            bounds=np.column_stack((np.zeros(route_count), capacity)), method="highs-ds",
        )
        if not res.success:
            raise MPCInfeasibleError(f"The return capacities do not admit a steady solution: {res.message}")
        steady = np.maximum(res.x, 0)

    tail = int(max(network.return_delay.max(initial=0), network.demand_delay.max(initial=0)))
    steps = horizon + tail
    days = np.arange(steps - 1)
    shift = csr_matrix((np.ones(len(days)), (days + 1, days)), shape=(steps, steps))
    A_eq = hstack((
        eye(state_count * steps, format="csr") - kron(shift, model.A, format="csr"),
        -kron(eye(steps, format="csr"), model.B, format="csr"),
    ), format="csr")
    fixed_rhs = np.tile(model.offset, steps)
    inventory_objective = np.zeros((state_count, steps))
    inventory_objective[model.stock, :horizon] = stock_cost[:, None]
    objective = np.r_[inventory_objective.ravel(order="F"), np.tile(return_cost, horizon),
                      np.zeros(route_count * tail)]

    lower, upper = _prediction_bounds(model, steps)
    tail_dispatch = np.tile(steady, tail)
    bounds = np.column_stack((
        np.r_[lower.ravel(order="F"), np.zeros(route_count * horizon), tail_dispatch],
        np.r_[upper.ravel(order="F"), np.tile(capacity, horizon), tail_dispatch],
    ))
    first_dispatch = slice(state_count * steps, state_count * steps + route_count)

    def next_command(state: SimulationState, day: int):
        rhs = fixed_rhs.copy()
        rhs[:state_count] += model.A @ state.x
        res = linprog(objective, A_eq=A_eq, b_eq=rhs, bounds=bounds, method="highs-ds")
        if res.status == 2:
            raise MPCInfeasibleError(
                f"No feasible MPC plan on day {day}. Check stock, arrivals, inventory bounds and return capacities."
            )
        if not res.success:
            raise RuntimeError(f"MPC optimisation failed on day {day}: {res.message}")
        return np.maximum(res.x[first_dispatch], 0)

    return next_command


def _prediction_bounds(model: Dynamics, steps: int):
    network = model.network
    state_count = model.A.shape[0]
    stock_lower, stock_upper = network.inventory_bounds.T
    lower = np.zeros((state_count, steps))
    upper = np.full((state_count, steps), np.inf)
    lower[model.stock, :] = stock_lower[:, None]
    upper[model.stock, :] = stock_upper[:, None]
    if not network.is_constant_demand:
        min_delta = network.demand_min - network.nominal_demand
        max_delta = network.demand_max - network.nominal_demand
        effect = model.demand_map
        min_change = np.zeros(len(model.stock))
        max_change = np.zeros(len(model.stock))
        for step in range(steps):
            # For each stock, minimize and maximize the propagated demand error over the box.
            stock_effect = effect[model.stock, :].toarray()
            positive = np.maximum(stock_effect, 0)
            negative = np.minimum(stock_effect, 0)
            min_change += positive @ min_delta + negative @ max_delta
            max_change += positive @ max_delta + negative @ min_delta
            lower[model.stock, step] = stock_lower - min_change
            upper[model.stock, step] = stock_upper - max_change
            effect = model.A @ effect
    if (lower > upper).any():
        raise MPCInfeasibleError("Inventory bounds are too narrow for the demand intervals over the prediction window.")
    return lower, upper


def _weights(value, count, name, *, allow_infinite=False):
    weights = np.asarray(value, dtype=float)
    if weights.ndim == 0:
        weights = np.full(count, weights)
    if weights.shape != (count,) or not (weights >= 0).all() or (not allow_infinite and not np.isfinite(weights).all()):
        raise ValueError(f"{name} must be nonnegative and scalar or have {count} entries.")
    return weights
