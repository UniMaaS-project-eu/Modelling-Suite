"""Build the shared delayed state-space model once for simulation and MPC."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

from .define_production_distribution_network import Network


@dataclass(frozen=True)
class Dynamics:
    network: Network
    A: csr_matrix
    B: csr_matrix
    demand_map: csr_matrix
    offset: NDArray
    stock: NDArray
    empty_pipeline: NDArray
    full_pipeline: NDArray


def production_distribution_dynamics(network: Network) -> Dynamics:
    """Build ``x_next = A @ x + B @ u + demand_map @ d`` for daily dispatch.

    State entries are plant stock, empty arrivals and full arrivals. Each
    pipeline column contains dispatches arriving that many days later,
    with column zero due on the next simulation day. ``offset`` is the
    demand contribution at nominal rates.
    """
    delays = np.r_[network.return_delay, network.demand_delay]
    if not np.isfinite(delays).all() or ((delays < 1) | (delays != np.trunc(delays))).any():
        raise ValueError("Transit delays must be positive whole days.")
    empty_delay = network.return_delay.astype(int)
    full_delay = network.demand_delay.astype(int)
    n, m, q = len(network.plants), len(empty_delay), len(full_delay)
    empty_width = int(empty_delay.max(initial=1))
    full_width = int(full_delay.max(initial=1))
    end_of_empty = n + m * empty_width
    state_count = end_of_empty + q * full_width
    stock = np.arange(n)
    empty = np.arange(n, end_of_empty).reshape(m, empty_width, order="F")
    full = np.arange(end_of_empty, state_count).reshape(q, full_width, order="F")

    # Plant stock stays in place. Queued arrivals enter plant stock or move forward one day.
    rows = np.r_[stock, network.return_nodes[:, 1], network.demand_nodes[:, 1],
                 empty[:, :-1].ravel(), full[:, :-1].ravel()]
    cols = np.r_[stock, empty[:, 0], full[:, 0], empty[:, 1:].ravel(), full[:, 1:].ravel()]
    A = csr_matrix((np.ones(rows.size), (rows, cols)), shape=(state_count, state_count))
    B = _dispatch_matrix(network.return_nodes[:, 0], empty, empty_delay, state_count)
    demand_map = _dispatch_matrix(network.demand_nodes[:, 0], full, full_delay, state_count)
    return Dynamics(network, A, B, demand_map, demand_map @ network.nominal_demand, stock, empty, full)


def _dispatch_matrix(origins, slots, delays, state_count):
    routes = np.arange(len(origins))
    rows = np.r_[origins, slots[routes, delays - 1]]
    vals = np.r_[-np.ones(len(routes)), np.ones(len(routes))]
    return csr_matrix((vals, (rows, np.tile(routes, 2))), shape=(state_count, len(routes)))


def steady_pipeline(daily_dispatch, transit_days):
    """Return the scheduled arrivals at day zero for constant daily dispatches."""
    rates = np.asarray(daily_dispatch, dtype=float)
    delays = np.asarray(transit_days, dtype=float)
    if rates.ndim != 1 or rates.shape != delays.shape or not np.isfinite(rates).all():
        raise ValueError("Supply one rate and one delay per route.")
    if (rates < 0).any() or not np.isfinite(delays).all() or ((delays < 1) | (delays != np.trunc(delays))).any():
        raise ValueError("Rates must be nonnegative and delays must be positive whole days.")
    return rates[:, None] * (np.arange(1, int(delays.max(initial=0)) + 1) <= delays[:, None])
