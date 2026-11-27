"""Solve the MATLAB model's two steady-state empty flow LPs."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog

from .define_production_distribution_network import Network


@dataclass(frozen=True)
class StaticFlows:
    return_routes: NDArray
    return_delay: NDArray
    minimum_flow: NDArray
    minimum_delay_flow: NDArray
    minimum_empty_flow: float
    total_full_flow: float
    minimum_total_flow: float
    empty_in_transit: float
    full_in_transit: float
    minimum_on_site_stock: float
    minimum_fleet: float

    @property
    def flow_table(self) -> NDArray:
        return np.rec.fromarrays(
            (self.return_routes[:, 0], self.return_routes[:, 1], self.return_delay,
             self.minimum_flow, self.minimum_delay_flow),
            names="source,target,delay,minimum_flow,minimum_delay_flow",
        )


def solve_static_flows(network: Network) -> StaticFlows:
    """Balance nominal full demand and choose empty flows under both objectives."""
    rhs = -network.B_u @ network.nominal_demand
    route_count = len(network.return_routes)
    if route_count:
        minimum_flow = _solve(network, rhs, np.ones(route_count))
        minimum_delay_flow = _solve(network, rhs, network.return_delay)
    else:
        if not np.allclose(rhs, 0, atol=1e-7, rtol=0):
            raise ValueError("Nominal demand is unbalanced and there are no return routes.")
        minimum_flow = minimum_delay_flow = np.empty(0)

    minimum_empty_flow = float(minimum_flow.sum())
    total_full_flow = float(network.nominal_demand.sum())
    empty_in_transit = float(network.return_delay @ minimum_delay_flow)
    full_in_transit = float(network.demand_delay @ network.nominal_demand)
    minimum_on_site_stock = float(network.inventory_bounds[:, 0].sum())
    return StaticFlows(
        network.return_routes, network.return_delay, minimum_flow, minimum_delay_flow, minimum_empty_flow,
        total_full_flow, minimum_empty_flow + total_full_flow, empty_in_transit, full_in_transit,
        minimum_on_site_stock, empty_in_transit + full_in_transit + minimum_on_site_stock,
    )


def _solve(network, rhs, objective):
    result = linprog(objective, A_eq=network.B_c, b_eq=rhs, method="highs-ds")
    if not result.success:
        raise RuntimeError(f"Static flow optimisation failed: {result.message}")
    if not np.allclose(network.B_c @ result.x, rhs, atol=1e-6, rtol=0):
        raise RuntimeError("The computed flows do not balance at every plant.")
    return np.maximum(result.x, 0)
