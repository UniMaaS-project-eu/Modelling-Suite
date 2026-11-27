"""Build the fixed or interval-demand UPV container network."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class Network:
    plants: NDArray
    demand_routes: NDArray
    return_routes: NDArray
    demand_nodes: NDArray
    return_nodes: NDArray
    demand: NDArray
    demand_delay: NDArray
    return_delay: NDArray
    demand_distance_km: NDArray
    return_distance_km: NDArray
    inventory_bounds: NDArray
    xy: NDArray
    optimal_route_style: NDArray
    B_u: csr_matrix
    B_c: csr_matrix

    @property
    def demand_min(self) -> NDArray:
        return self.demand[:, 0]

    @property
    def demand_max(self) -> NDArray:
        return self.demand[:, 1]

    @property
    def nominal_demand(self) -> NDArray:
        return self.demand_min + (self.demand_max - self.demand_min) / 2

    @property
    def is_constant_demand(self) -> bool:
        return bool(np.array_equal(self.demand_min, self.demand_max))


def define_production_distribution_network(
    plants: ArrayLike | None = None,
    demand_routes: ArrayLike | None = None,
    return_routes: ArrayLike | None = None,
    *,
    constant_demand: bool = False,
    inventory_bounds: ArrayLike | None = None,
    route_distances: ArrayLike | None = None,
    xy: ArrayLike | None = None,
) -> Network:
    """Use the built-in UPV data, or supply plants and both directed route tables.

    Demand rows are ``[from, to, rate]``, ``[from, to, rate, transit_days]``,
    or ``[from, to, min_rate, max_rate, transit_days]``. Three-column rows
    inherit the delay of the matching directed return route. Return rows are
    ``[from, to, transit_days]``. In ``network.demand``, fixed rates are
    represented as equal bounds. ``constant_demand=True`` fixes intervals at
    their midpoints. Shipments follow source-then-target order by plant index.

    Inventory limits are one ``[lower, upper]`` row per plant or one shared
    row. Route distances are directed rows ``[from, to, kilometres]``. The
    UPV defaults include both directions and inventory bounds of 0 to 500.
    """
    default = plants is None and demand_routes is None and return_routes is None
    route_style = np.empty((0, 4))
    if default:
        plants, demand_routes, return_routes, default_xy, route_style, distances = _upv_data()
        if xy is None:
            xy = default_xy
        if route_distances is None:
            route_distances = distances
    if plants is None or demand_routes is None or return_routes is None:
        raise ValueError("Supply plant IDs and both route tables for a custom network.")

    plants = np.asarray(plants, dtype=float)
    if plants.ndim != 1 or not plants.size or not np.isfinite(plants).all():
        raise ValueError("Plant IDs must be a nonempty vector of finite numbers.")
    plant_index = {plant: index for index, plant in enumerate(plants)}
    if len(plant_index) != len(plants):
        raise ValueError("Plant IDs must be unique.")
    xy = _rows(xy, (2,), "xy") if xy is not None else np.empty((0, 2))
    if xy.size and (len(xy) != len(plants) or len(np.unique(xy, axis=0)) != len(plants)):
        raise ValueError("xy must have one distinct coordinate pair per plant.")

    if inventory_bounds is None:
        inventory_bounds = [0, 500 if default else np.inf]
    bounds = np.atleast_2d(np.asarray(inventory_bounds, dtype=float))
    if bounds.shape == (1, 2):
        bounds = np.repeat(bounds, len(plants), axis=0)
    if bounds.shape != (len(plants), 2) or not (
        np.isfinite(bounds[:, 0]) & (bounds[:, 0] >= 0) & (bounds[:, 1] >= bounds[:, 0])
    ).all():
        raise ValueError("Inventory bounds must have one valid [lower, upper] row per plant.")

    full, full_nodes = _ordered_routes(demand_routes, (3, 4, 5), plant_index, "demand routes")
    empty, empty_nodes = _ordered_routes(return_routes, (3,), plant_index, "return routes")
    demand = full[:, 2:4].copy() if full.shape[1] == 5 else np.repeat(full[:, 2:3], 2, axis=1)
    if (demand[:, 0] > demand[:, 1]).any():
        raise ValueError("Demand minima must be no greater than the maxima.")
    if constant_demand:
        midpoint = demand[:, 0] + (demand[:, 1] - demand[:, 0]) / 2
        demand = np.repeat(midpoint[:, None], 2, axis=1)

    if full.shape[1] == 3:
        delays = {(a, b): delay for a, b, delay in empty}
        try:
            full_delay = np.array([delays[tuple(route)] for route in full[:, :2]])
        except KeyError as exc:
            raise ValueError(f"Supply transit days for demand route {exc.args[0]}.") from exc
    else:
        full_delay = full[:, -1]

    distances = {}
    if route_distances is not None:
        rows, _ = _ordered_routes(route_distances, (3,), plant_index, "route distances")
        distances = {(a, b): distance for a, b, distance in rows}

    return Network(
        plants=plants,
        demand_routes=full[:, :2],
        return_routes=empty[:, :2],
        demand_nodes=full_nodes,
        return_nodes=empty_nodes,
        demand=demand,
        demand_delay=full_delay,
        return_delay=empty[:, 2],
        demand_distance_km=np.array([distances.get(tuple(route), np.nan) for route in full[:, :2]]),
        return_distance_km=np.array([distances.get(tuple(route), np.nan) for route in empty[:, :2]]),
        inventory_bounds=bounds.copy(),
        xy=xy,
        optimal_route_style=route_style,
        B_u=_incidence(full_nodes, len(plants)),
        B_c=_incidence(empty_nodes, len(plants)),
    )


def _rows(values, columns, name):
    rows = np.array(values, dtype=float, copy=True)
    if rows.ndim == 1:
        rows = rows[None, :] if rows.size else np.empty((0, columns[0]))
    if rows.ndim != 2 or rows.shape[1] not in columns or not np.isfinite(rows).all():
        raise ValueError(f"{name} must be a finite table with column count in {columns}.")
    return rows


def _ordered_routes(values, columns, plant_index, name):
    rows = _rows(values, columns, name)
    try:
        nodes = np.array([[plant_index[a], plant_index[b]] for a, b in rows[:, :2]], dtype=int).reshape(-1, 2)
    except KeyError as exc:
        raise ValueError(f"{name} reference unknown plant {exc.args[0]:g}.") from exc
    if (nodes[:, 0] == nodes[:, 1]).any() or len(np.unique(nodes, axis=0)) != len(nodes):
        raise ValueError(f"{name} must have distinct, unique directed plant pairs.")
    if (rows[:, 2:] < 0).any():
        raise ValueError(f"{name} values must be nonnegative.")
    order = np.lexsort((nodes[:, 1], nodes[:, 0]))
    return rows[order], nodes[order]


def _incidence(nodes, plant_count):
    count = len(nodes)
    edges = np.arange(count)
    return csr_matrix(
        (np.r_[-np.ones(count), np.ones(count)], (np.r_[nodes[:, 0], nodes[:, 1]], np.tile(edges, 2))),
        shape=(plant_count, count),
    )


def _upv_data():
    plants = [64, 33, 34, 35, 707, 37, 291, 322, 11, 972, 14, 335, 16, 50, 220, 959]
    xy = [
        [0.7, 1.1], [0, 0], [-3.0, -1.2], [-1.0, -1.1], [2.5, -1.4], [-0.9, 1.8],
        [2.4, 1.0], [-3.2, -0.2], [-1.9, -0.4], [-2.4, 1.8], [1.4, -0.5], [0.1, -1.5],
        [-2.8, 0.7], [-1.5, 0.6], [1.2, 2.3], [-1.9, -1.6],
    ]
    demand = [
        [33, 37, 72], [33, 14, 66], [33, 64, 232], [33, 50, 28], [35, 11, 104], [35, 33, 65],
        [11, 33, 30], [335, 33, 19], [220, 64, 45], [16, 11, 2], [972, 50, 1], [972, 37, 2],
        [37, 50, 2], [34, 11, 3], [322, 11, 4], [959, 11, 2],
    ]
    # [plant A, plant B, days in transit, kilometres], in both directions.
    pairs = np.array([
        [33, 37, 5, 2185], [33, 14, 1, 165], [33, 64, 2, 889], [33, 50, 1, 342],
        [35, 11, 3, 1013], [35, 33, 3, 1106], [11, 33, 2, 516], [335, 33, 6, 2923],
        [220, 14, 2, 559], [220, 64, 2, 902], [16, 11, 3, 1005], [972, 50, 1, 482],
        [972, 37, 6, 2783], [707, 33, 2, 993], [37, 50, 6, 2590], [34, 11, 2, 989],
        [291, 11, 2, 951], [322, 11, 2, 557], [959, 11, 1, 420], [37, 335, 2, 785],
        [37, 35, 4, 1540], [64, 35, 1, 348], [64, 16, 1, 161], [64, 34, 1, 301],
        [64, 322, 1, 475], [64, 959, 2, 573], [11, 220, 1, 138],
    ])
    directed = np.vstack((pairs, pairs[:, [1, 0, 2, 3]]))
    # [lower plant ID, higher plant ID, bend from lower to higher, label position].
    style = np.array([
        [16, 64, 0.55, 0.50], [34, 64, -0.90, 0.50], [35, 64, 1.00, 0.50],
        [64, 322, -0.90, 0.65], [33, 37, 0, 0.35], [11, 220, 0, 0.72], [37, 335, 0, 0.75],
    ])
    return plants, demand, directed[:, :3], xy, style, directed[:, [0, 1, 3]]
