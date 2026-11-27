"""Draw the directed network, including pentagon plants and UPV route bends."""

import numpy as np

from .define_production_distribution_network import Network
from .solve_static_flows import StaticFlows


def plot_production_distribution_network(network: Network, solution: StaticFlows | None = None):
    """Return named Matplotlib figures for demand, routes, and optional static flows."""
    if network.xy.size:
        xy = network.xy
    else:
        angles = np.linspace(np.pi / 2, np.pi / 2 + 2 * np.pi, len(network.plants), endpoint=False)
        xy = np.column_stack((np.cos(angles), np.sin(angles)))
    demand_labels = [f"{low:.4g}" if low == high else f"[{low:.4g}, {high:.4g}]" for low, high in network.demand]
    figures = {
        "demand": _draw(network, xy, network.demand_nodes, demand_labels,
                         "Demand (uncontrollable flows)", "#0059b3", "-"),
        "controllable_routes": _draw(network, xy, network.return_nodes, _labels(network.return_delay),
                                     "Controllable routes (with delays)", "#bf4c00", "--"),
    }
    if solution is not None:
        if not np.array_equal(solution.return_routes, network.return_routes):
            raise ValueError("The static solution uses different return routes from the network.")
        active = solution.minimum_delay_flow > 1e-7
        style = {(a, b): (bend, fraction) for a, b, bend, fraction in network.optimal_route_style}
        figures["optimal_controllable_flows"] = _draw(
            network, xy, network.return_nodes[active], _labels(solution.minimum_delay_flow[active]),
            "Optimal controllable flows", "#0d664d", "-", style,
        )
    return figures


def _labels(values):
    return [f"{value:.4g}" for value in values]


def _draw(network, xy, nodes, edge_labels, title, color, line_style, route_style=None):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Polygon

    fig, ax = plt.subplots(figsize=(11, 8), layout="constrained")
    span = float(np.ptp(xy, axis=0).max()) or 1.0
    radius = min(0.048, 0.9 / len(xy)) * span
    paired = {tuple(edge) for edge in nodes}
    route_style = route_style or {}
    samples = np.linspace(0, 1, 80)[:, None]

    for (source, target), label in zip(nodes, edge_labels):
        displacement = xy[target] - xy[source]
        distance = np.linalg.norm(displacement)
        direction = displacement / distance
        normal = np.array([-direction[1], direction[0]])
        clearance = min(1.11 * radius, 0.4 * distance)
        first, last = xy[source] + clearance * direction, xy[target] - clearance * direction
        a, b = network.plants[[source, target]]
        manual_bend, label_position = route_style.get(tuple(sorted((a, b))), (0, 0.5))
        bend = 0.58 * radius * ((target, source) in paired) + np.sign(b - a) * manual_bend
        middle = (first + last) / 2 + bend * normal
        curve = _quadratic(samples, first, middle, last)
        ax.plot(curve[:, 0], curve[:, 1], color=color, linewidth=1.15, linestyle=line_style, zorder=1)

        tangent = (last - middle) / np.linalg.norm(last - middle)
        side = np.array([-tangent[1], tangent[0]])
        base = last - 0.36 * radius * tangent
        arrow = np.vstack((last, base + 0.13 * radius * side, base - 0.13 * radius * side))
        ax.add_patch(Polygon(arrow, facecolor=color, edgecolor=color, linewidth=0.6, zorder=2))

        label_xy = _quadratic(label_position, first, middle, last) + 0.16 * radius * normal
        ax.text(*label_xy, label, color=color, fontsize=9, ha="center", va="center", zorder=3,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.4})

    angles = np.pi / 2 + np.arange(5) * 2 * np.pi / 5
    vertices = radius * np.column_stack((np.cos(angles), np.sin(angles)))
    for center, plant in zip(xy, network.plants):
        ax.add_patch(Polygon(center + vertices, facecolor="white", edgecolor="#4c4c4c",
                             linestyle=":", linewidth=1, zorder=4))
        ax.text(*center, f"{plant:g}", fontsize=14, fontfamily="serif", ha="center", va="center", zorder=5)
    ax.margins(0.06)
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.set_title(title, fontsize=17, fontfamily="serif")
    return fig


def _quadratic(t, first, middle, last):
    return (1 - t) ** 2 * first + 2 * (1 - t) * t * middle + t**2 * last
