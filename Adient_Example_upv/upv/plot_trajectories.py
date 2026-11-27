"""Plot plant stock and route movements from a simulation result."""

import numpy as np

from .simulate_production_distribution_network import SimulationResult


def plot_trajectories(result: SimulationResult):
    """Return a figure of inventory, in-transit stock, and daily movements."""
    from matplotlib import pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(11, 9), layout="constrained")
    ax = axes[0]
    for plant, stock in zip(result.plants, result.inventory):
        ax.plot(result.days, stock, label=f"{plant:g}", linewidth=1.15)
    ax.set(title="End-of-day inventory by plant", ylabel="Empty containers")
    ax.legend(title="Plant", loc="center left", bbox_to_anchor=(1, 0.5), ncols=2, fontsize=8)

    ax = axes[1]
    ax.plot(result.days, result.empty_in_transit.sum(axis=0), label="Empty")
    ax.plot(result.days, result.full_in_transit.sum(axis=0), label="Full")
    ax.set(title="Containers in transit", ylabel="Containers")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))

    ax = axes[2]
    days = np.r_[result.shipment_days, result.shipment_days[-1] + 1]
    for label, values in (
        ("Empty dispatched", result.empty_dispatched), ("Empty arrived", result.empty_arrived),
        ("Full dispatched", result.full_dispatched), ("Full arrived", result.full_arrived),
    ):
        totals = values.sum(axis=0)
        ax.step(days, np.r_[totals, totals[-1]], where="post", label=label)
    ax.set(title="Container dispatches and arrivals", ylabel="Containers per day", xlabel="Simulation day")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    for ax in axes:
        ax.grid(alpha=0.2)
    return fig
