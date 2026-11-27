"""Run the 16-plant UPV example and save figures and daily freight costs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import (
    calculate_transport_cost,
    define_production_distribution_network,
    make_production_distribution_mpc,
    plot_production_distribution_network,
    plot_trajectories,
    production_distribution_dynamics,
    simulate_production_distribution_network,
    solve_static_flows,
    steady_pipeline,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("results"), help="Directory for PNGs and CSV")
    parser.add_argument("--days", type=int, default=20, help="Number of days to simulate")
    parser.add_argument("--mpc", action="store_true", help="Use feedback instead of the static return plan")
    parser.add_argument("--show", action="store_true", help="Open the generated figures interactively")
    args = parser.parse_args(argv)
    if args.days < 1:
        parser.error("--days must be positive")

    if not args.show:
        import matplotlib

        matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    network = define_production_distribution_network()
    model = production_distribution_dynamics(network)
    static = solve_static_flows(network)
    u = static.minimum_delay_flow
    control = make_production_distribution_mpc(model) if args.mpc else np.repeat(u[:, None], args.days, axis=1)
    result = simulate_production_distribution_network(
        model, control, days=args.days, initial_stock=np.full(len(network.plants), 100.0),
        initial_empty_arrivals=steady_pipeline(u, network.return_delay),
        initial_full_arrivals=steady_pipeline(network.nominal_demand, network.demand_delay),
    )
    cost = calculate_transport_cost(network, result)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    figures = plot_production_distribution_network(network, static)
    figures["trajectories"] = plot_trajectories(result)
    for name, fig in figures.items():
        fig.savefig(args.output_dir / f"{name}.png", dpi=150)
    with (args.output_dir / "daily_transport_cost.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(cost.daily.dtype.names)
        writer.writerows(cost.daily.tolist())

    print(f"Static minimum flow: {static.minimum_total_flow:,.0f} container movements/day")
    print(f"Static minimum fleet: {static.minimum_fleet:,.0f} containers")
    print(f"Simulation: {args.days} days, fleet {result.fleet[-1]:,.0f}, inventory feasible: {result.feasible}")
    print(f"Average freight cost: EUR {cost.average_daily_cost:,.2f}/day")
    print(f"Results saved to {args.output_dir.resolve()}")
    if args.show:
        plt.show()
    else:
        plt.close("all")


if __name__ == "__main__":
    main()
