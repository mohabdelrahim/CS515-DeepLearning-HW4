"""
main entry point.

Reads the hyper-parameters from the command line (see parameters.py) and
dispatches to the requested experiment. One --task switch covers both parts
of the assignment:

    # Part 1 - financial forecasting (LSTM / GRU)
    python main.py --task forecast            # (b) d-day returns
    python main.py --task rolling             # (c) rolling-average returns
    python main.py --task turning             # (d) bi-directional buy/pass
    python main.py --task all_part1           # all of the above + comparisons

    # Part 2 - transformer feedback communication
    python main.py --task comm                # train the TX/RX system
    python main.py --task all_part2           # train + SNR/rounds/feedback ablations

    # everything
    python main.py --task all

Real market data is used by default (yfinance). Every run is recorded under runs/ (see experiment.py).
"""

from __future__ import annotations

from parameters import get_params
from utils import get_device, set_seed


def main() -> None:
    params = get_params()
    set_seed(params.seed)
    device = get_device(params.device)

    print("=" * 78)
    print(f"CS515 HW4 | task = {params.task} | device = {device} | seed = {params.seed}")
    print("=" * 78)

    if params.task in {"forecast", "rolling", "turning", "all_part1"}:
        from part1.run_part1 import run_part1
        run_part1(params)

    elif params.task in {"comm", "all_part2"}:
        from part2.run_part2 import run_part2
        run_part2(params)

    elif params.task == "sweep_part1":
        from sweeps import run_part1_sweep
        run_part1_sweep(params)

    elif params.task == "sweep_part2":
        from sweeps import run_part2_sweep
        run_part2_sweep(params)

    elif params.task == "all":
        from part1.run_part1 import run_part1
        from part2.run_part2 import run_part2

        # Run the full Part 1, then the full Part 2.
        params_p1 = _with_task(params, "all_part1")
        run_part1(params_p1)
        params_p2 = _with_task(params, "all_part2")
        run_part2(params_p2)

    else:  # pragma: no cover - argparse already restricts choices
        raise ValueError(f"Unknown task: {params.task}")

    print("\nAll requested experiments finished. See the 'runs/' directory "
          "(and runs/index.md) for logs, metrics, checkpoints, and figures.")


def _with_task(params, task: str):
    """Return a shallow copy of params with a different task."""
    import copy

    p = copy.deepcopy(params)
    p.task = task
    return p


if __name__ == "__main__":
    main()
