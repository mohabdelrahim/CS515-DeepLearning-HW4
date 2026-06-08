"""
Experiment tracking

Each training run gets its own timestamped directory under runs/ holding the
configuration, console log, per-epoch metric history, model checkpoints,
figures, and a final metric summary. A global registry (runs/index.json and a
human-readable runs/index.md) is updated after every run.

Directory layout produced:

    runs/
      index.json                      # machine-readable registry of ALL runs
      index.md                        # same content, rendered as a Markdown table
      part1/forecast/20260608-1530_lstm/
        config.json                   # fully resolved hyper-parameters
        train.log                     # complete console log (tee'd to stdout)
        history.json                  # list of per-epoch metric dicts
        metrics.json                  # final / best metric summary
        checkpoints/best.pth          # best model (by monitored metric)
        checkpoints/last.pth          # most recent model
        plots/*.png                   # every figure generated for the run
        arrays/*.npz                  # cached predictions / tensors
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from dataclasses import asdict, is_dataclass
from datetime import datetime
from typing import Any, Dict, Optional

import torch


def _json_default(obj: Any):
    """Best-effort JSON encoder for numpy / torch / dataclass objects."""
    if is_dataclass(obj):
        return asdict(obj)
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, (set, tuple)):
        return list(obj)
    return str(obj)


class ExperimentTracker:
    """Creates and manages a single experiment run directory.

    Args:
        part: Top-level grouping, e.g. "part1" or "part2".
        task: Sub-task name, e.g. "forecast", "rolling", "turning",
            "comm".
        tag: Short human label appended to the timestamp (e.g. the model name).
        base_dir: Root directory for all runs (default "runs").
        config: Optional configuration object/dict saved as config.json.
    """

    def __init__(
        self,
        part: str,
        task: str,
        tag: str = "run",
        base_dir: str = "runs",
        config: Optional[Any] = None,
    ) -> None:
        self.part = part
        self.task = task
        self.tag = tag
        self.base_dir = base_dir

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        base_run_id = f"{timestamp}_{tag}"
        # Guard against collisions when several runs start within the same
        # second (e.g. the fast "all_part1" sweep): append a counter suffix.
        run_id = base_run_id
        suffix = 1
        while os.path.exists(os.path.join(base_dir, part, task, run_id)):
            run_id = f"{base_run_id}-{suffix}"
            suffix += 1
        self.run_id = run_id
        self.dir = os.path.join(base_dir, part, task, self.run_id)
        self.plots_dir = os.path.join(self.dir, "plots")
        self.ckpt_dir = os.path.join(self.dir, "checkpoints")
        self.arrays_dir = os.path.join(self.dir, "arrays")
        for d in (self.dir, self.plots_dir, self.ckpt_dir, self.arrays_dir):
            os.makedirs(d, exist_ok=True)

        self._start_time = time.time()
        self.history: list[Dict[str, Any]] = []

        self._setup_logger()
        self.config = config
        if config is not None:
            self.log_config(config)

        self._register_start()
        self.log(f"Run directory: {self.dir}")

    # ------------------------------------------------------------------ #
    # Logging
    # ------------------------------------------------------------------ #
    def _setup_logger(self) -> None:
        logger = logging.getLogger(self.run_id)
        logger.setLevel(logging.INFO)
        logger.propagate = False
        logger.handlers.clear()

        fmt = logging.Formatter("%(asctime)s | %(message)s", datefmt="%H:%M:%S")

        file_handler = logging.FileHandler(os.path.join(self.dir, "train.log"))
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(fmt)
        logger.addHandler(stream_handler)

        self.logger = logger

    def log(self, message: str = "") -> None:
        """Write a line to both the run log file and stdout."""
        self.logger.info(message)

    def log_config(self, config: Any) -> None:
        """Persist the resolved configuration to config.json and the log."""
        cfg = asdict(config) if is_dataclass(config) else dict(config)
        with open(os.path.join(self.dir, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2, default=_json_default)
        self.log("Configuration:")
        for k, v in cfg.items():
            self.log(f"    {k}: {v}")

    # ------------------------------------------------------------------ #
    # History / metrics
    # ------------------------------------------------------------------ #
    def update_history(self, epoch: int, metrics: Dict[str, Any]) -> None:
        """Append one epoch of metrics and immediately flush history.json.

        Flushing every epoch means an interrupted run still leaves a usable
        history on disk.
        """
        record = {"epoch": epoch, **metrics}
        self.history.append(record)
        with open(os.path.join(self.dir, "history.json"), "w") as f:
            json.dump(self.history, f, indent=2, default=_json_default)

    def save_metrics(self, metrics: Dict[str, Any], name: str = "metrics.json") -> None:
        """Write a final/summary metrics dict to the run directory."""
        with open(os.path.join(self.dir, name), "w") as f:
            json.dump(metrics, f, indent=2, default=_json_default)

    # ------------------------------------------------------------------ #
    # Checkpoints / artefacts
    # ------------------------------------------------------------------ #
    def save_checkpoint(self, state: Dict[str, Any], name: str = "best.pth") -> str:
        path = os.path.join(self.ckpt_dir, name)
        torch.save(state, path)
        return path

    def plot_path(self, name: str) -> str:
        """Return a path inside the run's plots/ directory."""
        if not name.lower().endswith((".png", ".pdf", ".svg")):
            name = name + ".png"
        return os.path.join(self.plots_dir, name)

    def array_path(self, name: str) -> str:
        if not name.endswith(".npz"):
            name = name + ".npz"
        return os.path.join(self.arrays_dir, name)

    # ------------------------------------------------------------------ #
    # Global registry
    # ------------------------------------------------------------------ #
    def _index_path(self) -> str:
        return os.path.join(self.base_dir, "index.json")

    def _load_index(self) -> list:
        path = self._index_path()
        if os.path.exists(path):
            try:
                with open(path) as f:
                    return json.load(f)
            except json.JSONDecodeError:
                return []
        return []

    def _write_index(self, index: list) -> None:
        with open(self._index_path(), "w") as f:
            json.dump(index, f, indent=2, default=_json_default)
        self._render_index_markdown(index)

    def _render_index_markdown(self, index: list) -> None:
        """Render the registry as a sortable Markdown table for quick browsing."""
        lines = [
            "# Experiment registry\n",
            f"_Auto-generated. {len(index)} run(s) recorded._\n",
            "| run_id | part | task | status | key metrics | dir |",
            "|---|---|---|---|---|---|",
        ]
        for rec in index:
            metrics = rec.get("summary", {}) or {}
            metric_str = ", ".join(
                f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
                for k, v in list(metrics.items())[:4]
            )
            lines.append(
                f"| {rec.get('run_id','')} | {rec.get('part','')} | "
                f"{rec.get('task','')} | {rec.get('status','')} | "
                f"{metric_str} | `{rec.get('dir','')}` |"
            )
        with open(os.path.join(self.base_dir, "index.md"), "w") as f:
            f.write("\n".join(lines) + "\n")

    def _register_start(self) -> None:
        index = self._load_index()
        cfg = (
            asdict(self.config)
            if is_dataclass(self.config)
            else (dict(self.config) if self.config else {})
        )
        index.append(
            {
                "run_id": self.run_id,
                "part": self.part,
                "task": self.task,
                "tag": self.tag,
                "dir": self.dir,
                "start_time": datetime.now().isoformat(timespec="seconds"),
                "status": "running",
                "config": cfg,
                "summary": {},
            }
        )
        self._write_index(index)

    def finalize(self, summary: Optional[Dict[str, Any]] = None, status: str = "done") -> None:
        """Mark the run as finished and store its headline metrics in the registry."""
        duration = time.time() - self._start_time
        summary = dict(summary or {})
        summary["duration_sec"] = round(duration, 1)

        index = self._load_index()
        for rec in index:
            if rec.get("run_id") == self.run_id and rec.get("dir") == self.dir:
                rec["status"] = status
                rec["end_time"] = datetime.now().isoformat(timespec="seconds")
                rec["summary"] = summary
                break
        self._write_index(index)

        self.save_metrics(summary, name="metrics.json")
        self.log(f"Finalized run ({status}) in {duration:.1f}s. Summary: {summary}")
