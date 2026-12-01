"""Shared helpers for the paper-artifact experiments.

The experiment scripts intentionally patch only exact, nearby source snippets.
Each patch is restored in a finally block, so running an experiment does not
leave generated parameter choices in the checkout.
"""

from __future__ import annotations

import contextlib
import csv
import os
import re
import subprocess
from pathlib import Path
from typing import Iterator, Sequence


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
BUILD = ROOT / "build"
DEMO = BUILD / "evrf_demo"
DEFAULT_BATCH_SIZE = 1000


@contextlib.contextmanager
def exact_replacements(replacements: Sequence[tuple[Path, str, str]]) -> Iterator[None]:
    """Apply exact replacements and restore original files on exit."""
    originals: dict[Path, str] = {}
    try:
        for path, old, new in replacements:
            text = path.read_text()
            if path not in originals:
                originals[path] = text
            if text.count(old) != 1:
                raise RuntimeError(f"Expected exactly one match for {old!r} in {path}")
            path.write_text(text.replace(old, new, 1))
        yield
    finally:
        for path, text in originals.items():
            path.write_text(text)


def batch_size_replacement(batch_size: int) -> tuple[Path, str, str]:
    demo = ROOT / "examples" / "evrf_demo.cpp"
    return (
        demo,
        "        run_batch_experiment(config, EC, Cl, g, quad_gen, randgen, 1000, setup_file, load_setup, blinded_key);",
        f"        run_batch_experiment(config, EC, Cl, g, quad_gen, randgen, {batch_size}, setup_file, load_setup, blinded_key);",
    )


def ensure_results() -> None:
    RESULTS.mkdir(exist_ok=True)


def build_demo() -> None:
    subprocess.run(
        ["cmake", "--build", str(BUILD), "--target", "evrf_demo", "--parallel"],
        cwd=ROOT,
        check=True,
    )


def run_demo(output_name: str, *, threads: int | None = None, setup_file: Path | None = None, load_setup: bool = False, unblinded: bool = False) -> str:
    if not DEMO.exists():
        raise SystemExit("Missing build/evrf_demo; configure and build the project first.")
    # Rebuild while temporary source substitutions are active.  CMake tracks
    # the included .inl files, and the original files are restored afterward.
    build_demo()
    env = os.environ.copy()
    if threads is not None:
        env["OMP_NUM_THREADS"] = str(threads)
    command = [str(DEMO)]
    if unblinded:
        command.append("--unblinded")
    if setup_file is not None:
        command.extend(["--load-setup" if load_setup else "--save-setup", str(setup_file)])
    # The go-lfs four-square solver (txaty/lfs v0.1.0) has a data race: it returns shared
    # big.Ints to a sync.Pool while sibling goroutines may still read them, which surfaces
    # as "panic: underflow" (SIGABRT). Retry only that failure; timings are taken from the
    # successful run, and each crashed run's output is kept for inspection.
    max_attempts = 3
    for attempt in range(1, max_attempts + 1):
        try:
            completed = subprocess.run(command, cwd=ROOT, env=env, text=True, capture_output=True, check=True)
            break
        except subprocess.CalledProcessError as error:
            diagnostic = (error.stdout or "") + (error.stderr or "")
            if "panic: underflow" in diagnostic and attempt < max_attempts:
                (RESULTS / f"{output_name}.lfs_crash_{attempt}").write_text(diagnostic)
                print(f"evrf_demo hit the go-lfs race (attempt {attempt}); retrying", flush=True)
                continue
            (RESULTS / output_name).write_text(diagnostic)
            raise RuntimeError(
                f"evrf_demo failed with return code {error.returncode}; output was saved to "
                f"{RESULTS / output_name}\n{diagnostic}"
            ) from error
    output = completed.stdout + completed.stderr
    (RESULTS / output_name).write_text(output)
    return output


def value(output: str, pattern: str) -> float:
    match = re.search(pattern, output)
    if not match:
        raise RuntimeError(f"Could not find timing matching {pattern!r}")
    return float(match.group(1))


def batch_time(output: str, kind: str, batch_size: int) -> float:
    """Return amortized time from BatchEVRF's total timing line."""
    total = value(output, rf"BatchEVRF {kind} \({batch_size} instances\): ([0-9.eE+-]+) s")
    return total / batch_size


def write_csv(name: str, fieldnames: Sequence[str], rows: Sequence[dict[str, object]]) -> Path:
    path = RESULTS / name
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def save_plot(name: str, x: Sequence[float], series: Sequence[tuple[str, Sequence[float]]], xlabel: str, ylabel: str) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; raw output and CSV were still written")
        return
    for label, y in series:
        plt.plot(x, y, marker="o", label=label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    if len(series) > 1:
        plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS / name, dpi=200)
    plt.close()
