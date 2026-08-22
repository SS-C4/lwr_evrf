"""Measure amortized batch prover and verifier time versus batch size."""

from common import ROOT, batch_size_replacement, batch_time, exact_replacements, run_demo, write_csv, save_plot, ensure_results


def main() -> None:
    ensure_results()
    setup_file = ROOT / "results" / "batching_setup.cache"
    rows = []
    for batch_size in (1, 4, 16, 64, 256, 1024):
        with exact_replacements([batch_size_replacement(batch_size)]):
            output = run_demo(f"batching_size_{batch_size}.txt", threads=1, setup_file=setup_file, load_setup=setup_file.exists())
        rows.append({"batch_size": batch_size, "prover_seconds_per_instance": batch_time(output, "prove", batch_size), "verifier_seconds_per_instance": batch_time(output, "verify", batch_size)})
    write_csv("batching.csv", rows[0].keys(), rows)
    x = [r["batch_size"] for r in rows]
    save_plot("batching.png", x, [("prover", [r["prover_seconds_per_instance"] for r in rows]), ("verifier", [r["verifier_seconds_per_instance"] for r in rows])], "batch size", "amortized time per instance (s)")


if __name__ == "__main__":
    main()
