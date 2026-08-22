"""Measure prover and verifier time versus OMP thread count."""

from common import DEFAULT_BATCH_SIZE, RESULTS, batch_size_replacement, batch_time, ensure_results, exact_replacements, run_demo, save_plot, write_csv


def main() -> None:
    ensure_results()
    rows = []
    batch_size = DEFAULT_BATCH_SIZE
    setup_file = RESULTS / "parallelism_setup.cache"
    with exact_replacements([batch_size_replacement(batch_size)]):
        for threads in (1, 2, 4, 6, 8, 10, 12):
            output = run_demo(f"parallelism_batch_{batch_size}_threads_{threads}.txt", threads=threads, setup_file=setup_file, load_setup=setup_file.exists())
            rows.append({
                "batch_size": batch_size,
                "threads": threads,
                "prover_seconds_per_instance": batch_time(output, "prove", batch_size),
                "verifier_seconds_per_instance": batch_time(output, "verify", batch_size),
            })
    write_csv("parallelism.csv", rows[0].keys(), rows)
    save_plot(f"parallelism_batch_{batch_size}.png", [r["threads"] for r in rows], [("prover", [r["prover_seconds_per_instance"] for r in rows]), ("verifier", [r["verifier_seconds_per_instance"] for r in rows])], "OpenMP threads", "amortized time per instance (s)")


if __name__ == "__main__":
    main()
