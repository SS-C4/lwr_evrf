"""Compare single-thread timing at the two discriminant sizes."""

from common import DEFAULT_BATCH_SIZE, ROOT, batch_size_replacement, batch_time, exact_replacements, run_demo, value, write_csv, save_plot, ensure_results


def main() -> None:
    ensure_results()
    demo = ROOT / "examples" / "evrf_demo.cpp"
    rows = []
    batch_size = DEFAULT_BATCH_SIZE
    with exact_replacements([batch_size_replacement(batch_size)]):
        for bits in (1827, 3072):
            with exact_replacements([(demo, "size_t disc_bitlength = 3072u;", f"size_t disc_bitlength = {bits}u;")]):
                setup_file = ROOT / "results" / f"discriminant_{bits}.cache"
                output = run_demo(f"discriminant_batch_{batch_size}_{bits}.txt", threads=1, setup_file=setup_file, load_setup=setup_file.exists())
            rows.append({
                "batch_size": batch_size,
                "discriminant_bits": bits,
                "setup_seconds": value(output, r"BatchEVRF setup \((?:computed|loaded)\): ([0-9.eE+-]+) s"),
                "prover_seconds_per_instance": batch_time(output, "prove", batch_size),
                "verifier_seconds_per_instance": batch_time(output, "verify", batch_size),
            })
    write_csv("discriminant.csv", rows[0].keys(), rows)
    save_plot(f"discriminant_batch_{batch_size}.png", [r["discriminant_bits"] for r in rows], [("prover", [r["prover_seconds_per_instance"] for r in rows]), ("verifier", [r["verifier_seconds_per_instance"] for r in rows])], "discriminant size (bits)", "amortized time per instance (s)")


if __name__ == "__main__":
    main()
