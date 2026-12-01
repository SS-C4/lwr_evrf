"""Measure TABLE_W's effect on table precomputation time and amortized prover time.

Setup is always recomputed (never loaded from a cache) so that the fixed-base
table time, reported separately from key-dependent setup, is measured.
"""

import math

from common import DEFAULT_BATCH_SIZE, ROOT, batch_size_replacement, batch_time, exact_replacements, run_demo, value, write_csv, save_plot, ensure_results


DISCRIMINANT_BITS = 3072
NUM_GENERATORS = 5
NUM_TABLES = 2
QFI_COEFFICIENTS = 3


def estimated_precomp_bytes(table_w: int) -> int:
    """Estimate both fixed-base tables, including all five QFI generators."""
    coefficient_bytes = math.ceil((DISCRIMINANT_BITS / 2) / 8)
    qfi_bytes = QFI_COEFFICIENTS * coefficient_bytes
    return NUM_TABLES * NUM_GENERATORS * (2**table_w) * qfi_bytes


def main() -> None:
    ensure_results()
    ops = ROOT / "src" / "ops.inl"
    rows = []
    batch_size = DEFAULT_BATCH_SIZE
    with exact_replacements([batch_size_replacement(batch_size)]):
        for table_w in (8, 10, 12, 13):
            with exact_replacements([(ops, "inline size_t TABLE_W = 12;", f"inline size_t TABLE_W = {table_w};")]):
                output = run_demo(f"precomputation_batch_{batch_size}_table_w_{table_w}.txt", threads=1)
            rows.append({
                "batch_size": batch_size,
                    "table_w": table_w,
                    "table_elements_per_table": 2 ** table_w,
                    "estimated_precomp_bytes": estimated_precomp_bytes(table_w),
                    "table_seconds": value(output, r"Fixed-base tables: ([0-9.eE+-]+) s"),
                    "setup_seconds": value(output, r"BatchEVRF setup \((?:computed|loaded)\): ([0-9.eE+-]+) s"),
                "prover_seconds_per_instance": batch_time(output, "prove", batch_size),
                "verifier_seconds_per_instance": batch_time(output, "verify", batch_size),
            })
    write_csv("precomputation.csv", rows[0].keys(), rows)
    save_plot(f"precomputation_batch_{batch_size}.png", [r["estimated_precomp_bytes"] / (1024**2) for r in rows], [("prover", [r["prover_seconds_per_instance"] for r in rows]), ("verifier", [r["verifier_seconds_per_instance"] for r in rows])], "estimated full precomputation size (MiB)", "amortized time per instance (s)")


if __name__ == "__main__":
    main()
