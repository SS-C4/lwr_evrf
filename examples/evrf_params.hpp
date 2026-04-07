#pragma once
#include <string>
#include <vector>

/**
 * @brief Configuration for an eVRF experiment.
 *
 * n: The number of elements (dimension).
 * q_bits: The number of additional bits for q beyond p (i.e., q = p * 2^q_bits).
 */
struct ExperimentConfig
{
    std::string name;
    size_t n;
    size_t q_total_bits; // Total bitlength of q (approx. nbits(p) + multiplier bits)
};

/**
 * @brief The "Table" of experiments.
 *
 * Add or modify entries here to run different parameter sets.
 */
static const std::vector<ExperimentConfig> experiments = {
    {"n=7000, q=350", 7000, 350},
    // {"n=6000, q=400", 6000, 400},
    // {"n=3000, q=800", 3000, 800},
};
