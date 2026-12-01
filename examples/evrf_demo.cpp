// eVRF end-to-end demonstration with timing
// Runs the full eVRF protocol and reports timing for each phase.

#include "bicycl.hpp"
#include "src/evrf.hpp"
#include "src/ops.hpp"
#include "src/proofs.hpp"
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "evrf_params.hpp"

BICYCL::ClassGroup sample_group(long seed)
{
    BICYCL::RandGen randgen;
    randgen.set_seed(BICYCL::Mpz(seed));

    size_t disc_bitlength = 3072u;
    BICYCL::Mpz disc;

    while (true)
    {
        disc = randgen.random_prime(disc_bitlength);
        BICYCL::Mpz mod4;
        BICYCL::Mpz::mod(mod4, disc, BICYCL::Mpz(4ul));
        if (mod4 == 3ul)
            break;
    }
    disc.neg();

    return BICYCL::ClassGroup(disc);
}

BICYCL::QFI random_primeform(BICYCL::ClassGroup &Cl, BICYCL::RandGen &randgen)
{
    while (true)
    {
        BICYCL::Mpz prime = randgen.random_prime(64);
        int kronecker = Cl.discriminant().kronecker(prime);
        if (kronecker == 1)
            return Cl.primeform(prime);
    }
}

void run_experiment(const ExperimentConfig &config, const BICYCL::ECGroup &EC, const BICYCL::ClassGroup &Cl,
                    const BICYCL::QFI &g, const std::vector<BICYCL::QFI> &quad_gen, BICYCL::RandGen &randgen)
{
    BICYCL::Mpz p = EC.order();
    size_t p_bits = p.nbits();

    // Calculate multiplier such that q = p * 2^q_bits_diff has config.q_total_bits bits
    size_t q_bits_diff = (config.q_total_bits > p_bits) ? (config.q_total_bits - p_bits) : 0;

    BICYCL::Mpz q;
    BICYCL::Mpz::mulby2k(q, p, q_bits_diff);

    std::cout << "\n>>> Running Experiment: " << config.name << " <<<\n"
              << "Parameters: n=" << config.n << ", q (" << q.nbits() << " bits) = p * 2^" << q_bits_diff << "\n";

    size_t n = config.n;
    // Single-instance demo (unused by main) runs the optimized variant, which needs no rho.
    BICYCL::eVRFParams params(n, p, q, BICYCL::STAT_SEC_BITS, false);

    // Secret key
    std::vector<BICYCL::Mpz> k(n);
    for (size_t i = 0; i < n; i++)
        k[i] = randgen.random_mpz(q);

    std::vector<size_t> max_bitlen = BICYCL::evrf_exponent_bit_bounds(params, Cl);
    std::cout << "Dynamic max_bitlen: [";
    for (size_t i = 0; i < max_bitlen.size(); ++i)
        std::cout << (i == 0 ? "" : ", ") << max_bitlen[i];
    std::cout << "]\n";

    auto t2 = std::chrono::high_resolution_clock::now();
    BICYCL::eVRF evrf(params, EC, Cl, g, quad_gen, k, max_bitlen);
    auto t3 = std::chrono::high_resolution_clock::now();
    std::cout << "eVRF precomputation: " << std::chrono::duration<double>(t3 - t2).count() << " s" << std::endl;

    int num_iterations = 10; // Reduced for demo speed, adjust as needed
    double total_prove_time = 0.0;

    std::cout << "Running " << num_iterations << " iterations for average timing..." << std::endl;

    for (int iter = 0; iter < num_iterations; ++iter)
    {
        // ---- Hash values H(x) ----
        std::vector<BICYCL::Mpz> hx(n);
        for (size_t i = 0; i < n; i++)
            hx[i] = randgen.random_mpz(q);

        // ---- Compute VRF output ----
        BICYCL::Mpz ip(0ul);
        for (size_t i = 0; i < n; i++)
            BICYCL::Mpz::addmul(ip, hx[i], k[i]);

        BICYCL::Mpz ip_scaled;
        BICYCL::Mpz::mul(ip_scaled, p, ip);

        BICYCL::Mpz d_val, r_val;
        BICYCL::Mpz::fdiv_qr(d_val, r_val, ip_scaled, q);

        BICYCL::Mpz d_mod;
        BICYCL::Mpz::mod(d_mod, d_val, p);

        BICYCL::ECPoint wec(EC);
        EC.scal_mul_gen(wec, BICYCL::BN(d_mod));

        // ---- Prove ----
        auto t4 = std::chrono::high_resolution_clock::now();
        evrf.prove(randgen, hx, EC, wec);
        auto t5 = std::chrono::high_resolution_clock::now();
        total_prove_time += std::chrono::duration<double>(t5 - t4).count();
    }

    std::cout << "eVRF prove (avg): " << total_prove_time / num_iterations << " s\n";

    // ---- Verify (only the last one) ----
    auto t6 = std::chrono::high_resolution_clock::now();
    bool ok = evrf.verify(EC);
    auto t7 = std::chrono::high_resolution_clock::now();
    std::cout << "eVRF verify: " << std::chrono::duration<double>(t7 - t6).count() << " s\n";
    std::cout << "Verification: " << (ok ? "PASSED" : "FAILED") << std::endl;

    if (!ok)
    {
        std::cerr << "Error: Verification failed for experiment " << config.name << std::endl;
        exit(1);
    }
}

void run_batch_experiment(const ExperimentConfig &config, const BICYCL::ECGroup &EC, const BICYCL::ClassGroup &Cl,
                          const BICYCL::QFI &g, const std::vector<BICYCL::QFI> &quad_gen, BICYCL::RandGen &randgen,
                          size_t batch_size = 10, const std::string &setup_file = {}, bool load_setup = false,
                          bool blinded_key = true)
{
    BICYCL::Mpz p = EC.order();
    size_t p_bits = p.nbits();

    size_t q_bits_diff = (config.q_total_bits > p_bits) ? (config.q_total_bits - p_bits) : 0;

    BICYCL::Mpz q;
    BICYCL::Mpz::mulby2k(q, p, q_bits_diff);

    std::cout << "\n>>> Running Batch Experiment: " << config.name << " (batch_size=" << batch_size << ") <<<\n"
              << "Parameters: n=" << config.n << ", q (" << q.nbits() << " bits) = p * 2^" << q_bits_diff << "\n"
              << "Key variant: " << (blinded_key ? "blinded (main)" : "unblinded (optimized)") << "\n";

    size_t n = config.n;
    BICYCL::eVRFParams params(n, p, q, BICYCL::STAT_SEC_BITS, blinded_key);

    // Secret key (same for all instances)
    std::vector<BICYCL::Mpz> k(n);
    for (size_t i = 0; i < n; i++)
        k[i] = randgen.random_mpz(q);

    // Key-blinding exponents (blinded-key variant only)
    std::vector<BICYCL::Mpz> rho;
    if (blinded_key)
    {
        BICYCL::Mpz rho_bound(1ul);
        BICYCL::Mpz::mulby2k(rho_bound, rho_bound, BICYCL::KEY_BLIND_BITS);
        rho.resize(n);
        for (size_t i = 0; i < n; i++)
            rho[i] = randgen.random_mpz(rho_bound);
    }

    std::vector<size_t> max_bitlen = BICYCL::evrf_exponent_bit_bounds(params, Cl);
    std::cout << "Dynamic max_bitlen: [";
    for (size_t i = 0; i < max_bitlen.size(); ++i)
        std::cout << (i == 0 ? "" : ", ") << max_bitlen[i];
    std::cout << "]\n";

    // ---- Setup (shared across all instances) ----
    auto t0 = std::chrono::high_resolution_clock::now();
    BICYCL::BatchEVRF batch(params, EC, Cl, g, quad_gen, k, max_bitlen, batch_size, setup_file, load_setup, rho);
    auto t1 = std::chrono::high_resolution_clock::now();
    std::cout << "BatchEVRF setup (" << (load_setup ? "loaded" : "computed") << "): "
              << std::chrono::duration<double>(t1 - t0).count() << " s" << std::endl;
    if (!load_setup)
        std::cout << "Fixed-base tables: " << batch.table_setup_seconds << " s" << std::endl;

    // ---- Generate different inputs for each instance ----
    std::vector<std::vector<BICYCL::Mpz>> hx_vec(batch_size);
    std::vector<BICYCL::ECPoint> wec_vec;
    wec_vec.reserve(batch_size);

    for (size_t b = 0; b < batch_size; ++b)
    {
        // Different H(x) for each instance
        hx_vec[b].resize(n);
        for (size_t i = 0; i < n; i++)
            hx_vec[b][i] = randgen.random_mpz(q);

        // Compute VRF output for this instance
        BICYCL::Mpz ip(0ul);
        for (size_t i = 0; i < n; i++)
            BICYCL::Mpz::addmul(ip, hx_vec[b][i], k[i]);

        BICYCL::Mpz ip_scaled;
        BICYCL::Mpz::mul(ip_scaled, p, ip);

        BICYCL::Mpz d_val, r_val;
        BICYCL::Mpz::fdiv_qr(d_val, r_val, ip_scaled, q);

        BICYCL::Mpz d_mod;
        BICYCL::Mpz::mod(d_mod, d_val, p);

        wec_vec.emplace_back(EC);
        EC.scal_mul_gen(wec_vec.back(), BICYCL::BN(d_mod));
    }

    // ---- Batch Prove ----
    auto t2 = std::chrono::high_resolution_clock::now();
    batch.prove(randgen, hx_vec, EC, wec_vec);
    auto t3 = std::chrono::high_resolution_clock::now();
    double prove_time = std::chrono::duration<double>(t3 - t2).count();
    std::cout << "BatchEVRF prove (" << batch_size << " instances): " << prove_time << " s"
              << " (avg: " << prove_time / batch_size << " s/instance)\n";

    // ---- Batch Verify ----
    auto t4 = std::chrono::high_resolution_clock::now();
    std::vector<bool> results = batch.verify(randgen, EC);
    auto t5 = std::chrono::high_resolution_clock::now();
    double verify_time = std::chrono::duration<double>(t5 - t4).count();
    std::cout << "BatchEVRF verify (" << batch_size << " instances): " << verify_time << " s"
              << " (avg: " << verify_time / batch_size << " s/instance)\n";

    bool all_ok = true;
    for (size_t i = 0; i < batch_size; ++i)
    {
        if (!results[i])
        {
            std::cerr << "  Instance " << i << ": FAILED" << std::endl;
            all_ok = false;
        }
    }
    std::cout << "Verification: " << (all_ok ? "ALL PASSED" : "SOME FAILED") << std::endl;

    if (!all_ok)
    {
        std::cerr << "Error: Batch verification failed for experiment " << config.name << std::endl;
        exit(1);
    }
}

int main(int argc, char **argv)
{
    std::cout << "=== eVRF Multi-Experiment Demo ===\n";

    std::string setup_file;
    bool load_setup = false;
    bool blinded_key = true;
    for (int i = 1; i < argc; ++i)
    {
        std::string option(argv[i]);
        if ((option == "--save-setup" || option == "--load-setup") && i + 1 < argc)
        {
            setup_file = argv[++i];
            load_setup = option == "--load-setup";
        }
        else if (option == "--unblinded")
        {
            blinded_key = false;
        }
        else if (option == "--help")
        {
            std::cout << "Usage: evrf_demo [--unblinded] [--save-setup FILE | --load-setup FILE]\n";
            return 0;
        }
        else
        {
            throw std::invalid_argument("unknown or incomplete option: " + option);
        }
    }

    // ---- Setup (once) ----
    BICYCL::ClassGroup Cl = sample_group(42);
    // The fixed prime 3 is not guaranteed to split for every sampled
    // discriminant (in particular, not for every experiment bit length).
    // Choose a valid small prime form instead, while keeping this setup
    // deterministic through the seeded generator.
    BICYCL::QFI g;
    BICYCL::Mpz fixed_prime(3ul);
    if (Cl.discriminant().kronecker(fixed_prime) == 1)
    {
        g = Cl.primeform(fixed_prime);
    }
    else
    {
        BICYCL::RandGen generator_randgen;
        generator_randgen.set_seed(BICYCL::Mpz(44L));
        while (true)
        {
            BICYCL::Mpz prime = generator_randgen.random_prime(64);
            if (Cl.discriminant().kronecker(prime) == 1)
            {
                g = Cl.primeform(prime);
                break;
            }
        }
    }

    BICYCL::SecLevel seclevel(128);
    BICYCL::ECGroup EC(seclevel);

    BICYCL::RandGen randgen;
    randgen.set_seed(BICYCL::Mpz(43L));

    // Generators
    std::vector<BICYCL::QFI> quad_gen(5);
    quad_gen[0] = g;
    for (size_t i = 1; i < 5; i++)
        quad_gen[i] = random_primeform(Cl, randgen);

    // Iterating over experiments defined in evrf_params.hpp
    for (const auto &config : experiments)
    {
        // run_experiment(config, EC, Cl, g, quad_gen, randgen);
        run_batch_experiment(config, EC, Cl, g, quad_gen, randgen, 1000, setup_file, load_setup, blinded_key);
    }

    std::cout << "\nAll experiments completed successfully.\n";
    return 0;
}
