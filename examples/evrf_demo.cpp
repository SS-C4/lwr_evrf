// eVRF end-to-end demonstration with timing
// Runs the full eVRF protocol and reports timing for each phase.

#include <iostream>
#include <chrono>
#include <cmath>
#include "src/ops.hpp"
#include "src/proofs.hpp"
#include "src/evrf.hpp"
#include "bicycl.hpp"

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

void run_experiment(const ExperimentConfig& config,
                    const BICYCL::ECGroup& EC,
                    const BICYCL::ClassGroup& Cl,
                    const BICYCL::QFI& g,
                    const std::vector<BICYCL::QFI>& quad_gen,
                    BICYCL::RandGen& randgen)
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
    BICYCL::eVRFParams params(n, p, q);

    // Secret key
    std::vector<BICYCL::Mpz> k(n);
    for (size_t i = 0; i < n; i++)
        k[i] = randgen.random_mpz(q);

    // Dynamic bitlengths for nupow precomputation and ZK proofs
    size_t q_bits = q.nbits();
    size_t n_bits = (n > 0) ? (size_t)std::ceil(std::log2((double)n)) : 0;
    size_t zk_bound_bits = Cl.class_number_bound().nbits() + 256;

    // base_bits covers secrets like ip_scaled (ord * n * p) and responses (k + c*x)
    size_t base_bits = p_bits + n_bits + p_bits + q_bits; 
    size_t safe_base = std::max(zk_bound_bits + 256, base_bits + 512);

    // last_bits covers quadratic terms like q^2 * k_i * k_j in masking
    // k_i and k_j are up to zk_bound_bits, so k_i * k_j is 2 * zk_bound_bits.
    size_t safe_last = std::max((size_t)4400, 2 * q_bits + 2 * zk_bound_bits + 512);

    std::vector<size_t> max_bitlen = {safe_base, safe_base, safe_base, safe_base, safe_last};

    std::cout << "Dynamic max_bitlen: [" << safe_base << ", ..., " << safe_last << "]\n";

    auto t2 = std::chrono::high_resolution_clock::now();
    BICYCL::eVRF evrf(params, EC, Cl, g, quad_gen, k, max_bitlen);
    auto t3 = std::chrono::high_resolution_clock::now();
    std::cout << "eVRF precomputation: "
              << std::chrono::duration<double>(t3 - t2).count() << " s" << std::endl;

    int num_iterations = 10; // Reduced for demo speed, adjust as needed
    double total_prove_time = 0.0;

    std::cout << "Running " << num_iterations << " iterations for average timing..." << std::endl;

    for (int iter = 0; iter < num_iterations; ++iter) {
        // ---- Hash values H(x) ----
        std::vector<BICYCL::Mpz> hx(n);
        for (size_t i = 0; i < n; i++)
            hx[i] = randgen.random_mpz(p);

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

    if (!ok) {
        std::cerr << "Error: Verification failed for experiment " << config.name << std::endl;
        exit(1);
    }
}

int main()
{
    std::cout << "=== eVRF Multi-Experiment Demo ===\n";

    // ---- Setup (once) ----
    BICYCL::ClassGroup Cl = sample_group(42);
    BICYCL::QFI g = Cl.primeform(BICYCL::Mpz(3ul));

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
    for (const auto& config : experiments) {
        run_experiment(config, EC, Cl, g, quad_gen, randgen);
    }

    std::cout << "\nAll experiments completed successfully.\n";
    return 0;
}
