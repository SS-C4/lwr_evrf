// eVRF end-to-end demonstration with timing
// Runs the full eVRF protocol and reports timing for each phase.

#include <iostream>
#include <chrono>
#include "src/ops.hpp"
#include "src/proofs.hpp"
#include "src/evrf.hpp"
#include "bicycl.hpp"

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

int main()
{
    std::cout << "=== eVRF Demo ===\n\n";

    // ---- Parameters ----
    // n = 7000, p = ord (~256 bits), q ≈ 350 bits (multiple of p)
    constexpr size_t n = 7000;

    // ---- Setup ----
    auto t0 = std::chrono::high_resolution_clock::now();

    BICYCL::ClassGroup Cl = sample_group(42);
    BICYCL::QFI g = Cl.primeform(BICYCL::Mpz(3ul));

    BICYCL::SecLevel seclevel(128);
    BICYCL::ECGroup EC(seclevel);
    BICYCL::Mpz ord = EC.order(); // ~256 bits

    BICYCL::Mpz p = ord;

    BICYCL::Mpz q;
    BICYCL::Mpz::mulby2k(q, p, 94); // q = p * 2^94 (approx 256 + 94 = 350 bits)

    BICYCL::RandGen randgen;
    randgen.set_seed(BICYCL::Mpz(43L));

    BICYCL::eVRFParams params(n, p, q);

    std::cout << "EC order bits: " << ord.nbits() << std::endl;

    // Generators
    std::vector<BICYCL::QFI> quad_gen(5);
    quad_gen[0] = g;
    for (size_t i = 1; i < 5; i++)
        quad_gen[i] = random_primeform(Cl, randgen);

    // Secret key
    std::vector<BICYCL::Mpz> k(n);
    for (size_t i = 0; i < n; i++)
        k[i] = randgen.random_mpz(q);

    // Max bitlen
    std::vector<size_t> max_bitlen = {2000, 2000, 2000, 2000, 4400};

    auto t1 = std::chrono::high_resolution_clock::now();
    std::cout << "Key generation: "
              << std::chrono::duration<double>(t1 - t0).count() << " s" << std::endl;

    // ---- eVRF construction (precomputation) ----
    auto t2 = std::chrono::high_resolution_clock::now();
    BICYCL::eVRF evrf(params, EC, Cl, g, quad_gen, k, max_bitlen);
    auto t3 = std::chrono::high_resolution_clock::now();
    std::cout << "eVRF precomputation: "
              << std::chrono::duration<double>(t3 - t2).count() << " s" << std::endl;

    int num_iterations = 100;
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
        BICYCL::Mpz::mul(ip_scaled, ord, ip);

        BICYCL::Mpz d_val, r_val;
        BICYCL::Mpz::fdiv_qr(d_val, r_val, ip_scaled, q);

        BICYCL::Mpz d_mod;
        BICYCL::Mpz::mod(d_mod, d_val, ord);

        BICYCL::ECPoint wec(EC);
        EC.scal_mul_gen(wec, BICYCL::BN(d_mod));

        if (iter == 0) {
            std::cout << "VRF output d bits: " << d_val.nbits() << std::endl;
        }

        // ---- Prove ----
        auto t4 = std::chrono::high_resolution_clock::now();
        evrf.prove(randgen, hx, EC, wec);
        auto t5 = std::chrono::high_resolution_clock::now();
        total_prove_time += std::chrono::duration<double>(t5 - t4).count();
    }

    std::cout << "\n--- Average over " << num_iterations << " iterations ---\n";
    std::cout << "eVRF prove (avg): " << total_prove_time / num_iterations << " s (" << total_prove_time << " s total)\n";
    
    // ---- Verify (only the last one) ----
    std::cout << "Verifying the final proof for correctness..." << std::endl;
    auto t6 = std::chrono::high_resolution_clock::now();
    bool ok = evrf.verify(EC);
    auto t7 = std::chrono::high_resolution_clock::now();
    std::cout << "eVRF verify (single run): " << std::chrono::duration<double>(t7 - t6).count() << " s\n";
    std::cout << "Verification: " << (ok ? "PASSED" : "FAILED") << std::endl;

    return ok ? 0 : 1;
}
