#include "test/test_fixtures.hpp"

// ---- PoE proof ----

TEST_F(ClassGroupFixture, PoEProof)
{
    BICYCL::Mpz x = randgen.random_mpz_2exp(256);

    BICYCL::QFI w;
    Cl.nupow(w, g, x);

    BICYCL::PoEProof poe_proof(Cl, g, 256);
    poe_proof.prove(x, w);

    ASSERT_TRUE(poe_proof.verify()) << "PoE proof verification failed";
}

// ---- PoEVec proof ----

TEST_F(ClassGroupFixture, PoEVecProof)
{
    size_t n = 3;
    std::vector<BICYCL::Mpz> k(n);
    for (size_t i = 0; i < n; i++)
        k[i] = randgen.random_mpz_2exp(256);

    std::vector<BICYCL::Mpz> x(n);
    for (size_t i = 0; i < n; i++)
        x[i] = randgen.random_mpz_2exp(256);

    // Compute w = prod g_i^{x_i} = g^{sum k_i x_i}
    BICYCL::Mpz sum_kx(0ul);
    for (size_t i = 0; i < n; i++)
        BICYCL::Mpz::addmul(sum_kx, k[i], x[i]);

    BICYCL::QFI w;
    Cl.nupow(w, g, sum_kx);

    BICYCL::QFI u; // identity
    BICYCL::PoEVecProof poevec_proof(Cl, g, k, 3072);
    poevec_proof.prove(x, u, w);

    ASSERT_TRUE(poevec_proof.verify()) << "PoEVec proof verification failed";
}

// ---- ZKPoKRep proof ----

TEST_F(ClassGroupFixture, ZKPoKRepProof)
{
    BICYCL::Mpz x = randgen.random_mpz_2exp(256);

    BICYCL::QFI w;
    Cl.nupow(w, g, x);

    BICYCL::ZKPoKRePProof zkpokrep_proof(Cl, g, 1792);
    zkpokrep_proof.prove(randgen, x, w);

    ASSERT_TRUE(zkpokrep_proof.verify()) << "ZKPoKRep proof verification failed";
}

// ---- ZKQuad proof ----

TEST_F(ClassGroupFixture, ZKQuadProof)
{
    size_t n = 2;
    std::vector<BICYCL::QFI> gen(n + 1);
    for (size_t i = 0; i <= n; i++)
        gen[i] = random_primeform();

    std::vector<size_t> max_bitlen(n + 1);
    for (size_t i = 0; i < n; ++i)
        max_bitlen[i] = 2000;
    max_bitlen[n] = 4000;
    BICYCL::ZKQuadProof zkquad_proof(Cl, gen, max_bitlen);

    std::vector<BICYCL::Mpz> x(n);
    for (size_t i = 0; i < n; i++)
        x[i] = randgen.random_mpz_2exp(128);
    x[1] = BICYCL::Mpz(0ul); // satisfy x_0 * x_1 = 0

    BICYCL::QFI w = Cl.one();
    for (size_t i = 0; i < n; i++)
    {
        BICYCL::QFI tmp;
        Cl.nupow(tmp, gen[i], x[i]);
        Cl.nucomp(w, w, tmp);
    }

    std::vector<std::tuple<size_t, size_t, BICYCL::Mpz>> constraints;
    constraints.push_back(std::make_tuple(0, 1, BICYCL::Mpz(1ul)));

    zkquad_proof.prove(randgen, x, w, constraints);

    ASSERT_TRUE(zkquad_proof.verify()) << "ZKQuad proof verification failed";
}

// ---- ZKQuad2 proof ----

TEST_F(ClassGroupFixture, ZKQuad2Proof)
{
    size_t m_val = 2;
    std::vector<size_t> nt = {2, 3};
    size_t N = *std::max_element(nt.begin(), nt.end());

    std::vector<BICYCL::QFI> gen(N + 1);
    for (size_t i = 0; i <= N; i++)
        gen[i] = random_primeform();

    std::vector<size_t> max_bitlen(N + 1);
    for (size_t i = 0; i < N; ++i)
        max_bitlen[i] = 2000;
    max_bitlen[N] = 4000;
    BICYCL::ZKQuad2Proof zkquad2_proof(Cl, gen, max_bitlen, nt);

    std::vector<std::vector<BICYCL::Mpz>> x(m_val);
    for (size_t t = 0; t < m_val; t++)
    {
        x[t].resize(nt[t]);
        for (size_t j = 0; j < nt[t]; j++)
            x[t][j] = randgen.random_mpz_2exp(128);
    }
    x[1][0] = BICYCL::Mpz(0ul); // satisfy constraint

    std::vector<BICYCL::QFI> Xcomm(m_val);
    for (size_t t = 0; t < m_val; t++)
    {
        Xcomm[t] = Cl.one();
        for (size_t j = 0; j < nt[t]; j++)
        {
            BICYCL::QFI tmp;
            Cl.nupow(tmp, gen[j], x[t][j]);
            Cl.nucomp(Xcomm[t], Xcomm[t], tmp);
        }
    }

    std::vector<std::tuple<size_t, size_t, size_t, size_t, BICYCL::Mpz>> constraints;
    constraints.push_back(std::make_tuple(0, 1, 0, 0, BICYCL::Mpz(1ul)));

    zkquad2_proof.prove(randgen, x, Xcomm, constraints);

    ASSERT_TRUE(zkquad2_proof.verify()) << "ZKQuad2 proof verification failed";
}

// ---- PoLink proof ----

TEST_F(ClassGroupFixture, PoLinkProof)
{
    BICYCL::SecLevel seclevel(128);
    BICYCL::ECGroup EC(seclevel);

    BICYCL::Mpz x = randgen.random_mpz_2exp(256);
    BICYCL::Mpz z = randgen.random_mpz_2exp(256);
    BICYCL::QFI g2 = random_primeform();

    BICYCL::QFI g1x, g2z, Xuo;
    Cl.nupow(g1x, g, x);
    Cl.nupow(g2z, g2, z);
    Cl.nucomp(Xuo, g1x, g2z);

    BICYCL::ECPoint wec(EC);
    BICYCL::Mpz x_mod = x;
    BICYCL::Mpz::mod(x_mod, x, EC.order());
    EC.scal_mul_gen(wec, BICYCL::BN(x_mod));

    BICYCL::PoLinkProof polink_proof(Cl, g, g2, EC, {1792, 1792});
    polink_proof.prove(randgen, x, z, Xuo, EC, wec);

    ASSERT_TRUE(polink_proof.verify(EC)) << "PoLink proof verification failed";

    BICYCL::PoLinkProof second_polink_proof(Cl, g, g2, EC, {1792, 1792});
    second_polink_proof.prove(randgen, x, z, Xuo, EC, wec);
    std::vector<BICYCL::PoLinkProof *> polink_batch{&polink_proof, &second_polink_proof};
    ASSERT_TRUE(BICYCL::PoLinkProof::batch_verify(randgen, polink_batch, EC))
        << "Batched two-base PoLink verification failed";

    BICYCL::PoLinkProof mismatched_second_coordinate(Cl, g, g2, EC, {1792, 1792});
    BICYCL::Mpz bad_z = z;
    BICYCL::Mpz::add(bad_z, bad_z, BICYCL::Mpz(1ul));
    mismatched_second_coordinate.prove(randgen, x, bad_z, Xuo, EC, wec);
    ASSERT_FALSE(mismatched_second_coordinate.verify(EC)) << "PoLink accepted an incorrect second coordinate";
}

// ---- SchnorrEC proof ----

TEST_F(ClassGroupFixture, SchnorrECProof)
{
    BICYCL::SecLevel seclevel(128);
    BICYCL::ECGroup EC(seclevel);

    BICYCL::SchnorrECProof schnorrec_proof(EC);

    BICYCL::Mpz x = randgen.random_mpz(EC.order());

    BICYCL::ECPoint wec(EC);
    EC.scal_mul_gen(wec, BICYCL::BN(x));

    schnorrec_proof.prove(randgen, x, EC, wec);

    ASSERT_TRUE(schnorrec_proof.verify(EC)) << "SchnorrEC proof verification failed";
}

// ---- eVRF end-to-end proof ----

TEST_F(ClassGroupFixture, eVRFProof)
{
    // ---- Hardcoded parameters ----
    // n = 7000, p = ord (~256 bits), q ≈ 350 bits (multiple of p)
    constexpr size_t n = 7000;

    BICYCL::SecLevel seclevel(128);
    BICYCL::ECGroup EC(seclevel);
    BICYCL::Mpz ord = EC.order(); // ~256 bits

    BICYCL::Mpz p = ord;

    BICYCL::Mpz q;
    BICYCL::Mpz::mulby2k(q, p, 94); // q = p * 2^94 (approx 256 + 94 = 350 bits)

    BICYCL::eVRFParams params(n, p, q);

    // ---- Generators ----
    // g_1 = gc (main generator), g_2..g_4 for four-square, g_5 = constraint
    std::vector<BICYCL::QFI> quad_gen(5);
    quad_gen[0] = g; // g_1
    for (size_t i = 1; i < 5; i++)
        quad_gen[i] = random_primeform();

    // ---- Secret key k ∈ Z_q^n ----
    std::vector<BICYCL::Mpz> k(n);
    for (size_t i = 0; i < n; i++)
        k[i] = randgen.random_mpz(q);

    // ---- Max bitlen (computed from parameters) ----
    // PoEVec: sum k_i*q_i where q_i ≈ 2^32, k_i < 2^350 → sum ≈ 2^395 → 400
    // But shared with ZKQuad2 gen[0] which needs ~1600
    // ZKQuad2 gen[0..3]: zk_bound ≈ 2^1792, q_tj ≈ 2^1536 → 1600
    // ZKQuad2 gen[4]: k_last products ≈ 2^4287 → 4300
    std::vector<size_t> max_bitlen = {2000, 2000, 2000, 2000, 4400};

    // ---- Construct eVRF ----
    BICYCL::eVRF evrf(params, EC, Cl, g, quad_gen, k, max_bitlen);

    // ---- Hash values H(x) ∈ Z_q^n ----
    std::vector<BICYCL::Mpz> hx(n);
    for (size_t i = 0; i < n; i++)
        hx[i] = randgen.random_mpz(q);
    hx[0] = p; // Exercise the paper's Z_q domain with a value outside Z_p.

    // ---- Compute VRF output: F_k(x) = floor(ord * <H(x), k> / q) mod ord ----
    BICYCL::Mpz ip(0ul);
    for (size_t i = 0; i < n; i++)
        BICYCL::Mpz::addmul(ip, hx[i], k[i]);

    BICYCL::Mpz ip_scaled;
    BICYCL::Mpz::mul(ip_scaled, ord, ip);

    BICYCL::Mpz d_val, r_val;
    BICYCL::Mpz::fdiv_qr(d_val, r_val, ip_scaled, q);

    BICYCL::Mpz d_mod;
    BICYCL::Mpz::mod(d_mod, d_val, ord);

    // Y_ec = g_ec^{d mod ord}
    BICYCL::ECPoint wec(EC);
    EC.scal_mul_gen(wec, BICYCL::BN(d_mod));

    // ---- Prove & Verify ----
    evrf.prove(randgen, hx, EC, wec);

    ASSERT_TRUE(evrf.verify(EC)) << "eVRF proof verification failed";
}
