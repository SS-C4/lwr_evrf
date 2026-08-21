#include "bench_fixtures.hpp"

// ---- PoE proof ----

static void BM_PoEProve(benchmark::State &state)
{
    auto &Cl = get_group();
    auto &g = get_gen();
    auto &randgen = get_randgen();

    BICYCL::Mpz x = randgen.random_mpz_2exp(400);
    BICYCL::QFI w;
    Cl.nupow(w, g, x);

    BICYCL::PoEProof poe_proof(Cl, g, 400);

    for (auto _ : state)
    {
        poe_proof.prove(x, w);
    }
}
BENCHMARK(BM_PoEProve);

// ---- PoEVec proof ----

static void BM_PoEVecProve(benchmark::State &state)
{
    auto &Cl = get_group();
    auto &g = get_gen();
    auto &randgen = get_randgen();

    size_t n = state.range(0);

    std::vector<BICYCL::Mpz> k(n);
    for (size_t i = 0; i < n; i++)
        k[i] = randgen.random_mpz_2exp(256);

    std::vector<BICYCL::Mpz> x(n);
    BICYCL::Mpz sum_kx(0ul);
    for (size_t i = 0; i < n; i++)
    {
        x[i] = randgen.random_mpz_2exp(400);
        BICYCL::Mpz::addmul(sum_kx, k[i], x[i]);
    }

    BICYCL::QFI w;
    Cl.nupow(w, g, sum_kx);
    BICYCL::QFI u; // identity

    BICYCL::PoEVecProof poevec_proof(Cl, g, k, 3072);

    for (auto _ : state)
    {
        poevec_proof.prove(x, u, w, sum_kx);
    }
}
BENCHMARK(BM_PoEVecProve)->Arg(3);

// ---- ZKPoKRep proof ----

static void BM_ZKPoKRepProve(benchmark::State &state)
{
    auto &Cl = get_group();
    auto &g = get_gen();
    auto &randgen = get_randgen();

    BICYCL::Mpz x = randgen.random_mpz_2exp(400);
    BICYCL::QFI w;
    Cl.nupow(w, g, x);

    BICYCL::ZKPoKRePProof zkpokrep_proof(Cl, g, 4000);

    for (auto _ : state)
    {
        zkpokrep_proof.prove(randgen, x, w);
    }
}
BENCHMARK(BM_ZKPoKRepProve);

// ---- ZKQuad proof ----

static void BM_ZKQuadProve(benchmark::State &state)
{
    auto &Cl = get_group();
    auto &randgen = get_randgen();

    size_t n = state.range(0);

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
        x[i] = randgen.random_mpz_2exp(400);
    x[1] = BICYCL::Mpz(0ul);

    BICYCL::QFI w = Cl.one();
    for (size_t i = 0; i < n; i++)
    {
        BICYCL::QFI tmp;
        Cl.nupow(tmp, gen[i], x[i]);
        Cl.nucomp(w, w, tmp);
    }

    std::vector<std::tuple<size_t, size_t, BICYCL::Mpz>> constraints;
    constraints.push_back(std::make_tuple(0, 1, BICYCL::Mpz(1ul)));

    for (auto _ : state)
    {
        zkquad_proof.prove(randgen, x, w, constraints);
    }
}
BENCHMARK(BM_ZKQuadProve)->Arg(5);

// ---- ZKQuad2 proof ----

static void BM_ZKQuad2Prove(benchmark::State &state)
{
    auto &Cl = get_group();
    auto &randgen = get_randgen();

    // The eVRF's blinded quotient statement has arities (1, 4, 2, 1).
    std::vector<size_t> nt = {1, 4, 2, 1};
    size_t m_val = nt.size();
    size_t N = 4;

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
            x[t][j] = randgen.random_mpz_2exp(400);
    }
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

    // No coefficients mention the blinded quotient's second coordinate. The
    // actual sparse LWR form changes only scalar arithmetic, not group costs.
    std::vector<std::tuple<size_t, size_t, size_t, size_t, BICYCL::Mpz>> constraints;

    state.counters["guo_msm_4"] = 2;
    state.counters["guo_msm_2"] = 2;
    state.counters["guo_sm"] = 7;

    for (auto _ : state)
    {
        zkquad2_proof.prove(randgen, x, Xcomm, constraints);
    }
}
BENCHMARK(BM_ZKQuad2Prove);

// ---- PoLink proof ----

static void BM_PoLinkProve(benchmark::State &state)
{
    auto &Cl = get_group();
    auto &g = get_gen();
    auto &randgen = get_randgen();

    BICYCL::SecLevel seclevel(128);
    BICYCL::ECGroup EC(seclevel);

    BICYCL::Mpz x = randgen.random_mpz_2exp(400);
    BICYCL::Mpz z = randgen.random_mpz_2exp(400);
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

    state.counters["guo_msm_2"] = 2;
    state.counters["ec_sm"] = 1;

    for (auto _ : state)
    {
        polink_proof.prove(randgen, x, z, Xuo, EC, wec);
    }
}
BENCHMARK(BM_PoLinkProve);

// ---- SchnorrEC proof ----

static void BM_SchnorrECProve(benchmark::State &state)
{
    auto &randgen = get_randgen();

    BICYCL::SecLevel seclevel(128);
    BICYCL::ECGroup EC(seclevel);

    BICYCL::Mpz x = randgen.random_mpz(EC.order());
    BICYCL::ECPoint wec(EC);
    EC.scal_mul_gen(wec, BICYCL::BN(x));

    BICYCL::SchnorrECProof schnorrec_proof(EC);

    for (auto _ : state)
    {
        schnorrec_proof.prove(randgen, x, EC, wec);
    }
}
BENCHMARK(BM_SchnorrECProve);
