#include "bench_fixtures.hpp"

// ---- nudupl ----

static void BM_NuDupl(benchmark::State &state)
{
    auto &Cl = get_group();
    BICYCL::QFI f = get_gen();
    BICYCL::QFI r;

    for (auto _ : state)
    {
        Cl.nudupl(r, f);
        f = r;
    }
}
BENCHMARK(BM_NuDupl);

// ---- nupow (BICYCL native) ----

static void BM_NuPow(benchmark::State &state)
{
    auto &Cl = get_group();
    BICYCL::QFI f = get_gen();

    auto &randgen = get_randgen();
    size_t bitlen = state.range(0);
    BICYCL::Mpz exp = randgen.random_mpz_2exp(bitlen);
    BICYCL::QFI r;

    for (auto _ : state)
    {
        Cl.nupow(r, f, exp);
        f = r;
    }
}
BENCHMARK(BM_NuPow)->Arg(256);

// ---- nupow with precomputation ----

static void BM_NuPowPrecomp(benchmark::State &state)
{
    auto &Cl = get_group();
    BICYCL::QFI f = get_gen();

    auto &randgen = get_randgen();
    size_t bitlen = state.range(0);
    BICYCL::Mpz exp = randgen.random_mpz_2exp(bitlen);

    size_t tab_size = 1ULL << BICYCL::TABLE_W;
    BICYCL::QFI *tab1 = new BICYCL::QFI[tab_size];
    BICYCL::QFI *tab2 = new BICYCL::QFI[tab_size];
    BICYCL::nupow_precomp(Cl, tab1, tab2, f, bitlen);
    BICYCL::QFI r;

    for (auto _ : state)
    {
        BICYCL::nupow_omp_2t(Cl, r, f, exp, bitlen, BICYCL::TABLE_W, tab1, tab2);
        f = r;
    }

    delete[] tab1;
    delete[] tab2;
}
BENCHMARK(BM_NuPowPrecomp)->Arg(400);

// ---- MSM (BICYCL native) ----

static void BM_MsmBicycl(benchmark::State &state)
{
    auto &Cl = get_group();
    auto &randgen = get_randgen();
    size_t npoints = state.range(0);
    size_t bitlen = state.range(1);

    std::vector<BICYCL::QFI> P(npoints);
    for (size_t i = 0; i < npoints; i++)
        P[i] = random_primeform();

    std::vector<BICYCL::Mpz> a(npoints);
    for (size_t i = 0; i < npoints; i++)
        a[i] = randgen.random_mpz_2exp(bitlen);

    BICYCL::QFI msm_res;

    for (auto _ : state)
    {
        Cl.nupow(msm_res, P, a, 7);
    }
}
BENCHMARK(BM_MsmBicycl)->Args({1000, 256});

// ---- MSM Pippenger with precomputation ----

static void BM_MsmPippPrecomp(benchmark::State &state)
{
    auto &Cl = get_group();
    auto &randgen = get_randgen();
    size_t npoints = state.range(0);
    size_t bitlen = state.range(1);

    std::vector<BICYCL::QFI> P(npoints);
    for (size_t i = 0; i < npoints; i++)
        P[i] = random_primeform();

    std::vector<BICYCL::Mpz> a(npoints);
    for (size_t i = 0; i < npoints; i++)
        a[i] = randgen.random_mpz_2exp(bitlen);

    size_t c = 12;
    size_t q = (1UL << c);
    size_t h = (size_t)ceil(bitlen / log2(q));

    std::vector<BICYCL::QFI> tab(npoints * h);
    BICYCL::msm_precomp(Cl, tab.data(), P.data(), npoints, bitlen, c);

    BICYCL::QFI msm_res;

    for (auto _ : state)
    {
        BICYCL::msm_pipp(Cl, msm_res, npoints, P.data(), a.data(), bitlen, c, tab.data());
    }
}
BENCHMARK(BM_MsmPippPrecomp)->Args({7000, 350});
