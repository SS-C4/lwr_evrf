#include "test/test_fixtures.hpp"

// ---- nupow with precomputation ----

TEST_F(ClassGroupFixture, NuPowPrecomp)
{
    size_t bitlen = 2000;
    size_t ntests = 5;

    // Precomputation
    size_t tab_size = 1ULL << BICYCL::TABLE_W;
    BICYCL::QFI *tab1 = new BICYCL::QFI[tab_size];
    BICYCL::QFI *tab2 = new BICYCL::QFI[tab_size];
    BICYCL::nupow_precomp(Cl, tab1, tab2, g, bitlen);

    for (size_t i = 0; i < ntests; i++)
    {
        BICYCL::QFI r, r_check;
        BICYCL::Mpz exp = randgen.random_mpz_2exp(bitlen);
        BICYCL::nupow_omp_2t(Cl, r, g, exp, bitlen, BICYCL::TABLE_W, tab1, tab2);
        Cl.nupow(r_check, g, exp);
        EXPECT_EQ(r, r_check) << "nupow_precomp mismatch on test " << i;
    }

    delete[] tab1;
    delete[] tab2;
}

// ---- MSM ----

TEST_F(ClassGroupFixture, MsmBicycl)
{
    size_t npoints = 8;
    size_t bitlen = 128;
    size_t ntests = 5;

    // Generate random base points
    std::vector<BICYCL::QFI> P(npoints);
    for (size_t i = 0; i < npoints; i++)
    {
        P[i] = random_primeform();
    }

    for (size_t t = 0; t < ntests; t++)
    {
        // Random scalars
        std::vector<BICYCL::Mpz> a(npoints);
        for (size_t i = 0; i < npoints; i++)
            a[i] = randgen.random_mpz_2exp(bitlen);

        // Precomputation
        size_t c = 12;
        size_t q = (1UL << c);
        size_t h = (size_t)ceil(bitlen / log2(q));

        std::vector<BICYCL::QFI> tab(npoints * h);
        BICYCL::msm_precomp(Cl, tab.data(), P.data(), npoints, bitlen, c);

        BICYCL::QFI msm_res, msm_res_check;
        BICYCL::msm_pipp(Cl, msm_res, npoints, P.data(), a.data(), bitlen, c, tab.data());

        // Naive MSM for checking
        Cl.nupow(msm_res_check, P, a, 7);

        EXPECT_EQ(msm_res, msm_res_check) << "MSM mismatch on test " << t;
    }
}
