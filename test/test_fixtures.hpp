#ifndef TEST_FIXTURES_HPP
#define TEST_FIXTURES_HPP

#include <gtest/gtest.h>
#include "src/ops.hpp"
#include "src/proofs.hpp"
#include "src/evrf.hpp"
#include "bicycl.hpp"

// Shared class group setup — expensive (~2s), reused across all tests in a suite
class ClassGroupFixture : public ::testing::Test
{
  protected:
    static BICYCL::ClassGroup Cl;
    static BICYCL::QFI g;
    static BICYCL::RandGen randgen;
    static bool initialized;

    static void SetUpTestSuite()
    {
        if (initialized)
            return;

        long seed = 42;
        BICYCL::QFI r, f;
        BICYCL::RandGen rg;
        rg.set_seed(BICYCL::Mpz(seed));

        size_t disc_bitlength = 3072u;
        BICYCL::Mpz disc;

        while (true)
        {
            disc = rg.random_prime(disc_bitlength);
            BICYCL::Mpz mod4;
            BICYCL::Mpz::mod(mod4, disc, BICYCL::Mpz(4ul));
            if (mod4 == 3ul)
                break;
        }
        disc.neg();

        Cl = BICYCL::ClassGroup(disc);
        g = Cl.primeform(BICYCL::Mpz(3ul));
        randgen.set_seed(BICYCL::Mpz(seed + 1));
        initialized = true;
    }

    // Helper: sample a random primeform with kronecker(disc, p) = 1
    BICYCL::QFI random_primeform()
    {
        while (true)
        {
            BICYCL::Mpz prime = randgen.random_prime(64);
            int kronecker = Cl.discriminant().kronecker(prime);
            if (kronecker == 1)
                return Cl.primeform(prime);
        }
    }
};

// Static member definitions
inline BICYCL::ClassGroup ClassGroupFixture::Cl = BICYCL::ClassGroup(BICYCL::Mpz(-3L));
inline BICYCL::QFI ClassGroupFixture::g;
inline BICYCL::RandGen ClassGroupFixture::randgen;
inline bool ClassGroupFixture::initialized = false;

#endif // TEST_FIXTURES_HPP
