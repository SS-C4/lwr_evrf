#ifndef BENCH_FIXTURES_HPP
#define BENCH_FIXTURES_HPP

#include <benchmark/benchmark.h>
#include "src/ops.hpp"
#include "src/proofs.hpp"
#include "src/evrf.hpp"
#include "bicycl.hpp"

static BICYCL::ClassGroup make_group(long seed)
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

static BICYCL::ClassGroup &get_group()
{
    static BICYCL::ClassGroup Cl = make_group(42);
    return Cl;
}

static BICYCL::QFI &get_gen()
{
    static BICYCL::QFI g = get_group().primeform(BICYCL::Mpz(3ul));
    return g;
}

static BICYCL::RandGen &get_randgen()
{
    static BICYCL::RandGen rg = []()
    {
        BICYCL::RandGen r;
        r.set_seed(BICYCL::Mpz(43L));
        return r;
    }();
    return rg;
}

static BICYCL::QFI random_primeform()
{
    auto &Cl = get_group();
    auto &randgen = get_randgen();
    while (true)
    {
        BICYCL::Mpz prime = randgen.random_prime(64);
        int kronecker = Cl.discriminant().kronecker(prime);
        if (kronecker == 1)
            return Cl.primeform(prime);
    }
}

#endif // BENCH_FIXTURES_HPP
