#ifndef EVRF_HPP
#define EVRF_HPP

#include "bicycl.hpp"

namespace BICYCL
{
    // Parameter class for eVRF configuration
    struct eVRFParams
    {
        const size_t n;  // Vector dimension / parameter n
        const size_t p;  // Parameter p
        const size_t q;  // Parameter q
        
        eVRFParams(size_t n = 0, size_t p = 0, size_t q = 0)
            : n(n), p(p), q(q) {}
    };

    // wec = gec^{F_k(x)} and proof is ZK
    // F_k(x) = floor(ord * <H(x), k> / q) mod ord
    // where H(x) is hash to vector, k is secret key vector
    class eVRF
    {
    protected:
        eVRFParams params;
        ClassGroup C;
        QFI gc;

        ECPoint wec;
        std::vector<QFI> gk;
        std::vector<Mpz> x, k;

        PoEProof poe_proof;
        ZKQuadProof quad_proof;
        PoLinkProof link_proof;

    public:
        eVRF(const eVRFParams &params, const ECGroup &EC, const ClassGroup &C, const QFI &gc, size_t max_bitlen);
        void prove(RandGen &randgen,
                   const std::vector<Mpz> &x, const std::vector<QFI> &gk, const ECPoint &wec, const ECGroup &EC,
                   const std::vector<Mpz> &k);
        bool verify(const std::vector<QFI> &x, const std::vector<QFI> &gk, const ECPoint &wec, const ECGroup &EC);
    };
}

#include "evrf.inl"

#endif // EVRF_HPP
