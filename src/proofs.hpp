#ifndef PROOFS_HPP
#define PROOFS_HPP

#include "bicycl.hpp"

namespace BICYCL
{
    // w = u^x and x is public
    // If u is not set, w = g^x
    // PoE
    class PoEProof
    {
    protected:
        ClassGroup C;
        QFI gen;

        Mpz x;
        QFI u, w, Q;

        QFI *tab1, *tab2; // for nupow with precomputation
        size_t max_bitlen; // for nupow with precomputation

    public:
        PoEProof(const ClassGroup &C, const QFI &gen, const size_t max_bitlen);
        void prove(const Mpz &x, const QFI &w);
        void prove(const Mpz &x, const QFI &u, const QFI &w);
        bool verify();
    };

    // w = g^x and proof is ZK
    // ZKPoKRep
    class ZKPoKRePProof
    {
    protected:
        ClassGroup C;
        QFI gen;
        Mpz x, k, r;
        QFI w, A, Q;

        QFI *tab1, *tab2; // for nupow with precomputation
        size_t max_bitlen; // for nupow with precomputation

    public:
        ZKPoKRePProof(const ClassGroup &C, const QFI &gen, const size_t max_bitlen);
        void prove(RandGen &randgen, const Mpz &x, const QFI &w);
        bool verify();
    };

    // w = g1^x1 * g2^x2 * ... and sum_{i,j} a_i x_i x_j = 0 and proof is ZK
    // ZKQuad
    class ZKQuadProof
    {
    protected:
        ClassGroup C;
        std::vector<QFI> gen;
        std::vector<Mpz> x, k, r;
        std::vector<std::tuple<size_t, size_t, Mpz>> a;
        QFI w, A, Y, B, Q, Qy;

        std::vector<QFI*> tab1, tab2; // for nupow with precomputation
        std::vector<size_t> max_bitlen; // for nupow with precomputation

    public:
        ZKQuadProof(const ClassGroup &C, const std::vector<QFI> &gen, const std::vector<size_t> &max_bitlen);
        void prove(RandGen &randgen, const std::vector<Mpz> &x, const QFI &w, const std::vector<std::tuple<size_t, size_t, Mpz>> &a);
        bool verify();
    };

    // wc = gc^x and wec = gec^(x mod ord) for CL and EC and proof is ZK
    // PoLink
    class PoLinkProof
    {
    protected:
        ClassGroup C;
        QFI gc;

        Mpz x, k, r;
        QFI wc, Ac, Qc;
        ECPoint wec, Aec;

        QFI *tab1, *tab2; // for nupow with precomputation
        size_t max_bitlen; // for nupow with precomputation

    public:
        PoLinkProof(const ClassGroup &C, const QFI &gc, const ECGroup &EC, const size_t max_bitlen);
        void prove(RandGen &randgen, const Mpz &x, const QFI &wc, const ECGroup &EC, const ECPoint &wec);
        bool verify(const ECGroup &EC);
    };

    // wec = gec^x for EC and proof is ZK
    // SchnorrEC
    class SchnorrECProof
    {
    protected:
        Mpz x, k, r;
        ECPoint wec, Aec;

    public:
        SchnorrECProof(const ECGroup &EC);
        void prove(RandGen &randgen, const Mpz &x, const ECGroup &EC, const ECPoint &wec);
        bool verify(const ECGroup &EC);
    };
}

#include "proofs.inl"

#endif // PROOFS_HPP