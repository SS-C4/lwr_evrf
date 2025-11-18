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

    public:
        PoEProof(const ClassGroup &C, const QFI &gen);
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

    public:
        ZKPoKRePProof(const ClassGroup &C, const QFI &gen);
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
        std::vector<std::pair<size_t, size_t>> a;
        QFI w, A, Y, B, Q, Qy;

    public:
        ZKQuadProof(const ClassGroup &C, const std::vector<QFI> &gen);
        void prove(RandGen &randgen, const std::vector<Mpz> &x, const QFI &w, const std::vector<std::pair<size_t, size_t>> &a);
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

    public:
        PoLinkProof(const ClassGroup &C, const QFI &gc, const ECGroup &EC);
        void prove(RandGen &randgen, const Mpz &x, const QFI &wc, const ECGroup &EC, const ECPoint &wec);
        bool verify(const ECGroup &EC);
    };

    // wec = gec^x for EC and proof is ZK
    // SchnorrEC
    class SchnorrECProof
    {
    protected:
        ECGroup EC;

        Mpz x, k, r;
        ECPoint wec, Aec;

    public:
        void prove(RandGen &randgen, const Mpz &x, const ECGroup &EC, const ECPoint &wec);
        bool verify(const ECGroup &EC);
    };
}

#include "proofs.inl"

#endif // PROOFS_HPP