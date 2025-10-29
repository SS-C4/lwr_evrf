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

    //
    // ZKQuad
    class ZKQuadProof
    {
    protected:
        ClassGroup C;
        QFI* gen;

        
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
        OpenSSL::ECPoint wec, Aec;

    public:
        PoLinkProof(const ClassGroup &C, const QFI &gc, const OpenSSL::ECGroup &EC);
        void prove(RandGen &randgen, const Mpz &x, const QFI &wc, const OpenSSL::ECGroup &EC, const OpenSSL::ECPoint &wec);
        bool verify(const OpenSSL::ECGroup &EC);
    };
}

#include "proofs.inl"

#endif // PROOFS_HPP