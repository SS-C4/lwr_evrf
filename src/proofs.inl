#include "proofs.hpp"

namespace BICYCL
{
    // HashToPrime
    template <typename... Args>
    inline
    Mpz hash_to_prime(Args &...args) {
        OpenSSL::HashAlgo hash (NID_sha3_256);
        OpenSSL::HashAlgo::Digest digest = hash(args...);

        Mpz p(digest);
        p.nextprime();
        return p;
    }

    // Hash
    template <typename... Args>
    inline
    Mpz hash(Args &...args) {
        OpenSSL::HashAlgo hash (NID_sha3_256);
        OpenSSL::HashAlgo::Digest digest = hash(args...);

        return Mpz(digest);
    }

    // ZKbound
    inline
    Mpz zk_bound(const ClassGroup &C) {
        Mpz b = C.class_number_bound();
        Mpz::mulby2k(b, b, 256);
        return b;
    }

    // PoE
    inline
    PoEProof::PoEProof(const ClassGroup &C, const QFI &gen) : C(C), gen(gen) { }

    inline
    void PoEProof::prove(const Mpz &x, const QFI &w) {
        this->x = x;
        this->w = w;

        Mpz l = hash_to_prime(x, w);
        
        Mpz q,r;
        Mpz::fdiv_qr(q, r, x, l);
        C.nupow(Q, gen, q);
    }

    inline
    void PoEProof::prove(const Mpz &x, const QFI &u, const QFI &w) {
        this->x = x;
        this->u = u;
        this->w = w;

        Mpz l = hash_to_prime(x, u, w);
        
        Mpz q,r;
        Mpz::fdiv_qr(q, r, x, l);
        C.nupow(Q, u, q);
    }

    inline
    bool PoEProof::verify() {
        QFI lhs, rhs;
        if (u == QFI()) {
            Mpz l = hash_to_prime(x, w);

            Mpz r;
            Mpz::mod(r, x, l);

            QFI Ql, gr;
            C.nupow(Ql, Q, l);
            C.nupow(gr, gen, r);

            lhs = w;
            C.nucomp(rhs, Ql, gr);
        }

        else {
            Mpz l = hash_to_prime(x, u, w);

            Mpz r;
            Mpz::mod(r, x, l);

            QFI Ql, ur;
            C.nupow(Ql, Q, l);
            C.nupow(ur, u, r);

            lhs = w;
            C.nucomp(rhs, Ql, ur);
        }
        
        return lhs == rhs;
    }

    // ZkPoKRep
    inline
    ZKPoKRePProof::ZKPoKRePProof(const ClassGroup &C, const QFI &gen) : C(C), gen(gen) {
        C.class_number_bound();
     }

    inline
    void ZKPoKRePProof::prove(RandGen &randgen, const Mpz &x, const QFI &w) {
        this->x = x;
        this->w = w;

        this->k = randgen.random_mpz(zk_bound(C));
        C.nupow(A, gen, k);

        Mpz l = hash_to_prime(A, w);
        Mpz c = hash(l);

        Mpz q,r;
        Mpz s = k;
        Mpz::addmul(s, x, c);

        Mpz::fdiv_qr(q, r, s, l);
        C.nupow(Q, gen, q);
        this->r = r;
    }

    inline
    bool ZKPoKRePProof::verify() {
        Mpz l = hash_to_prime(A, w);
        Mpz c = hash(l);

        QFI lhs, rhs;
        C.nupow(lhs, w, c);
        C.nucomp(lhs, lhs, A);

        QFI Ql, gr;
        C.nupow(Ql, Q, l);
        C.nupow(gr, gen, r);
        C.nucomp(rhs, Ql, gr);

        return lhs == rhs;
    }
}