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

    // PoLink
    inline
    PoLinkProof::PoLinkProof(const ClassGroup &C, const QFI &g, const OpenSSL::ECGroup &EC) 
        : C(C), gc(g), wec(EC), Aec(EC)
    {
        C.class_number_bound();
    }

    inline
    void PoLinkProof::prove(RandGen &randgen, const Mpz &x, const QFI &wc, const OpenSSL::ECGroup &EC, const OpenSSL::ECPoint &wec) {
        this->x = x;
        this->wc = wc;
        this->wec = wec;

        this->k = randgen.random_mpz(zk_bound(C));
        C.nupow(Ac, gc, k);
        EC.scal_mul_gen(Aec, OpenSSL::BN(k));

        OpenSSL::ECPointGroupCRefPair wec_for_hash(wec, EC);
        OpenSSL::ECPointGroupCRefPair Aec_for_hash(Aec, EC);
        Mpz l = hash_to_prime(Ac, Aec_for_hash, wc, wec_for_hash);
        Mpz::mul(l, l, EC.order());
        Mpz c = hash(l);

        Mpz q,r;
        Mpz s = k;
        Mpz::addmul(s, x, c);

        Mpz::fdiv_qr(q, r, s, l);
        C.nupow(Qc, gc, q);
        this->r = r;
    }

    inline
    bool PoLinkProof::verify(const OpenSSL::ECGroup &EC) {
        OpenSSL::ECPointGroupCRefPair wec_for_hash(wec, EC);
        OpenSSL::ECPointGroupCRefPair Aec_for_hash(Aec, EC);
        Mpz l = hash_to_prime(Ac, Aec_for_hash, wc, wec_for_hash);
        Mpz::mul(l, l, EC.order());
        Mpz c = hash(l);

        // CL check
        QFI lhs, rhs;
        C.nupow(lhs, wc, c);
        C.nucomp(lhs, lhs, Ac);

        QFI Qql, gr;
        C.nupow(Qql, Qc, l);
        C.nupow(gr, gc, r);
        C.nucomp(rhs, Qql, gr);

        // EC check
        OpenSSL::ECPoint lhs_ec(EC), rhs_ec(EC);
        Mpz rmodq = r;
        Mpz::mod(rmodq, r, EC.order());
        EC.scal_mul_gen(lhs_ec, OpenSSL::BN(rmodq));
        EC.scal_mul(rhs_ec, OpenSSL::BN(c), wec);
        EC.ec_add(rhs_ec, rhs_ec, Aec);

        return lhs == rhs && EC.ec_point_eq(lhs_ec, rhs_ec);
    }
}