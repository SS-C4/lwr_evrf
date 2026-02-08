namespace BICYCL
{
    eVRF::eVRF(const eVRFParams &params, const ECGroup &EC, const ClassGroup &C, const QFI &gc, size_t max_bitlen)
        : params(params), C(C), gc(gc), wec(EC), 
        poe_proof(C, gc, max_bitlen), 
        quad_proof(C, std::vector<QFI>{gc}, std::vector<size_t>{max_bitlen}), 
        link_proof(C, gc, EC, max_bitlen)
    {
        // Not the most efficient -- repeats precomputation for proof classes
    }

    void eVRF::prove(RandGen &randgen,
                     const std::vector<Mpz> &x, const std::vector<QFI> &gk, const ECPoint &wec, const ECGroup &EC,
                     const std::vector<Mpz> &k)
    {
        this->x = x;
        this->gk = gk;
        this->wec = wec;
        this->k = k;

        
    }

    bool eVRF::verify(const std::vector<QFI> &x, const std::vector<QFI> &gk, const ECPoint &wec, const ECGroup &EC)
    {
        // Verify method implementation (if any)
        return true; // Placeholder return
    }
}
