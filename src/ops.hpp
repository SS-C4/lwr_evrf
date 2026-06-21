#ifndef OPS_HPP
#define OPS_HPP

#include "bicycl.hpp"
#include <cstddef>
#include <cstdint>

namespace BICYCL
{

// Global flag to enable/disable verifier parallelism.
// When true, verify functions use OpenMP parallel regions for independent exponentiations.
// When false, verifier runs single-threaded (legacy behavior).
extern bool VERIFIER_PARALLEL;

void nupow_precomp(const ClassGroup &C, QFI *tab1, QFI *tab2, const QFI &f, size_t exp_bits);

void nupow_fast(const ClassGroup &C, QFI &r, const QFI &f, const Mpz &n, size_t t, uint8_t w, const QFI *tab1,
                const QFI *tab2, bool is_verifier = false);

void msm_precomp(const ClassGroup &C, QFI *tab, const QFI *P, const size_t len, const size_t rbits, const size_t c);

void msm_pipp(const ClassGroup &C, QFI &res, const size_t len, const QFI *P, const Mpz *a, const size_t rbits,
              const size_t c, const QFI *tab);

struct MSMHint {
    std::vector<QFI> cross_terms;
};

void msm_delegation_precomp(const ClassGroup &C, RandGen &randgen, const std::vector<QFI>& G, 
                            std::vector<QFI>& G_hat, Mpz& r_delegation);

void msm_delegation_prove(const ClassGroup &C, const QFI& gen, const std::vector<Mpz>& X, 
                          const std::vector<Mpz>& k_sec, size_t chunk_size, MSMHint& hint,
                          size_t max_bitlen, const QFI* tab1 = nullptr, const QFI* tab2 = nullptr);

void msm_delegation_verify(const ClassGroup &C, const std::vector<QFI>& G_hat, const std::vector<Mpz>& X, 
                           const Mpz& r_delegation, const MSMHint& hint, QFI& M_scaled);

} // namespace BICYCL

#include "ops.inl"

#endif // OPS_HPP
