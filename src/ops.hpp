#ifndef OPS_HPP
#define OPS_HPP

#include "bicycl.hpp"
#include <cstddef>
#include <cstdint>

namespace BICYCL
{

    void nupow_precomp(
        ClassGroup &C,
        QFI *tab1,
        QFI *tab2,
        const QFI &f,
        size_t exp_bits);

    void nupow_omp_2t(
        ClassGroup &C,
        QFI &r,
        const QFI &f,
        const Mpz &n,
        size_t t,
        uint8_t w,
        const QFI *tab1,
        const QFI *tab2);

    void msm_precomp(
        ClassGroup &C,
        QFI *tab,
        const QFI *P,
        const size_t len,
        const size_t rbits,
        const size_t c);

    void msm_pipp(
        ClassGroup &C,
        QFI &res,
        const size_t len,
        const QFI *P,
        const Mpz *a,
        const size_t rbits,
        const size_t c,
        const QFI *tab);

} // namespace BICYCL

#include "ops.inl"

#endif // OPS_HPP
