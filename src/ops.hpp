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

} // namespace BICYCL

#include "ops.inl"

#endif // OPS_HPP
