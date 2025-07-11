#include "ops.hpp"
#include <omp.h>

#define TABLE_W 10

namespace BICYCL
{

    // Two table precomputation for NUPOW
    inline void nupow_precomp(
        ClassGroup &C,
        QFI *tab1,
        QFI *tab2,
        const QFI &f,
        size_t exp_bits)
    {
        size_t tab_size = 1ULL << TABLE_W;

        size_t d, e;
        d = (exp_bits + TABLE_W - 1) / TABLE_W;
        e = (d + 1) / 2;

#pragma omp parallel for
        for (size_t i = 0; i < tab_size; i++)
        {
            Mpz exp(0ul);
            for (size_t j = 0; j < TABLE_W; j++)
            {
                if (i & (1 << j))
                    exp.setbit(j * d);
            }

            C.nupow(tab1[i], f, exp);
            Mpz exp2;
            exp2.setbit(e);
            C.nupow(tab2[i], tab1[i], exp2);
        }
    }

    inline void nupow_omp_2t(
        ClassGroup &C,
        QFI &r,
        const QFI &f,
        const Mpz &n,
        size_t t,
        uint8_t w,
        const QFI *tab1,
        const QFI *tab2)
    {
        if (n.is_zero())
        {
            r = C.one();
        }
        else
        {
            int d, e;
            d = (t + w - 1) / w;
            e = (d + 1) / 2;

            Mpz n_blocks[w], running_n;
            running_n = n;

            for (int i = 0; i < w; i++)
            {
                Mpz::mod2k(n_blocks[i], running_n, d);
                Mpz::divby2k(running_n, running_n, d);
            }

            size_t first_exps[e];
            size_t second_exps[e];
            QFI r_updates;

            for (int i = e - 1; i >= 0; i--)
            {
                first_exps[i] = 0;
                second_exps[i] = 0;

                for (int j = 0; j < w; j++)
                {
                    first_exps[i] += (n_blocks[j].extract_bits(i, 1) << j);
                    second_exps[i] += (n_blocks[j].extract_bits(i + e, 1) << j);
                }
            }

            for (int i = e - 1; i >= 0; i--)
            {
#pragma omp parallel sections num_threads(2)
                {
#pragma omp section
                    {
                        C.nucomp(r_updates, tab1[first_exps[i]], tab2[second_exps[i]]);
                    }
#pragma omp section
                    {
                        C.nudupl(r, r);
                    }
                }
                C.nucomp(r, r, r_updates);
            }
        }
    }

} // namespace BICYCL
