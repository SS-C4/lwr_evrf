#include "ops.hpp"
#include <omp.h>

namespace BICYCL
{
    size_t TABLE_W = 10;

    // Two table precomputation for NUPOW
    // Algorithm 3.45 in Guide to Elliptic Curve Cryptography, Hankerson, Menezes, Vanstone
    // Note: tab1 and tab2 must be allocated with size 2^TABLE_W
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

    // Optimized Pippenger bucketing method with precomputation
    // Note: tab must be allocated with size len * ceil(log_q(r))
    inline void msm_precomp(
        ClassGroup &C,
        QFI *tab,
        const QFI *P,
        const size_t len,
        const size_t rbits,
        const size_t c)
    {
        // Compute q^j P_i for j=0,...,h-1 and i=0,...,len-1
        size_t q = (1UL << c);
        size_t h = (size_t)ceil(rbits / log2(q));

#pragma omp parallel for
        for (size_t i = 0; i < len; i++)
        {
            tab[i * h] = P[i];
            for (size_t j = 1; j < h; j++)
            {
                C.nupow(tab[i * h + j], tab[i * h + j - 1], Mpz(q));
            }
        }
    }

    inline void msm_pipp(
        ClassGroup &C,
        QFI &res,
        const size_t len,
        const QFI *P,
        const Mpz *a,
        const size_t rbits,
        const size_t c,
        const QFI *tab)
    {
        size_t q = (1UL << c);
        size_t h = (size_t)ceil(rbits / log2(q));

        // Step 1: Partition scalars into base-q digits
        Mpz a_digits[len * h];
#pragma omp parallel for
        for (size_t i = 0; i < len; i++)
        {
            Mpz running_a = a[i];
            for (size_t j = 0; j < h; j++)
            {
                Mpz::mod2k(a_digits[i * h + j], running_a, c);
                Mpz::divby2k(running_a, running_a, c);
            }
        }

        // Step 2: Initialize buckets S_1 ... S_{q-1}
        std::vector<QFI> buckets(q);
        for (size_t k = 0; k < q; k++)
            buckets[k] = C.one(); // identity element

        // Step 3.1: Sort precomputed points into buckets by corresponding digit
        std::vector<std::vector<size_t>> bucket_indices(q);
        for (size_t i = 0; i < len; i++)
        {
            for (size_t j = 0; j < h; j++)
            {
                size_t digit = a_digits[i * h + j].extract_bits(c, c+1);
                if (digit != 0)
                    bucket_indices[digit].push_back(i * h + j);
            }
        }

#pragma omp parallel for
        for (size_t k = 1; k < q; k++)
        {
            for (size_t idx : bucket_indices[k])
            {
                C.nucomp(buckets[k], buckets[k], tab[idx]);
            }
        }

        // Step 4: Subsum accumulation Algorithm 1
        QFI tmp = C.one();
        QFI tmp1 = C.one();
        for (size_t i = q - 1; i >= 1; i--)
        {
            C.nucomp(tmp, tmp, buckets[i]);
            C.nucomp(tmp1, tmp1, tmp);
            if (i == 1)
                break; // to avoid unsigned wraparound
        }

        res = tmp1;
    }

} // namespace BICYCL
