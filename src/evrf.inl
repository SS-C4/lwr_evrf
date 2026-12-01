#include "evrf.hpp"
#include <fstream>
#include <omp.h>
#include <cstdio>

namespace BICYCL
{
inline std::vector<size_t> evrf_exponent_bit_bounds(const eVRFParams &params, const ClassGroup &C)
{
    if (params.n == 0)
        throw std::invalid_argument("evrf_exponent_bit_bounds: n must be positive");
    if (params.p <= 0L || params.q <= 1L)
        throw std::invalid_argument("evrf_exponent_bit_bounds: p and q must be positive");

    const Mpz one(1ul);
    Mpz q_max;
    Mpz::sub(q_max, params.q, one);

    // Maximum s = p * sum_i h_i*k_i for h_i,k_i in [0,q-1].
    Mpz s_max;
    Mpz::mul(s_max, q_max, q_max);
    Mpz::mul(s_max, s_max, Mpz(static_cast<unsigned long>(params.n)));
    Mpz::mul(s_max, s_max, params.p);

    Mpz d_max, d_remainder;
    Mpz::fdiv_qr(d_max, d_remainder, s_max, params.q);

    Mpz mask_bound = zk_bound(C);
    Mpz mask_max;
    Mpz::sub(mask_max, mask_bound, one);

    // Fiat--Shamir c is a SHA3-256 digest interpreted as a nonnegative integer.
    Mpz challenge_max(1ul);
    Mpz::mulby2k(challenge_max, challenge_max, 256);
    Mpz::sub(challenge_max, challenge_max, one);

    auto max_assign = [](Mpz &dst, const Mpz &candidate)
    {
        if (candidate > dst)
            dst = candidate;
    };
    auto response_bound = [&](const Mpz &witness_max)
    {
        Mpz bound;
        Mpz::mul(bound, challenge_max, witness_max);
        Mpz::add(bound, bound, mask_max);
        return bound;
    };

    // g_1 carries s, a_1, d, the public dummy coordinate, key setup values,
    // and the common-base PoEVec quotient.
    Mpz g1_max = mask_max;
    max_assign(g1_max, q_max);
    max_assign(g1_max, s_max);
    max_assign(g1_max, response_bound(s_max));

    // g_2 additionally carries rho < B_zk. g_3 and g_4 only carry
    // four-square coordinates (< q) alongside their proof masks.
    Mpz g2_witness_max = mask_max;
    max_assign(g2_witness_max, q_max);
    Mpz g2_max = response_bound(g2_witness_max);
    max_assign(g2_max, mask_max);
    if (params.blinded_key)
    {
        // Blinded-key variant: g_2 also carries rho_i < 2^KEY_BLIND_BITS in the key,
        // rho_C = p * <h, rho> in C and in the PoEVec quotient, and the ZKQuad2
        // response for the rho_C coordinate.
        Mpz rho_c_max(1ul);
        Mpz::mulby2k(rho_c_max, rho_c_max, KEY_BLIND_BITS);
        Mpz::sub(rho_c_max, rho_c_max, one);
        Mpz::mul(rho_c_max, rho_c_max, q_max);
        Mpz::mul(rho_c_max, rho_c_max, Mpz(static_cast<unsigned long>(params.n)));
        Mpz::mul(rho_c_max, rho_c_max, params.p);
        max_assign(g2_max, response_bound(rho_c_max));
    }
    Mpz g34_max = response_bound(q_max);
    max_assign(g34_max, mask_max);

    // Sum of the absolute coefficients in the sparse eVRF relation.
    Mpz q_sq, q_qminusone, two_q;
    Mpz::mul(q_sq, params.q, params.q);
    Mpz::mul(q_qminusone, params.q, q_max);
    Mpz::mul(two_q, params.q, Mpz(2ul));

    Mpz coeff_sum(5ul); // four a_j^2 terms and s^2
    Mpz::add(coeff_sum, coeff_sum, two_q);
    Mpz::add(coeff_sum, coeff_sum, q_sq);
    Mpz::add(coeff_sum, coeff_sum, q_qminusone);
    Mpz::add(coeff_sum, coeff_sum, q_max);

    // b = Q(k).
    Mpz mask_sq, k_last_max;
    Mpz::mul(mask_sq, mask_max, mask_max);
    Mpz::mul(k_last_max, coeff_sum, mask_sq);

    // y = B_Q(x,k). rho has no quadratic coefficient, so it is intentionally
    // excluded from the relation witness maximum.
    Mpz relation_witness_max = s_max;
    max_assign(relation_witness_max, q_max);
    max_assign(relation_witness_max, d_max);
    Mpz x_last_max;
    Mpz::mul(x_last_max, coeff_sum, relation_witness_max);
    Mpz::mul(x_last_max, x_last_max, mask_max);
    Mpz::mul(x_last_max, x_last_max, Mpz(2ul));

    // The last quotient exponent cannot exceed |b+c*y| in magnitude.
    Mpz last_response_max;
    Mpz::mul(last_response_max, challenge_max, x_last_max);
    Mpz::add(last_response_max, last_response_max, k_last_max);
    Mpz::add(last_response_max, last_response_max, one); // negative floor quotient allowance

    Mpz auxiliary_max = k_last_max;
    max_assign(auxiliary_max, x_last_max);
    max_assign(auxiliary_max, last_response_max);

    return {g1_max.nbits(), g2_max.nbits(), g34_max.nbits(), g34_max.nbits(), auxiliary_max.nbits()};
}

inline void evrf_check_key_blinding(const eVRFParams &params, const std::vector<Mpz> &k, const std::vector<Mpz> &rho)
{
    if (!params.blinded_key)
    {
        if (!rho.empty())
            throw std::invalid_argument("eVRF: rho must be empty unless params.blinded_key is set");
        return;
    }
    if (rho.size() != k.size())
        throw std::invalid_argument("eVRF: rho must have the same dimension as k");
    for (const Mpz &v : rho)
    {
        if (v < 0L || v.nbits() > KEY_BLIND_BITS)
            throw std::invalid_argument("eVRF: rho_i must lie in [0, 2^KEY_BLIND_BITS)");
    }
}

inline std::vector<QFI> evrf_key_commitments(const ClassGroup &C, const std::vector<QFI> &quad_gen,
                                             const std::vector<Mpz> &k, const std::vector<Mpz> &rho,
                                             const std::vector<size_t> &max_bitlen, const std::vector<QFI *> &tab1,
                                             const std::vector<QFI *> &tab2)
{
    std::vector<QFI> K(k.size());
    for (size_t i = 0; i < k.size(); ++i)
    {
        BICYCL::nupow_fast(C, K[i], quad_gen[0], k[i], max_bitlen[0], BICYCL::TABLE_W, tab1[0], tab2[0]);
        if (!rho.empty())
        {
            QFI blind;
            BICYCL::nupow_fast(C, blind, quad_gen[1], rho[i], max_bitlen[1], BICYCL::TABLE_W, tab1[1], tab2[1]);
            C.nucomp(K[i], K[i], blind);
        }
    }
    return K;
}

// Constructor (owns tables)
inline eVRF::eVRF(const eVRFParams &params, const ECGroup &EC, const ClassGroup &C, const QFI &gc,
                  const std::vector<QFI> &quad_gen, const std::vector<Mpz> &k, const std::vector<size_t> &max_bitlen,
                  const std::vector<Mpz> &rho)
    : params(params), Cl(C), gc(gc), quad_gen(quad_gen), wec(EC), k(k), rho(rho),
      gc_max_bitlen(max_bitlen.empty() ? 0 : max_bitlen[0]), quad_max_bitlen(max_bitlen), owns_tables_(true)
{
    evrf_check_key_blinding(params, k, rho);
    size_t tab_size = 1ULL << BICYCL::TABLE_W;
    quad_tab1.resize(quad_gen.size());
    quad_tab2.resize(quad_gen.size());

    for (size_t i = 0; i < quad_gen.size(); ++i)
    {
        quad_tab1[i] = new BICYCL::QFI[tab_size];
        quad_tab2[i] = new BICYCL::QFI[tab_size];
        size_t mbl = (i < max_bitlen.size()) ? max_bitlen[i] : gc_max_bitlen;
        BICYCL::nupow_precomp(C, quad_tab1[i], quad_tab2[i], quad_gen[i], mbl);
    }

    // Step 1: PoEVec with base=g_1, multipliers=k
    if (params.blinded_key)
    {
        // Bases K_i = g_1^{k_i} g_2^{rho_i}, padded and folded as in BatchEVRF
        auto setup = std::make_shared<PoEVecSetup>();
        setup->gen_list = evrf_key_commitments(C, quad_gen, k, rho, max_bitlen, quad_tab1, quad_tab2);
        size_t padded_size = (k.size() + BICYCL::MSM_C - 1) / BICYCL::MSM_C * BICYCL::MSM_C;
        setup->gen_list.resize(padded_size, C.one());
        RandGen setup_randgen;
        msm_delegation_precomp(C, setup_randgen, setup->gen_list, setup->G_hat, setup->r_delegation);
        poevec_proof.emplace(C, gc, k, setup, gc_max_bitlen, quad_tab1[0], quad_tab2[0]);
        poevec_proof->set_key_blinding(quad_gen[1], rho, max_bitlen[1], quad_tab1[1], quad_tab2[1]);
    }
    else
    {
        poevec_proof.emplace(C, gc, k, gc_max_bitlen, quad_tab1[0], quad_tab2[0]);
    }
    // Step 3: ZKQuad2 — m=4 commitments, nt={1, 4, 2, 1} (first arity 2 in the blinded-key variant)
    quad2_proof.emplace(C, quad_gen, max_bitlen,
                        std::vector<size_t>{params.blinded_key ? 2u : 1u, 4, 2, 1}, quad_tab1, quad_tab2);
    // Step 4: PoLink — link g_1 coordinate of a g_1/g_2 commitment to the EC output
    link_proof.emplace(C, quad_gen[0], quad_gen[1], EC, std::vector<size_t>{max_bitlen[0], max_bitlen[1]},
                       std::vector<QFI *>{quad_tab1[0], quad_tab1[1]},
                       std::vector<QFI *>{quad_tab2[0], quad_tab2[1]});
}

// Constructor (borrows shared tables and setup, does not own them)
inline eVRF::eVRF(const eVRFParams &params, const ECGroup &EC, const ClassGroup &C, const QFI &gc,
                  const std::vector<QFI> &quad_gen, const std::vector<Mpz> &k, const std::vector<Mpz> &rho,
                  const std::vector<size_t> &max_bitlen, std::vector<QFI *> &shared_tab1,
                  std::vector<QFI *> &shared_tab2, std::shared_ptr<PoEVecSetup> shared_setup_ptr)
    : params(params), Cl(C), gc(gc), quad_gen(quad_gen), wec(EC), k(k), rho(rho),
      gc_max_bitlen(max_bitlen.empty() ? 0 : max_bitlen[0]), quad_max_bitlen(max_bitlen), quad_tab1(shared_tab1), quad_tab2(shared_tab2),
      owns_tables_(false)
{
    evrf_check_key_blinding(params, k, rho);
    // Step 1: PoEVec with base=g_1, multipliers=k (use pre-computed setup)
    poevec_proof.emplace(C, gc, k, shared_setup_ptr, gc_max_bitlen, quad_tab1[0], quad_tab2[0]);
    if (params.blinded_key)
        poevec_proof->set_key_blinding(quad_gen[1], rho, max_bitlen[1], quad_tab1[1], quad_tab2[1]);
    // Step 3: ZKQuad2 — m=4 commitments, nt={1, 4, 2, 1} (first arity 2 in the blinded-key variant)
    quad2_proof.emplace(C, quad_gen, max_bitlen,
                        std::vector<size_t>{params.blinded_key ? 2u : 1u, 4, 2, 1}, quad_tab1, quad_tab2);
    // Step 4: PoLink — link g_1 coordinate of a g_1/g_2 commitment to the EC output
    link_proof.emplace(C, quad_gen[0], quad_gen[1], EC, std::vector<size_t>{max_bitlen[0], max_bitlen[1]},
                       std::vector<QFI *>{quad_tab1[0], quad_tab1[1]},
                       std::vector<QFI *>{quad_tab2[0], quad_tab2[1]});
}

inline eVRF::~eVRF()
{
    if (owns_tables_)
    {
        for (size_t i = 0; i < quad_tab1.size(); ++i)
        {
            delete[] quad_tab1[i];
            delete[] quad_tab2[i];
        }
    }
}

// Prove: hx = H(x) hash values, wec = Y_ec = g_ec^{F_k(x)}
inline void eVRF::prove(RandGen &randgen, const std::vector<Mpz> &hx, const ECGroup &EC, const ECPoint &wec)
{
    if (hx.size() != params.n)
        throw std::invalid_argument("eVRF::prove: hash vector has the wrong dimension");
    for (const Mpz &h : hx)
    {
        if (h < 0L || h >= params.q)
            throw std::invalid_argument("eVRF::prove: hash coordinates must be canonical Z_q values");
    }

    this->hx = hx;
    this->wec = wec;

    Mpz ord = EC.order();
    const Mpz &q_param = params.q;

    // ---- Step 1: PoHP (PoEVec) ----
    // Compute ip = <H(x), k>, then ip_scaled = ord * ip
    Mpz ip(0ul);
    for (size_t i = 0; i < hx.size(); ++i)
        Mpz::addmul(ip, hx[i], k[i]);

    Mpz::mul(ip_scaled, ord, ip);

    // Compute C = g_1^{ip_scaled}
    BICYCL::nupow_fast(Cl, Ccomm, gc, ip_scaled, gc_max_bitlen, BICYCL::TABLE_W, quad_tab1[0], quad_tab2[0]);
    if (params.blinded_key)
    {
        // Blinded-key variant: C = prod_i K_i^{ord*h_i} = g_1^{ip_scaled} g_2^{rho_c}, rho_c = ord * <H(x), rho>
        Mpz rho_ip(0ul);
        for (size_t i = 0; i < hx.size(); ++i)
            Mpz::addmul(rho_ip, hx[i], rho[i]);
        Mpz::mul(rho_c_val, ord, rho_ip);
        QFI g2rho_c;
        BICYCL::nupow_fast(Cl, g2rho_c, quad_gen[1], rho_c_val, quad_max_bitlen[1], BICYCL::TABLE_W, quad_tab1[1],
                           quad_tab2[1]);
        Cl.nucomp(Ccomm, Ccomm, g2rho_c);
    }

    // PoEVec exponents: ord * H(x)_i for each i
    std::vector<Mpz> pohp_x(hx.size());
    for (size_t i = 0; i < hx.size(); ++i)
        Mpz::mul(pohp_x[i], ord, hx[i]);

    QFI u; // identity (unused base)
    poevec_proof->prove(pohp_x, u, Ccomm, ip_scaled);

    // ---- Step 2: Compute d, r, and four-square decomposition ----
    // d = floor(ip_scaled / q), r = ip_scaled mod q
    Mpz::fdiv_qr(d_val, r_val, ip_scaled, q_param);

    // Decompose r * (q - 1 - r) into four squares via go-lfs.
    Mpz q_minus_one_minus_r;
    Mpz::sub(q_minus_one_minus_r, q_param, Mpz(1ul));
    Mpz::sub(q_minus_one_minus_r, q_minus_one_minus_r, r_val);
    Mpz target;
    Mpz::mul(target, r_val, q_minus_one_minus_r);

    std::stringstream ss;
    ss << target;
    std::string n_str = ss.str();
    GoString go_str = {n_str.c_str(), (ptrdiff_t)n_str.length()};
    char *res_c = lfs_solve(go_str);
    std::string res(res_c);
    free(res_c); // Clean up C string

    if (res == "invalid input")
    {
        throw std::runtime_error("lfs_solve failed on " + n_str);
    }

    // Parse "{a, b, c, d}"
    if (!res.empty() && res.front() == '{')
        res.erase(0, 1);
    if (!res.empty() && res.back() == '}')
        res.pop_back();

    four_sq.clear();
    std::stringstream res_ss(res);
    std::string token;
    while (std::getline(res_ss, token, ','))
    {
        size_t start = token.find_first_not_of(" \t");
        if (start != std::string::npos)
            token = token.substr(start);
        Mpz val;
        std::stringstream temp_ss(token);
        temp_ss >> val;
        four_sq.push_back(val);
    }

    if (four_sq.size() != 4)
    {
        throw std::runtime_error("lfs_solve returned bad format: " + res);
    }

    // The paper's simulation argument fixes a nonzero coordinate on g_2 whenever the
    // decomposition target is nonzero. Move any such coordinate into that position.
    if (target != 0ul)
    {
        size_t nonzero = 0;
        while (nonzero < four_sq.size() && four_sq[nonzero] == 0ul)
            ++nonzero;
        if (nonzero == four_sq.size())
            throw std::runtime_error("four-square decomposition is zero for a nonzero target");
        std::swap(four_sq[1], four_sq[nonzero]);
    }

    rho_val = randgen.random_mpz(zk_bound(Cl));

    // ---- Step 3: ZKQuad2 ----
    // Commitments:
    //   t=0: X_0 = g_1^s (= C, where s = ip_scaled), n_0=1
    //        (blinded-key variant: X_0 = g_1^s g_2^{rho_c}, n_0=2; rho_c has no quadratic coefficient)
    //   t=1: X_1 = g_1^{a1} g_2^{a2} g_3^{a3} g_4^{a4}, n_1=4
    //   t=2: X_2 = g_1^d g_2^rho, n_2=2
    //   t=3: X_3 = g_1^1 (dummy, known value), n_3=1

    // Witness values x[t][j]
    std::vector<std::vector<Mpz>> quad_x(4);
    if (params.blinded_key)
        quad_x[0] = {ip_scaled, rho_c_val}; // s, rho_c
    else
        quad_x[0] = {ip_scaled}; // s
    quad_x[1] = four_sq;     // a_1, a_2, a_3, a_4
    quad_x[2] = {d_val, rho_val}; // d, rho
    quad_x[3] = {Mpz(1ul)};  // dummy = 1

    // Compute commitments X_t = prod_j g_j^{x_{t,j}}
    std::vector<QFI> Xcomm(4);
    Xcomm[0] = Ccomm;
    // X_1 = prod g_j^{a_j}
    Xcomm[1] = Cl.one();
    for (size_t j = 0; j < 4; ++j)
    {
        QFI tmp;
        BICYCL::nupow_fast(Cl, tmp, quad_gen[j], four_sq[j], quad_max_bitlen[j], BICYCL::TABLE_W, quad_tab1[j],
                           quad_tab2[j]);
        Cl.nucomp(Xcomm[1], Xcomm[1], tmp);
    }
    // X_2 = g_1^d g_2^rho
    QFI g1d, g2rho;
    BICYCL::nupow_fast(Cl, g1d, quad_gen[0], d_val, quad_max_bitlen[0], BICYCL::TABLE_W, quad_tab1[0], quad_tab2[0]);
    BICYCL::nupow_fast(Cl, g2rho, quad_gen[1], rho_val, quad_max_bitlen[1], BICYCL::TABLE_W, quad_tab1[1], quad_tab2[1]);
    Cl.nucomp(Xcomm[2], g1d, g2rho);
    // X_3 = g_1^1 (dummy)
    Xcomm[3] = gc; // g_1^1 = g_1

    // Quadratic constraints: sum a_{t,t',j,j'} x_{t,j} x_{t',j'} = 0
    // Expanded: sum a_j^2 + s^2 - 2q*s*d + q^2*d^2 -(q-1)*s + q(q-1)*d = 0.
    // rho is present only in the commitment; every quadratic coefficient involving it is zero.
    Mpz q_minus_one;
    Mpz::sub(q_minus_one, q_param, Mpz(1ul));
    Mpz neg_q_minus_one(q_minus_one);
    neg_q_minus_one.neg();
    Mpz neg_q(q_param);
    neg_q.neg();
    Mpz neg_2q;
    Mpz::mul(neg_2q, neg_q, Mpz(2ul));
    Mpz q_sq, q_times_q_minus_one;
    Mpz::mul(q_sq, q_param, q_param);
    Mpz::mul(q_times_q_minus_one, q_param, q_minus_one);

    std::vector<std::tuple<size_t, size_t, size_t, size_t, Mpz>> constraints;
    constraints.push_back({1, 1, 0, 0, Mpz(1ul)}); // a1^2
    constraints.push_back({1, 1, 1, 1, Mpz(1ul)}); // a2^2
    constraints.push_back({1, 1, 2, 2, Mpz(1ul)}); // a3^2
    constraints.push_back({1, 1, 3, 3, Mpz(1ul)}); // a4^2
    constraints.push_back({0, 0, 0, 0, Mpz(1ul)}); // s^2
    constraints.push_back({0, 2, 0, 0, neg_2q});   // -2q * s * d
    constraints.push_back({2, 2, 0, 0, q_sq});     // q^2 * d^2
    constraints.push_back({2, 3, 0, 0, q_times_q_minus_one}); // q(q-1) * d (via dummy)
    constraints.push_back({0, 3, 0, 0, neg_q_minus_one});    // -(q-1) * s (via dummy)

    quad2_proof->prove(randgen, quad_x, Xcomm, constraints);

    // ---- Step 4: PoLink ----
    // Link the first coordinate d of g_1^d g_2^rho to g_ec^d.
    link_proof->prove(randgen, d_val, rho_val, Xcomm[2], EC, wec);
}

inline bool eVRF::verify(const ECGroup &EC)
{
    bool ok_povec = poevec_proof->verify();
    if (!ok_povec)
        std::cout << "PoEVec verify failed!" << std::endl;

    bool ok_quad2 = quad2_proof->verify();
    if (!ok_quad2)
        std::cout << "ZKQuad2 verify failed!" << std::endl;

    bool ok_link = link_proof->verify(EC);
    if (!ok_link)
        std::cout << "PoLink verify failed!" << std::endl;

    return ok_povec && ok_quad2 && ok_link;
}

// ---- BatchEVRF ----

inline QFI read_setup_qfi(std::istream &in)
{
    Mpz a, b, c;
    if (!(in >> a >> b >> c))
        throw std::runtime_error("invalid eVRF setup cache: truncated class-group element");
    return QFI(a, b, c);
}

inline void write_setup_qfi(std::ostream &out, const QFI &f)
{
    out << f.a() << ' ' << f.b() << ' ' << f.c() << '\n';
}

inline void require_setup(bool condition, const std::string &message)
{
    if (!condition)
        throw std::runtime_error("eVRF setup cache mismatch: " + message);
}

inline void BatchEVRF::save_setup_file(const std::string &path) const
{
    const std::string temporary_path = path + ".tmp";
    std::ofstream out(temporary_path);
    if (!out)
        throw std::runtime_error("could not open eVRF setup cache for writing: " + temporary_path);

    out << (params.blinded_key ? "LWR_EVRF_BATCH_SETUP_V1_BLINDED\n" : "LWR_EVRF_BATCH_SETUP_V1\n");
    out << TABLE_W << ' ' << params.n << ' ' << params.stat_sec_bits << '\n';
    out << params.p << '\n' << params.q << '\n' << Cl.discriminant() << '\n';
    write_setup_qfi(out, gc);

    out << quad_gen.size() << '\n';
    for (const QFI &f : quad_gen)
        write_setup_qfi(out, f);

    out << k.size() << '\n';
    for (const Mpz &v : k)
        out << v << '\n';

    if (params.blinded_key)
    {
        out << rho.size() << '\n';
        for (const Mpz &v : rho)
            out << v << '\n';
    }

    out << max_bitlen.size() << '\n';
    for (size_t v : max_bitlen)
        out << v << '\n';

    const size_t tab_size = 1ULL << TABLE_W;
    out << tab_size << '\n';
    for (size_t i = 0; i < num_generators; ++i)
    {
        for (size_t j = 0; j < tab_size; ++j)
            write_setup_qfi(out, shared_tab1[i][j]);
        for (size_t j = 0; j < tab_size; ++j)
            write_setup_qfi(out, shared_tab2[i][j]);
    }

    out << shared_setup->gen_list.size() << '\n';
    for (const QFI &f : shared_setup->gen_list)
        write_setup_qfi(out, f);
    out << shared_setup->r_delegation << '\n';
    out << shared_setup->G_hat.size() << '\n';
    for (const QFI &f : shared_setup->G_hat)
        write_setup_qfi(out, f);

    out.close();
    if (!out)
        throw std::runtime_error("failed while writing eVRF setup cache: " + temporary_path);
    if (std::rename(temporary_path.c_str(), path.c_str()) != 0)
        throw std::runtime_error("could not replace eVRF setup cache: " + path);
}

inline void BatchEVRF::load_setup_file(const std::string &path)
{
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("could not open eVRF setup cache for reading: " + path);

    std::string magic;
    size_t cached_table_w, cached_n, cached_stat_sec_bits;
    in >> magic >> cached_table_w >> cached_n >> cached_stat_sec_bits;
    require_setup(magic == (params.blinded_key ? "LWR_EVRF_BATCH_SETUP_V1_BLINDED" : "LWR_EVRF_BATCH_SETUP_V1"),
                  "unsupported cache format or key variant");
    require_setup(cached_table_w == TABLE_W, "TABLE_W differs");
    require_setup(cached_n == params.n, "vector dimension differs");
    require_setup(cached_stat_sec_bits == params.stat_sec_bits, "statistical security parameter differs");

    Mpz cached_p, cached_q, cached_disc;
    in >> cached_p >> cached_q >> cached_disc;
    require_setup(cached_p == params.p && cached_q == params.q, "protocol moduli differ");
    require_setup(cached_disc == Cl.discriminant(), "class-group discriminant differs");
    require_setup(read_setup_qfi(in) == gc, "main generator differs");

    size_t count;
    in >> count;
    require_setup(count == quad_gen.size(), "quadratic generator count differs");
    for (const QFI &f : quad_gen)
        require_setup(read_setup_qfi(in) == f, "quadratic generator differs");

    in >> count;
    require_setup(count == k.size(), "secret-key length differs");
    for (const Mpz &v : k)
    {
        Mpz cached;
        in >> cached;
        require_setup(cached == v, "secret key differs");
    }

    if (params.blinded_key)
    {
        in >> count;
        require_setup(count == rho.size(), "key-blinding length differs");
        for (const Mpz &v : rho)
        {
            Mpz cached;
            in >> cached;
            require_setup(cached == v, "key blinding differs");
        }
    }

    in >> count;
    require_setup(count == max_bitlen.size(), "exponent-bound count differs");
    for (size_t v : max_bitlen)
    {
        size_t cached;
        in >> cached;
        require_setup(cached == v, "exponent bound differs");
    }

    size_t tab_size;
    in >> tab_size;
    require_setup(tab_size == (1ULL << TABLE_W), "table size differs");
    shared_tab1.resize(num_generators);
    shared_tab2.resize(num_generators);
    for (size_t i = 0; i < num_generators; ++i)
    {
        shared_tab1[i] = new QFI[tab_size];
        shared_tab2[i] = new QFI[tab_size];
        for (size_t j = 0; j < tab_size; ++j)
            shared_tab1[i][j] = read_setup_qfi(in);
        for (size_t j = 0; j < tab_size; ++j)
            shared_tab2[i][j] = read_setup_qfi(in);
    }

    shared_setup = std::make_shared<PoEVecSetup>();
    in >> count;
    shared_setup->gen_list.resize(count);
    for (QFI &f : shared_setup->gen_list)
        f = read_setup_qfi(in);
    in >> shared_setup->r_delegation >> count;
    shared_setup->G_hat.resize(count);
    for (QFI &f : shared_setup->G_hat)
        f = read_setup_qfi(in);
    require_setup(static_cast<bool>(in), "truncated cache");
}

inline BatchEVRF::BatchEVRF(const eVRFParams &params, const ECGroup &EC, const ClassGroup &C, const QFI &gc,
                            const std::vector<QFI> &quad_gen, const std::vector<Mpz> &k,
                            const std::vector<size_t> &max_bitlen, size_t batch_size,
                            const std::string &setup_file, bool load_setup, const std::vector<Mpz> &rho)
    : num_generators(quad_gen.size()), params(params), Cl(C), gc(gc), quad_gen(quad_gen), k(k), rho(rho),
      max_bitlen(max_bitlen)
{
    evrf_check_key_blinding(params, k, rho);
    if (load_setup && setup_file.empty())
        throw std::invalid_argument("BatchEVRF: --load-setup requires a cache file");
    if (load_setup)
        load_setup_file(setup_file);
    else
    {
        // Allocate and precompute tables once.
        size_t tab_size = 1ULL << BICYCL::TABLE_W;
        size_t gc_max_bitlen = max_bitlen.empty() ? 0 : max_bitlen[0];
        shared_tab1.resize(num_generators);
        shared_tab2.resize(num_generators);

        auto table_t0 = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < num_generators; ++i)
        {
            shared_tab1[i] = new BICYCL::QFI[tab_size];
            shared_tab2[i] = new BICYCL::QFI[tab_size];
            size_t mbl = (i < max_bitlen.size()) ? max_bitlen[i] : gc_max_bitlen;
            BICYCL::nupow_precomp(C, shared_tab1[i], shared_tab2[i], quad_gen[i], mbl);
        }
        table_setup_seconds =
            std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - table_t0).count();

        // Compute shared setup for PoEVec (gen_list, G_hat, r_delegation).
        shared_setup = std::make_shared<PoEVecSetup>();
        if (params.blinded_key)
        {
            // K_i = g_1^{k_i} g_2^{rho_i}
            shared_setup->gen_list =
                evrf_key_commitments(C, quad_gen, k, rho, max_bitlen, shared_tab1, shared_tab2);
        }
        else
        {
            shared_setup->gen_list.resize(k.size());
            for (size_t i = 0; i < k.size(); ++i)
                BICYCL::nupow_fast(C, shared_setup->gen_list[i], gc, k[i], gc_max_bitlen, BICYCL::TABLE_W,
                                   shared_tab1[0], shared_tab2[0]);
        }

        size_t padded_size = (k.size() + BICYCL::MSM_C - 1) / BICYCL::MSM_C * BICYCL::MSM_C;
        shared_setup->gen_list.resize(padded_size, C.one());

        RandGen randgen;
        msm_delegation_precomp(C, randgen, shared_setup->gen_list, shared_setup->G_hat,
                                shared_setup->r_delegation);
        if (!setup_file.empty())
            save_setup_file(setup_file);
    }

    // Create batch_size eVRF instances, all sharing the same tables and setup
    instances.reserve(batch_size);
    for (size_t i = 0; i < batch_size; ++i)
    {
        instances.push_back(std::unique_ptr<eVRF>(
            new eVRF(params, EC, C, gc, quad_gen, k, rho, max_bitlen, shared_tab1, shared_tab2, shared_setup)));
    }
}

inline BatchEVRF::~BatchEVRF()
{
    // Destroy instances first (they reference shared tables)
    instances.clear();

    // Free shared tables
    for (size_t i = 0; i < num_generators; ++i)
    {
        delete[] shared_tab1[i];
        delete[] shared_tab2[i];
    }
}

inline void BatchEVRF::prove(RandGen &randgen, const std::vector<std::vector<Mpz>> &hx_vec, const ECGroup &EC,
                             const std::vector<ECPoint> &wec_vec)
{
    if (hx_vec.size() != wec_vec.size())
        throw std::runtime_error("BatchEVRF::prove: hx_vec and wec_vec must have the same size");
    if (hx_vec.size() != instances.size())
        throw std::runtime_error("BatchEVRF::prove: input size must match batch_size");

    for (size_t i = 0; i < instances.size(); ++i)
    {
        instances[i]->prove(randgen, hx_vec[i], EC, wec_vec[i]);
    }
}

inline std::vector<bool> BatchEVRF::verify(RandGen &randgen, const ECGroup &EC)
{
    size_t N = instances.size();
    std::vector<bool> results(N, true);

    // ---- Batch PoEVec verification ----
    // Collect poevec_proof pointers from all instances (same gen_list/keys)
    std::vector<PoEVecProof *> poevec_proofs;
    poevec_proofs.reserve(N);
    for (size_t i = 0; i < N; ++i)
        poevec_proofs.push_back(&(*instances[i]->poevec_proof));

    bool ok_povec = PoEVecProof::batch_verify(randgen, poevec_proofs);
    if (!ok_povec)
    {
        std::cout << "Batch PoEVec verify failed!" << std::endl;
        // Fall back to individual verification to identify which failed
#pragma omp parallel for if (VERIFIER_PARALLEL && !omp_in_parallel())
        for (size_t i = 0; i < N; ++i)
        {
            if (!instances[i]->poevec_proof->verify())
            {
                std::cout << "  PoEVec verify failed for instance " << i << std::endl;
                results[i] = false;
            }
        }
    }

    // ---- Batch ZKQuad2 verification ----
    std::vector<ZKQuad2Proof *> quad2_proofs;
    quad2_proofs.reserve(N);
    for (size_t i = 0; i < N; ++i)
        quad2_proofs.push_back(&(*instances[i]->quad2_proof));

    bool ok_quad2 = ZKQuad2Proof::batch_verify(randgen, quad2_proofs);
    if (!ok_quad2)
    {
        std::cout << "Batch ZKQuad2 verify failed!" << std::endl;
#pragma omp parallel for if (VERIFIER_PARALLEL && !omp_in_parallel())
        for (size_t i = 0; i < N; ++i)
        {
            if (!instances[i]->quad2_proof->verify())
            {
                std::cout << "  ZKQuad2 verify failed for instance " << i << std::endl;
                results[i] = false;
            }
        }
    }

    // ---- Batch PoLink verification ----
    std::vector<PoLinkProof *> link_proofs;
    link_proofs.reserve(N);
    for (size_t i = 0; i < N; ++i)
        link_proofs.push_back(&(*instances[i]->link_proof));

    bool ok_link = PoLinkProof::batch_verify(randgen, link_proofs, EC);
    if (!ok_link)
    {
        std::cout << "Batch PoLink verify failed!" << std::endl;
#pragma omp parallel for if (VERIFIER_PARALLEL && !omp_in_parallel())
        for (size_t i = 0; i < N; ++i)
        {
            if (!instances[i]->link_proof->verify(EC))
            {
                std::cout << "  PoLink verify failed for instance " << i << std::endl;
                results[i] = false;
            }
        }
    }

    return results;
}

} // namespace BICYCL
