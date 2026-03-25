#include "evrf.hpp"
#include <omp.h>

namespace BICYCL
{
// Constructor
inline eVRF::eVRF(const eVRFParams &params, const ECGroup &EC, const ClassGroup &C, const QFI &gc,
                  const std::vector<QFI> &quad_gen, const std::vector<Mpz> &k, const std::vector<size_t> &max_bitlen)
    : params(params), Cl(C), gc(gc), quad_gen(quad_gen), wec(EC), k(k),
      gc_max_bitlen(max_bitlen.empty() ? 0 : max_bitlen[0])
{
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

    // Step 1: PoHP — PoEVec with base=g_1, multipliers=k
    pohp_proof.emplace(C, gc, k, gc_max_bitlen, quad_tab1[0], quad_tab2[0]);
    // Step 3: ZKQuad2 — m=4 commitments, nt={1, 4, 1, 1}
    quad2_proof.emplace(C, quad_gen, max_bitlen, std::vector<size_t>{1, 4, 1, 1}, quad_tab1, quad_tab2);
    // Step 4: PoLink — CL generator=g_1, EC generator
    link_proof.emplace(C, gc, EC, gc_max_bitlen, quad_tab1[0], quad_tab2[0]);
}

inline eVRF::~eVRF()
{
    for (size_t i = 0; i < quad_tab1.size(); ++i)
    {
        delete[] quad_tab1[i];
        delete[] quad_tab2[i];
    }
}

// Prove: hx = H(x) hash values, wec = Y_ec = g_ec^{F_k(x)}
inline void eVRF::prove(RandGen &randgen, const std::vector<Mpz> &hx, const ECGroup &EC, const ECPoint &wec)
{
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
    BICYCL::nupow_omp_2t(Cl, Ccomm, gc, ip_scaled, gc_max_bitlen, BICYCL::TABLE_W, quad_tab1[0], quad_tab2[0]);

    // PoEVec exponents: ord * H(x)_i for each i
    std::vector<Mpz> pohp_x(hx.size());
    for (size_t i = 0; i < hx.size(); ++i)
        Mpz::mul(pohp_x[i], ord, hx[i]);

    QFI u; // identity (unused base)
    pohp_proof->prove(pohp_x, u, Ccomm);

    // ---- Step 2: Compute d, r, and four-square decomposition ----
    // d = floor(ip_scaled / q), r = ip_scaled mod q
    Mpz::fdiv_qr(d_val, r_val, ip_scaled, q_param);

    // Decompose r * (q - r) into four squares via go-lfs
    Mpz q_minus_r;
    Mpz::sub(q_minus_r, q_param, r_val);
    Mpz target;
    Mpz::mul(target, r_val, q_minus_r);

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

    // ---- Step 3: ZKQuad2 ----
    // Commitments:
    //   t=0: X_0 = g_1^s (= C, where s = ip_scaled), n_0=1
    //   t=1: X_1 = g_1^{a1} g_2^{a2} g_3^{a3} g_4^{a4}, n_1=4
    //   t=2: X_2 = g_1^d, n_2=1
    //   t=3: X_3 = g_1^1 (dummy, known value), n_3=1

    // Witness values x[t][j]
    std::vector<std::vector<Mpz>> quad_x(4);
    quad_x[0] = {ip_scaled}; // s
    quad_x[1] = four_sq;     // a_1, a_2, a_3, a_4
    quad_x[2] = {d_val};     // d
    quad_x[3] = {Mpz(1ul)};  // dummy = 1

    // Compute commitments X_t = prod_j g_j^{x_{t,j}}
    std::vector<QFI> Xcomm(4);
    Xcomm[0] = Ccomm;
    // X_1 = prod g_j^{a_j}
    Xcomm[1] = Cl.one();
    for (size_t j = 0; j < 4; ++j)
    {
        QFI tmp;
        BICYCL::nupow_omp_2t(Cl, tmp, quad_gen[j], four_sq[j], gc_max_bitlen, BICYCL::TABLE_W, quad_tab1[j],
                             quad_tab2[j]);
        Cl.nucomp(Xcomm[1], Xcomm[1], tmp);
    }
    // X_2 = g_1^d
    BICYCL::nupow_omp_2t(Cl, Xcomm[2], gc, d_val, gc_max_bitlen, BICYCL::TABLE_W, quad_tab1[0], quad_tab2[0]);
    // X_3 = g_1^1 (dummy)
    Xcomm[3] = gc; // g_1^1 = g_1

    // Quadratic constraints: sum a_{t,t',j,j'} x_{t,j} x_{t',j'} = 0
    // Expanded: a1^2 + a2^2 + a3^2 + a4^2 + s^2 - 2q*s*d + q^2*d^2 + q^2*d - q*s = 0
    Mpz neg_q(q_param);
    neg_q.neg();
    Mpz neg_2q;
    Mpz::mul(neg_2q, neg_q, Mpz(2ul));
    Mpz q_sq;
    Mpz::mul(q_sq, q_param, q_param);

    std::vector<std::tuple<size_t, size_t, size_t, size_t, Mpz>> constraints;
    constraints.push_back({1, 1, 0, 0, Mpz(1ul)}); // a1^2
    constraints.push_back({1, 1, 1, 1, Mpz(1ul)}); // a2^2
    constraints.push_back({1, 1, 2, 2, Mpz(1ul)}); // a3^2
    constraints.push_back({1, 1, 3, 3, Mpz(1ul)}); // a4^2
    constraints.push_back({0, 0, 0, 0, Mpz(1ul)}); // s^2
    constraints.push_back({0, 2, 0, 0, neg_2q});   // -2q * s * d
    constraints.push_back({2, 2, 0, 0, q_sq});     // q^2 * d^2
    constraints.push_back({2, 3, 0, 0, q_sq});     // q^2 * d (via dummy)
    constraints.push_back({0, 3, 0, 0, neg_q});    // -q * s (via dummy)

    quad2_proof->prove(randgen, quad_x, Xcomm, constraints);

    // ---- Step 4: PoLink ----
    // Link g_1^d (CL) to g_ec^d (EC) — proves same exponent d
    link_proof->prove(randgen, d_val, Xcomm[2], EC, wec);
}

inline bool eVRF::verify(const ECGroup &EC)
{
    bool ok_pohp = pohp_proof->verify();
    if (!ok_pohp)
        std::cout << "PoHP verify failed!" << std::endl;

    bool ok_quad2 = quad2_proof->verify();
    if (!ok_quad2)
        std::cout << "ZKQuad2 verify failed!" << std::endl;

    bool ok_link = link_proof->verify(EC);
    if (!ok_link)
        std::cout << "PoLink verify failed!" << std::endl;

    return ok_pohp && ok_quad2 && ok_link;
}
} // namespace BICYCL
