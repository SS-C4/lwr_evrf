#include "incl.cpp"

// Sample a class group with a negative discriminant of bitlength ~3072
BICYCL::ClassGroup sample_group(long seed) {
    BICYCL::QFI r, f;

    BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed));

	size_t disc_bitlength = 3072u;
    BICYCL::Mpz disc;

    while (true)
	{
		disc = randgen.random_prime(disc_bitlength);
		
		BICYCL::Mpz mod4;
		BICYCL::Mpz::mod(mod4, disc, BICYCL::Mpz(4ul));
		if (mod4 == 3ul)
			break;
	}
	disc.neg();

    return BICYCL::ClassGroup(disc);
}

// --------------------------------------------------------------
// Benchmarking functions
// --------------------------------------------------------------

// Benchmark BICYCL::nudupl
void bench_nudupl(long seed, size_t niter = 10000) {
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::QFI f = Cl.primeform(BICYCL::Mpz(3ul));

	BICYCL::QFI r;
	//Time this using chrono
	auto start = std::chrono::high_resolution_clock::now();
	for (size_t i = 0; i < niter; i++) {
		Cl.nudupl(r, f);
		f = r;
	}
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff = end - start;
	std::cout << "BICYCL::nudupl time per op: " << diff.count() / niter << " s\n";
}

// Benchmark BICYCL::nupow
void bench_nupow_bicycl(long seed, size_t bitlen, size_t niter = 1000) {
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::QFI f = Cl.primeform(BICYCL::Mpz(3ul));

	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed+1));
	BICYCL::Mpz exp = randgen.random_mpz_2exp(bitlen);
	BICYCL::QFI r;

	//Time this using chrono
	auto start = std::chrono::high_resolution_clock::now();
	for (size_t i = 0; i < niter; i++) {
		Cl.nupow(r, f, exp);
		f = r;
	}
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff = end - start;
	std::cout << "BICYCL::nupow time per op: " << diff.count() / niter << " s\n";
}

// Benchmark nupow with precomputation (two tables)
void bench_nupow_precomp(long seed, size_t bitlen, size_t niter = 1000) {
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::QFI f = Cl.primeform(BICYCL::Mpz(3ul));

	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed+1));
	BICYCL::Mpz exp = randgen.random_mpz_2exp(bitlen);
	
	// Precomp
	size_t tab_size = 1ULL << BICYCL::TABLE_W;
	BICYCL::QFI *tab1 = new BICYCL::QFI[tab_size];
	BICYCL::QFI *tab2 = new BICYCL::QFI[tab_size];

	BICYCL::nupow_precomp(Cl, tab1, tab2, f, bitlen);
	BICYCL::QFI r;

	//Time this using chrono
	auto start = std::chrono::high_resolution_clock::now();
	for (size_t i = 0; i < niter; i++) {
		BICYCL::nupow_omp_2t(Cl, r, f, exp, bitlen, BICYCL::TABLE_W, tab1, tab2);
		f = r;
	}
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff = end - start;
	std::cout << "nupow_precomp time per op: " << diff.count() / niter << " s\n";
}

// Benchmark BICYCL MSM
void bench_msm_bicycl(long seed, size_t npoints = 8, size_t bitlen = 128) {
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));

	// Generate random base points
	std::vector<BICYCL::QFI> P(npoints);
	for (size_t i = 0; i < npoints; i++) {
		BICYCL::Mpz prime;
		while (true) {
			prime = randgen.random_prime(64);
			int kronecker = Cl.discriminant().kronecker(prime);
			if (kronecker == 1)
				break;
		}
		P[i] = Cl.primeform(prime);
	}

	// Random scalars
	std::vector<BICYCL::Mpz> a(npoints);
	for (size_t i = 0; i < npoints; i++)
		a[i] = randgen.random_mpz_2exp(bitlen);

	// Benchmark MSM
	BICYCL::QFI msm_res;
	auto start = std::chrono::high_resolution_clock::now();
	Cl.nupow(msm_res, P, a, 7);
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff = end - start;
	std::cout << "BICYCL MSM time: " << diff.count() << " s\n";
}

// Benchmark msm_pipp_precomp
void bench_msm_pipp_precomp(long seed, size_t npoints = 8, size_t bitlen = 128) {
    BICYCL::ClassGroup Cl = sample_group(seed);
    BICYCL::RandGen randgen;
    randgen.set_seed(BICYCL::Mpz(seed + 1));

    // Generate random base points
    std::vector<BICYCL::QFI> P(npoints);
    for (size_t i = 0; i < npoints; i++) {
        BICYCL::Mpz prime;
		// Sample random prime with kronecker(disc, p) = 1
        while (true) {
            prime = randgen.random_prime(64);
			int kronecker = Cl.discriminant().kronecker(prime);
            if (kronecker == 1)
				break;
        }
        P[i] = Cl.primeform(prime);
    }

    // Random scalars
    std::vector<BICYCL::Mpz> a(npoints);
    for (size_t i = 0; i < npoints; i++)
        a[i] = randgen.random_mpz_2exp(bitlen);

    // MSM parameters
    size_t c = 12; // window size (can be tuned)
    size_t q = (1UL << c);
    size_t h = (size_t)ceil(bitlen / log2(q));

    // Precomputation table
    std::vector<BICYCL::QFI> tab(npoints * h);
    BICYCL::msm_precomp(Cl, tab.data(), P.data(), npoints, bitlen, c);

    // Benchmark msm_pipp
    BICYCL::QFI msm_res;
    auto start = std::chrono::high_resolution_clock::now();
    BICYCL::msm_pipp(Cl, msm_res, npoints, P.data(), a.data(), bitlen, c, tab.data());
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;

    std::cout << "msm_pipp time: " << diff.count() << " s\n";
}

// --------------------------------------------------------------
// Testing functions
// --------------------------------------------------------------

// Test nupow with precomputation
void test_nupow_precomp(long seed, size_t bitlen, size_t ntests = 10) {
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::QFI f = Cl.primeform(BICYCL::Mpz(3ul));

	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed+1));

	// Precomputation
	size_t tab_size = 1ULL << BICYCL::TABLE_W;
	BICYCL::QFI *tab1 = new BICYCL::QFI[tab_size];
	BICYCL::QFI *tab2 = new BICYCL::QFI[tab_size];

	BICYCL::nupow_precomp(Cl, tab1, tab2, f, bitlen);

	for (size_t i = 0; i < ntests; i++) {
		BICYCL::QFI r, r_check;
		BICYCL::Mpz exp = randgen.random_mpz_2exp(bitlen);
		BICYCL::nupow_omp_2t(Cl, r, f, exp, bitlen, BICYCL::TABLE_W, tab1, tab2);
		
		Cl.nupow(r_check, f, exp);
		if (!(r == r_check)) {
			std::cout << "exp: " << exp << "\n";
			std::cout << "r: " << r << "\n";
			std::cout << "r_check: " << r_check << "\n";
			std::cout << "test_nupow_precomp failed on test " << i << "\n";
			exit(1);
		}
	}
}

// Test MSM
void test_msm_bicycl(long seed, size_t npoints = 8, size_t bitlen = 128, size_t ntests = 5) {
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));

	// Generate random base points
	std::vector<BICYCL::QFI> P(npoints);
	for (size_t i = 0; i < npoints; i++) {
		BICYCL::Mpz prime;
		while (true) {
			prime = randgen.random_prime(64);
			int kronecker = Cl.discriminant().kronecker(prime);
			if (kronecker == 1)
				break;
		}
		P[i] = Cl.primeform(prime);
	}

	for (size_t t = 0; t < ntests; t++) {
		// Random scalars
		std::vector<BICYCL::Mpz> a(npoints);
		for (size_t i = 0; i < npoints; i++)
			a[i] = randgen.random_mpz_2exp(bitlen);

		// Precomp
		// MSM parameters
		size_t c = 12; // window size (can be tuned)
		size_t q = (1UL << c);
		size_t h = (size_t)ceil(bitlen / log2(q));

		// Precomputation table
		std::vector<BICYCL::QFI> tab(npoints * h);
		BICYCL::msm_precomp(Cl, tab.data(), P.data(), npoints, bitlen, c);

		BICYCL::QFI msm_res, msm_res_check;
		BICYCL::msm_pipp(Cl, msm_res, npoints, P.data(), a.data(), bitlen, c, tab.data());

		// Naive MSM for checking
		Cl.nupow(msm_res_check, P, a, 7);

		if (!(msm_res == msm_res_check)) {
			std::cout << "test_msm_bicycl failed on test " << t << "\n";
			exit(1);
		}
	}
}

// PoE proof
void test_poe_proof() {
	long seed = 42;
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::QFI g = Cl.primeform(BICYCL::Mpz(3ul));

	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));
	BICYCL::Mpz x = randgen.random_mpz_2exp(256);

	BICYCL::QFI w;
	Cl.nupow(w, g, x);

	BICYCL::PoEProof poe_proof(Cl, g, 256);
	poe_proof.prove(x, w);

	// Verify the proof
	if (!poe_proof.verify()) {
		std::cout << "PoE proof verification failed\n";
		exit(1);
	}
}

// ZKPoKRep proof
void test_zkpokrep_proof() {
	long seed = 42;
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::QFI g = Cl.primeform(BICYCL::Mpz(3ul));

	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));
	BICYCL::Mpz x = randgen.random_mpz_2exp(256);

	BICYCL::QFI w;
	Cl.nupow(w, g, x);

	BICYCL::ZKPoKRePProof zkpokrep_proof(Cl, g, 1792);
	zkpokrep_proof.prove(randgen, x, w);

	// Verify the proof
	if (!zkpokrep_proof.verify()) {
		std::cout << "ZKPoKRep proof verification failed\n";
		exit(1);
	}
}

// ZKQuad proof
void test_zkquad_proof() {
	long seed = 42;
	BICYCL::ClassGroup Cl = sample_group(seed);
	
	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));

	// Create generators (n+1 generators for n variables)
	// gen[0..n-1] are for the variables, gen[n] is for the quadratic constraint
	size_t n = 2; // 2 variables x_0, x_1
	std::vector<BICYCL::QFI> gen(n + 1);
	for (size_t i = 0; i <= n; i++) {
		BICYCL::Mpz prime;
		while (true) {
			prime = randgen.random_prime(64);
			int kronecker = Cl.discriminant().kronecker(prime);
			if (kronecker == 1)
				break;
		}
		gen[i] = Cl.primeform(prime);
	}

	// Set max_bitlen: 2000 for first n generators, 4000 for last generator
	std::vector<size_t> max_bitlen(n + 1);
	for (size_t i = 0; i < n; ++i) max_bitlen[i] = 2000;
	max_bitlen[n] = 4000;
	BICYCL::ZKQuadProof zkquad_proof(Cl, gen, max_bitlen);

	// Create random secrets x_0, x_1
	std::vector<BICYCL::Mpz> x(n);
	for (size_t i = 0; i < n; i++) {
		x[i] = randgen.random_mpz_2exp(128);
	}

	// Define quadratic constraint: a_{0,1} * x_0 * x_1 = 0
	// For simplicity, set a_{0,1} = 1 and ensure x_0 * x_1 = 0 by setting x_1 = 0
	x[1] = BICYCL::Mpz(0ul);

	// Compute commitment w = g_0^{x_0} * g_1^{x_1}
	// Only use the first n generators (not gen[n] which is for the constraint)
	BICYCL::QFI w = Cl.one();
	for (size_t i = 0; i < n; i++) {
		BICYCL::QFI tmp;
		Cl.nupow(tmp, gen[i], x[i]);
		Cl.nucomp(w, w, tmp);
	}

	// Define constraint: 1 * x_0 * x_1 = 0
	// Format: tuple<i, j, a_ij> where the constraint is sum_{tuples} a_ij * x_i * x_j = 0
	std::vector<std::tuple<size_t, size_t, BICYCL::Mpz>> constraints;
	constraints.push_back(std::make_tuple(0, 1, BICYCL::Mpz(1ul)));

	zkquad_proof.prove(randgen, x, w, constraints);

	// Verify the proof
	if (!zkquad_proof.verify()) {
		std::cout << "ZKQuad proof verification failed\n";
		exit(1);
	}
}

// ZKQuad2 proof
void test_zkquad2_proof() {
	long seed = 42;
	BICYCL::ClassGroup Cl = sample_group(seed);

	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));

	// m = 2 commitments, n_0 = 2, n_1 = 3
	size_t m_val = 2;
	std::vector<size_t> nt = {2, 3};
	size_t N = *std::max_element(nt.begin(), nt.end()); // N = 3

	// Create N+1 generators
	std::vector<BICYCL::QFI> gen(N + 1);
	for (size_t i = 0; i <= N; i++) {
		BICYCL::Mpz prime;
		while (true) {
			prime = randgen.random_prime(64);
			int kronecker = Cl.discriminant().kronecker(prime);
			if (kronecker == 1)
				break;
		}
		gen[i] = Cl.primeform(prime);
	}

	// max_bitlen: 2000 for variable generators, 4000 for constraint generator
	std::vector<size_t> max_bitlen(N + 1);
	for (size_t i = 0; i < N; ++i) max_bitlen[i] = 2000;
	max_bitlen[N] = 4000;
	BICYCL::ZKQuad2Proof zkquad2_proof(Cl, gen, max_bitlen, nt);

	// Create random secrets x[t][j]
	std::vector<std::vector<BICYCL::Mpz>> x(m_val);
	for (size_t t = 0; t < m_val; t++) {
		x[t].resize(nt[t]);
		for (size_t j = 0; j < nt[t]; j++) {
			x[t][j] = randgen.random_mpz_2exp(128);
		}
	}

	// Define constraint: a^{0,1}_{0,0} = 1, meaning x_{0,0} * x_{1,0} = 0
	// Set x_{1,0} = 0 to satisfy
	x[1][0] = BICYCL::Mpz(0ul);

	// Compute commitments X_t = prod_j g_j^{x_{t,j}}
	std::vector<BICYCL::QFI> Xcomm(m_val);
	for (size_t t = 0; t < m_val; t++) {
		Xcomm[t] = Cl.one();
		for (size_t j = 0; j < nt[t]; j++) {
			BICYCL::QFI tmp;
			Cl.nupow(tmp, gen[j], x[t][j]);
			Cl.nucomp(Xcomm[t], Xcomm[t], tmp);
		}
	}

	// Constraints: (t, t', j, j', a_val)
	std::vector<std::tuple<size_t, size_t, size_t, size_t, BICYCL::Mpz>> constraints;
	constraints.push_back(std::make_tuple(0, 1, 0, 0, BICYCL::Mpz(1ul)));

	zkquad2_proof.prove(randgen, x, Xcomm, constraints);

	if (!zkquad2_proof.verify()) {
		std::cout << "ZKQuad2 proof verification failed\n";
		exit(1);
	}
}

// PoLink proof
void test_polink_proof() {
	long seed = 42;
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::QFI gc = Cl.primeform(BICYCL::Mpz(3ul));

	// Create EC group (P256)
	BICYCL::SecLevel seclevel(128);
	BICYCL::ECGroup EC(seclevel);

	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));
	BICYCL::Mpz x = randgen.random_mpz_2exp(256);

	// Compute wc = gc^x in class group
	BICYCL::QFI wc;
	Cl.nupow(wc, gc, x);

	// Compute wec = gec^(x mod ord) in EC group
	BICYCL::ECPoint wec(EC);
	BICYCL::Mpz x_mod = x;
	BICYCL::Mpz::mod(x_mod, x, EC.order());
	EC.scal_mul_gen(wec, BICYCL::BN(x_mod));

	BICYCL::PoLinkProof polink_proof(Cl, gc, EC, 1792);
	polink_proof.prove(randgen, x, wc, EC, wec);

	// Verify the proof
	if (!polink_proof.verify(EC)) {
		std::cout << "PoLink proof verification failed\n";
		exit(1);
	}
}

// SchnorrEC proof
void test_schnorrec_proof() {
	long seed = 42;
	
	// Create EC group (P256)
	BICYCL::SecLevel seclevel(128);
	BICYCL::ECGroup EC(seclevel);

	BICYCL::SchnorrECProof schnorrec_proof(EC);

	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));
	BICYCL::Mpz x = randgen.random_mpz(EC.order());

	// Compute wec = gec^x
	BICYCL::ECPoint wec(EC);
	EC.scal_mul_gen(wec, BICYCL::BN(x));

	schnorrec_proof.prove(randgen, x, EC, wec);

	// Verify the proof
	if (!schnorrec_proof.verify(EC)) {
		std::cout << "SchnorrEC proof verification failed\n";
		exit(1);
	}
}

// --------------------------------------------------------------
// Benchmark proof functions
// --------------------------------------------------------------

// Benchmark PoE proof
void bench_poe_proof(long seed, size_t niter = 100) {
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::QFI g = Cl.primeform(BICYCL::Mpz(3ul));

	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));

	// Prepare test data
	std::vector<BICYCL::Mpz> x_values(niter);
	std::vector<BICYCL::QFI> w_values(niter);
	for (size_t i = 0; i < niter; i++) {
		x_values[i] = randgen.random_mpz_2exp(400);
		Cl.nupow(w_values[i], g, x_values[i]);
	}

	// Benchmark prove
	BICYCL::PoEProof poe_proof(Cl, g, 400);
	auto start = std::chrono::high_resolution_clock::now();
	for (size_t i = 0; i < niter; i++) {
		poe_proof.prove(x_values[i], w_values[i]);
	}
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff = end - start;
	std::cout << "PoE proof (prove) time per op: " << diff.count() / niter << " s\n";
}

// Benchmark ZKPoKRep proof
void bench_zkpokrep_proof(long seed, size_t niter = 100) {
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::QFI g = Cl.primeform(BICYCL::Mpz(3ul));

	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));

	// Prepare test data
	std::vector<BICYCL::Mpz> x_values(niter);
	std::vector<BICYCL::QFI> w_values(niter);
	for (size_t i = 0; i < niter; i++) {
		x_values[i] = randgen.random_mpz_2exp(400);
		Cl.nupow(w_values[i], g, x_values[i]);
	}

	// Create proof object with precomputation (outside timing loop)
	BICYCL::ZKPoKRePProof zkpokrep_proof(Cl, g, 4000);

	// Benchmark prove
	auto start = std::chrono::high_resolution_clock::now();
	for (size_t i = 0; i < niter; i++) {
		zkpokrep_proof.prove(randgen, x_values[i], w_values[i]);
	}
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff = end - start;
	std::cout << "ZKPoKRep proof (prove) time per op: " << diff.count() / niter << " s\n";
}

// Benchmark ZKQuad proof
void bench_zkquad_proof(long seed, size_t n = 2, size_t niter = 100) {
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));

	// Create generators
	std::vector<BICYCL::QFI> gen(n + 1);
	for (size_t i = 0; i <= n; i++) {
		BICYCL::Mpz prime;
		while (true) {
			prime = randgen.random_prime(64);
			int kronecker = Cl.discriminant().kronecker(prime);
			if (kronecker == 1)
				break;
		}
		gen[i] = Cl.primeform(prime);
	}

	// Prepare test data
	std::vector<std::vector<BICYCL::Mpz>> x_values(niter);
	std::vector<BICYCL::QFI> w_values(niter);
	std::vector<std::tuple<size_t, size_t, BICYCL::Mpz>> constraints;
	constraints.push_back(std::make_tuple(0, 1, BICYCL::Mpz(1ul)));

	for (size_t i = 0; i < niter; i++) {
		x_values[i].resize(n);
		for (size_t j = 0; j < n; j++) {
			x_values[i][j] = randgen.random_mpz_2exp(400);
		}
		// Set constraint: x_0 * x_1 = 0
		x_values[i][1] = BICYCL::Mpz(0ul);

		// Compute commitment
		w_values[i] = Cl.one();
		for (size_t j = 0; j < n; j++) {
			BICYCL::QFI tmp;
			Cl.nupow(tmp, gen[j], x_values[i][j]);
			Cl.nucomp(w_values[i], w_values[i], tmp);
		}
	}

	// Create proof object (outside timing loop)
	// Set max_bitlen: 2000 for first n generators, 4000 for last generator
	std::vector<size_t> max_bitlen(n + 1);
	for (size_t i = 0; i < n; ++i) max_bitlen[i] = 2000;
	max_bitlen[n] = 4000;
	BICYCL::ZKQuadProof zkquad_proof(Cl, gen, max_bitlen);

	// Benchmark prove
	auto start = std::chrono::high_resolution_clock::now();
	for (size_t i = 0; i < niter; i++) {
		zkquad_proof.prove(randgen, x_values[i], w_values[i], constraints);
	}
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff = end - start;
	std::cout << "ZKQuad proof (prove) time per op: " << diff.count() / niter << " s\n";
}

// Benchmark ZKQuad2 proof
void bench_zkquad2_proof(long seed, size_t m_val = 2, size_t max_n = 3, size_t niter = 100) {
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));

	// nt[t] = max_n for all t
	std::vector<size_t> nt(m_val, max_n);
	size_t N = max_n;

	// Create N+1 generators
	std::vector<BICYCL::QFI> gen(N + 1);
	for (size_t i = 0; i <= N; i++) {
		BICYCL::Mpz prime;
		while (true) {
			prime = randgen.random_prime(64);
			int kronecker = Cl.discriminant().kronecker(prime);
			if (kronecker == 1)
				break;
		}
		gen[i] = Cl.primeform(prime);
	}

	// Prepare test data
	std::vector<std::vector<std::vector<BICYCL::Mpz>>> x_values(niter);
	std::vector<std::vector<BICYCL::QFI>> X_values(niter);
	// Constraint: a^{0,1}_{0,0} = 1, meaning x_{0,0} * x_{1,0} = 0
	std::vector<std::tuple<size_t, size_t, size_t, size_t, BICYCL::Mpz>> constraints;
	constraints.push_back(std::make_tuple(0, 1, 0, 0, BICYCL::Mpz(1ul)));

	for (size_t i = 0; i < niter; i++) {
		x_values[i].resize(m_val);
		X_values[i].resize(m_val);
		for (size_t t = 0; t < m_val; t++) {
			x_values[i][t].resize(nt[t]);
			for (size_t j = 0; j < nt[t]; j++) {
				x_values[i][t][j] = randgen.random_mpz_2exp(400);
			}
		}
		// Set x_{1,0} = 0 to satisfy constraint
		x_values[i][1][0] = BICYCL::Mpz(0ul);

		// Compute commitments
		for (size_t t = 0; t < m_val; t++) {
			X_values[i][t] = Cl.one();
			for (size_t j = 0; j < nt[t]; j++) {
				BICYCL::QFI tmp;
				Cl.nupow(tmp, gen[j], x_values[i][t][j]);
				Cl.nucomp(X_values[i][t], X_values[i][t], tmp);
			}
		}
	}

	// Create proof object (outside timing loop)
	std::vector<size_t> max_bitlen(N + 1);
	for (size_t i = 0; i < N; ++i) max_bitlen[i] = 2000;
	max_bitlen[N] = 4000;
	BICYCL::ZKQuad2Proof zkquad2_proof(Cl, gen, max_bitlen, nt);

	// Benchmark prove
	auto start = std::chrono::high_resolution_clock::now();
	for (size_t i = 0; i < niter; i++) {
		zkquad2_proof.prove(randgen, x_values[i], X_values[i], constraints);
	}
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff = end - start;
	std::cout << "ZKQuad2 proof (prove) time per op: " << diff.count() / niter << " s\n";
}

// Benchmark PoLink proof
void bench_polink_proof(long seed, size_t niter = 100) {
	BICYCL::ClassGroup Cl = sample_group(seed);
	BICYCL::QFI gc = Cl.primeform(BICYCL::Mpz(3ul));

	BICYCL::SecLevel seclevel(128);
	BICYCL::ECGroup EC(seclevel);

	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));

	// Prepare test data
	std::vector<BICYCL::Mpz> x_values(niter);
	std::vector<BICYCL::QFI> wc_values(niter);
	std::vector<BICYCL::ECPoint> wec_values;
	wec_values.reserve(niter);

	for (size_t i = 0; i < niter; i++) {
		x_values[i] = randgen.random_mpz_2exp(400);
		Cl.nupow(wc_values[i], gc, x_values[i]);

		BICYCL::Mpz x_mod = x_values[i];
		BICYCL::Mpz::mod(x_mod, x_values[i], EC.order());
		wec_values.emplace_back(EC);
		EC.scal_mul_gen(wec_values.back(), BICYCL::BN(x_mod));
	}

	// Create proof object with precomputation (outside timing loop)
	BICYCL::PoLinkProof polink_proof(Cl, gc, EC, 1792);

	// Benchmark prove
	auto start = std::chrono::high_resolution_clock::now();
	for (size_t i = 0; i < niter; i++) {
		polink_proof.prove(randgen, x_values[i], wc_values[i], EC, wec_values[i]);
	}
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff = end - start;
	std::cout << "PoLink proof (prove) time per op: " << diff.count() / niter << " s\n";
}

// Benchmark SchnorrEC proof
void bench_schnorrec_proof(long seed, size_t niter = 100) {
	BICYCL::SecLevel seclevel(128);
	BICYCL::ECGroup EC(seclevel);

	BICYCL::RandGen randgen;
	randgen.set_seed(BICYCL::Mpz(seed + 1));

	// Prepare test data
	std::vector<BICYCL::Mpz> x_values(niter);
	std::vector<BICYCL::ECPoint> wec_values;
	wec_values.reserve(niter);

	for (size_t i = 0; i < niter; i++) {
		x_values[i] = randgen.random_mpz(EC.order());
		wec_values.emplace_back(EC);
		EC.scal_mul_gen(wec_values.back(), BICYCL::BN(x_values[i]));
	}

	// Create proof object (outside timing loop)
	BICYCL::SchnorrECProof schnorrec_proof(EC);

	// Benchmark prove
	auto start = std::chrono::high_resolution_clock::now();
	for (size_t i = 0; i < niter; i++) {
		schnorrec_proof.prove(randgen, x_values[i], EC, wec_values[i]);
	}
	auto end = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> diff = end - start;
	std::cout << "SchnorrEC proof (prove) time per op: " << diff.count() / niter << " s\n";
}

// --------------------------------------------------------------
// Test and bench
// --------------------------------------------------------------
void main_test_func(){
    std::cout << "Testing...\n";

	test_nupow_precomp(42, 2000, 5);
	test_msm_bicycl(42, 8, 128, 5);
	test_poe_proof();
	test_zkpokrep_proof();
	test_zkquad_proof();
	test_zkquad2_proof();
	test_polink_proof();
	test_schnorrec_proof();

	std::cout << "Tests done.\n";
}

void main_bench_func(){
	std::cout << "Benchmarking...\n";

	std::cout << "\n=== Operation Benchmarks ===\n";
	bench_nudupl(42);
	bench_nupow_bicycl(42, 256);
	bench_nupow_precomp(42, 400);
	bench_msm_bicycl(42, 1000, 256);
	bench_msm_pipp_precomp(42, 7000, 350);

	std::cout << "\n=== Proof Benchmarks ===\n";
	bench_poe_proof(42, 100);
	bench_zkpokrep_proof(42, 100);
	bench_zkquad_proof(42, 5, 100);
	bench_zkquad2_proof(42, 2, 3, 100);
	bench_polink_proof(42, 100);
	bench_schnorrec_proof(42, 100);
	
	std::cout << "Benchmarking done.\n";
}