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

// --------------------------------------------------------------
// Test and bench
// --------------------------------------------------------------
void main_test_func(){
    std::cout << "Testing...\n";
	test_nupow_precomp(42, 256, 5);
	test_msm_bicycl(42, 8, 128, 5);
	std::cout << "Tests done.\n";
}

void main_bench_func(){
	std::cout << "Benchmarking...\n";
	bench_nudupl(42);
	// bench_nupow_bicycl(42, 256);
	// bench_nupow_precomp(42, 400);
	// bench_msm_bicycl(42, 1000, 256);
	// bench_msm_pipp_precomp(42, 7000, 350);
	std::cout << "Benchmarking done.\n";
}