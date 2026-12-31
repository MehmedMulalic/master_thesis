#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <sycl/sycl.hpp>
#include "SyclMethods.hpp"
#include "SolverMethods.hpp"
#include "Common.hpp"
namespace {
sycl::queue make_queue() {
    auto on_error = [](sycl::exception_list errors) {
        for (auto error : errors) std::rethrow_exception(error);
    };
    sycl::queue q{sycl::gpu_selector_v, on_error, sycl::property_list{
        sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};

    gpu_selector(q.get_device());
    if (q.get_device().get_info<sycl::info::device::max_work_group_size>() < TPB)
        throw std::runtime_error("SYCL requires a " + std::to_string(TPB) + "-thread work group");
    return q;
}

std::size_t grid_count(std::size_t n) {
    if (n < 2 || n > INT_MAX / n / n)
        throw std::invalid_argument("Grid size must be >= 2 and its cube must fit a signed 32-bit index");
    return n*n*n;
}

struct FreeUSM { // USM Deleter
    sycl::queue& q;
    void operator()(void* p) const {
        q.wait();
        sycl::free(p, q);
    }
};

template<class T>
using DevicePtr = std::unique_ptr<T, FreeUSM>;

template<class T>
DevicePtr<T> allocate(sycl::queue& q, std::size_t count) {
    auto* p = sycl::malloc_device<T>(count, q);
    if (!p) throw std::bad_alloc();
    return DevicePtr<T>(p, FreeUSM{q});
}

sycl::nd_range<1> work_range(std::size_t count) {
    return {sycl::range<1>(GET_BLOCKS(count) * TPB), sycl::range<1>(TPB)};
}

template<class Kernel>
sycl::event launch(sycl::queue& q, std::size_t count, Kernel kernel) {
    return q.parallel_for(work_range(count), [=](sycl::nd_item<1> item) {
        const auto idx = item.get_global_id(0);
        if (idx < count) kernel(idx);
    });
}

double elapsed_ms(sycl::event first, sycl::event last) {
    last.wait_and_throw();
    const auto start = first.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto end = last.get_profiling_info<sycl::info::event_profiling::command_end>();
    return (end - start) * 1e-6;
}

double total_sum(sycl::queue& q, const double* u, std::size_t count) {
    auto result = allocate<double>(q, 1);
    auto sum = sycl::reduction(result.get(), sycl::plus<double>(),
        sycl::property::reduction::initialize_to_identity{});
    q.parallel_for(work_range(count), sum, [=](sycl::nd_item<1> item, auto& acc) {
        const auto idx = item.get_global_id(0);
        if (idx < count) acc += u[idx];
    });
    double total;
    q.memcpy(&total, result.get(), sizeof(total)).wait_and_throw();
    return total;
}
} // namespace

void init_u0(sycl::queue& queue, double* u0, double Lx, int nx, double A, double x0, double sigma_initial) {
    const std::size_t N = std::size_t(nx) * nx * nx;
    const auto blocks = GET_BLOCKS(N);

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(blocks * TPB),
                sycl::range<1>(TPB)
            ),
            [=](sycl::nd_item<1> item) {
                const auto idx = item.get_global_id(0);
                if (idx >= N) return;

                const int k = idx % nx;
                const int j = (idx / nx) % nx;
                const int i = idx / (nx * nx);

                const double delta = Lx / (nx-1);
                const double dx = i*delta - x0;
                const double dy = j*delta - x0;
                const double dz = k*delta - x0;

                u0[idx] = A * sycl::exp(
                    -(dx*dx + dy*dy + dz*dz) /
                    (2.0 * sigma_initial * sigma_initial)
                );
            }
        );
    });
}

HeatParams init_heat_equation(const ParsedArgs& args, sycl::queue& queue, bool stability=true) {
    const std::size_t nx = args.grid_size;
    if (nx < 2) throw std::invalid_argument("Grid size must be at least 2");
    HeatParams params;
    
    double A = 100.0;                       // Peak temperature (°C)
    double sigma_initial = 0.2;             // Initial width (metres)

    double x0 = 0.5;                        // Center
    double Lx = 1.0;                        // Domain limit (metres)

    double dx = Lx / (args.grid_size-1);    // Grid spacing
    double steps = 60.0 * args.t_final / DT;
    if (!(steps >= 0.5 && steps < 0x1.0p31 - 0.5))
        throw std::invalid_argument("--t-final must yield between 1 and 2147483647 time steps");

    const int num_steps = static_cast<int>(steps + 0.5);
    printf("Simulation duration: %g min (%d steps)\n\n", args.t_final, num_steps);

    // Stability
    double r = ALPHA * DT / (dx*dx);
    if (r > 1.0 / 6.0 && stability) {
        std::ostringstream msg;
        msg << "Unstable simulation; must be below 0.167. Current r: " << r;
        throw std::runtime_error(msg.str());
    }

    double* d_u0 = sycl::malloc_device<double>(nx * nx * nx, queue);
    if (!d_u0) throw std::bad_alloc();

    // Initial condition (Gaussian bump)
    try {
        init_u0(queue, d_u0, Lx, nx, A, x0, sigma_initial);
        queue.wait_and_throw();
    } catch (...) {
        sycl::free(d_u0, queue);
        throw;
    }
    
    params.num_steps = num_steps;
    params.dx = dx;
    params.d_u0 = d_u0;
    return params;
}

double dot(sycl::queue& q, std::size_t N, const double* A, const double* B) {
    double* device_output = sycl::malloc_device<double>(1, q);

    q.submit([&](sycl::handler& h) {
        auto reduction = sycl::reduction(
            device_output, sycl::plus<double>(),
            sycl::property::reduction::initialize_to_identity{}
        );

        h.parallel_for(
            sycl::range<1>(N), reduction,
            [=](sycl::id<1> id, auto& reducer) {
                reducer += A[id] * B[id];
            }
        );
    });

    double output;
    q.memcpy(&output, device_output, sizeof(double)).wait();

    sycl::free(device_output, q);
    return output;
}

void axpy(sycl::queue& q, std::size_t N, double alpha, const double* X, double* y) {
    q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> id) {
        y[id] += alpha * X[id];
    });
}

int cg(sycl::queue& q, int maxiter) {
    // int it = 0;

    // for (; it < maxiter; ++it) {
    //         spmv(q, A, p, Ap);
    //         axpy(q, n, alpha, p, x); // x += alpha * p
    //         axpy(q, n, -alpha, Ap, r); // r -= alpha * Ap
    // }

    /*
    r = b - A@x
    if prec is not None:
        u = prec@r
    else:
        u = r.copy()
    p = u.copy()
    ru = (r.T) @ u

    for k in range(maxit):
        res = rel_residual_norm_iter(A, x, b)
        rel_res_vec.append(res)
        if res < tol:
            break

        Ap = A@p
        alpha = ru / (p.T @ Ap)
        x = x + alpha*p
        r = r - alpha*Ap

        u = prec@r if prec is not None else r.copy()
        ru_new = (r.T) @ u
        beta = ru_new / ru
        p = u + beta*p
        
        ru = ru_new
        iterations += 1
    */

    return 0;
}
/*
* Monte Carlo
*/
SlabResult sycl_monte_carlo(const ParsedArgs& args) {
    auto q = make_queue();
    if (!q.get_device().has(sycl::aspect::atomic64))
        throw std::runtime_error("The Monte Carlo method requires 64-bit atomics");

    const auto particle_count = args.particle_count;
    const auto seed = args.seed;
    const double domain = args.domain, sigma_t = args.sigma_t, p_scatter = args.p_scatter;
    auto storage = allocate<uint64_t>(q, 4);
    auto* counts = storage.get();
    auto simulate = [&]() {
        q.memset(counts, 0, 4 * sizeof(uint64_t));
        return launch(q, particle_count, [=](std::size_t tid) {
            double x = 0.0, mu = 1.0;
            uint64_t steps = 0;
            int outcome;
            for (;;) {
                const auto r = philox4x64_10(tid, steps++, 0, 0, seed, 0);
                const auto s = (-sycl::log(1.0 - uniform64(r.x)) / sigma_t); // Distance
                x += mu * s; // Free flight

                if (x >= domain) { outcome = 0; break; } // Transmission
                if (x < 0.0) { outcome = 1; break; } // Reflection
                if (uniform64(r.y) >= p_scatter) { outcome = 2; break; } // Absorbed/scattered
                mu = 2.0*uniform64(r.z) - 1.0;
            }

            using Atomic = sycl::atomic_ref<uint64_t, sycl::memory_order::relaxed,
                sycl::memory_scope::device, sycl::access::address_space::global_space>;
            Atomic(counts[outcome]).fetch_add(uint64_t{1});
            Atomic(counts[3]).fetch_add(steps);
        });
    };
    simulate().wait_and_throw(); // warm up
    auto event = simulate(); // main
    const double ms = elapsed_ms(event, event);
    uint64_t host[4];
    q.memcpy(host, counts, sizeof(host)).wait_and_throw();
    return {host[0], host[1], host[2], host[3], ms};
}

/*
* Using Conjugate Gradient to solve -d^2u/dx^2 = sin(pi * x) with zero boundary conditions
* whose exact solution is known to be u = sin(pi*x)/pi^2. Initial x is set to 0.
* 1. Build the sparse Laplacian matrix A
* 2. Calculate the solution b
* 3. Iterate until convergence
*/
double sycl_conjugate_gradient(const ParsedArgs& args) {
    // std::cout << "\nProblem size N:           " << args.N;
    // std::cout << "Maximum iteration count:  " << args.maxiter;

    // sycl::queue q{
    //     sycl::gpu_selector_v,
    //     sycl::property_list{sycl::property::queue::enable_profiling{}}
    // };

    // int err = gpu_selector(q);
    // if (err) {
    //     std::exit(EXIT_FAILURE);
    // }

    // double warmup_ms = 0.0;
    // (void)cg_kernel();
    // q.wait();

    // double kernel_ms = 0.0;
    // auto start = std::chrono::steady_clock::now();
    // float x = cg_kernel();
    // auto end = std::chrono::steady_clock::now();

    // double framework_ms = std::chrono::duration<double, std::milli>(end - start).count();

    // std::printf("Estimate:          %.6f\n", x);
    // std::printf("Kernel time:       %.6f ms\n", kernel_ms);
    // std::printf("Framework time:    %.6f ms\n", framework_ms);
    return 0;


    // const size_t X = 4;
    // std::vector<int> result(X*X*X, -1);

    // auto timing = timed_kernel(sycl::range<3>(X,X,X), [&](sycl::id<3> idx) {
    //     size_t x = idx[0];
    //     size_t y = idx[1];
    //     size_t z = idx[2];

    //     size_t linear = x * (X*X) + y * X + z;
    //     result[linear] = static_cast<int>(x * 100 + y * 10 + z);
    // });

    // Check results
    // bool passed = true;

    // for (size_t x = 0; x < X; ++x) {
    //     for (size_t y = 0; y < X; ++y) {
    //         for (size_t z = 0; z < X; ++z) {

    //             size_t linear =
    //                 x * (X * X) +
    //                 y * X +
    //                 z;

    //             int expected =
    //                 static_cast<int>(x * 100 + y * 10 + z);

    //             if (result[linear] != expected) {
    //                 std::cout
    //                     << "FAIL: ("
    //                     << x << ", " << y << ", " << z
    //                     << ") = " << result[linear]
    //                     << ", expected " << expected << '\n';

    //                 passed = false;
    //             }
    //         }
    //     }
    // }

    // std::cout << (passed
    //     ? "SANITY TEST PASSED\n"
    //     : "SANITY TEST FAILED\n");

    // std::cout << "CPU time: "
    //           << timing.cpu_miliseconds
    //           << " ms\n";

    // std::cout << "GPU time: "
    //           << timing.gpu_miliseconds
    //           << " ms\n";

    // return passed ? 0 : 1;
}

/*
* Implementation of the Direct Coulomb Summation.
* Defines atoms as an array of [x, y, z, q] where x, y, z are the position and q is the charge.
* 1. Sample random atom values
* 2. Calculate U = k_e * (Ei qi/ri)
*/
double sycl_dcs(const ParsedArgs& args) {
    const std::size_t n = args.grid_size, count = grid_count(n);
    const std::size_t particles = args.particle_count;
    std::printf("\n");
    std::printf("Grid size:              [%zu, %zu, %zu]\n", n, n, n);
    std::printf("Amount of particles:    %zu\n", particles);

    auto q = make_queue();
    struct Atom { double x, y, z, q; };
    auto storage = allocate<Atom>(q, particles);
    auto potential = allocate<double>(q, count);
    auto* atoms = storage.get();
    auto* U = potential.get();
    const auto seed = args.seed;

    launch(q, particles, [=](std::size_t p) { // Fill atoms
        const auto a = philox_atom64(p, n, seed, 0);
        atoms[p] = {double(a.x), double(a.y), double(a.z), a.q};
    });

    auto solve = [&]() {
        return launch(q, count, [=](std::size_t idx) {
            const double x = idx % n, y = (idx / n) % n, z = idx / (n*n);
            double sum = 0.0;
            for (std::size_t p = 0; p < particles; ++p) {
                const double dx = x - atoms[p].x;
                const double dy = y - atoms[p].y;
                const double dz = z - atoms[p].z;
                const double r2 = dx*dx + dy*dy + dz*dz;
                if (r2 > 0.0) sum += atoms[p].q / sycl::sqrt(r2);
            }
            U[idx] = K_E * sum;
        });
    };
    solve().wait_and_throw();

    auto event = solve();
    std::printf("Runtime: %.3f ms\n", elapsed_ms(event, event));
    return total_sum(q, U, count);
}
double sycl_spectral(const ParsedArgs& args) {
    // std::printf("\nGrid size:          [%d, %d, %d]", args.grid_size, args.grid_size, args.grid_size);

    // sycl::queue q{
    //     sycl::gpu_selector_v,
    //     sycl::property_list{sycl::property::queue::enable_profiling{}}
    // };

    // int err = gpu_selector(q);
    // if (err) {
    //     std::exit(EXIT_FAILURE);
    // }

    // double warmup_ms = 0.0;
    // (void)spectral_kernel();
    // q.wait();

    // double kernel_ms = 0.0;
    // auto start = std::chrono::steady_clock::now();
    // float u = spectral_kernel();
    // auto end = std::chrono::steady_clock::now();

    // double framework_ms = std::chrono::duration<double, std::milli>(end - start).count();

    // std::printf("Estimate:          %.6f\n", u);
    // std::printf("Kernel time:       %.6f ms\n", kernel_ms);
    // std::printf("Framework time:    %.6f ms\n", framework_ms);
    
    return 0;
}

double spmv_kernel(sycl::queue& q, std::size_t N, double* kernel_ms) {
    // double* sum = sycl::malloc_device<double>(1, q);
    
    // sycl::event ev1 = q.submit([&](sycl::handler& h) {
    //     auto reduction = sycl::reduction(
    //         sum, sycl::plus<float>(),
    //         sycl::property::reduction::initialize_to_identity{}
    //     );

    //     h.parallel_for(
    //         sycl::range<1>(N), reduction,
    //         [=](sycl::id<1> id, auto& reducer) {
    //             //
    //     });
    // });


    // sycl::event ev2 = q.submit([&](sycl::handler h) {
    //     h.depends_on(ev1);

    //     h.parallel_for(sycl::range<1>(N), [=]() {

    //     });
    // });
    // ev2.wait();

    // auto t_start = ev2.get_profiling_info<sycl::info::event_profiling::command_start>();
    // auto t_end = ev2.get_profiling_info<sycl::info::event_profiling::command_end>();
    // *kernel_ms = static_cast<double>(t_end - t_start) * 1e-6;

    return 0;
}

/*
* Calculates the sparse matrix vector multiplication y = Ax.
* The kernel utilizes power iteration to increase its duration.
*/
double sycl_spmv(const ParsedArgs& args) {
    // sycl::queue q{
    //     sycl::gpu_selector_v,
    //     sycl::property_list{sycl::property::queue::enable_profiling{}}
    // };

    // int err = gpu_selector(q);
    // if (err) {
    //     std::exit(EXIT_FAILURE);
    // }

    // double warmup_ms = 0.0;
    // (void)spmv_kernel();
    // q.wait();

    // double kernel_ms = 0.0;
    // auto start = std::chrono::steady_clock::now();
    // float y = spmv_kernel();
    // auto end = std::chrono::steady_clock::now();

    // double framework_ms = std::chrono::duration<double, std::milli>(end - start).count();

    // std::printf("Estimate:          %.6f\n", y);
    // std::printf("Kernel time:       %.6f ms\n", kernel_ms);
    // std::printf("Framework time:    %.6f ms\n", framework_ms);

    return 0;
}

/*
* Stencil
*/
double sycl_stencil(const ParsedArgs& args) {
    const std::size_t n = args.grid_size;
    std::printf("\nGrid size:    [%zu, %zu, %zu]\n", n, n, n);

    sycl::queue q{sycl::gpu_selector_v, sycl::property_list{
        sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};

    const auto device = q.get_device();
    gpu_selector(device);


    const std::size_t elementCount = grid_count(n);
    const HeatParams params = init_heat_equation(args, q);
    const double coeff = ALPHA * DT / (params.dx*params.dx);

}
