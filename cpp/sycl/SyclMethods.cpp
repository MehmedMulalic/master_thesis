#include <iostream>
#include <memory>
#include <sstream>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>
#include <chrono>
#include <cmath>
#include <string>
#include <sycl/sycl.hpp>

#include "SyclMethods.hpp"
#include "SolverMethods.hpp"
#include "Common.hpp"

void init_u0(sycl::queue& queue, double* u0, double Lx, int nx, double A, double x0, double sigma_initial) {
    const int N = nx * nx * nx;
    const int blocks = GET_BLOCKS(N);

    queue.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(
                sycl::range<1>(blocks),
                sycl::range<1>(TPB)
            ),
            [=](sycl::nd_item<1> item) {
                const int idx = item.get_global_id(0);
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

void spmv(sycl::queue& q, std::size_t N, const CSR& A, const double* x, double* y) {
    q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> id) {
        int i = id[0];
        double sum = 0.0;
        for (int k = A.row_ptr[i]; k < A.row_ptr[i+1]; ++k)
            sum += A.val[k] * x[A.col[k]];
        
        y[i] = sum;
    });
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

// float mc_kernel(sycl::queue& q, std::uint64_t seed, std::size_t N,
//                 std::size_t d, float bound, double* kernel_ms) {
//     float* sum = sycl::malloc_device<float>(1, q);

//     sycl::event ev = q.submit([&](sycl::handler& h) {
//         auto reduction = sycl::reduction(
//             sum, sycl::plus<float>(),
//             sycl::property::reduction::initialize_to_identity{}
//         );
        
//         h.parallel_for(
//             sycl::range<1>(N), reduction,
//             [=](sycl::id<1> id, auto& reducer) {
//                 std::uint64_t state = splitmix64(seed + id[0] * 0x9E3779B97F4A7C15ULL);

//                 float sq_norm = 0.0f;
//                 for (std::size_t i = 0; i < d; ++i) {
//                     state = splitmix64(state);
//                     float u = next_float(state);
//                     float v = -bound + 2.0f * bound * u;
//                     sq_norm += v * v;
//                 }

//                 acc += sycl::exp(-sq_norm);
//             }
//         );
//     });
//     ev.wait();

//     auto t_start = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
//     auto t_end = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
//     *kernel_ms = static_cast<double>(t_end - t_start) * 1e-6;

//     float host_sum = 0.0f;
//     q.memcpy(&host_sum, sum, sizeof(float)).wait();
//     sycl::free(sum, q);

//     float mean = host_sum / static_cast<float>(N);
//     float volume = std::pow(2.0f * bound, static_cast<float>(d));
//     return volume * mean;
// }

/*
* Monte Carlo integration of the Gaussian integral.
* The theoretical value should converge to pi ** (d / 2) as N approaches infinity.
* 1. Draw samples
* 2. Normalization
* 3. Evaluate f(x_i)
* 4. MC estimator
*/
double sycl_monte_carlo(const ParsedArgs& args) {
    // std::cout << "\nProblem size N:     " << args.N;
    // std::cout << "Dimension d:        " << args.d;

    // sycl::queue q{
    //     sycl::gpu_selector_v,
    //     sycl::property_list{sycl::property::queue::enable_profiling{}}
    // };

    // int err = gpu_selector(q);
    // if (err) {
    //     std::exit(EXIT_FAILURE);
    // }

    // double warmup_ms = 0.0;
    // (void)mc_kernel(q, 42, args.N, args.d, args.bound, &warmup_ms);
    // q.wait();

    // double kernel_ms = 0.0;
    // auto start = std::chrono::steady_clock::now();
    // float I_estimate = mc_kernel(q, 42, args.N, args.d, args.bound, &kernel_ms);
    // auto end = std::chrono::steady_clock::now();

    // double framework_ms = std::chrono::duration<double, std::milli>(end - start).count();

    // std::printf("Estimate:          %.6f\n", I_estimate);
    // std::printf("Kernel time:       %.6f ms\n", kernel_ms);
    // std::printf("Framework time:    %.6f ms\n", framework_ms);
    return 0;
}

double cg_kernel() {
    return 0;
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

float dcs_kernel() {}

/*
* Implementation of the Direct Coulomb Summation.
* Defines atoms as an array of [x, y, z, q] where x, y, z are the position and q is the charge.
* 1. Sample random atom values
* 2. Calculate U = k_e * (Ei qi/ri)
*/
double sycl_dcs(const ParsedArgs& args) {
    // std::printf("\nGrid size:              [%d, %d, %d]\n", args.grid_size, args.grid_size, args.grid_size);
    // std::printf("Amount of particles:    %d\n", args.particle_count);

    // sycl::queue q{
    //     sycl::gpu_selector_v,
    //     sycl::property_list{sycl::property::queue::enable_profiling{}}
    // };

    // int err = gpu_selector(q);
    // if (err) {
    //     std::exit(EXIT_FAILURE);
    // }

    // double warmup_ms = 0.0;
    // (void)dcs_kernel();
    // q.wait();

    // double kernel_ms = 0.0;
    // auto start = std::chrono::steady_clock::now();
    // float q = dcs_kernel();
    // auto end = std::chrono::steady_clock::now();

    // double framework_ms = std::chrono::duration<double, std::milli>(end - start).count();

    // std::printf("Estimate:          %.6f\n", q);
    // std::printf("Kernel time:       %.6f ms\n", kernel_ms);
    // std::printf("Framework time:    %.6f ms\n", framework_ms);
    return 0;
}

float spectral_kernel() {}

/*
*/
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
*/
double sycl_stencil(const ParsedArgs& args) {
    const std::size_t n = args.grid_size;
    std::printf("\nGrid size:    [%zu, %zu, %zu]\n", n, n, n);

    sycl::queue q{sycl::gpu_selector_v, sycl::property_list{
        sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}};

    const auto device = q.get_device();
    gpu_selector(device);


    const std::size_t elementCount = n * n * n;
    const HeatParams params = init_heat_equation(args, q);
    const double coeff = ALPHA * DT / (params.dx*params.dx);

}
