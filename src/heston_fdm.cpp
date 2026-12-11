#include<algorithm>
#include<vector>
#include<cstddef>
#include<stdexcept>
#include<utility>
#include<cmath>

#include "tridiagonal.hpp"

struct Stencil{
    double lower;
    double diag;
    double upper;
};

double first_derivative(const std::vector<double>&u, int i, double dS){
    return (u[i+1] - u[i-1])/(2.0*dS);
}

double second_derivative(const std::vector<double>&u, int i, double dS){
    return (u[i+1] - 2*u[i] + u[i-1])/(dS*dS);
}

double stock_operator(const std::vector<double>&u, int i, double dS, double S, double v, double r, double q){
    double delta = first_derivative(u,i,dS);
    double gamma = second_derivative(u,i,dS);

    return 0.5*v*S*S*gamma + (r-q)*S*delta - 0.5*r*u[i];
}

Stencil stock_stencil(double S, double v, double dS, double r, double q){
    double diffusion = 0.5*v*S*S/(dS*dS);
    double drift = (r-q)*S/(2.0*dS);

    return {
        diffusion - drift,//lower
        -2.0*diffusion - 0.5*r,//diag
        diffusion+drift//upper
    };
}

double variance_operator(const std::vector<double>& u, int j, double dv,
                         double v, double xi, double kappa, double theta,
                         double r) {
    double u_v  = first_derivative(u, j, dv);
    double u_vv = second_derivative(u, j, dv);

    return 0.5*xi*xi*v*u_vv + kappa*(theta-v)*u_v - 0.5*r*u[j];
}


Stencil variance_stencil(double v, double dv, double xi, double kappa, double theta, double r){
    double diffusion = 0.5*xi*xi*v/(dv*dv);
    double drift = kappa*(theta-v)/(2.0*dv);

    return {
        diffusion - drift,
        -2.0*diffusion - 0.5*r,
        diffusion + drift
    };
}

Stencil implicit_row(const Stencil&w, double k){
    return {
        -k*w.lower,
        1.0-k*w.diag,
        -k*w.upper
    };
}

heston::TridiagonalLU build_stock_line(std::size_t ns, double dS, double v, double r, double q, double k){
    if(ns < 3){
        throw std::invalid_argument("Stock grid needs >=3 points");
    }

    std::vector<double> lower(ns-1,0.0);
    std::vector<double> diag(ns,0.0);
    std::vector<double> upper(ns-1,0.0);

    diag.front() = 1.0;
    diag.back() = 1.0;

    for(std::size_t i = 1 ; i < ns-1; ++i){
        double S = i*dS;
        Stencil w = stock_stencil(S,v,dS,r,q);
        Stencil row = implicit_row(w,k);

        lower[i-1] = row.lower;
        diag[i] = row.diag;
        upper[i] = row.upper;
    }

    return heston::TridiagonalLU(
        std::move(lower),std::move(diag),std::move(upper)
    );
}

heston::TridiagonalLU build_variance_line(std::size_t nv, double dv, double xi, double kappa, double theta, double r, double k){
    if (nv < 3) {
        throw std::invalid_argument("Variance grid needs at least 3 points");
    }

    std::vector<double> lower(nv - 1, 0.0);
    std::vector<double> diag(nv, 0.0);
    std::vector<double> upper(nv - 1, 0.0);

    // First row: evolve the variance PDE at v = 0.
    double a = kappa * theta / dv;
    Stencil zero_variance{0.0, -a - 0.5 * r, a};
    Stencil first = implicit_row(zero_variance, k);
    diag[0]  = first.diag;
    upper[0] = first.upper;

    for (std::size_t j = 1; j < nv - 1; ++j) {
        double v = j * dv;
        Stencil w = variance_stencil(v, dv, xi, kappa, theta, r);
        Stencil row = implicit_row(w, k);

        lower[j - 1] = row.lower;
        diag[j]      = row.diag;
        upper[j]     = row.upper;
    }

    // Last row: u[last] - u[last - 1] = 0.
    lower.back() = -1.0;
    diag.back() = 1.0;

    return heston::TridiagonalLU(
        std::move(lower), std::move(diag), std::move(upper));
}

double first_sweep_rhs_interior(const std::vector<double>& U,
std::size_t ns, std::size_t i, std::size_t j,const Stencil& w, double k) {
    std::size_t p = j * ns + i;

    double LvU = w.lower * U[p - ns]
               + w.diag  * U[p]
               + w.upper * U[p + ns];

    return U[p] + k * LvU;
}

double call_upper_boundary(double Smax, double strike, double r, double q, double tau) {
    return Smax * std::exp(-q * tau) - strike * std::exp(-r * tau);
}

std::vector<double> first_sweep(
    const std::vector<double>& U,
    const std::vector<heston::TridiagonalLU>& stock_lines,
    std::size_t ns, std::size_t nv,
    double dS, double dv,
    double strike, double r, double q,
    double xi, double kappa, double theta,
    double tau, double dt)
{
    if (ns < 3 || nv < 3 || U.size() != ns * nv ||
        stock_lines.size() < nv - 1) {
        throw std::invalid_argument("Invalid grid or stock lines in first_sweep");
    }

    const double k = 0.5 * dt;
    const double Smax = (ns - 1) * dS;

    const double g_old = call_upper_boundary(Smax, strike, r, q, tau);
    const double g_new = call_upper_boundary(Smax, strike, r, q, tau + dt);

    const double right_boundary =
        0.5 * ((1.0 - 0.5 * k * r) * g_old
             + (1.0 + 0.5 * k * r) * g_new);

    std::vector<double> Y(U.size());
    std::vector<double> rhs(ns);

    for (std::size_t j = 0; j < nv - 1; ++j) {
        rhs.front() = 0.0;
        rhs.back() = right_boundary;

        if (j == 0) {
            // At v = 0, use the forward difference into row 1.
            for (std::size_t i = 1; i < ns - 1; ++i) {
                const double u = U[i];
                const double u_v = (U[ns + i] - u) / dv;
                const double LvU = kappa * theta * u_v - 0.5 * r * u;

                rhs[i] = u + k * LvU;
            }
        } else {
            const double v = j * dv;
            const Stencil w = variance_stencil(v, dv, xi, kappa, theta, r);

            for (std::size_t i = 1; i < ns - 1; ++i) {
                rhs[i] = first_sweep_rhs_interior(U, ns, i, j, w, k);
            }
        }

        // Solve this stock row. The solution overwrites rhs.
        stock_lines[j].solve_in_place(rhs);
        std::copy(rhs.begin(), rhs.end(), Y.begin() + j * ns);
    }

    // At v = vmax, zero slope means the last row equals the row below.
    std::copy_n(Y.begin() + (nv - 2) * ns, ns, Y.begin() + (nv - 1) * ns);

    return Y;
}

std::vector<double> second_sweep(
    const std::vector<double>& Y,
    const heston::TridiagonalLU& variance_line,
    std::size_t ns, std::size_t nv,
    double dS, double dv,
    double strike, double r, double q,
    double tau, double dt)
{
    if (ns < 3 || nv < 3 || Y.size() != ns * nv) {
        throw std::invalid_argument("Invalid grid in second_sweep");
    }

    const double k = 0.5 * dt;
    const double Smax = (ns - 1) * dS;
    const double right_boundary =
        call_upper_boundary(Smax, strike, r, q, tau + dt);

    std::vector<double> Unew(Y.size());
    std::vector<double> rhs(nv);

    // The stock boundaries are known at the end of the time step.
    for (std::size_t j = 0; j < nv; ++j) {
        Unew[j * ns] = 0.0;
        Unew[j * ns + ns - 1] = right_boundary;
    }

    // Solve one variance column for each interior stock price.
    for (std::size_t i = 1; i < ns - 1; ++i) {
        const double S = i * dS;

        for (std::size_t j = 0; j < nv - 1; ++j) {
            const double v = j * dv;
            const std::size_t p = j * ns + i;
            const Stencil w = stock_stencil(S, v, dS, r, q);

            const double LsY = w.lower * Y[p - 1]
                             + w.diag  * Y[p]
                             + w.upper * Y[p + 1];

            rhs[j] = Y[p] + k * LsY;
        }

        // Last matrix row enforces Unew[last] - Unew[last - 1] = 0.
        rhs.back() = 0.0;

        variance_line.solve_in_place(rhs);

        for (std::size_t j = 0; j < nv; ++j) {
            Unew[j * ns + i] = rhs[j];
        }
    }

    return Unew;
}

std::vector<double> solve_heston_pr(
    std::size_t ns, std::size_t nv, std::size_t nt, double Smax, double vmax, double T, double strike, double r, double q, double xi, double kappa, double theta
){
    if(ns<3||nv<3||nt==0||Smax <= 0.0 || vmax <= 0.0 || T<0.0){
        throw std::invalid_argument("Invalid PR grid or maturity");
    }

    const double dS = Smax/(ns-1);
    const double dv = vmax/(nv-1);
    const double dt = T/nt;
    const double k = 0.5*dt;

    //at tau = 0, every var row has the same call payoff 
    std::vector<double>U(ns*nv);
    for(std::size_t j = 0 ; j < nv ; ++j){
        for(std::size_t i = 0 ; i < ns ; ++i){
            U[j*ns + i] = std::max(i*dS-strike,0.0);
        }
    }

    if(T == 0.0){
        return U;
    }


    //each var level has its own stock matrix 
    //top row copied in first sweep so no matrix needed 

    std::vector<heston::TridiagonalLU> stock_lines;
    stock_lines.reserve(nv-1);

    for(std::size_t j = 0 ; j < nv - 1; ++j){
        stock_lines.push_back(build_stock_line(ns,dS,j*dv,r,q,k));
    }

    // All interior stock columns share one variance matrix.
    const auto variance_line =
        build_variance_line(nv, dv, xi, kappa, theta, r, k);

    for (std::size_t n = 0; n < nt; ++n) {
        const double tau = n * dt;

        auto Y = first_sweep(U, stock_lines, ns, nv, dS, dv,
                             strike, r, q, xi, kappa, theta, tau, dt);

        U = second_sweep(Y, variance_line, ns, nv, dS, dv,
                         strike, r, q, tau, dt);
    }

    return U;
}

double interpolate_price(const std::vector<double>& U,
                         std::size_t ns, std::size_t nv,
                         double Smax, double vmax,
                         double S0, double v0) {
    if (ns < 2 || nv < 2 || U.size() != ns * nv) {
        throw std::invalid_argument("Invalid price surface");
    }
    if (Smax <= 0.0 || vmax <= 0.0 ||
        S0 < 0.0 || S0 > Smax || v0 < 0.0 || v0 > vmax) {
        throw std::invalid_argument("Invalid grid or point outside the grid");
    }

    // Convert spot and variance into fractional grid indices.
    double x = (S0 / Smax) * (ns - 1);
    double y = (v0 / vmax) * (nv - 1);

    // Lower-left corner of the cell containing (S0, v0).
    std::size_t i = std::min(static_cast<std::size_t>(x), ns - 2);
    std::size_t j = std::min(static_cast<std::size_t>(y), nv - 2);

    double wx = x - i;  // fraction of the way across the cell
    double wy = y - j;  // fraction of the way up the cell

    std::size_t p = j * ns + i;

    double lower_price = std::lerp(U[p],      U[p + 1],      wx);
    double upper_price = std::lerp(U[p + ns], U[p + ns + 1], wx);

    return std::lerp(lower_price, upper_price, wy);
}