#include<algorithm>
#include<vector>
#include<cstddef>
#include<stdexcept>
#include<utility>
#include<cmath>

#include "fdm.hpp"

struct MixedStencil{
    double upper_right;
    double upper_left;
    double lower_right;
    double lower_left;
};


double mixed_derivative(const std::vector<double>&U, std::size_t ns, std::size_t i, std::size_t j, double dS, double dv){
    const std::size_t p = j*ns + i;
    const double delta_upper = (U[p+1+ns] - U[p-1+ns])/(2*dS);
    const double delta_lower = (U[p + 1 - ns] - U[p - 1 - ns])/(2*dS);

    return (delta_upper - delta_lower)/(2*dv);

}


MixedStencil mixed_stencil(double S, double v, double dS, double dv, double rho, double xi){
    double c = (rho*xi*S*v)/(4*dS*dv);
    double upper_right = c;
    double upper_left = -c;
    double lower_right = -c;
    double lower_left = +c;

    return MixedStencil{
        upper_right,
        upper_left,
        lower_right,
        lower_left
    };
}

double mixed_operator(const std::vector<double>& U,
                      std::size_t ns, std::size_t i, std::size_t j,
                      double dS, double dv, double rho, double xi) {
    const std::size_t p = j * ns + i;  // interior node
    const MixedStencil w = mixed_stencil(i * dS, j * dv, dS, dv, rho, xi);

    // TODO: Return the weighted sum of the four corners around p.
    // Use w.upper_right, w.upper_left, w.lower_right, and w.lower_left.
    return w.upper_right*U[p + ns + 1] + 
            w.upper_left*U[p + ns - 1] + 
            w.lower_right*U[p- ns + 1] + 
            w.lower_left*U[p - ns - 1];
}

double cs_predictor_interior(const std::vector<double>& U,
std::size_t ns, std::size_t i, std::size_t j,
double dS, double dv, double dt,
double r, double q, double xi,
double kappa, double theta, double rho) {
    const std::size_t p = j * ns + i;
    const double S = i * dS;
    const double v = j * dv;

    // TODO: Apply stock_stencil at (S, v) using offsets -1, 0, +1.
    Stencil stock_w = stock_stencil(S,v,dS,r,q);

    double stock_val = stock_w.lower*U[p-1] + stock_w.diag*U[p] + stock_w.upper*U[p+1];

    // TODO: Apply variance_stencil at v using offsets -ns, 0, +ns.

    Stencil var_w = variance_stencil(v,dv,xi,kappa,theta,r);

    double var_val = var_w.lower*U[p-ns] + var_w.diag*U[p] + var_w.upper*U[p+ns];

    // TODO: Call your existing mixed_operator at (i, j).

    double mix_val = mixed_operator(U,ns,i,j,dS,dv,rho,xi);

    // TODO: Return the predicted value at p using the three contributions.

    return U[p] + dt * (stock_val + var_val + mix_val);
}

double cs_predictor_zero_variance(const std::vector<double>& U,
std::size_t ns, std::size_t i,
double dS, double dv, double dt,
double r, double q,double kappa, double theta) {
    const std::size_t p = i;  // j == 0
    const double S = i * dS;

    // TODO: Compute U_S with a centered difference along this row.

    double U_s = (U[p + 1] - U[p-1])/(2*dS);

    // TODO: Compute U_v with a forward difference into row 1.

    double U_v = (U[p+ns] - U[p])/(dv);

    // TODO: Combine the two drift terms and the full discount term.

    double U_t = (r-q)*S*U_s + kappa*theta*U_v - r*U[p];

    // TODO: Return the old price plus dt times that rate of change.

    return U[p] + dt*(U_t);
}

std::vector<double> cs_predictor_surface(
    const std::vector<double>& U,
    std::size_t ns, std::size_t nv,
    double dS, double dv, double dt,
    double r, double q, double xi,
    double kappa, double theta, double rho) {

    std::vector<double> Y0 = U;

    // TODO: Fill the bottom row (j == 0) using cs_predictor_zero_variance.

    for(std::size_t i = 1 ; i < ns - 1 ; ++i){
        Y0[i] = cs_predictor_zero_variance(U,ns,i,dS,dv,dt,r,q,kappa,theta);
    }

    // TODO: Fill the interior rows (1 <= j < nv - 1)
    //       using cs_predictor_interior. Store each result at j * ns + i.

    for(std::size_t j = 1 ; j < nv - 1 ; ++j){
        for(std::size_t i = 1 ; i < ns-1 ; ++i){
            std::size_t p = j*ns + i;
            Y0[p] = cs_predictor_interior(U, ns, i, j,dS, dv, dt, r, q, xi, kappa, theta,rho);
        }
    }

    // TODO: Enforce the zero-slope condition at vmax
    //       by copying the completed row nv - 2 into row nv - 1.

    std::copy_n(Y0.begin() + (nv-2)*ns, ns, Y0.begin() + (nv-1)*ns);

    return Y0;
}


std::vector<double> cs_stock_sweep(
    const std::vector<double>& stage,
    const std::vector<double>& Uold,
    const std::vector<heston::TridiagonalLU>& stock_lines,
    std::size_t ns, std::size_t nv,
    double dS, double dv, double dt,
    double r, double q, double strike, double tau) {

    const double k = 0.5 * dt;
    const double Smax = (ns - 1) * dS;
    const double right_boundary =
        call_upper_boundary(Smax, strike, r, q, tau + dt);

    std::vector<double> result(stage.size());
    std::vector<double> rhs(ns);

    for (std::size_t j = 0; j < nv - 1; ++j) {
        const double v = j * dv;

        // TODO: Set rhs.front() and rhs.back() for this stock row.
        rhs.front() = 0.0;
        rhs.back() = right_boundary;

        for (std::size_t i = 1; i < ns - 1; ++i) {
            const std::size_t p = j * ns + i;
            const double S = i * dS;

            // TODO: Get the stock stencil at (S, v).
            Stencil w = stock_stencil(S,v,dS,r,q);
            // TODO: Apply its three weights to Uold to compute L_S Uold.
            double l_s = w.lower*Uold[p-1] + w.diag*Uold[p] + w.upper*Uold[p+1];
            // TODO: Fill rhs[i] using stage[p] and that contribution.
            rhs[i] = stage[p] - k*l_s;
        }

        // TODO: Solve rhs in place using the factorization for row j.
        stock_lines[j].solve_in_place(rhs);
        // TODO: Copy the solved row into result starting at j * ns.
        std::copy(rhs.begin(),rhs.end(),result.begin() + j*ns);
    }

    // TODO: Copy the completed row nv - 2 into row nv - 1.
    std::copy_n(result.begin() + (ns)*(nv-2), ns, result.begin() + (ns)*(nv-1));
    return result;
}

std::vector<double> cs_variance_sweep(
    const std::vector<double>& stage,
    const std::vector<double>& Uold,
    const heston::TridiagonalLU& variance_line,
    std::size_t ns, std::size_t nv,
    double dS, double dv, double dt,
    double r, double q, double xi, double kappa, double theta,
    double strike, double tau) {

    const double k = 0.5 * dt;
    const double Smax = (ns - 1) * dS;
    const double right_boundary =
        call_upper_boundary(Smax, strike, r, q, tau + dt);

    std::vector<double> result(stage.size());
    std::vector<double> rhs(nv);

    // TODO: For every j, set the left and right stock edges of result.
    for (std::size_t j = 0; j < nv; ++j) {
        result[j * ns] = 0.0;
        result[j * ns + ns - 1] = right_boundary;
    }

    for (std::size_t i = 1; i < ns - 1; ++i) {
        // TODO: Fill rhs[0] using the one-sided variance operator at v = 0.
        rhs[0] = stage[i] - k*(kappa*theta*(Uold[i+ns] - Uold[i])/(dv) - 0.5*r*Uold[i]);

        for (std::size_t j = 1; j < nv - 1; ++j) {
            const std::size_t p = j * ns + i;
            const double v = j * dv;

            // TODO: Apply variance_stencil to Uold at p.
            Stencil w = variance_stencil(v,dv,xi,kappa,theta,r);
            double l_v = Uold[p - ns]*w.lower + Uold[p]*w.diag + Uold[p + ns]*w.upper;
            // TODO: Fill rhs[j] from stage[p] and that contribution.
            rhs[j] = stage[p] - k*l_v;
        }

        // TODO: Set rhs.back() for the zero-slope boundary equation.
        rhs.back() = 0.0;
        // TODO: Solve rhs in place using variance_line.
        variance_line.solve_in_place(rhs);
        // TODO: Write each solved rhs[j] into result[j * ns + i].
        for (std::size_t j = 0; j < nv; ++j) {
            result[j * ns + i] = rhs[j];
        }
    }

    return result;
}

std::vector<double> cs_mixed_correction(
    const std::vector<double>& Y0,
    const std::vector<double>& Y2,
    const std::vector<double>& Uold,
    std::size_t ns, std::size_t nv,
    double dS, double dv, double dt,
    double rho, double xi) {

    const double k = 0.5 * dt;
    std::vector<double> corrected = Y0;

    for (std::size_t j = 1; j < nv - 1; ++j) {
        for (std::size_t i = 1; i < ns - 1; ++i) {
            const std::size_t p = j * ns + i;

            // TODO: Evaluate mixed_operator at (i, j) on Y2.
            double mix_y2 = mixed_operator(Y2,ns,i,j,dS,dv,rho,xi);
            // TODO: Evaluate mixed_operator at (i, j) on Uold.
            double mix_Uold = mixed_operator(Uold,ns,i,j,dS,dv,rho,xi);
            // TODO: Add the correction to corrected[p].

            corrected[p] += k*(mix_y2-mix_Uold);
        }
    }

    // TODO: Copy the corrected row nv - 2 into row nv - 1.

    std::copy_n(corrected.begin() + ns*(nv-2), ns, corrected.begin() + ns*(nv-1));

    return corrected;
}

std::vector<double> cs_step(
    const std::vector<double>& Uold,
    const std::vector<heston::TridiagonalLU>& stock_lines,
    const heston::TridiagonalLU& variance_line,
    std::size_t ns, std::size_t nv,
    double dS, double dv, double dt,
    double r, double q, double xi, double kappa, double theta,
    double rho, double strike, double tau) {

    // TODO: Build Y0 with cs_predictor_surface.
    std::vector<double>Y0 = cs_predictor_surface(Uold,ns,nv,dS,dv,dt,r,q,xi,kappa,theta,rho);

    // TODO: Stock sweep from Y0 -> Y1.
    std::vector<double>Y1 = cs_stock_sweep(Y0,Uold,stock_lines,ns,nv,dS,dv,dt,r,q,strike,tau);
    // TODO: Variance sweep from Y1 -> Y2.
    std::vector<double>Y2 = cs_variance_sweep(Y1,Uold,variance_line,ns,nv,dS,dv,dt,r,q,xi,kappa,theta,strike,tau);
    // TODO: Build corrected from Y0, Y2, and Uold.
    std::vector<double>corrected = cs_mixed_correction(Y0,Y2,Uold,ns,nv,dS,dv,dt,rho,xi);
    // TODO: Stock sweep from corrected -> Z1.
    std::vector<double>Z1 = cs_stock_sweep(corrected,Uold,stock_lines,ns,nv,dS,dv,dt,r,q,strike,tau);
    // TODO: Variance sweep from Z1 and return the result.
    std::vector<double>result = cs_variance_sweep(Z1,Uold,variance_line,ns,nv,dS,dv,dt,r,q,xi,kappa,theta,strike,tau);

    return result;
}

std::vector<double> solve_heston_cs(
    std::size_t ns, std::size_t nv, std::size_t nt,
    double Smax, double vmax, double T, double strike,
    double r, double q, double xi, double kappa, double theta,
    double rho) {

    if (ns < 3 || nv < 3 || nt == 0 ||
        Smax <= 0.0 || vmax <= 0.0 || T < 0.0) {
        throw std::invalid_argument("Invalid CS grid or maturity");
    }
    if (!(rho >= -1.0 && rho <= 1.0)) {
        throw std::invalid_argument("Heston correlation must be in [-1, 1]");
    }

    const double dS = Smax / (ns - 1);
    const double dv = vmax / (nv - 1);
    const double dt = T / nt;
    const double k = 0.5 * dt;

    // At expiry the call payoff is the same on every variance row.
    std::vector<double> U(ns * nv);
    for (std::size_t j = 0; j < nv; ++j) {
        for (std::size_t i = 0; i < ns; ++i) {
            const double S = i * dS;
            U[j * ns + i] = std::max(S - strike, 0.0);
        }
    }

    if (T == 0.0) {
        return U;
    }

    // One stock matrix per solved variance row. The top row is copied.
    std::vector<heston::TridiagonalLU> stock_lines;
    stock_lines.reserve(nv - 1);
    for (std::size_t j = 0; j < nv - 1; ++j) {
        const double v = j * dv;
        stock_lines.push_back(build_stock_line(ns, dS, v, r, q, k));
    }

    // Every interior stock column uses the same variance matrix.
    const auto variance_line =
        build_variance_line(nv, dv, xi, kappa, theta, r, k);

    for (std::size_t n = 0; n < nt; ++n) {
        const double tau = n * dt;
        U = cs_step(U, stock_lines, variance_line,
                    ns, nv, dS, dv, dt,
                    r, q, xi, kappa, theta, rho, strike, tau);
    }

    return U;
}