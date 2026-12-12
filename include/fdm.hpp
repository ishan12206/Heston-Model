#pragma once

#include <cstddef>
#include "tridiagonal.hpp"

struct Stencil {
    double lower;
    double diag;
    double upper;
};

Stencil stock_stencil(double S, double v, double dS, double r, double q);

Stencil variance_stencil(double v, double dv, double xi,
                         double kappa, double theta, double r);

heston::TridiagonalLU build_stock_line(std::size_t ns, double dS, double v,
                                       double r, double q, double k);

heston::TridiagonalLU build_variance_line(std::size_t nv, double dv,
                                          double xi, double kappa, double theta,
                                          double r, double k);

double call_upper_boundary(double Smax, double strike,
                           double r, double q, double tau);


                           
std::vector<double> solve_heston_pr(
    std::size_t ns, std::size_t nv, std::size_t nt,
    double Smax, double vmax, double T, double strike,
    double r, double q, double xi, double kappa, double theta);

std::vector<double> solve_heston_cs(
    std::size_t ns, std::size_t nv, std::size_t nt,
    double Smax, double vmax, double T, double strike,
    double r, double q, double xi, double kappa, double theta, double rho);

double interpolate_price(const std::vector<double>& U,
                         std::size_t ns, std::size_t nv,
                         double Smax, double vmax, double S0, double v0);