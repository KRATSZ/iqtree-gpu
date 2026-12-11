#pragma once

#include "likelihood_api.h"
#include <cfloat>
#include <climits>
#include <cmath>
#include <limits>

#ifdef __CUDACC__
#define IQGPU_HD __host__ __device__
#else
#define IQGPU_HD
#endif

namespace iqgpu {
namespace scaling {

constexpr double log_two = 0.693147180559945309417232121458176568;
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr double nan = std::numeric_limits<double>::quiet_NaN();

struct Product {
    double mantissa;
    int exponent;
};

IQGPU_HD inline bool finite(double value) {
    return value <= DBL_MAX
        && value >= -DBL_MAX;
}

IQGPU_HD inline Product normalized(double value) {
    int exponent = 0;
    const double mantissa = finite(value) ? ::frexp(value, &exponent) : nan;
    return {mantissa, exponent};
}

IQGPU_HD inline Product multiply(Product a, Product b) {
    if (!finite(a.mantissa) || !finite(b.mantissa))
        return {nan, 0};
    if (a.mantissa == 0 || b.mantissa == 0)
        return {0, 0};
    return {a.mantissa * b.mantissa, a.exponent + b.exponent};
}

template<int states>
IQGPU_HD double product_vector(double (&left)[states], const double (&right)[states]) {
    Product products[states];
    int maximum = INT_MIN;
    for (int i = 0; i < states; ++i) {
        products[i] = multiply(normalized(left[i]), normalized(right[i]));
        if (!finite(products[i].mantissa))
            return nan;
        if (products[i].mantissa != 0 && products[i].exponent > maximum)
            maximum = products[i].exponent;
    }
    if (maximum == INT_MIN) {
        for (int i = 0; i < states; ++i)
            left[i] = 0;
        return 0;
    }
    for (int i = 0; i < states; ++i)
        left[i] = products[i].mantissa == 0 ? 0
            : ::ldexp(products[i].mantissa, products[i].exponent - maximum);
    return maximum * log_two;
}

struct Dot {
    double mantissa = 0;
    int exponent = 0;

    IQGPU_HD void add(Product lhs, double rhs) {
        const Product term = multiply(lhs, normalized(rhs));
        if (!finite(term.mantissa)) {
            mantissa = nan;
        } else if (term.mantissa != 0 && finite(mantissa)) {
            if (mantissa == 0) {
                mantissa = term.mantissa;
                exponent = term.exponent;
            } else if (exponent >= term.exponent) {
                mantissa += ::ldexp(term.mantissa, term.exponent - exponent);
            } else {
                mantissa = ::ldexp(mantissa, exponent - term.exponent) + term.mantissa;
                exponent = term.exponent;
            }
        }
    }
};

struct Root {
    Dot likelihood, first, second;

    IQGPU_HD void add(double frequency, double left, double right, double d1 = 0, double d2 = 0) {
        const Product lhs = multiply(normalized(frequency), normalized(left));
        likelihood.add(lhs, right);
        first.add(lhs, d1);
        second.add(lhs, d2);
    }
};

struct Category {
    Root root;
    double log_scale;
};

struct CategorySum {
    double mantissa = 0;
    double log_scale = -infinity;

    IQGPU_HD void add(Dot value, double scale, double weight) {
        if (!finite(value.mantissa) || (!finite(scale) && scale != -infinity)) {
            mantissa = nan;
            return;
        }
        if (value.mantissa == 0 || weight == 0 || scale == -infinity)
            return;
        const Product term = multiply(normalized(value.mantissa), normalized(weight));
        const double next = scale + (value.exponent + term.exponent) * log_two;
        if (!finite(next)) {
            mantissa = nan;
        } else if (next > log_scale) {
            mantissa = ::fma(::exp(log_scale - next), mantissa, term.mantissa);
            log_scale = next;
        } else {
            mantissa = ::fma(::exp(next - log_scale), term.mantissa, mantissa);
        }
    }

    IQGPU_HD double log_abs() const { return log_scale + ::log(::fabs(mantissa)); }

    IQGPU_HD double ratio_to(double denominator_log) const {
        return mantissa == 0 ? 0 : ::copysign(::exp(log_abs() - denominator_log), mantissa);
    }
};

struct Integration {
    CategorySum likelihood, first, second;

    IQGPU_HD void add(const Category &category, double weight) {
        likelihood.add(category.root.likelihood, category.log_scale, weight);
        first.add(category.root.first, category.log_scale, weight);
        second.add(category.root.second, category.log_scale, weight);
    }

    IQGPU_HD IqGpuResult result() const {
        if (!(likelihood.mantissa > 0) || !finite(first.mantissa) || !finite(second.mantissa))
            return {nan, nan, nan};
        const double logl = likelihood.log_abs();
        const double d1 = first.ratio_to(logl);
        return {logl, d1, second.ratio_to(logl) - d1 * d1};
    }
};

}  // namespace scaling
}  // namespace iqgpu

#undef IQGPU_HD
