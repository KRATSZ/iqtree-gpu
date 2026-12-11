#include "likelihood_scaling.h"

#include <cassert>
#include <iomanip>
#include <iostream>

namespace scaling = iqgpu::scaling;

int main() {
    const double leaf_values[2][3] = {{1e-180, 1e-180, 1}, {1e-150, 1e-150, 1e-100}};
    const double frequencies[4] = {0.1, 0.2, 0.3, 0.4};
    double cached_left[2][4], cached_right[2][4], cached_scale[2];
    scaling::Integration fresh, reused;
    for (int category = 0; category < 2; ++category) {
        const auto &leaf = leaf_values[category];
        double left[4] = {leaf[0], leaf[0], leaf[0], leaf[0]};
        const double sibling[4] = {leaf[1], leaf[1], leaf[1], leaf[1]};
        const double log_scale = scaling::product_vector(left, sibling);
        // An internal right-hand operand can be cached before focal transforms.
        const double right[4] = {leaf[2], leaf[2], leaf[2], leaf[2]};
        scaling::Root root;
        for (int state = 0; state < 4; ++state) {
            root.add(frequencies[state], left[state], right[state],
                     (2.0 + category) * right[state], (3.0 + category) * right[state]);
            cached_left[category][state] = left[state];
            cached_right[category][state] = right[state];
        }
        cached_scale[category] = log_scale;
        fresh.add({root, log_scale}, 0.5);
    }

    for (int category = 0; category < 2; ++category) {
        scaling::Root root;
        for (int state = 0; state < 4; ++state) {
            const double right = cached_right[category][state];
            root.add(frequencies[state], cached_left[category][state], right,
                     (2.0 + category) * right, (3.0 + category) * right);
        }
        reused.add({root, cached_scale[category]}, 0.5);
    }

    const auto measured = fresh.result(), cached = reused.result();
    const long double l0 = std::log(0.5L) + 2 * std::log(1e-180L);
    const long double l1 = std::log(0.5L) + 2 * std::log(1e-150L) + std::log(1e-100L);
    const long double relative = std::exp(l1 - l0);
    const long double expected = l0 + std::log1p(relative);
    const long double first = (2 + 3 * relative) / (1 + relative);
    const long double second = (3 + 4 * relative) / (1 + relative) - first * first;
    assert(std::abs(measured.log_likelihood - expected) < 1e-12L);
    assert(std::abs(measured.first - first) < 1e-12L);
    assert(std::abs(measured.second - second) < 1e-12L);
    assert(cached.log_likelihood == measured.log_likelihood);
    assert(cached.first == measured.first);
    assert(cached.second == measured.second);

    // The largest entries on opposite lanes must not mask representable products.
    double disjoint[2] = {1.0, 1e-310};
    const double other[2] = {1e-310, 1.0};
    const auto scaled = scaling::product_vector(disjoint, other);
    assert(std::isfinite(scaled) && disjoint[0] == disjoint[1] && disjoint[0] > 0);

    scaling::Integration nonfinite;
    nonfinite.add({{}, -scaling::infinity}, 1);
    nonfinite.add({{}, scaling::nan}, 1);
    assert(std::isnan(nonfinite.result().log_likelihood));
    std::cout << std::fixed << std::setprecision(15) << "logL=" << measured.log_likelihood
              << " reference=" << expected << " d1=" << measured.first << " d2=" << measured.second
              << " cache=bitwise-identical\n";
}
