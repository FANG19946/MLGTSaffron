#ifndef BRUTE_FORCE_HPP
#define BRUTE_FORCE_HPP

#include <Eigen/Dense>
#include <vector>
#include <algorithm>
#include <utility>
#include <memory>
#include <stdexcept>
#include <pybind11/pybind11.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include "HNSWRunner.hpp"

namespace py = pybind11;

class BruteForce {
public:
    using Matrix = Eigen::Matrix<float, Eigen::Dynamic,
                                 Eigen::Dynamic, Eigen::RowMajor>;

private:
    const Matrix& data_;

public:
    explicit BruteForce(const HNSWRunner& runner)
    : data_(runner.data_eigen_) {}

    std::vector<std::pair<uint, float>>
    search(const Eigen::VectorXf& query, uint K) const {

        if (query.size() != data_.cols())
            throw std::runtime_error("Query dimension mismatch");

        std::vector<std::pair<uint, float>> results;
        results.reserve(data_.rows());

        for (uint i = 0; i < data_.rows(); ++i) {
            float similarity = query.dot(data_.row(i));
            results.emplace_back(i, similarity);
        }

        if (K < results.size()) {
            std::partial_sort(
                results.begin(), results.begin() + K, results.end(),
                [](const auto& a, const auto& b) {
                    return a.second > b.second;
                }
            );
            results.resize(K);
        } else {
            std::sort(results.begin(), results.end(),
                [](const auto& a, const auto& b) {
                    return a.second > b.second;
                });
        }

        return results;
    }
};

#endif