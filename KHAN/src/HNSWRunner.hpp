#ifndef HNSW_RUNNER_HPP
#define HNSW_RUNNER_HPP

#include "headers.hpp"
#include "StandardHNSW.hpp"
#include "SimilarityCache.hpp"
#include <memory>

class HNSWRunner {

public:
    Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic,
                  Eigen::RowMajor> data_eigen_;

    SimilarityCache cache_;
    std::unique_ptr<HNSW> index_;
    // std::unique_ptr<BruteForce> brute_force_;

public:

    HNSWRunner(
        pybind11::array_t<float> data_points,
        uint num_features,
        uint M = 16,
        uint efConstruction = 200,
        uint ef = 50,
        double mL = 0.0,
        uint ep = 0,
        int debug = 0
    )
        : data_eigen_(
            data_points.shape(0),
            data_points.shape(1)
        ),
        cache_(num_features, data_eigen_)
    {
        auto r = data_points.unchecked<2>();

        for (uint i = 0; i < r.shape(0); ++i) {
            for (uint j = 0; j < r.shape(1); ++j) {
                data_eigen_(i, j) = r(i, j);
            }
        }

        index_ = std::make_unique<HNSW>(
            data_eigen_,
            num_features,
            cache_,
            10.0,       // num_degrees
            M,
            efConstruction,
            ef,
            mL,
            ep,
            debug
        );
        // brute_force_ = std::make_unique<BruteForce>(data_eigen_);
        
    }

    vector<uint> search(
        pybind11::array_t<float> query,
        uint k,
        uint ef
    ) {
        Eigen::Map<const Eigen::VectorXf> q(
            query.data(),
            query.shape(0)
        );

        return index_->search(q, k, ef);
    }
};

#endif