
#include "headers.hpp"
#include "BloomHashFunction.hpp"
#include "HYDRA.hpp"
#include "BruteForceHashSearch.hpp"

namespace py = pybind11;

PYBIND11_MODULE(HYDRA, m) {
    m.doc() = "HYDRA approximate nearest neighbor search.";

    // Constants
    m.attr("NUM_POOLS_COEFF") = NUM_POOLS_COEFF;
    m.attr("POOLS_PER_ITEM") = POOLS_PER_ITEM;
    m.attr("SIGNATURE_COEFF") = SIGNATURE_COEFF;
    m.attr("BLOOM_HASH_BITS") = BLOOM_HASH_BITS;
    m.attr("BLOOM_NUM_HASHES") = BLOOM_NUM_HASHES;
    m.attr("BLOOM_THRESHOLD") = BLOOM_THRESHOLD;

    // HYDRA
    py::class_<HYDRA>(m, "HYDRA",
        "HYDRA nearest neighbor search implementation.")

        .def(py::init<
            py::array_t<float>,
            uint,
            uint,
            uint,
            uint,
            double,
            double,
            int,
            bool>(),
            py::arg("data_points"),
            py::arg("num_neighbors"),
            py::arg("num_features"),
            py::arg("num_hashes") = BLOOM_NUM_HASHES,
            py::arg("hash_bits") = BLOOM_HASH_BITS,
            py::arg("num_degrees") = 10,
            py::arg("cover_fraction") = 0.99,
            py::arg("debug") = 0,
            py::arg("normalize") = true)

        .def_readonly("threshold_", &HYDRA::threshold_)
        .def_readonly("all_hashes_", &HYDRA::all_hashes_)
        .def_readonly("packed_hashes_", &HYDRA::packed_hashes_)
        .def_readonly("num_masks_", &HYDRA::num_masks_)

        .def("search", &HYDRA::search, py::arg("query"))
        .def("bruteSearch", &HYDRA::bruteSearch, py::arg("query"))
        .def("__call__", &HYDRA::operator(), py::arg("query"));

    // Brute Force Search baseline
    // py::class_<BruteForceHashSearch>(
    //     m,
    //     "BruteForceHashSearch",
    //     "Brute-force hash search baseline.")

    //     .def(py::init<
    //         uint,
    //         uint,
    //         uint,
    //         uint,
    //         uint,
    //         int,
    //         std::vector<std::vector<bool>>,
    //         std::vector<std::vector<uint64_t>>&
    //     >(),
    //         py::arg("threshold"),
    //         py::arg("num_features"),
    //         py::arg("dimension"),
    //         py::arg("num_hashes"),
    //         py::arg("hash_bits"),
    //         py::arg("debug") = 0,
    //         py::arg("all_hashes"),
    //         py::arg("packed_hashes"))

    //     .def(
    //         "bruteSearch",
    //         py::overload_cast<py::array_t<float>>(
    //             &BruteForceHashSearch::bruteSearch),
    //         py::arg("query"))

    //     .def(
    //         "bruteSearch",
    //         py::overload_cast<py::array_t<float>, uint>(
    //             &BruteForceHashSearch::bruteSearch),
    //         py::arg("query"),
    //         py::arg("excess"));
}
