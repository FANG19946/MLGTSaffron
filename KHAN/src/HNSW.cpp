#include "HNSWRunner.hpp"
#include "BruteForce.hpp"

namespace py = pybind11;

PYBIND11_MODULE(HNSW, m) {
    m.doc() = "HNSW and brute-force nearest neighbor search";

    py::class_<HNSWRunner>(m, "HNSW")
        // Keep your existing HNSW binding unchanged
        .def(
            py::init<
                py::array_t<float>,
                uint, uint, uint, uint,
                double, uint, int
            >(),
            py::arg("data_points"),
            py::arg("num_features"),
            py::arg("M") = 16,
            py::arg("efConstruction") = 200,
            py::arg("ef") = 50,
            py::arg("mL") = 0.0,
            py::arg("ep") = 0,
            py::arg("debug") = 0
        )
        .def(
            "search",
            &HNSWRunner::search,
            py::arg("query"),
            py::arg("K"),
            py::arg("ef") = 50
        );

    py::class_<BruteForce>(m, "BruteForce")
        .def(py::init<const HNSWRunner&>(),
            py::arg("runner"))
        .def(
            "search",
            &BruteForce::search,
            py::arg("query"),
            py::arg("K")
        );
}