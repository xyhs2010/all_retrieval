#include <torch/extension.h>

#include "ops.h"

PYBIND11_MODULE(_C, m) {
  m.doc() = "all_retrieval C++/CUDA extension";

  m.def("add", &add_forward,
        "Elementwise add (CUDA when inputs are CUDA tensors, CPU otherwise)",
        py::arg("a"), py::arg("b"));
}
