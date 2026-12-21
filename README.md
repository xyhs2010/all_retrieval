# all_retrieval

Minimal Python + C++/CUDA extension skeleton using CMake, pybind11, PyTorch and
scikit-build-core.

## Layout

- `CMakeLists.txt` — CMake build (C++17 + CUDA, links PyTorch/pybind11)
- `pyproject.toml` — package metadata + scikit-build-core config
- `csrc/` — C++/CUDA sources
  - `ops.h` / `ops.cpp` — host-side declarations & dispatch
  - `ops.cu` — CUDA kernels
  - `bindings.cpp` — pybind11 module definition (`_C`)
- `src/all_retrieval/` — Python package (thin wrapper around `_C`)
- `tests/test_ops.py` — smoke test

## Install (editable)

```bash
.venv/bin/python -m pip install -e .
```

The build reads PyTorch's location from the active Python environment and
detects `nvcc` under `/usr/local/cuda`. With `editable.rebuild = true`, editing
C++/CUDA sources triggers an incremental rebuild automatically on the next
`import all_retrieval` (silent unless it fails).

To override the CUDA target architecture (default `86`, RTX 3090), edit
`CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt` or pass it via:

```bash
.venv/bin/python -m pip install -e . --no-build-isolation --config-settings=cmake.define.CMAKE_CUDA_ARCHITECTURES=89
```

## Test

```bash
.venv/bin/python tests/test_ops.py
```

## Add a new op

1. Declare the C++ function in `csrc/ops.h`, implement dispatch in `csrc/ops.cpp`.
2. Put the CUDA kernel/launcher in `csrc/ops.cu`.
3. Bind it in `csrc/bindings.cpp` via `m.def(...)`.
4. Wrap/expose it in `src/all_retrieval/__init__.py`.
5. Add a case to `tests/test_ops.py`.
