#pragma once

// Keep this header lightweight: it is included by ops.cu, and pulling
// torch/extension.h (pybind11) into nvcc makes compilation very slow.
#include <ATen/core/Tensor.h>

// Elementwise add; dispatches to CUDA if inputs are CUDA tensors, CPU otherwise.
at::Tensor add_forward(const at::Tensor& a, const at::Tensor& b);

// CUDA implementation (defined in ops.cu).
at::Tensor add_cuda(const at::Tensor& a, const at::Tensor& b);
