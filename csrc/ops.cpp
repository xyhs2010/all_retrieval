#include "ops.h"

#include <ATen/ATen.h>

namespace {

at::Tensor add_cpu(const at::Tensor& a, const at::Tensor& b) {
  return a + b;
}

}  // namespace

at::Tensor add_forward(const at::Tensor& a, const at::Tensor& b) {
  TORCH_CHECK(a.sizes() == b.sizes(),
              "add: input shapes must match, got ", a.sizes(), " and ", b.sizes());
  TORCH_CHECK(a.scalar_type() == b.scalar_type(),
              "add: input dtypes must match, got ", a.scalar_type(), " and ",
              b.scalar_type());

  if (a.is_cuda() || b.is_cuda()) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(),
                "add: both tensors must be on CUDA or both on CPU");
    TORCH_CHECK(a.device() == b.device(),
                "add: tensors must be on the same CUDA device");
    return add_cuda(a, b);
  }
  return add_cpu(a, b);
}
