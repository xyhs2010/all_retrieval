#include "ops.h"

#include <ATen/Dispatch.h>
#include <ATen/ops/empty_like.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>

namespace {

template <typename scalar_t>
__global__ void add_kernel(const scalar_t* __restrict__ a,
                           const scalar_t* __restrict__ b,
                           scalar_t* __restrict__ out,
                           int64_t n) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = a[idx] + b[idx];
  }
}

}  // namespace

at::Tensor add_cuda(const at::Tensor& a, const at::Tensor& b) {
  TORCH_CHECK(a.is_cuda() && b.is_cuda(), "add_cuda: expects CUDA tensors");
  TORCH_CHECK(a.sizes() == b.sizes(), "add_cuda: shapes must match");
  TORCH_CHECK(a.scalar_type() == b.scalar_type(), "add_cuda: dtypes must match");

  const c10::cuda::OptionalCUDAGuard device_guard(a.device());

  // Make inputs contiguous so the kernel can treat storage as a flat array.
  const auto a_c = a.contiguous();
  const auto b_c = b.contiguous();
  auto out = at::empty_like(a_c);

  const int64_t n = a_c.numel();
  if (n == 0) {
    return out;
  }

  constexpr int threads = 256;
  const int64_t blocks = (n + threads - 1) / threads;
  auto stream = c10::cuda::getCurrentCUDAStream();

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::kHalf, at::kBFloat16, a_c.scalar_type(), "add_cuda", [&] {
        add_kernel<scalar_t><<<static_cast<unsigned int>(blocks), threads, 0, stream>>>(
            a_c.data_ptr<scalar_t>(),
            b_c.data_ptr<scalar_t>(),
            out.data_ptr<scalar_t>(),
            n);
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  return out;
}
