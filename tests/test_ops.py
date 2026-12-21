"""Smoke tests: python tests/test_ops.py"""

import torch

import all_retrieval


def main() -> None:
    a = torch.randn(1000, 1000)
    b = torch.randn(1000, 1000)
    torch.testing.assert_close(all_retrieval.add(a, b), a + b)

    if torch.cuda.is_available():
        a_cu = a.cuda()
        b_cu = b.cuda()
        torch.testing.assert_close(all_retrieval.add(a_cu, b_cu), a_cu + b_cu)

        a16 = a_cu.half()
        b16 = b_cu.half()
        torch.testing.assert_close(all_retrieval.add(a16, b16), a16 + b16)

        # Non-contiguous input
        a_t = a_cu.t()
        b_t = b_cu.t()
        torch.testing.assert_close(all_retrieval.add(a_t, b_t), a_t + b_t)

    print("all tests passed (cuda available: {})".format(torch.cuda.is_available()))


if __name__ == "__main__":
    main()
