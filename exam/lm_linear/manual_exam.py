import numpy as np

NToken = 1023

base = np.load("data/lm_linear/base.npy")  # (NToken, 128, 131072) fp16
C = np.load("data/lm_linear/C.npy")  # (NToken, 128) fp16
bare_w = np.load("data/lm_linear/barew.npy")  # (NToken, 131072) fp16
router_topk = np.load("data/lm_linear/router_topk.npy")  # (NToken, 8) int
router_w = np.load("data/lm_linear/router_w.npy")  # (NToken, 256) fp16
old_logits = np.load("data/lm_linear/normal_top_logits.npy")  # (NToken, 128) fp16

def sparse_linear(base, ww):
  import scipy.sparse as sp

  ww_csr = sp.csr_matrix(ww)

  # 2. 预分配结果数组
  out = np.empty((base.shape[0], base.shape[1]), dtype=base.dtype)

  # 3. 逐行取出非零列索引，只切片计算非零部分
  for i in range(base.shape[0]):
    start, end = ww_csr.indptr[i], ww_csr.indptr[i + 1]
    cols = ww_csr.indices[start:end]  # 仅约 1310 个非零列索引
    vals = ww_csr.data[start:end]  # 对应的非零权重

    # base[i, :, cols] 形状为 (128, ~1310)，vals 形状为 (~1310,)
    # 注意：numpy 花式索引 base[i, :, cols] 会发生转置，变成 (~1310, 128)，所以用 vals @ ...
    out[i] = vals @ base[i, :, cols]
  return out


def all_expert_exam():
  rw = router_w
  bw = bare_w.astype(np.float32)
  rw = np.maximum(rw - 0.009, 0)
  rw = rw / np.sum(rw, axis=-1, keepdims=True)
  # bw = np.maximum(bw, 0)  # 这一行加与不加关系是比较大的，加上会差
  ww = bw * rw.repeat(512, axis=-1)
  # logits = C + np.sum(base * ww[:, None, :], axis=-1)
  logits = C + sparse_linear(base, ww)

  score = lambda _: np.mean(_[:, 1:] < _[:, :1])
  print(score(old_logits))
  print(score(logits))

  import ipdb
  ipdb.set_trace()


def sparse_bw_exam():
  import os

  rw = router_w
  bw = bare_w.astype(np.float32)
  rw = np.maximum(rw - 0.009, 0)
  # rw = rw ** 2  # 会差一点，差距不大
  rw = rw / np.sum(rw, axis=-1, keepdims=True)
  bw = np.maximum(bw, 0)
  ww = bw * rw.repeat(512, axis=-1)
  ww = ww.astype(np.float32)
  logits = C + sparse_linear(base, ww)

  mean_b_path = "data/lm_linear/mean_base.npy"
  if os.path.exists(mean_b_path):
    mean_b = np.load(mean_b_path)
  else:
    mean_b = base.reshape((NToken, 128, 256, 512)).mean(axis=-1)
    np.save(mean_b_path, mean_b)
  sum_bw = np.minimum(bare_w, 0).astype(np.float32).reshape((NToken, 256, 512)).sum(axis=-1)
  logits1 = logits + 2 * np.sum(mean_b * sum_bw[:, None, :] * rw[:, None, :], axis=-1)

  score = lambda _: np.mean((_[:, 1:] < _[:, :1]).all(axis=1))
  print(score(old_logits))
  print(score(logits))
  print(score(logits1))

  import ipdb
  ipdb.set_trace()


def sparse_bw_exam2():
  import os

  rw = router_w
  bw = bare_w.astype(np.float32)
  rw = rw ** 2
  rw = rw / np.sum(rw, axis=-1, keepdims=True)
  ww = bw * rw.repeat(512, axis=-1)
  ww = np.maximum(ww - 0.01, 0)
  ww = ww.astype(np.float32)
  logits = C + sparse_linear(base, ww)

  mean_b_path = "data/lm_linear/mean_base.npy"
  if os.path.exists(mean_b_path):
    mean_b = np.load(mean_b_path)
  else:
    mean_b = base.reshape((NToken, 128, 256, 512)).mean(axis=-1)
    np.save(mean_b_path, mean_b)
  sum_bw = np.minimum(bare_w, 0).astype(np.float32).reshape((NToken, 256, 512)).sum(axis=-1)
  logits1 = logits + 2 * np.sum(mean_b * sum_bw[:, None, :] * rw[:, None, :], axis=-1)

  score = lambda _: np.mean((_[:, 1:] < _[:, :1]).all(axis=1))
  print(score(old_logits))
  print(score(logits))
  print(score(logits1))

  import ipdb
  ipdb.set_trace()


# all_expert_exam()
sparse_bw_exam()
# sparse_bw_exam2()
