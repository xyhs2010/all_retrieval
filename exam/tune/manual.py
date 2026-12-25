import numpy as np

x = np.load("data/tune/exam14/x.npy")
gate_w = np.load("data/tune/exam14/gate_w.npy")

dist = gate_w @ x.T
inds = np.argsort(dist)
near_x = x[inds[:, -64:]]
proj_x = np.mean(near_x, axis=1)

sample_inds = inds[:, -(2 ** np.arange(0, 12))]
sample_dist = dist[np.arange(len(dist))[:, None], sample_inds]

gate_norm = np.sum(gate_w ** 2, axis=-1, keepdims=True) ** 0.5
proj_norm = np.sum(proj_x ** 2, axis=-1, keepdims=True) ** 0.5

rate = 0.1

new_w = gate_w - rate * proj_x * gate_norm / proj_norm
target = np.exp(new_w @ x.T)
sample_target = target[np.arange(len(dist))[:, None], sample_inds]
sample_target = sample_target * np.mean(sample_dist) / np.mean(sample_target)

print(sample_target)
print(sample_dist)

import ipdb
ipdb.set_trace()
