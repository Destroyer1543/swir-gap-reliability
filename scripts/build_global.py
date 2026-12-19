"""Fixed sample of training-global spectra (fit split) for the global-statistics ablation."""
import os
import numpy as np
from evirest.data.dataset import ChipStore, get_stats, MAN

rng = np.random.default_rng(0)
st = ChipStore(["fit"], mmap=True)
mean, std = get_stats()
P = 4096
ci = rng.integers(0, len(st), P)
r, c = rng.integers(0, 256, P), rng.integers(0, 256, P)
Z, keep = [], []
for i, rr, cc in zip(ci, r, c):
    if st.V[i, rr, cc]:
        Z.append((np.asarray(st.X[i, :, rr, cc]) - mean) / std)
Z = np.array(Z, np.float32)
fit = (np.arange(len(Z)) % 2 == 0)
from evirest.config import INDEX_SUFFIX as SUFFIX
np.savez(os.path.join(MAN, f"global_ref{SUFFIX}.npz"), Z=Z, fit=fit)
print("global ref", Z.shape, fit.sum())
