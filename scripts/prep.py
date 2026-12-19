"""After download: chip index, fit-split band statistics, and per-split memory caches."""
import json, os
from evirest.data.dataset import build_chip_index, ChipStore, band_stats, BANDS, MAN
from evirest.config import INDEX_SUFFIX as SUFFIX

df = build_chip_index()
print(df.groupby("split").agg(chips=("group_id", "size"), groups=("group_id", "nunique"), primary=("primary", "sum")))
fit = ChipStore(["fit"])
mean, std = band_stats(fit.X, fit.V)
json.dump(dict(bands=BANDS, mean=mean.tolist(), std=std.tolist(), n_chips=len(fit)),
          open(os.path.join(MAN, f"band_stats{SUFFIX}.json"), "w"), indent=1)
print("mean", mean, "\nstd", std)
for s in ["uncfit", "dev", "cal", "test", "geo"]:
    st = ChipStore([s])
    print(s, len(st), st.df.group_id.nunique())
