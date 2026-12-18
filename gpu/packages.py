"""Which packages of workloads/gpu/ a GPU measures. It is shared by gpu/run_all.py, which measures them,
and analysis/report.py, which compares the GPUs with their largest slices."""

# Memory of the GPUs in the paper (GiB) and a part of their nvidia-smi names.
MODELS = {"rtx3090": (24, "RTX 3090"), "a100": (40, "A100"), "rtx_pro_6000": (96, "RTX PRO 6000")}
# The path that is measured at every slice rank that fits (Figure 5(b)).
EVERY_RANK = ("m20-path1",)


def choose(index, name, memory):
    """The packages of a set for a GPU with this memory: one list per run, the package to measure
    first and, for largest, the smaller ones that follow if it does not fit. The sets are those of
    gpu/run_all.py."""
    if name == "main":
        return [[path] for path, entry in index.items() if entry["path"] == path]
    # The tensors of the widest step take memory_gib; the libraries need some more.
    fits = {path: entry for path, entry in index.items() if entry["memory_gib"] < 0.9 * memory}
    if name == "m20_ranks":
        return [[path] for path, entry in fits.items() if entry["path"] in EVERY_RANK]
    runs = {}
    for path, entry in sorted(fits.items(), key=lambda item: -item[1]["slice_rank"]):
        runs.setdefault(entry["path"], []).append(path)
    return [runs[path] for path in index if path in runs]
