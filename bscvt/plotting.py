"""Plotting helpers (require matplotlib)."""
import numpy as np

from .objective import CVTObjective


def plot_diagram(problem, X, box=None, ax=None, cells=True, centroids=True,
                 title=None, seed=1):
    """Voronoi cells of the images F(X) in the box, images (red) and cell
    centroids (blue)."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    box = box if box is not None else problem.box
    X = np.asarray(X, float)
    if ax is None:
        ax = plt.gca()
    obj = CVTObjective(problem, len(X), box)
    v = obj.info(X.ravel(), cells=cells)
    M = len(X)
    if hasattr(problem, "to_original"):          # normalized problem: plot in
        T = problem.to_original                  # original coordinates
        v["Y"], v["centroid"] = T(v["Y"]), T(v["centroid"])
        if cells:
            v["cells"] = [T(c) for c in v["cells"]]
        box = problem.original_box
    ms = 4 if M < 500 else (2 if M < 3000 else 1)
    if cells:
        cols = 0.6 + 0.4 * np.random.default_rng(seed).random((M, 3))
        ax.add_collection(PolyCollection(v["cells"], facecolors=cols, edgecolors="0.5",
                                         linewidths=0.6 if M < 500 else 0.2))
    if centroids:
        ax.plot(v["centroid"][:, 0], v["centroid"][:, 1], ".", c="tab:blue", ms=ms)
    ax.plot(v["Y"][:, 0], v["Y"][:, 1], ".", c="tab:red", ms=ms)
    ax.set_xlim(box[0], box[1])
    ax.set_ylim(box[2], box[3])
    ax.set_title(title if title is not None else f"M = {M}, E = {v['G']:.6g}",
                 fontsize=10)
    return ax


def plot_stages(result, path=None, cells=True, size=4.2):
    """One panel per stage of a bscvt.run result."""
    import matplotlib.pyplot as plt

    S = len(result.stages)
    fig, axs = plt.subplots(1, S, figsize=(size * S, size), squeeze=False)
    for k, (ax, st) in enumerate(zip(axs[0], result.stages)):
        plot_diagram(result.problem, st["X"], result.box, ax=ax, cells=cells,
                     title=f"stage {k}: M = {st['M']}, E = {st['energy']:.6g}")
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=150)
    return fig


def plot_boundary(boundary, ax=None, reference=None, **kw):
    """Draw the loops of a bscvt.boundary.Boundary (and a reference curve)."""
    import matplotlib.pyplot as plt
    if ax is None:
        ax = plt.gca()
    style = dict(color="tab:red", lw=1.2)
    style.update(kw)
    for k, L in enumerate(boundary.loops):
        L = np.vstack([L, L[:1]])
        ax.plot(L[:, 0], L[:, 1], label="extracted boundary" if k == 0 else None, **style)
    if reference is not None:
        R = np.asarray(reference)
        ax.plot(R[:, 0], R[:, 1], "k--", lw=0.8, label="reference")
    return ax
