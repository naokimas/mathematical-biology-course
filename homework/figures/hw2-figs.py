"""
Figure for hw2_MATH463-Fall2026.tex (MATH 463, section 3 self-study problems).

  hw2-node-spiral.png : schematic of a stable node and a stable spiral (Problem 2)
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import expm

plt.rcParams.update({"font.size": 11, "axes.linewidth": 0.9})

fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.4),
                         gridspec_kw={"height_ratios": [1.6, 1]})
mats = [(np.array([[-2.0, 1.0], [1.0, -2.0]]),
         "stable node\n(real eigenvalues $-1$, $-3$)"),
        (np.array([[-0.3, -1.0], [1.0, -0.3]]),
         "stable spiral\n(complex eigenvalues $-0.3\\pm i$)")]
ts = np.linspace(0, 14, 1400)
for j, (A, title) in enumerate(mats):
    ax = axes[0, j]
    for ang in np.linspace(0, 2 * np.pi, 9)[:-1] + 0.2:
        z0 = np.array([np.cos(ang), np.sin(ang)])
        Z = np.array([expm(A * t) @ z0 for t in ts])
        ax.plot(Z[:, 0], Z[:, 1], "k-", lw=1)
        i0, i1 = 25, 45
        ax.annotate("", xy=Z[i1], xytext=Z[i0],
                    arrowprops=dict(arrowstyle="-|>", color="k", lw=1.1))
    ax.plot(0, 0, "o", ms=9, mfc="tab:red", mec="k", zorder=5)
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    ax.set_title(title, fontsize=11)
    ax = axes[1, j]
    z0 = np.array([np.cos(0.2), np.sin(0.2)])
    Z = np.array([expm(A * t) @ z0 for t in ts])
    ax.plot(ts, Z[:, 0], lw=1.6)
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlabel("$t$")
    ax.set_ylabel("$x(t)$")
    ax.set_yticks([0])
    ax.set_title("no oscillation" if j == 0 else "damped oscillation", fontsize=11)
fig.tight_layout()
fig.savefig("hw2-node-spiral.png", dpi=200)
plt.close(fig)
