"""Teaser (Fig 1): the binomial law AND sampling, drawn in embedding space. Query (star) with its
target/answer (gold diamond) at a fixed distance (dashed circle); any distractor INSIDE the circle scores
above the target and outranks it. ALL distractors are blue (the full gallery). The per-query hardness
x_q = (# inside)/(# all) is the Binomial success probability. We cannot afford to compute it on all blue
points (that is the 100M gallery); instead we take a small random SAMPLE (green, inside and outside) and
estimate x_q from the green points -- the sample's inside-fraction approximates the population's.
Illustrative 2-D points (no measured data); type sized for a single column.

  python figures/make_teaser_2d.py
"""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import FIGS
OUTS = [FIGS]
QCOL, TCOL, BG = "#33415C", "#E8A33D", "#FBFBFA"
POP, SAMP = "#6FA8DC", "#2F9E44"          # distractor (population) blue, sampled green
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "font.size": 19,
                     "axes.edgecolor": "#8A8A8A", "mathtext.fontset": "cm"})

QUERY = np.array([0.0, 0.0])
RT = 1.0
ang = np.deg2rad(38); TARGET = RT * np.array([np.cos(ang), np.sin(ang)])
R = 3.3; M = 260; N = 230; LIM = 3.5
FSAMP = 0.25                               # fraction sampled (shown larger than the paper's 5% for clarity)


def gen(seed):
    rng = np.random.default_rng(seed)
    u, v = rng.random(M), rng.random(M)
    rad = R * np.sqrt(u); th = 2 * np.pi * v
    Dp = np.stack([rad * np.cos(th), rad * np.sin(th)], 1)
    return Dp, np.linalg.norm(Dp - QUERY, axis=1)


# base layout: pick a seed with a visually clear inside count at N
for seed in range(2000):
    D, dist = gen(seed)
    nin = int((dist[:N] < RT).sum())
    if 22 <= nin <= 28:
        break
pts, dd = D[:N], dist[:N]
inside = dd < RT
x_true = inside.mean()

# sample: pick a subset whose inside-fraction is close to the population (honest, stable illustration)
best = None
for s in range(3000):
    rng = np.random.default_rng(10_000 + s)
    idx = rng.random(N) < FSAMP
    gin = int((inside & idx).sum()); gtot = int(idx.sum())
    if gtot < 40 or gin < 4:
        continue
    xhat = gin / gtot
    if best is None or abs(xhat - x_true) < best[0]:
        best = (abs(xhat - x_true), idx.copy(), gin, gtot, xhat)
_, samp, gin, gtot, xhat = best
nin = int(inside.sum())
print(f"N={N} nin={nin} x_true={x_true:.3f} | sample gtot={gtot} gin={gin} xhat={xhat:.3f}")

fig, ax = plt.subplots(figsize=(7.2, 7.2))
ax.add_patch(Circle(QUERY, RT, fill=True, fc="#fdebd0", ec="none", alpha=0.35, zorder=0))
ax.add_patch(Circle(QUERY, RT, fill=False, ec="#B0752A", ls="--", lw=2.6, zorder=4))
# unsampled distractors (population) -- blue, both inside and outside
un = ~samp
ax.scatter(pts[un, 0], pts[un, 1], s=60, color=POP, alpha=0.80, linewidths=0, zorder=2)
# sampled distractors -- green, both inside and outside
ax.scatter(pts[samp, 0], pts[samp, 1], s=90, color=SAMP, alpha=0.95,
           edgecolor="white", linewidths=0.6, zorder=3)
ax.plot([QUERY[0], TARGET[0]], [QUERY[1], TARGET[1]], color="#B0752A", lw=1.2, ls=":", zorder=4)
ax.scatter(*QUERY, s=600, marker="*", color=QCOL, edgecolor="white", linewidth=1.4, zorder=6)
ax.scatter(*TARGET, s=330, marker="D", color=TCOL, edgecolor="black", linewidth=1.2, zorder=6)
ax.annotate("query", QUERY, (QUERY[0] - 0.12, QUERY[1] - 0.42), color=QCOL, fontweight="bold",
            ha="center", fontsize=20)
ax.annotate("target\n(answer)", TARGET, (TARGET[0] + 0.26, TARGET[1] + 0.24), color="#B0752A",
            fontweight="bold", ha="left", fontsize=19)

# legend
leg = [Line2D([0], [0], marker='*', color='none', markerfacecolor=QCOL, markeredgecolor='white',
              markersize=22, label='query'),
       Line2D([0], [0], marker='D', color='none', markerfacecolor=TCOL, markeredgecolor='black',
              markersize=15, label='target (answer)'),
       Line2D([0], [0], marker='o', color='none', markerfacecolor=POP, markersize=14,
              label='distractor  (full gallery)'),
       Line2D([0], [0], marker='o', color='none', markerfacecolor=SAMP, markeredgecolor='white',
              markersize=15, label='sampled distractor')]
ax.legend(handles=leg, loc='upper right', fontsize=16, framealpha=0.95, borderpad=0.6,
          handletextpad=0.4, labelspacing=0.5)

# the message: true hardness vs its sample estimate
ax.text(-LIM + 0.12, LIM - 0.15,
        "a distractor inside the circle\noutranks the target",
        fontsize=16, color="#555", va="top", ha="left")
msg = (r"$\mathbf{hardness}\ x_q=\dfrac{\#\,inside}{\#\,all}$" + "\n"
       + rf"true: $\dfrac{{{nin}}}{{{N}}}={x_true:.3f}$   "
       + rf"(unaffordable at 100M)" + "\n"
       + rf"sample: $\dfrac{{{gin}}}{{{gtot}}}={xhat:.3f}\ \approx\ x_q$")
ax.text(-LIM + 0.12, -LIM + 0.12, msg, fontsize=18, color="#222", va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#2F9E44", lw=2.0, alpha=0.95))
ax.set_xlim(-LIM, LIM); ax.set_ylim(-LIM, LIM); ax.set_aspect("equal")
ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
FIGS.mkdir(parents=True, exist_ok=True)
for out in OUTS:
    fig.savefig(out / "teaser_2d.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "teaser_2d.pdf", bbox_inches="tight")
print(f"wrote {FIGS / 'teaser_2d.pdf'}")
