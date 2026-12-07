"""Fig. 6 and the cost numbers of Sec. 5: GPU-hours and CO2 for indexing 100M images vs the 5%
protocol, under the named assumptions."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from webscale_eval.config import FIGS

TFLOP_PER_IMG = 3.0        # ViT-L/16 at 768 px
N_FULL = 100e6
SUSTAINED_TFLOPS = 150.0   # A100 at about 50% of bf16 peak
GPU_WATT = 400.0
GRID_KG_PER_KWH = 0.40
N_BACKBONES_SWEEP = 7
N_PROTOCOL = 5_000_000


def cost(n_img):
    gpu_hours = TFLOP_PER_IMG * n_img / SUSTAINED_TFLOPS / 3600
    kwh = gpu_hours * GPU_WATT / 1000
    return gpu_hours, kwh, kwh * GRID_KG_PER_KWH


if __name__ == "__main__":
    gh_full, kwh_full, kg_full = cost(N_FULL)
    gh_prot, kwh_prot, kg_prot = cost(N_PROTOCOL)
    print(f"index 100M per backbone: {gh_full:.0f} GPU-h, {kwh_full:.0f} kWh, {kg_full:.0f} kg CO2")
    print(f"5% protocol per backbone: {gh_prot:.1f} GPU-h, {kg_prot:.1f} kg CO2  ({kg_full / kg_prot:.0f}x less)")
    print(f"sweep of {N_BACKBONES_SWEEP} backbones at 100M: {kg_full * N_BACKBONES_SWEEP:.0f} kg CO2")
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    labels = ["index 100M\n(1 backbone)", f"sweep 100M\n({N_BACKBONES_SWEEP} backbones)", "5% protocol\n(1 backbone)"]
    vals = [kg_full, kg_full * N_BACKBONES_SWEEP, kg_prot]
    bars = ax.bar(labels, vals, color=["#c0392b", "#7b241c", "#27ae60"])
    ax.set_yscale("log")
    ax.set_ylabel("kg CO$_2$eq")
    ax.set_title("Indexing cost of evaluation")
    for r, v in zip(bars, vals):
        ax.text(r.get_x() + r.get_width() / 2, v * 1.15, f"{v:.0f}" if v >= 1 else f"{v:.3f}", ha="center", fontsize=10)
    ax.grid(alpha=0.25, axis="y", which="both")
    plt.tight_layout()
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / "co2.png", dpi=200, bbox_inches="tight")
    fig.savefig(FIGS / "co2.pdf", bbox_inches="tight")
    print(f"wrote {FIGS / 'co2.png'}")
