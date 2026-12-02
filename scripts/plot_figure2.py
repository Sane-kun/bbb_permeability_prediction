"""Render split_1 development-set property distributions by BBB class."""
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.text import Annotation
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from figure_fonts import EXPORT_DPI, LEGEND_SIZE, use_arial


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
GROUPS = ["BBB+", "BBB-"]
LABELS = ["BBB+", "BBB−"]
COLORS = ["#789FDF", "#F3AB5E"]
CONTINUOUS = [("cLogP", "cLogP"), ("TPSA", "TPSA (Å²)"), ("MW", "Molecular weight (Da)")]
# Pool sparse upper tails into an explicitly labeled last category.
DISCRETE = [("HBD", "Hydrogen bond donors", 10),
            ("HBA", "Hydrogen bond acceptors", 16),
            ("rotatable", "Rotatable bonds", 16)]


def main():
    start = time.monotonic()
    raw = pd.read_csv(ROOT / "data/molecules_and_splits.tsv", sep="\t")
    props = [p for p, _ in CONTINUOUS] + [p for p, _, _ in DISCRETE]
    data = raw.loc[raw.split_1.isin(["train", "validation"]), ["source_id", "label", *props]]
    assert data.source_id.is_unique and set(data.label) == set(GROUPS)
    assert np.isfinite(data[props]).all().all()
    audit = ROOT / "results/data_audit"
    audited = pd.read_csv(audit / "development_properties.tsv", sep="\t")
    pd.testing.assert_frame_equal(data.sort_values("source_id").reset_index(drop=True),
                                  audited[data.columns].sort_values("source_id").reset_index(drop=True))
    quantiles = pd.read_csv(audit / "development_quantiles.tsv", sep="\t").set_index(["label","property"])
    groups = [data[data.label == group] for group in GROUPS]
    for frame, group in zip(groups, GROUPS):
        for p in props:
            q = quantiles.loc[(group, p)]
            assert q.n == len(frame)
            np.testing.assert_allclose(frame[p].quantile([.25, .5, .75]), [q.q1, q["median"], q.q3])

    use_arial()
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#535353", "axes.linewidth": .75,
                         "xtick.major.size": 3, "ytick.major.size": 3,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "savefig.facecolor": "white", "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 3, figsize=(8.15, 5.65))
    fig.subplots_adjust(left=.115, right=.98, bottom=.097, top=.909, wspace=.52, hspace=.475)
    for ax, (p, title) in zip(axes[0], CONTINUOUS):
        values = [frame[p].to_numpy() for frame in groups]
        violins = ax.violinplot(values, widths=.78, points=512, bw_method="scott", showextrema=False)
        for body, color in zip(violins["bodies"], COLORS):
            body.set_facecolor(color)
            body.set_edgecolor(color)
            body.set_alpha(1)
            body.set_linewidth(.8)
        ax.boxplot(values, widths=.135, whis=1.5, showfliers=False, patch_artist=True,
                   boxprops={"facecolor":"white", "edgecolor":"#343434", "linewidth":.8},
                   medianprops={"color":"#202020", "linewidth":1.15},
                   capprops={"color":"#343434", "linewidth":.7},
                   whiskerprops={"color":"#343434", "linewidth":.7})
        ax.set(xlim=(.45,2.55), xticks=[1,2], xticklabels=LABELS, ylabel=title)
    records = []
    for ax, (p, title, tail) in zip(axes[1], DISCRETE):
        bins = np.arange(tail+1)
        for frame, group, color, direction in zip(groups, GROUPS, COLORS, [1, -1]):
            v = frame[p].to_numpy()
            assert np.all(v >= 0) and np.all(v == v.astype(int))
            counts = np.bincount(np.minimum(v.astype(int), tail), minlength=tail+1)
            freq = 100 * counts / len(v)
            assert counts.sum() == len(v)
            np.testing.assert_allclose(freq.sum(), 100)
            ax.bar(bins, direction * freq, width=.80, color=color, linewidth=0)
            for k, count, pct in zip(bins, counts, freq):
                records.append((p, group, k, k == tail, count, len(v), pct))
        ticks = [0,2,4,6,8,10] if tail == 10 else [0,4,8,12,16]
        ax.set(xticks=ticks, xticklabels=[f"≥{k}" if k == tail else str(k) for k in ticks],
               xlim=(-.65,tail+.85), xlabel=title)
        limit = 1.12 * np.abs(ax.dataLim.intervaly).max()
        step = 20 if limit > 30 else 10
        last_tick = int(limit // step) * step
        ax.set(ylim=(-limit, limit), yticks=np.arange(-last_tick, last_tick+step, step))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{abs(value):g}"))
        ax.axhline(0, color="#535353", linewidth=.7)
    for color, label, frame, loc in zip(COLORS, LABELS, groups, ["upper right", "lower right"]):
        handle = Patch(facecolor=color, label=f"{label} (n = {len(frame):,})")
        legend = axes[1,0].legend(handles=[handle], loc=loc, fontsize=LEGEND_SIZE, frameon=False,
                                  handlelength=.8, handletextpad=.4)
        if loc == "upper right":
            axes[1,0].add_artist(legend)
    axes[1,0].set_ylabel("Molecules within class (%)")
    for row, letters in zip(axes, ("ABC", "DEF")):
        for col, (ax, letter) in enumerate(zip(row, letters)):
            # Envelope includes ticks, axis labels and legends; share anchors by row/column.
            def bounds(renderer, row=row, col=col):
                column = Bbox.union([a.get_tightbbox(renderer) for a in axes[:,col]])
                band = Bbox.union([a.get_tightbbox(renderer) for a in row])
                return Bbox.from_extents(column.x0, band.y0, column.x1, band.y1)
            fig.add_artist(Annotation(letter, (0,1), xycoords=bounds, xytext=(0,7),
                                      textcoords="offset points", ha="right", va="bottom",
                                      fontsize=12, weight="bold"))
    tables = OUT / "data"
    tables.mkdir(parents=True, exist_ok=True)
    data.to_csv(tables / "figure2_properties.tsv", sep="\t", index=False)
    pd.DataFrame(records, columns=["property","label","value","pooled_upper_tail","count",
                                   "class_n","percent"]).to_csv(tables / "figure2_frequencies.tsv",
                                                                sep="\t", index=False)
    for ext in ("pdf","svg","png"):
        fig.savefig(OUT / f"figure2_property_distributions.{ext}", dpi=EXPORT_DPI)
    plt.close(fig)
    print(f"{len(data):,} molecules; rendered and checked in {time.monotonic()-start:.2f} s")


if __name__ == "__main__":
    main()
