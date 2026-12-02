"""Draw Figure 3 from the frozen test predictions and paired scaffold evaluation."""
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from matplotlib.text import Annotation
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.metrics import auc, roc_auc_score, roc_curve

from figure_fonts import EXPORT_DPI, LEGEND_SIZE, use_arial

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
EVAL = ROOT / "results/evaluation"
MODELS = ["LR", "RF", "D-MPNN"]
NAMES = ["Logistic regression", "Random forest", "D-MPNN"]
COLORS = ["#4C78C6", "#EF8730", "#55A66D"]
REFERENCE_GRAY = "#969696"
SPLITS = ["split_1", "split_2", "split_3"]
MARKERS = ["o", "^", "s"]


def mean_roc(groups):
    """Average TPR at matching FPR, retaining both ends of each vertical jump."""
    curves, scores = [], []
    for _, group in groups:
        x, y, _ = roc_curve(group.y, group.prob, drop_intermediate=False)
        curves.append((x, y))
        scores.append(roc_auc_score(group.y, group.prob))
    grid = np.unique(np.concatenate([x for x, _ in curves]))
    values = []
    for x, y in curves:
        low = np.interp(grid, x, y)
        high = low.copy()
        knots, first = np.unique(x, return_index=True)
        low[np.searchsorted(grid, knots)] = y[first]
        values.append(np.column_stack((low, high)).ravel())
    x, y = grid.repeat(2), np.mean(values, axis=0)
    score = np.mean(scores)
    np.testing.assert_allclose(auc(x, y), score, atol=1e-12, rtol=0)
    return x, y, score


def main():
    start = time.monotonic()
    predictions = pd.read_csv(ROOT / "results/predictions/test_primary.tsv", sep="\t")
    primary = predictions[predictions.split == "split_1"]
    scores = pd.read_csv(EVAL / "summary.tsv", sep="\t").set_index(["split", "model"])
    intervals = pd.read_csv(EVAL / "bootstrap_intervals.tsv", sep="\t").query("kind == 'model_gain'").set_index("model")
    gains = scores[["base_auc", "morgan_auc", "delta_auc", "ci_low", "ci_high", "n_seeds"]]
    np.testing.assert_allclose(gains.morgan_auc - gains.base_auc, gains.delta_auc, atol=1e-12)
    use_arial()
    plt.rcParams.update({"font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#535353", "axes.linewidth": 0.75,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "savefig.facecolor": "white", "svg.fonttype": "none",
                         "pdf.fonttype": 42, "xtick.major.size": 3, "ytick.major.size": 3})
    fig, axes = plt.subplots(2, 2, figsize=(8.15, 6.83),
                             gridspec_kw={"height_ratios": [1.55, 1]})
    fig.subplots_adjust(left=.115, right=.975, bottom=.083, top=.930, wspace=.39, hspace=.44)
    # Shift the complete ROC row down by 1.2 pt to match Figure 2's visible row gap.
    for ax in axes[0]:
        ax.set_position(ax.get_position(original=True).translated(0, -1.2/(72*fig.get_figheight())))
    tables = []
    for ax, variant in zip(axes[0], ["base", "morgan"]):
        ax.plot([0, 100], [0, 100], color="#AAAAAA", lw=.85, ls=(0, (3, 3)))
        for model, name, color in zip(MODELS, NAMES, COLORS):
            rows = primary[(primary.model == model) & (primary.variant == variant)]
            x, y, score = mean_roc(rows.groupby("seed"))
            expected = scores.loc[("split_1", model), variant + "_auc"]
            np.testing.assert_allclose(score, expected, atol=1e-12, rtol=0)
            ax.plot(100*x, 100*y, lw=1.35, color=color, label=f"{name}  AUC={score:.3f}")
            tables.append(pd.DataFrame(dict(split="split_1", model=model, variant=variant,
                                            fpr=x, tpr=y, auc=score)))
        ticks = np.arange(0, 101, 20)
        ax.set(xlim=(0, 100), ylim=(0, 100), xticks=ticks, yticks=ticks,
               xlabel="False positive rate (%)", ylabel="True positive rate (%)", aspect="equal")
        ax.spines[["top", "right"]].set_visible(True)
        ax.legend(loc="lower right", alignment="left", frameon=False, fontsize=LEGEND_SIZE,
                  handlelength=1.6, handletextpad=.55, labelspacing=.3, borderaxespad=.55)
    c, placeholder = axes[1]
    row = c.get_position()
    placeholder.remove()
    # Reserve extra width for D's three paired-input axes.
    c.set_position([row.x0, row.y0, .315, row.height-.023])
    c.set(yticks=[2, 1, 0], yticklabels=[name.replace(" ", "\n") for name in NAMES],
          ylim=(-.55, 2.55), xlim=(-.048, .078), xticks=[-.04,-.02,0,.02,.04,.06],
          xlabel="Change in ROC-AUC")
    c.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    c.tick_params(axis="y", direction="out", length=3, pad=5)
    for label in c.get_yticklabels():
        label.set_multialignment("center")
    c.axvline(0, color=REFERENCE_GRAY, lw=.85, ls=(0,(3,3)), zorder=0)
    draws = pd.read_csv(EVAL / "bootstrap_draws.tsv", sep="\t")
    assert len(draws) == draws.replicate.nunique() == 2000
    for y, model, body in zip([2,1,0], MODELS, COLORS):
        tail = .68 + .32 * np.array(to_rgb(body))
        samples = draws[model].to_numpy()
        est, low, high = intervals.loc[model, ["estimate","ci_low","ci_high"]].astype(float)
        np.testing.assert_allclose([est,low,high],
                                   gains.loc[("split_1",model),["delta_auc","ci_low","ci_high"]])
        np.testing.assert_allclose(np.quantile(samples,[.025,.975]), [low,high], atol=1e-12)
        x = np.unique(np.r_[np.linspace(samples.min(), samples.max(), 400), low, est, high])
        density = gaussian_kde(samples)(x)
        half = .31 * density / density.max()
        for region, fill in [(x<=low,tail), ((x>=low)&(x<=high),body), (x>=high,tail)]:
            c.fill_between(x, y-half, y+half, where=region, color=fill, alpha=1, linewidth=0)
        height = np.interp(est,x,half)
        c.vlines(est, y-height, y+height, color="#60656A", lw=1.05)

    paired = fig.add_gridspec(1,3,left=.545,right=.986,bottom=row.y0,top=c.get_position().y1,wspace=.17)
    pair_axes = []
    styles = ["-", "--", ":"]
    for j, split in enumerate(SPLITS):
        ax = fig.add_subplot(paired[j])
        pair_axes.append(ax)
        for model, color, style, marker, offset in zip(MODELS, COLORS, styles, MARKERS, [-.035,0,.035]):
            values = gains.loc[(split,model),["base_auc","morgan_auc"]].to_numpy(float)
            ax.plot(np.array([0,1])+offset, values, color=color, ls=style, marker=marker,
                    ms=4.1, lw=1.25, mec="white", mew=.35)
        ax.set(xlim=(-.37,1.37), ylim=(.794,.978), yticks=[.80,.85,.90,.95],
               xticks=[0,1], xticklabels=["− Morgan","+ Morgan"])
        ax.tick_params(axis="x",labelsize=7,pad=3)
        ax.set_title(f"Split {j+1}",fontsize=8.5,pad=4)
        ax.grid(axis="y", lw=.45, color="#E6E8EA")
        ax.set_axisbelow(True)
        if j == 0:
            ax.set_ylabel("Test ROC-AUC",fontsize=8.5)
        else:
            ax.tick_params(axis="y",left=False,labelleft=False)
            ax.spines["left"].set_visible(False)
    handles = [Line2D([],[],color=color, ls=style, marker=marker, ms=4, lw=1.15, label=name)
               for name,color,style,marker in zip(NAMES,COLORS,styles,MARKERS)]
    fig.canvas.draw()
    label_box = c.xaxis.label.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
    legend_y = (label_box.y0 + label_box.y1) / 2
    legend_x = (pair_axes[0].get_position().x0 + pair_axes[-1].get_position().x1) / 2
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(legend_x,legend_y),ncol=3,
               frameon=False,fontsize=LEGEND_SIZE,handlelength=1.6,handletextpad=.55,columnspacing=.85)
    for ax, letter in zip(axes[0], "AB"):
        fig.add_artist(Annotation(letter, xy=(0,1), xycoords=ax.get_tightbbox,
                                  xytext=(0,7),textcoords="offset points",ha="right",va="bottom",
                                  fontsize=12,weight="bold"))
    for panel, letter in [([c],"C"),(pair_axes,"D")]:
        def bounds(renderer, panel=panel):
            box = Bbox.union([ax.get_tightbbox(renderer) for ax in panel])
            band = Bbox.union([ax.get_tightbbox(renderer) for ax in [c,*pair_axes]])
            return Bbox.from_extents(box.x0,box.y0,box.x1,band.y1)
        fig.add_artist(Annotation(letter, xy=(0,1), xycoords=bounds,xytext=(0,7),
                                  textcoords="offset points",ha="right",va="bottom",
                                  fontsize=12,weight="bold"))
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    pd.concat(tables, ignore_index=True).to_csv(OUT / "data/figure3_roc.tsv", sep="\t", index=False)
    gains.to_csv(OUT / "data/figure3_gains.tsv", sep="\t")
    page = Bbox.from_bounds(0, 0, fig.get_figwidth(), fig.get_figheight() + .0625)
    for ext in ["pdf", "svg", "png"]:
        fig.savefig(OUT / f"figure3_morgan_gain.{ext}", dpi=EXPORT_DPI, bbox_inches=page)
    plt.close(fig)
    print(f"Figure 3 generated and checked in {time.monotonic()-start:.2f} s")


if __name__ == "__main__":
    main()
