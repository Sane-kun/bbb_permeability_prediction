"""Plot split-specific similarity profiles and two preselected test compounds."""
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.text import Annotation
from matplotlib.transforms import Bbox
from fontTools.pens.recordingPen import RecordingPen
from fontTools.svgLib.path import parse_path
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

from figure_fonts import EXPORT_DPI, LEGEND_SIZE, use_arial
from plot_figure3 import MODELS, NAMES, MARKERS, SPLITS, REFERENCE_GRAY

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results/evaluation"
OUT = ROOT / "figures"
BINS = ["low", "middle", "high"]
STYLES = ["-", "--", ":"]
SPLIT_COLORS = ["#F04445", "#00B9C9", "#BC40DE"]
ATOM_LABEL_COLORS = {7: "#103FE0", 8: "#F03A0B", 16: "#E6DB00"}


def load_data():
    setup = json.loads((ROOT / "config/test_evaluation.json").read_text())
    preds = pd.read_csv(ROOT / "results/predictions/test_primary.tsv", sep="\t")
    pairs = preds.pivot(index=["split","model","seed","source_id","y"], columns="variant",
                        values="prob").reset_index()
    nn = pd.read_csv(EVAL / "similarity_neighbors.tsv", sep="\t")
    pairs = pairs.merge(nn, on=["split","source_id"], validate="many_to_one")
    assert len(pairs) * 2 == len(preds)
    for variant in ["base","morgan"]:
        assert pairs[variant].between(0,1).all()
        pairs[f"{variant}_class"] = pairs[variant].ge(setup["threshold"]).astype(int)
    correct_base = pairs.base_class.eq(pairs.y)
    correct_morgan = pairs.morgan_class.eq(pairs.y)
    pairs["fixed"] = ~correct_base & correct_morgan
    pairs["broken"] = correct_base & ~correct_morgan
    keys = ["split","model","bin"]
    counts = pairs.groupby([*keys,"seed"]).agg(test_n=("source_id","size"),fixed=("fixed","sum"),
                                               broken=("broken","sum"))
    counts["net_per_100"] = 100 * (counts.fixed - counts.broken) / counts.test_n
    actual = counts.groupby(keys).mean()
    saved = pd.read_csv(EVAL / "similarity_flips_mean.tsv", sep="\t").set_index(keys).sort_index()
    assert len(saved) == 27 and actual.index.equals(saved.index)
    for name in actual:
        np.testing.assert_allclose(actual[name], saved[name], atol=1e-10)
    strata = pd.read_csv(EVAL / "similarity_strata.tsv", sep="\t")
    profiles = saved.reset_index().merge(strata[["split","bin","q1","q2","minimum","maximum"]],
                                         on=["split","bin"], validate="many_to_one")
    examples = pd.read_csv(EVAL / "example_molecules.tsv", sep="\t").set_index("direction")
    assert set(examples.index) == {"fixed","broken"} and examples.status.eq("selected").all()
    master = pd.read_csv(ROOT / "data/molecules_and_splits.tsv", sep="\t").set_index("source_id")
    selected = pairs[pairs.split.eq(setup["primary_split"]) & pairs.source_id.isin(examples.source_id)].copy()
    for direction, ex in examples.iterrows():
        row = master.loc[ex.source_id]
        assert row.parent == ex.parent and row.label == ex.label and row[setup["primary_split"]] == "test"
        part = selected[selected.source_id.eq(ex.source_id)]
        np.testing.assert_allclose(part.similarity, ex.similarity)
        assert part.bin.eq(ex.bin).all() and part.y.eq(ex.y).all()
        dm = part[part.model.eq("D-MPNN")]
        assert len(dm) == 3 and dm[direction].all()
        assert set(part.model) == set(MODELS)
    return profiles, examples, selected


def molecular_paths(ax, smiles):
    """Render RDKit's 2D depiction as vector paths, including the atom glyphs and wedges."""
    width, height = 490, 165
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.useBWAtomPalette()
    opts.fixedBondLength = 30
    opts.minFontSize = 17
    opts.fontFile = findfont(FontProperties(family="Arial"), fallback_to_default=False)
    molecule = Chem.MolFromSmiles(smiles)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, molecule)
    drawer.FinishDrawing()
    ax.set(xlim=(0,width), ylim=(height,0), aspect="equal")
    ax.set_axis_off()
    path_codes = {"moveTo":MplPath.MOVETO, "lineTo":MplPath.LINETO,
                  "qCurveTo":MplPath.CURVE3, "curveTo":MplPath.CURVE4}
    for element in ET.fromstring(drawer.GetDrawingText()).findall("{*}path"):
        pen = RecordingPen()
        parse_path(element.attrib["d"], pen)
        verts, codes = [], []
        for command, points in pen.value:
            if command == "closePath":
                verts.append((0,0))
                codes.append(MplPath.CLOSEPOLY)
            elif command != "endPath":
                verts.extend(points)
                codes.extend([path_codes[command]] * len(points))
        style = dict(pair.split(":",1) for pair in element.get("style","").split(";") if pair)
        fill = style.get("fill",element.get("fill","none"))
        # RDKit tags each glyph with atom-N; bond paths carry a leading bond-N tag.
        tag = element.get("class", "").split()
        if len(tag) == 1 and tag[0].startswith("atom-"):
            atom = molecule.GetAtomWithIdx(int(tag[0][5:]))
            fill = ATOM_LABEL_COLORS.get(atom.GetAtomicNum(), fill)
        ax.add_patch(PathPatch(MplPath(verts,codes), facecolor=fill, edgecolor=style.get("stroke","none"),
                               linewidth=.85, joinstyle="miter", capstyle="butt"))


def example_panel(ax, ex, selected):
    ax.set(xlim=(0,1), ylim=(-.125,1))
    ax.set_axis_off()
    ax.text(0,1,f"Molecule {ex.source_id}", va="top", weight="bold", fontsize=10)
    ax.text(1,1,"Observed " + ex.label.replace("-","−"), va="top", ha="right")
    ax.text(0,.885,f"Max. Tanimoto similarity: {ex.similarity:.3f} ({ex.bin})",va="top",fontsize=8.5)
    molecular_paths(ax.inset_axes([.02,.405,.96,.35], transform=ax.transData), ex.parent)
    headers = ["Model","Without FP","With FP"]
    edges = np.linspace(0, 1, len(headers)+1)
    positions = (edges[:-1] + edges[1:]) / 2
    top_rule, mid_rule, bottom_rule = .319, .207, -.137
    for x, label in zip(positions,headers):
        ax.text(x,(top_rule+mid_rule)/2,label,ha="center",va="center",fontsize=8,weight="bold")
    ax.hlines([top_rule,mid_rule,bottom_rule],0,1,color="#879096",lw=[.85,.55,.85],clip_on=False)
    row_pitch = (mid_rule-bottom_rule) / len(MODELS)
    for i, (model, name) in enumerate(zip(MODELS, NAMES)):
        runs = selected[selected.source_id.eq(ex.source_id) & selected.model.eq(model)]
        y = mid_rule - (i+.5)*row_pitch
        ax.text(positions[0],y,name,ha="center",va="center",fontsize=8.5)
        changed = runs.base_class.ne(runs.morgan_class).all()
        for x, variant in zip(positions[1:],["base","morgan"]):
            classes = runs[f"{variant}_class"].unique()
            assert len(classes) == 1, "A single displayed call requires seed agreement"
            ax.text(x,y,"BBB+" if classes[0] else "BBB−",ha="center",va="center",fontsize=8.5,
                    weight="bold" if changed and variant == "morgan" else "normal")


def main():
    start = time.monotonic()
    profiles, examples, selected = load_data()
    use_arial()
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "axes.edgecolor":"#535353","axes.linewidth":.75,
                         "xtick.major.size":3,"ytick.major.size":3,
                         "pdf.fonttype":42,"svg.fonttype":"none","figure.facecolor":"white",
                         "axes.facecolor":"white","savefig.facecolor":"white"})
    fig = plt.figure(figsize=(8.15,6.23))
    upper = fig.add_gridspec(1,3,left=.115,right=.978,bottom=.6142,top=.8711,wspace=.38)
    lower = fig.add_gridspec(1,2,left=.0567,right=.978,bottom=.0440,top=.4473,wspace=.21)
    top_axes, bottom_axes = [], []
    for col,(model,name) in enumerate(zip(MODELS,NAMES)):
        ax = fig.add_subplot(upper[col])
        top_axes.append(ax)
        ax.axhline(0,color=REFERENCE_GRAY,lw=.85,ls=(0,(3,3)))
        block = profiles[profiles.model.eq(model)].set_index(["split","bin"])
        for split, color, marker, ls in zip(SPLITS,SPLIT_COLORS,MARKERS,STYLES):
            vals = block.loc[split].loc[BINS,"net_per_100"]
            ax.plot(range(3),vals,color=color,ls=ls,marker=marker,ms=4,lw=1.35)
        ax.set(xticks=range(3),xticklabels=["Low","Middle","High"],xlim=(-.16,2.16),
               yticks=[-10,-5,0,5,10],ylim=(-10.5,10.5),xlabel="Similarity to training set")
        ax.set_title(name,fontsize=9.5,weight="bold",pad=6)
    top_axes[0].set_ylabel("Net correct per 100 molecules")
    handles = [Line2D([],[],ls=ls,marker=m,color=color,lw=1,ms=4,label=f"Split {i}")
               for i,(m,ls,color) in enumerate(zip(MARKERS,STYLES,SPLIT_COLORS),1)]
    top_axes[0].legend(handles=handles,loc="lower right",fontsize=LEGEND_SIZE,frameon=False,
                       labelspacing=.17,handlelength=1.7,handletextpad=.4,borderaxespad=.20)
    for col, direction in enumerate(["fixed","broken"]):
        ax = fig.add_subplot(lower[col])
        bottom_axes.append(ax)
        example_panel(ax, examples.loc[direction], selected)
    for axes, letters in [(top_axes,"ABC"),(bottom_axes,"DE")]:
        for ax, letter in zip(axes,letters):
            def bounds(renderer, ax=ax, axes=axes):
                box = ax.get_tightbbox(renderer)
                row = Bbox.union([other.get_tightbbox(renderer) for other in axes])
                return Bbox.from_extents(box.x0,row.y0,box.x1,row.y1)
            fig.add_artist(Annotation(letter,(0,1),xycoords=bounds,xytext=(0,7),
                                      textcoords="offset points",ha="right",va="bottom",
                                      fontsize=12,weight="bold"))
    tables = OUT / "data"
    tables.mkdir(parents=True,exist_ok=True)
    profiles.to_csv(tables / "figure4_similarity_profiles.tsv",sep="\t",index=False)
    examples.reset_index().merge(selected[["source_id","model","seed","base","morgan","base_class",
                                           "morgan_class"]],on="source_id",validate="one_to_many").to_csv(
        tables / "figure4_examples.tsv",sep="\t",index=False)
    # Trim only the top margin; preserve the two row layouts and bottom margin.
    page = Bbox.from_bounds(0, 0, fig.get_figwidth(), fig.get_figheight() - .1095)
    for ext in ["pdf","svg","png"]:
        fig.savefig(OUT / f"figure4_similarity.{ext}",dpi=EXPORT_DPI,bbox_inches=page)
    plt.close(fig)
    print(f"Checked 27 estimates and both examples; rendered in {time.monotonic()-start:.2f} s")


if __name__ == "__main__":
    main()
