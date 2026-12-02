"""Render the B3DB cohort flow and frozen scaffold assignments (Figure 1)."""
from itertools import groupby
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd

from figure_fonts import EXPORT_DPI, LEGEND_SIZE, use_arial

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"
SPLITS = ["split_1", "split_2", "split_3"]
ROLES = ["train", "validation", "test"]
COLORS = {"train": "#D9DCE0", "validation": "#F2D369", "test": "#CA91D5"}


def main():
    start = time.monotonic()
    data = pd.read_csv(ROOT / "data/molecules_and_splits.tsv", sep="\t")
    audit = pd.read_csv(ROOT / "data/row_audit.tsv", sep="\t")
    flow = audit.status.value_counts()
    assert set(flow.index) == {"included", "parse_failed", "duplicate"}
    assert data.source_id.is_unique and data.parent.is_unique
    assert set(data.source_id) == set(audit.loc[audit.status == "included", "source_id"])
    assert data.scaffold.notna().all() and data[SPLITS].isin(ROLES).all().all()
    groups = data.groupby("scaffold")
    assert groups[SPLITS].nunique().eq(1).all().all()
    scaffolds = groups[SPLITS].first().assign(molecules=groups.size()).reset_index()
    tests = scaffolds[SPLITS].eq("test")
    assert tests.sum(axis=1).le(1).all()
    # Place each test block first in split order, then group by the full role pattern.
    scaffolds["test_block"] = np.where(tests.any(axis=1), tests.to_numpy().argmax(axis=1)+1, 4)
    scaffolds = scaffolds.sort_values(["test_block", *SPLITS, "scaffold"]).reset_index(drop=True)
    scaffolds.insert(0, "display_index", scaffolds.index+1)
    assignments = data[SPLITS].melt(var_name="split", value_name="role")
    counts = pd.crosstab(assignments.split, assignments.role)
    counts = counts.loc[SPLITS, ROLES]
    metadata = pd.read_csv(ROOT / "data/split_summary.tsv", sep="\t")
    for row in metadata.itertuples():
        split = f"split_{row.split}"
        assert counts.loc[split, row.role] == row.molecules
        assert scaffolds[split].eq(row.role).sum() == row.scaffolds
    n = len(scaffolds)
    classes = data.label.value_counts()
    use_arial()
    plt.rcParams.update({"font.size":9, "text.color":"#222222",
                         "figure.facecolor":"white", "savefig.facecolor":"white",
                         "pdf.fonttype":42, "svg.fonttype":"none"})
    grid_height = 4.75
    # Match Figure 2's visible inter-row whitespace at the common export width.
    extra_row_gap = .1583
    fig = plt.figure(figsize=(8.15, grid_height + extra_row_gap))
    row_height = grid_height / fig.get_figheight()

    def row_axes(bottom):
        axes = fig.add_axes([0, bottom, 1, row_height])
        axes.set(xlim=(0, 1), ylim=(0, 1))
        axes.axis("off")
        return axes

    ax = row_axes(1 - row_height)
    def label(x, y, s, size=9, va="center", **kw):
        return ax.text(x, y, s, fontsize=size, va=va, **kw)
    split_label_left = .050

    def panel_letter(letter, left, top_artists):
        def top_bounds(renderer):
            return Bbox.union([item.get_window_extent(renderer) for item in top_artists])
        ax.annotate(letter, (left, 1), xycoords=(ax.transData, top_bounds),
                    xytext=(0, 7), textcoords="offset points", ha="right",
                    va="bottom", fontsize=12, weight="bold")
    ink = "#606A71"
    mid = .748
    rows = [mid+.137, mid, mid-.137]

    def arrow(start, end, y):
        ax.annotate("", xy=(end,y), xytext=(start,y),
                    arrowprops=dict(arrowstyle="->", lw=.95, color=ink, mutation_scale=11,
                                    shrinkA=0, shrinkB=0))

    page_height_pt = grid_height * 72
    title_gap = 19.5 / page_height_pt
    renderer = fig.canvas.get_renderer()

    workflow_patches = []

    def workflow_box(left, right, y, text, *, size=9, accent=None, title=None):
        x = (left+right)/2
        body = label(x, y, text.splitlines()[0], size, ha="center", linespacing=1.35)
        first_height = body.get_window_extent(renderer).height / ax.bbox.height
        body.set_text(text)
        body_height = body.get_window_extent(renderer).height / ax.bbox.height
        content_height = body_height
        if title:
            heading = label(x, y, title, size, ha="center", weight="bold")
            title_height = heading.get_window_extent(renderer).height / ax.bbox.height
            content_height = title_height/2 + title_gap + body_height - first_height/2
            heading.set_y(y + (content_height-title_height)/2)
            body.set_y(y - (content_height-body_height)/2)
        height = max(.094, content_height + 15 / page_height_pt)
        box = Rectangle((left,y-height/2),right-left,height,facecolor="white",
                        edgecolor=accent or "#A6AFB4",linewidth=1.1 if accent else .65)
        ax.add_patch(box)
        workflow_patches.append(box)

    page_width_pt = fig.get_figwidth() * 72
    widths = np.array([100, 68, 88, 77, 93]) / page_width_pt
    # Direct, fork, merge-and-fork, and merge transitions.
    gaps = np.array([18, 26, 40, 26]) / page_width_pt
    columns = []
    x = split_label_left
    for i,width in enumerate(widths):
        if i:
            x += gaps[i-1]
        columns.append((x,x+width))
        x += width
    prep, split_col, model_col, fp, evaluate = columns
    workflow_box(*prep,mid,f"B3DB: {len(data):,} molecules",title="Data preparation",size=8.7)
    workflow_box(*split_col,mid,"3 fixed splits",title="Scaffold split",size=8.7)

    models = [("Logistic regression", "#4C78C6"),
              ("Random forest", "#EF8730"),
              ("D-MPNN", "#55A66D")]
    for y,(model,color) in zip(rows,models):
        workflow_box(*model_col,y,model,accent=color)

    fp_rows = [mid+.077,mid-.077]
    for y,name in zip(fp_rows,["Without Morgan\nfingerprint","With Morgan\nfingerprint"]):
        workflow_box(*fp,y,name)
    workflow_box(*evaluate,mid,"Compare ΔAUC\nacross splits",title="Test-set evaluation",size=8.4)

    # Give a many-to-many transition distinct merge and fork junctions within one gap.
    levels = [[mid],[mid],rows,fp_rows,[mid]]
    for i,(sources,targets) in enumerate(zip(levels,levels[1:])):
        from_x, to_x = columns[i][1], columns[i+1][0]
        if columns[i] == model_col:
            gap = to_x-from_x
            merge_x = from_x + gap/3
            fork_x = to_x - gap/3
            ax.hlines(sources,from_x,merge_x,color=ink,lw=.8)
            ax.vlines(merge_x,min(sources),max(sources),color=ink,lw=.8)
            ax.hlines(mid,merge_x,fork_x,color=ink,lw=.8)
            ax.vlines(fork_x,min(targets),max(targets),color=ink,lw=.8)
            for y in targets:
                arrow(fork_x,to_x-.001,y)
            continue
        junction = (from_x+to_x)/2
        for y in sources:
            ax.hlines(y,from_x,junction,color=ink,lw=.8)
        if sources != targets:
            ax.vlines(junction,min(sources+targets),max(sources+targets),color=ink,lw=.8)
        for y in targets:
            arrow(junction,to_x-.001,y)

    panel_letter("A",split_label_left,workflow_patches)
    ax = row_axes(0)
    acyclic = data.scaffold.eq("ACYCLIC").sum()
    left, right = .098,.561
    # Allow about 20.5 pt between B and C, counting C's panel letter.
    table_left, table_right = .611,.983
    # Anchor both panel tops first, then translate the entire table with its title.
    lower_panel_top = .456
    scaffold_label = label((left+right)/2,.083,f"Scaffold groups in a shared order (n = {n:,})",
                           8.5,ha="center")
    table_title = label((table_left+table_right)/2,lower_panel_top,"Number of molecules per scaffold split",
                        9.5,ha="center",va="top",weight="bold")
    title_height = table_title.get_window_extent(renderer).height / ax.bbox.height
    top_rule = lower_panel_top - title_height/2 - .035
    # Match the full height of B, including its scaffold-axis label.
    mid_rule = top_rule - 22 / page_height_pt
    header_y = (top_rule + mid_rule) / 2
    key_y = header_y - 7.5 / page_height_pt
    bottom_rule = scaffold_label.get_window_extent(renderer).transformed(ax.transData.inverted()).y0
    row_pitch = (mid_rule - bottom_rule) / len(SPLITS)
    first_row_y = mid_rule - row_pitch/2
    panel_letter("C",table_left,[table_title])
    edges = np.linspace(table_left, table_right, len(ROLES)+2)
    split_x, *col_x = (edges[:-1] + edges[1:]) / 2
    label(split_x,header_y,"Split",9,ha="center",weight="bold")
    legend_artists = []
    for key_x,x,role in zip([.17,.30,.445],col_x,ROLES):
        legend_artists.extend(ax.plot(key_x,.443,marker="s",ms=6,color=COLORS[role]))
        legend_artists.append(label(key_x+.012,lower_panel_top,role.capitalize(),LEGEND_SIZE,va="top"))
        label(x,header_y,role.capitalize(),9,ha="center")
        ax.plot([x-.014,x+.014],[key_y]*2,color=COLORS[role],lw=2.4,solid_capstyle="round")
    ax.hlines([top_rule,mid_rule,bottom_rule],table_left,table_right,color="#879096",lw=[.85,.55,.85])
    panel_letter("B",split_label_left,legend_artists)
    for j,split in enumerate(SPLITS):
        y=.344-.088*j
        label(split_label_left,y,f"Split {j+1}",9,ha="left")
        table_y = first_row_y - j * row_pitch
        label(split_x,table_y,f"Split {j+1}",9,ha="center")
        pos=0
        for role, group in groupby(scaffolds[split]):
            length=sum(1 for _ in group)
            ax.add_patch(Rectangle((left+(right-left)*pos/n,y-.028),
                                   (right-left)*length/n,.056,
                                   facecolor=COLORS[role],linewidth=0,antialiased=False))
            if role in ("validation", "test"):
                label(left+(right-left)*(pos+length/2)/n, y, f"{length:,}",
                      8.5, color="#252525", ha="center")
            pos+=length
        assert pos==n
        for x,role in zip(col_x,ROLES):
            label(x,table_y,f"{counts.loc[split,role]:,}",9,ha="center")
    root = OUT / "data"
    root.mkdir(parents=True,exist_ok=True)
    totals = {"source_records":len(audit), **flow.to_dict(), **classes.to_dict(),
              "scaffold_groups":n, "acyclic_molecules":acyclic}
    pd.Series(totals,name="count").rename_axis("category").to_csv(root/"figure1_flow.tsv",sep="\t")
    scaffolds.drop(columns="test_block").to_csv(root/"figure1_scaffold_roles.tsv",sep="\t",index=False)
    metadata.to_csv(root/"figure1_split_counts.tsv",sep="\t",index=False)
    # Extend only the top edge to align the first panel letter with Figure 2.
    page = Bbox.from_bounds(0, 0, fig.get_figwidth(), fig.get_figheight() + .19)
    for ext in ["pdf","svg","png"]:
        fig.savefig(OUT/f"figure1_cohort_splits.{ext}",dpi=EXPORT_DPI,bbox_inches=page)
    plt.close(fig)
    print(f"{n:,} scaffold positions verified; rendered in {time.monotonic()-start:.2f} s")


if __name__ == "__main__":
    main()
