"""Render the manuscript's ten result figures from frozen CSVs.

Run python paper/plot_figures.py with pandas, numpy, matplotlib and Times
New Roman installed. Coordinates for layout are points at print size.
The architecture and results/final are never written to.
"""
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Patch
import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parent
DATA = PAPER.parent / "results" / "final"
FONT = "Times New Roman"
INK, GRAY, GRID = "#182632", "#445462", "#d9e0e4"
GREEN, BLUE, RED = "#087354", "#12549a", "#a02235"
PURPLE, OCHRE, TEAL = "#774698", "#b45b09", "#00839a"
PALE = "#e6f3ed"
OPT, MLP, PRIOR, FULL = "C-RPD-Opt", "C-RPD-MLP", "C-RPD-FastPrior", "GNN-Full"
FIX, STATIC, NR = OPT + "-FixedShare", "StaticRPD", "NonRobustDPP"
SAFE, DUAL = "MAPPO-GAT-Safe", "MAPPO-GAT-Safe-Dual"
DRO = ["WDRO-Cantelli", "EmpBernstein-DRO", "EmpBernstein-Exp"]
WORK, BV, DV, COMPLETE = "work_pct", "battery_viol_pct", "deadline_viol_pct", "full_pct"
SHORT = {OPT: "Opt", FIX: "Fixed-Share", MLP: "MLP", PRIOR: "FastPrior",
         FULL: "Full", STATIC: "Static", NR: "Nonrobust", SAFE: "Safe",
         DUAL: "Safe-Dual", "GNN-IntraOnly": "IntraOnly", "BinaryOFDMA": "Binary OFDMA",
         "BinaryOFDMA-Fair": "Opt-Binary", OPT + "-Binary": "Opt-Binary",
         OPT + "-Rand": "Random expert", "StaticRPD-FIFO": "Static-FIFO",
         "MAPPO-GAT-Clip": "GAT-Clip",
         **dict(zip(DRO, ["Cantelli", "Emp. Bernstein", "Exp. Bernstein"]))}
STYLE = {"font.family": FONT, "font.size": 8.5, "pdf.fonttype": 42,
         "axes.spines.top": False, "axes.spines.right": False,
         "axes.spines.left": False, "axes.edgecolor": "#83929d",
         "axes.linewidth": .55, "axes.axisbelow": True, "text.color": INK,
         "axes.labelcolor": INK, "xtick.color": GRAY, "ytick.color": INK,
         "xtick.major.size": 2.1, "ytick.major.size": 0, "xtick.major.pad": 2,
         "xtick.major.width": .55, "grid.color": GRID, "grid.linewidth": .45,
         "legend.frameon": False, "legend.handletextpad": .5, "legend.borderpad": 0,
         "legend.borderaxespad": 0, "legend.columnspacing": 1.6,
         "axes.unicode_minus": True, "lines.solid_capstyle": "round"}


def read(name, folder="tables"):
    return pd.read_csv(DATA / folder / (name + ".csv"), float_precision="round_trip")


def canvas(h, w=499):
    return plt.figure(figsize=(w / 72, h / 72), dpi=144)


def point(fig, x, y):
    w, h = fig.get_size_inches() * 72
    return x / w, 1 - y / h


def label(fig, x, y, s, size=9.5, color=INK, bold=True, align="left"):
    return fig.text(*point(fig, x, y), s, size=size, color=color, va="center",
                    ha=align, weight="bold" if bold else "normal")


def axes(fig, x, y, w, h, grid="y"):
    a, b = point(fig, x, y+h)
    ax = fig.add_axes([a, b, point(fig, w, 0)[0], 1-point(fig, 0, h)[1]])
    if grid:
        ax.grid(axis=grid)
    return ax


def export(fig, name):
    fig.savefig(PAPER / "figures" / (name + ".pdf"), facecolor="white",
                metadata={"CreationDate": None, "Title": name})
    plt.close(fig)


def legend(fig, x, y, items, cols=None, loc="center", handles=2, size=8.6):
    fig.legend(handles=items, loc=loc, bbox_to_anchor=point(fig, x, y),
               ncol=cols or len(items), handlelength=handles, fontsize=size)


def key(name, color, marker, ls="None"):
    return Line2D([], [], color=color, ls=ls, lw=1.25, marker=marker,
                  ms=4.4, mew=.6, label=SHORT.get(name, name))


def rows(ax, names, show, highlight=True):
    n = len(names)
    ax.set_ylim(n-.5, -.5)
    ax.set_yticks(range(n), [SHORT.get(s, s) for s in names] if show else [])
    for i in range(n):
        if i % 2 == 0:
            ax.axhspan(i-.5, i+.5, fc=PALE if highlight and not i else "#f3f6f8", zorder=-3)
    if show and highlight:
        ax.get_yticklabels()[0].set(color=GREEN, weight="bold")


def intervals(df, metric):
    v = df[metric].to_numpy()
    d = np.array([v-df[metric+"_lo"].to_numpy(), df[metric+"_hi"].to_numpy()-v])
    assert np.isfinite(d).all() and d.min() >= -1.e-9, metric
    return v, np.maximum(d, 0)


def forest(ax, df, metric, dy, color, marker, ms=3.7):
    v, e = intervals(df, metric)
    ax.errorbar(v, np.arange(len(df))+dy, xerr=e, fmt=marker, ms=ms, mew=.7,
                elinewidth=1, capsize=1.35, color=color, zorder=4)


def target(ax, t, vertical=False, color=RED, ls="--"):
    (ax.axvline if vertical else ax.axhline)(t, color=color, ls=ls, lw=.9, zorder=2)


def risks():
    fig = canvas(216)
    panels = [
        (read("E1").query("channel=='3gpp_inf_sl'"),
         [OPT, OPT+"-Binary", "BinaryOFDMA", STATIC, "StaticRPD-FIFO", NR]),
        (read("E2").query("drift_mode=='step'"),
         [OPT, FIX, OPT+"-Rand", *DRO, "EKF-RPD", STATIC, NR])]
    for i, (df, order) in enumerate(panels):
        g = df.set_index("policy").loc[order]
        top = [15, 108][i]
        label(fig, 2, top-9, ["a   E1 · InF-SL", "b   E2 · Step"][i])
        for j, (k, title) in enumerate(zip([WORK, BV, DV],
                ["Work (%)", "Battery violations (%)", "Deadline violations (%)"])):
            x = 70 + j*146
            label(fig, x, top-9, title, 9)
            label(fig, x+133, top-9, "Mean", 8, GRAY, False, "right")
            ax = axes(fig, x, top, 105, len(g)*10.4, "x")
            rows(ax, order, j == 0)
            if j == 1:
                ax.set_xscale("symlog", linthresh=2)
                ax.set_xticks([0, 1, 2, 5, 10, 30, 100], ["0", "1", "2", "5", "10", "30", "100"])
                ax.set_xlim(-.13, 110)
            elif j == 0:
                ax.set_xticks([0, 4, 8, 12, 16] if not i else [0, 8, 16, 24, 32])
                ax.set_xlim(-.4, 18 if not i else 34)
            else:
                ax.set_xticks([0, 1, 3, 6, 9] if not i else [0, .5, 1, 1.5, 2, 2.5],
                              ["0","1","3","6","9"] if not i else ["0","0.5","1","1.5","2","2.5"])
                ax.set_xlim(-.1 if not i else -.05, 10.9 if not i else 2.9)
            ax.tick_params(axis="x", labelsize=8)
            if j:
                target(ax, 3-j, True)
                for tick in ax.get_xticklabels():
                    if tick.get_text() == str(3-j):
                        tick.set(color=RED, weight="bold")
            for r, (_, row) in enumerate(g.iterrows()):
                c = GREEN if r == 0 else "#405975"
                ax.hlines(r, row[k+"_lo"], row[k+"_hi"], lw=1.3, color=c)
                ax.plot(row[k], r, "D" if not r else "o", color=c, ms=3.6, mew=.6)
                ax.text(133/105, r, f"{row[k]:.3f}", transform=ax.get_yaxis_transform(),
                        ha="right", va="center", color=c, size=8.3, weight="bold" if not r else "normal")
    export(fig, "fig2_e1_e2_fair")


def step():
    f = read("events_aligned").query("clock=='sync' and -20<=offset<=60")
    raw = read("events", "performance").query("clock=='sync' and -20<=offset<=60")
    series = [(OPT, GREEN, "-"), (FIX, BLUE, "--")]
    fig, sup = canvas(188), canvas(171)
    for i, (metric, title, ticks, ymax) in enumerate([
            ("bv", "a   Battery violations (pooled count)", [0, 60, 120], 145),
            ("attempts", "b   Dispatch attempts (pooled count)", [0, 75, 150], 175),
            ("bits", "c   Delivered work (kbit per seed)", [0, 8, 16], 18),
            ("margin_uj", "a   Battery margin before dispatch (µJ)", [0, 10, 20, 30], 38)]):
        margin = i == 3
        page = sup if margin else fig
        x, top, w, h = (50, 17, 440, 55) if margin else (22, 16+i*55, 376, 34)
        label(page, x, top-10, title)
        ax = axes(page, x, top, w, h)
        ax.axvline(0, c=RED, lw=1.2, ls=":", zorder=5)
        for j, (p, c, ls) in enumerate(series):
            g = f[f.policy == p].sort_values("offset").set_index("offset")
            scale = 1000 if i == 2 else 1
            y = g[metric] / scale
            if i == 0:
                y = y.where(g.attempts > 0)
            if i >= 2:
                ax.fill_between(g.index, g[metric+"_lo"]/scale, g[metric+"_hi"]/scale,
                                color=c, alpha=.16, lw=0)
            ax.plot(g.index, y, color=c, ls=ls, lw=1.25, zorder=4-j)
            if not margin:
                ax.plot(0, y.loc[0], marker="os"[j], ms=4, color=c, mec="white", mew=.4, zorder=6)
                label(fig, 413, top+9+j*15, SHORT[p], 8.6, c, False)
                label(fig, 496, top+9+j*15, format(y.loc[0], ".2f" if i==2 else ".0f"), 9, c, True, "right")
        ax.set(yticks=ticks, ylim=(-ymax*.05, ymax), xlim=(-20.5, 60.5))
        ax.tick_params(bottom=i == 2, labelbottom=i == 2)
        ax.set_xticks(range(-20, 61, 10))
        if i == 2:
            ax.get_xticklabels()[2].set(color=RED, weight="bold")
            ax.set_xlabel("Slot relative to the step at t = 333", labelpad=2)
    for page, right in [(fig, 398), (sup, 490)]:
        legend(page, right, 6, [key(p, c, None, ls) for p, c, ls in series], loc="center right")
    label(fig, 455, 6, "At t = 333", 9, RED, True, "center")
    fig.add_artist(Line2D([405/499]*2, [.14, .99], transform=fig.transFigure, lw=.6, c="#a6b4bc"))
    export(fig, "fig3_dtaci_dynamics")

    label(sup, 50, 85, "b   Dispatch attempts by seed")
    legend(sup, 490, 85, [Patch(fc=GREEN, label="Attempt"), Patch(fc="#d5dade", label="No attempt")],
           loc="center right", handles=1.3)
    ax = axes(sup, 50, 95, 440, 51, None)
    for j, (p, _, _) in enumerate(series):
        g = raw[raw.policy == p].pivot(index="seed", columns="offset", values="attempts")
        assert g.shape == (10, 81) and not g.isna().any().any()
        for r, values in enumerate(g.to_numpy()):
            for x in np.flatnonzero(values > 0):
                ax.add_patch(Rectangle((x-20.5, r+10*j), 1, 1, fc=GREEN, ec="none"))
    ax.set_facecolor("#d5dade")
    ax.set(xlim=(-20.5,60.5), ylim=(20,0), xticks=range(-20,61,10))
    ax.set_yticks([5,15], ["Opt", "Fixed-Share"])
    ax.hlines(range(1,20), -20.5,60.5, color="white", lw=.25)
    ax.axhline(10, color="white", lw=1.5)
    target(ax, 0, True, RED, ":")
    ax.set_xlabel("Slot relative to the step at t = 333", labelpad=2)
    export(sup, "fig3_supp_margin_coverage")


def curve(ax, g, metric, style, shift, z):
    color, marker, ls = style
    v, e = intervals(g, metric)
    x = np.arange(len(v))+shift
    ax.errorbar(x, v, yerr=e, color=color, ls=ls, marker=marker, ms=4.2,
                lw=1.2, elinewidth=.85, mew=.7, capsize=1.65, zorder=z)


def loads():
    df = read("matched_load")
    order = [OPT, FIX, *DRO, STATIC]
    styles = [(GREEN,"o","-"), (BLUE,"s","--"), (RED,"^","-."),
              (PURPLE,"D",(0,(4,1.5))), (OCHRE,"h",":"), (INK,"v",(0,(6,2)))]
    fig = canvas(228)
    legend(fig, 250, 7, [key(p,*s) for p,s in zip(order, styles)])
    for i, (k, title, ticks, lim) in enumerate([
            (WORK, "a   Work (%)", [0,25,50,75,100], (-5,103)),
            (BV, "b   Battery violations (%)", [0,1,2,10,100], (-.23,130)),
            (DV, "c   Deadline violations (%)", [0,1,2,3], (-.12,3.15)),
            ("end_queued_pct", "d   End backlog (%)", [0,25,50,75,100], (-5,103))]):
        x, y = 22+(i%2)*251, 36+(i//2)*96
        label(fig, x, y-10, title)
        ax = axes(fig, x, y, 221, 67)
        if k == BV:
            ax.set_yscale("symlog", linthresh=2, linscale=1.55)
            label(fig, x+221, y-10, "Log above 2%", 8, GRAY, False, "right")
        if k in (BV, DV):
            target(ax, 2 if k==BV else 1, color=GRAY, ls=":")
        for j, (p, style) in enumerate(zip(order, styles)):
            g = df[df.policy == p].sort_values("load")
            curve(ax, g, k, style, .047*(j-2.5), 10-j)
        ax.set_yticks(ticks, [str(t) for t in ticks])
        ax.set(xlim=(-.34,4.34), ylim=lim)
        ax.set_xticks(range(5), [f"{v:g}" for v in g.load])
    label(fig, 250, 221, "Expected arrivals per user per slot", 9, INK, False, "center")
    export(fig, "fig_s3_matched_load")


def traces():
    fig = canvas(254)
    df, sh = read("E3"), read("E4")
    names = [OPT, MLP, PRIOR, FULL, "BinaryOFDMA-Fair", "SplitGreedy", STATIC, "BinaryOFDMA"]
    label(fig, 2, 7, "a   Discrete DVFS")
    legend(fig, 495, 7, [key("Work", GREEN,"o"), key("Full requests", BLUE,"s")],
           loc="center right", handles=1)
    for j, ms in enumerate([2, 5]):
        x = 70 + 221*j
        label(fig, x+96, 19, f"{ms} ms deadline · Share (%)", 9, INK, True, "center")
        ax = axes(fig, x, 27, 196, 87, "x")
        g = df[df.deadline_ms == ms].set_index("policy").loc[names]
        rows(ax, names, not j)
        for k, dy, c, m in [(WORK,-.19,GREEN,"o"), (COMPLETE,.19,BLUE,"s")]:
            forest(ax, g, k, dy, c, m, 3.2)
        ax.set(xlim=(0,19), xticks=range(0,19,3))
    names = [OPT, FULL, "GNN-IntraOnly", MLP, PRIOR, DUAL, SAFE]
    label(fig, 2, 139, "Shanghai trace")
    legend(fig, 495, 139, [key("Sustained overlap (S)", BLUE,"s"),
           key("Event-resolved (A)", GREEN,"o")], loc="center right", handles=1)
    for j, k in enumerate([WORK, BV]):
        x = 70 + 221*j
        label(fig, x, 154, ["b   Work (%)", "c   Battery violations (%)"][j], 9)
        label(fig, x+202, 154, "A − S (pp)", 8, GRAY, False, "right")
        ax = axes(fig, x, 162, 158, 77, "x")
        rows(ax, names, not j)
        s, a = [sh[sh.clock == clock].set_index("policy").loc[names,k] for clock in ("sync","segmented")]
        for i, (start, end) in enumerate(zip(s,a)):
            ax.annotate("", (end,i), (start,i), arrowprops=dict(
                arrowstyle="-|>", color="#52697a", lw=.95, shrinkA=2, shrinkB=2, mutation_scale=9))
            ax.text(202/158, i, f"{end-start:+.2f}".replace("-", "−"),
                    transform=ax.get_yaxis_transform(), ha="right", va="center", size=8.4)
        ax.plot(s, range(len(s)), "s", color=BLUE, ms=3.9, mew=.5)
        ax.plot(a, range(len(a)), "o", color=GREEN, ms=4.1, mew=.5)
        if j:
            ax.set(xlim=(0,1), xticks=np.arange(6)*.2)
        else:
            ax.set(xlim=(29,38.5), xticks=range(30,39,2))
    export(fig, "fig4_real_traces_e3_e4")


def scaling():
    fig = canvas(137)
    f = read("timing").query("superframe_interval==1")
    order = [MLP, OPT, FULL, PRIOR]
    styles = [(BLUE,"s","--"), (GREEN,"o","-"), (RED,"^","-."), (PURPLE,"D",":")]
    legend(fig, 250, 7, [key(p,*s) for p,s in zip(order,styles)])
    for i, k in enumerate([WORK, "barrier_p99_ms"]):
        x = 20+250*i
        label(fig, x, 25, ["a   Work (%)", "b   Estimated barrier P99 (ms)"][i])
        ax = axes(fig, x, 35, 223, 73)
        for j, (p, style) in enumerate(zip(order, styles)):
            g = f[f.policy==p].sort_values("users")
            curve(ax, g, k, style, (j-1.5)*.079, 7-j)
        ax.set(xlim=(-.32,3.32), ylim=(0,3.65) if i else (14,37),
               yticks=[0,1,2,3] if i else [15,20,25,30,35])
        ax.set_xticks(range(4), ["4 / 50", "9 / 200", "16 / 500", "25 / 1000"])
    label(fig, 250, 130, "Network size (cells / users)", 9, INK, False, "center")
    export(fig, "fig6a_e5_scaling")


def ablation():
    f = read("E6").set_index(["condition","policy"])
    conditions = ["base"]*4 + ["gamma0.05","DelayedOCV","DelayedOCV-Adap","DelayedOCV-6","DelayedOCV-8"]
    policies = [OPT, "C-RPD-BatOnly","C-RPD-NoPowerOpt","C-RPD-NoPrecharge","C-RPD-SingleACI"]+[OPT]*4
    names = ["Opt","Battery only","No power opt.","No precharge","Single step (0.05)",
             "OCV, no buffer","Adaptive","Fixed 6 µJ","Fixed 8 µJ"]
    g = f.loc[list(zip(conditions, policies))]
    assert len(g) == 9 and g.load.eq(.08).all()
    fig = canvas(191)
    for j, pair in enumerate([[(BV,"BV",RED), (DV,"DV",BLUE)],
                              [(WORK,"Work",GREEN), (COMPLETE,"Full requests",BLUE)]]):
        x = 74 + j*221
        label(fig, x, 7, ["a   Violations (%)", "b   Completion (%)"][j])
        legend(fig, x+198, 7, [key(t,c,m) for (_,t,c),m in zip(pair,"os")],
               loc="center right", handles=.85, size=8.3)
        ax = axes(fig, x, 19, 198, 156, "x")
        rows(ax, names, not j)
        for i, (metric, _, color) in enumerate(pair):
            forest(ax, g, metric, (i-.5)*.38, color, "os"[i])
            if not j:
                target(ax, 2-i, True, color, ":")
        ax.axhline(4.5, color="#657788", lw=.85)
        ax.set(xlim=(-.12,9) if not j else (0,14), xticks=range(0,10) if not j else range(0,15,2))
        if not j:
            for ix, c in [(1, BLUE), (2, RED)]:
                ax.get_xticklabels()[ix].set(color=c, weight="bold")
    export(fig, "fig6b_e6_ablation")


def learning():
    tr = read("training", "performance").query("exp=='E4'")
    names = [MLP, FULL, SAFE, DUAL, "MAPPO-GAT-Clip", "MAPPO-GAT", "PPO-Lagrangian", "LyDROO"]
    styles = [(GREEN,"o","-"), (BLUE,"^","--"), (RED,"s","-."), (PURPLE,"D",":"),
              (OCHRE,"h","--"), (INK,"v",(0,(5,2))), ("#6f5e45","p","-."),
              (TEAL,"P",(0,(3,1,1,1)))]
    fig = canvas(319)
    legend(fig, 250, 13, [key(p,*s) for p,s in zip(names,styles)], 4)
    for j, prefix in enumerate(["", "val_"]):
        x = 40 + j*244
        label(fig, x, 39, ["a   Training · five-episode trailing mean", "b   Validation · selection window"][j])
        for i, k in enumerate([WORK,BV,DV]):
            ax = axes(fig, x, 50+i*83, 209, 68)
            for r, (p, (c, m, ls)) in enumerate(zip(names, styles)):
                table = tr[tr.policy==p].pivot(index="episode", columns="seed",
                                              values=prefix+k).dropna(how="all")
                y = table.mean(axis=1)
                if not j:
                    y = y.rolling(5, min_periods=1).mean()
                ax.plot(y.index, y, color=c, ls=ls, lw=1.05, marker=m, ms=3.6,
                        mew=.55, markevery=1 if j else (r, 12))
            ax.set_ylabel(["Work (%)", "BV (%)", "DV (%)"][i], labelpad=3)
            ax.set_xlim((8,62) if j else (0,61))
            ax.set_xticks(range(10,61,10))
            ax.tick_params(bottom=i==2, labelbottom=i==2)
            if i:
                ax.set_yscale("symlog", linthresh=2, linscale=.85)
                ticks = [0,1,2,10,50] if i == 1 else [0,1,2,5,20]
                ax.set_yticks(ticks, list(map(str,ticks)))
                ax.set_ylim(-.08,65 if i == 1 else 25)
                target(ax, 3-i, color=GRAY, ls=":")
            else:
                ax.set(ylim=(0,62), yticks=[0,20,40,60])
    label(fig, 250, 310, "Episode   ·   BV and DV use a linear scale to 2% and a logarithmic scale above 2%.",
          8.5, GRAY, False, "center")
    export(fig, "fig_s1_learning_curves")


def segments():
    fig = canvas(130, 349)
    legend(fig, 180, 8, [Patch(fc=c, label=t) for c,t in
           [("#ccd5dc","Precharge"),(GREEN,"Uplink"),(BLUE,"Edge processing")]], handles=1.35)
    ax = axes(fig, 34, 29, 306, 73, "x")
    ax.set(xlim=(0,4), ylim=(-.65,1.65))
    ax.set_yticks([1,0], ["Cell 1","Cell 2"])
    ax.set_xticks(np.arange(9)*.5, [f"{x/2:g}" for x in range(9)])
    ax.set_xlabel("Time within the 10 ms frame (ms) · First 4 ms shown", labelpad=3)
    ax.axvspan(1.5, 2, color="#fae2df", zorder=-2)
    for y, start, end in [(1,.25,2), (0,1.5,3.15)]:
        for l,r,c in [(0,start,"#ccd5dc"),(start,end,GREEN),(end,end+.25,BLUE)]:
            ax.barh(y, r-l, left=l, height=.53, fc=c, ec="white", lw=.5)
        ax.text((start+end)/2, y, "Uplink", color="white", weight="bold", va="center", ha="center")
    for t in [1.5,2]:
        target(ax, t, True)
    ax.annotate("Mutual interference (0.5 ms)", (1.75,.5), (2.33,.5), va="center",
                ha="left", color=RED, weight="bold", arrowprops=dict(arrowstyle="-|>", color=RED, lw=.9))
    ax.annotate("", (1.5,1.62), (2,1.62), arrowprops=dict(arrowstyle="<->", lw=.9, color=RED))
    ax.text(1.75,1.76,"1.5–2.0 ms", weight="bold", color=RED, ha="center")
    export(fig, "fig_s2_segments")


def feedback():
    df = read("buffers")
    fig = canvas(288, 429)
    methods = [("fixed8","Fixed 8 µJ",GREEN,"o","-"), ("fixed6","Fixed 6 µJ",BLUE,"s","--"),
               ("none","No buffer",RED,"^","-."), ("adaptive","Adaptive",PURPLE,"D",":")]
    legend(fig, 221, 7, [key(name,*s) for _,name,*s in methods])
    for j, stress in enumerate([False,True]):
        x = 40 + j*198
        label(fig, x, 26, ["a   Normal reporting", "b   Permanent deletion"][j])
        for i, k in enumerate([WORK, BV, DV]):
            ax = axes(fig, x, 36+75*i, 182, 61)
            for u, (code, _, *style) in enumerate(methods):
                g = df[(df.stress==stress) & (df.condition=="ocv-"+code)].sort_values("delay_b")
                curve(ax, g, k, style, .088*(u-1.5), 7-u)
            ax.set_xticks(range(4), [f"{r.delay_b} / {r.noise_uj:g}" for r in g.itertuples()])
            ax.set_yticks([[32,35,38,41],[0,.4,.8,1.2],[0,.2,.4]][i])
            ax.set(xlim=(-.34,3.34), ylim=[(30,42),(-.06,1.23),(-.015,.53)][i])
            ax.tick_params(bottom=i==2, labelbottom=i==2, labelleft=not j)
            if not j:
                ax.set_ylabel(["Work (%)","BV (%)","DV (%)"][i])
    label(fig, 221, 267, "Battery feedback delay (slots) / OCV noise standard deviation (µJ)", 9, INK, False, "center")
    label(fig, 221, 281, "The BV and DV targets (2% and 1%) lie above the plotted ranges.", 8.5, GRAY, False, "center")
    export(fig, "fig_s4_ocv")


if __name__ == "__main__":
    for weight in ["normal", "bold"]:
        font_manager.findfont(font_manager.FontProperties(family=FONT, weight=weight), fallback_to_default=False)
    with mpl.rc_context(STYLE):
        risks()
        step()
        loads()
        traces()
        scaling()
        learning()
        segments()
        ablation()
        feedback()

