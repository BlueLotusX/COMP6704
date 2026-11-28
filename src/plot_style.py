from types import MappingProxyType

from matplotlib import rc_context
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

from src.solvers import SOLVERS

WIDTH = 5.5
STYLE = MappingProxyType({
    "Sim-GDA": ("#D55E00", "--", "o"),
    "Alt-GDA": ("#882255", ":", "P"),
    "Proj-EG": ("#0072B2", "-", "s"),
    "Proj-OGDA": ("#009E73", "-.", "^"),
    "Scalar-aGRAAL": ("#997700", "--", "D"),
    "BAT-GRAAL": ("#332288", "-", "X"),
    "ERM": ("#444444", "--", "v"),
})
RC = {
    "font.family": "DejaVu Sans", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8.7,
    "xtick.labelsize": 7.2, "ytick.labelsize": 7.2, "legend.fontsize": 7.1,
    "figure.titlesize": 9.2, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .7, "axes.grid": True, "axes.axisbelow": True,
    "grid.alpha": .18, "grid.linewidth": .48, "axes.labelpad": 3.5,
    "figure.facecolor": "white", "savefig.facecolor": "white",
    "savefig.transparent": False, "figure.constrained_layout.h_pad": .06,
    "figure.constrained_layout.w_pad": .065,
}


def style_context():
    return rc_context(RC)


def solver_style(solver):
    color, linestyle, marker = STYLE[solver]
    highlighted = solver == "BAT-GRAAL"
    return {"color": color, "linestyle": linestyle, "marker": marker,
            "linewidth": 1.75 if highlighted else 1.2,
            "markersize": 4.0 if highlighted else 3.25, "zorder": 5 if highlighted else 3}


def subplots(rows, columns, height, **kwargs):
    return plt.subplots(rows, columns, figsize=(WIDTH, height), layout="constrained", **kwargs)


def panel(axis, index, title):
    axis.set_title(f"({chr(97 + index)})  {title}", loc="left", fontweight="semibold")


def solver_legend(figure, methods=SOLVERS, title=None):
    handles = [Line2D([0], [0], label=name, **solver_style(name)) for name in methods]
    figure.legend(handles=handles, loc="outside lower center", ncol=3 if len(handles) <= 6 else 4,
                  frameon=False, title=title, title_fontsize=7.15)
