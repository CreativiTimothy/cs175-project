"""Chart colors shared by the report figures and the GUI.

Each model always gets the same color (color follows the entity, never its
rank), taken in a fixed order from a colorblind-checked categorical palette.
Benchmarks are neutral inks so they never look like one more model.
"""

MODEL_COLORS = {
    "ensemble": "#257de0",   # blue
    "lgbm": "#f47230",       # orange
    "fnn": "#00b894",        # aqua
    "logistic": "#f2a600",   # yellow
    "gru": "#ee7fac",        # magenta
    "lstm": "#008a17",       # green
    "rnn": "#6a4ce2",        # violet
    "momentum": "#ec4647",   # red
    "reversal": "#8a8a8a",
    "random": "#b5b5b5",
}
BENCHMARK_COLORS = {"spy": "#191919", "equal_weight": "#666666"}

TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
SEQUENTIAL_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = {"negative": "#ec4647", "neutral": "#efefef", "positive": "#257de0"}

MODEL_LABELS = {
    "ensemble": "Ensemble", "lgbm": "LightGBM", "fnn": "FNN", "logistic": "Logistic/Ridge", "gru": "GRU",
    "lstm": "LSTM", "rnn": "RNN", "momentum": "Momentum rule", "reversal": "Reversal rule", "random": "Random",
}
SCORE_LABELS = {"p_up": "P(up)", "p_beat": "P(beat SPY)", "q50": "Predicted return"}


def color_for(model):
    return MODEL_COLORS.get(model, "#8a8a8a")


def apply_matplotlib_style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"], "font.size": 10,
        "axes.edgecolor": AXIS, "axes.labelcolor": TEXT_SECONDARY, "axes.titlecolor": TEXT,
        "axes.titlesize": 12, "axes.titleweight": "bold", "axes.grid": True, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "legend.frameon": False, "legend.labelcolor": TEXT,
        "lines.linewidth": 2.0,
    })
