"""Loading settings files and building the folder paths every step uses."""

import copy
from pathlib import Path

import yaml

# The project root is the folder that contains the stockai package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _deep_merge(base, override):
    """Return base updated with override. Nested dictionaries are merged key by
    key, so an override file only needs the values it changes."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_config(path):
    """Read a YAML settings file. A file containing `extends: other.yaml`
    starts from other.yaml and overrides only what it lists."""
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}

    parent = config.pop("extends", None)
    if parent:
        config = _deep_merge(load_config(path.parent / parent), config)
    config["config_path"] = str(path)
    return config


class Paths:
    """All folders and files for one run (for example run_name 'full' or 'quick').

    Keeping them in one place means every module agrees on where things live:
      data/<run>/raw       downloaded bars and news
      data/<run>/interim   universe membership, 15:00 snapshots, weekly bars
      data/<run>/processed model-ready tables (features + labels)
      outputs/<run>/       evaluation results, figures, live predictions
      models/<run>/        final trained models used by the GUI
    """

    def __init__(self, config):
        run = config.get("run_name", "default")
        self.run = run
        self.data = PROJECT_ROOT / config["paths"]["data"] / run
        self.raw = self.data / "raw"
        self.interim = self.data / "interim"
        self.processed = self.data / "processed"
        self.outputs = PROJECT_ROOT / config["paths"]["outputs"] / run
        self.models = PROJECT_ROOT / config["paths"]["models"] / run

        # Raw downloads
        self.assets = self.raw / "assets.parquet"
        self.daily_raw = self.raw / "daily_raw.parquet"          # unadjusted prices (universe filters)
        self.daily_adj = self.raw / "daily_adjusted.parquet"     # split/dividend adjusted (features, labels)
        self.bars30_dir = self.raw / "bars_30min"                # one file per quarter
        self.bars1_dir = self.raw / "bars_1min"                  # 1-minute archive, one file per quarter
        self.news = self.raw / "news.parquet"

        # Derived tables
        self.membership = self.interim / "membership.parquet"
        self.snapshots = self.interim / "daily_snapshots.parquet"
        self.news_scored = self.interim / "news_scored.parquet"

    def dataset(self, timeframe, universe):
        return self.processed / f"{timeframe}_{universe}.parquet"

    def walkforward_dir(self, timeframe, name, holdout=False):
        folder = "holdout" if holdout else "walkforward"
        return self.outputs / folder / timeframe / name

    def model_dir(self, timeframe, universe, model_name):
        return self.models / timeframe / universe / model_name

    def predictions_file(self, timeframe, universe):
        return self.outputs / "predictions" / f"{timeframe}_{universe}.csv"

    def make_dirs(self):
        for folder in (self.raw, self.interim, self.processed, self.outputs, self.models, self.bars30_dir, self.bars1_dir):
            folder.mkdir(parents=True, exist_ok=True)


def bar_type(config, timeframe):
    """The kind of bars a timeframe is built from: '1day', '1week', '1month',
    '30min', or any other 'Nmin' where N divides the 390-minute session
    (5min, 15min, 65min, 78min, 130min, 195min ...).
    Several timeframes can share a bar type (1day and 1day_open both use daily
    bars but trade at different times)."""
    return config["timeframes"][timeframe].get("bars", timeframe)


def intraday_minutes(kind):
    """Bar length in minutes for an intraday bar type ('5min' -> 5), else None."""
    if kind.endswith("min") and kind[:-3].isdigit():
        return int(kind[:-3])
    return None


def uses_minute_archive(config):
    """True when some timeframe needs intraday bars other than the downloaded
    30-minute ones; those are built from the 1-minute archive."""
    return any(intraday_minutes(bar_type(config, tf)) not in (None, 30) for tf in config["timeframes"])


def decision_mode(config, timeframe):
    """For daily bars: 'close', 'next_open' or 'preclose' (see default.yaml)."""
    return config["timeframes"][timeframe].get("decision", "close")


def positions_carry_over(config, timeframe):
    """True when one period's exit is the next period's entry (daily
    close-to-close), so stocks that stay in the top k are held without new
    trading costs. See backtest.py."""
    return bar_type(config, timeframe) == "1day" and decision_mode(config, timeframe) == "close"


def preclose_timeframes(config):
    """Timeframes that need 15:00 snapshots built from 30-minute bars."""
    return [tf for tf in config["timeframes"]
            if bar_type(config, tf) == "1day" and decision_mode(config, tf) == "preclose"]


def resolve_project_path(relative):
    """Turn a path from the settings file into an absolute path."""
    path = Path(relative)
    return path if path.is_absolute() else PROJECT_ROOT / path


def read_symbol_file(relative):
    """Read a text file with one ticker symbol per line."""
    path = resolve_project_path(relative)
    with open(path, encoding="utf-8") as handle:
        return [line.strip().upper() for line in handle if line.strip() and not line.startswith("#")]
