"""Command-line entry point: python -m stockai <command> --config <file>

Commands, in the order you normally run them:
  download     get bars and news from Alpaca (resumable)
  build        turn bars into model-ready tables (features + labels)
  evaluate     walk-forward training and testing of every model
  sentiment    news-sentiment study (May 2026 onward)
  report       figures and tables for the final report
  train-final  train the models used for live predictions
  predict      today's top-k stocks (the GUI calls this too)
  all          download, build, evaluate, sentiment, report, train-final, predict

Run `python -m stockai <command> --help` for the options of one command.
"""

import argparse
import time

from stockai.config import load_config


def main():
    parser = argparse.ArgumentParser(prog="python -m stockai", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, help_text):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("--config", default="config/default.yaml", help="settings file (default: config/default.yaml)")
        return command

    download = add("download", "download bars and news from Alpaca")
    download.add_argument("--update", action="store_true", help="only refresh the most recent data")
    download.add_argument("--skip-news", action="store_true")
    download.add_argument("--skip-intraday", action="store_true")
    download.add_argument("--minutes", action="store_true",
                          help="also download the 1-minute archive (universes under minute_archive in the config)")
    download.add_argument("--only-minutes", action="store_true",
                          help="only download the 1-minute archive (needs an earlier download for the universes)")

    build = add("build", "build feature/label tables")
    build.add_argument("--timeframe", help="only this timeframe (1day, 1day_open, 1week, 1month, 30min ...)")
    build.add_argument("--universe", help="only this universe")

    evaluate = add("evaluate", "walk-forward evaluation")
    evaluate.add_argument("--timeframe", help="only this timeframe")
    evaluate.add_argument("--universe")
    evaluate.add_argument("--models", help="comma-separated subset of models.enabled")
    evaluate.add_argument("--holdout", action="store_true", help="train on everything before holdout_start, test on the holdout")
    evaluate.add_argument("--skip-transfer", action="store_true")
    evaluate.add_argument("--force", action="store_true", help="retrain models that already have saved predictions")

    add("sentiment", "news-sentiment study")

    report = add("report", "make figures and tables")
    report.add_argument("--holdout", action="store_true")

    final = add("train-final", "train the live-prediction models")
    final.add_argument("--timeframe")
    final.add_argument("--universe")

    predict = add("predict", "rank today's stocks")
    predict.add_argument("--timeframe")
    predict.add_argument("--universe")
    predict.add_argument("--no-update", action="store_true", help="skip downloading the latest bars first")

    everything = add("all", "run the whole pipeline")
    everything.add_argument("--skip-news", action="store_true")

    args = parser.parse_args()
    config = load_config(args.config)
    started = time.time()

    if args.command == "download":
        from stockai.download import run_download
        run_download(config, update=args.update, skip_news=args.skip_news, skip_intraday=args.skip_intraday,
                     minutes=args.minutes, only_minutes=args.only_minutes)

    elif args.command == "build":
        from stockai.dataset import run_build
        run_build(config, timeframe=args.timeframe, universe=args.universe)

    elif args.command == "evaluate":
        from stockai.walkforward import run_evaluate
        models = args.models.split(",") if args.models else None
        run_evaluate(config, timeframe=args.timeframe, universe=args.universe, models=models,
                     holdout=args.holdout, skip_transfer=args.skip_transfer, force=args.force)

    elif args.command == "sentiment":
        from stockai.news import run_sentiment_study
        run_sentiment_study(config)

    elif args.command == "report":
        from stockai.report import run_report
        run_report(config, holdout=args.holdout)

    elif args.command == "train-final":
        from stockai.predict import run_train_final
        run_train_final(config, timeframe=args.timeframe, universe=args.universe)

    elif args.command == "predict":
        from stockai.predict import run_predict
        run_predict(config, timeframe=args.timeframe, universe=args.universe, update=not args.no_update)

    elif args.command == "all":
        from stockai.dataset import run_build
        from stockai.download import run_download
        from stockai.news import run_sentiment_study
        from stockai.predict import run_predict, run_train_final
        from stockai.report import run_report
        from stockai.walkforward import run_evaluate
        run_download(config, skip_news=args.skip_news)
        run_build(config)
        run_evaluate(config)
        if not args.skip_news:
            run_sentiment_study(config)
        run_report(config)
        run_train_final(config)
        run_predict(config, update=False)

    print(f"Done in {(time.time() - started) / 60:.1f} minutes.")


if __name__ == "__main__":
    main()
