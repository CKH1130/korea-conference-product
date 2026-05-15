import argparse
import json
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent))

from backend.services.prediction_service import PredictionServiceError, predict_expected_returns


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict expected-return μ for ChipQ.")
    parser.add_argument(
        "--model-type",
        choices=["historical_mean", "lstm", "bilstm_transformer"],
        default="historical_mean",
    )
    parser.add_argument("--stocks", nargs="*", default=[], help="Ticker list. Defaults to the seeded universe.")
    parser.add_argument("--date", default=None)
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--forecast-horizon", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = {
        "model_type": args.model_type,
        "stock_list": args.stocks,
        "date": args.date,
        "window_size": args.window_size,
        "forecast_horizon": args.forecast_horizon,
    }
    try:
        result = predict_expected_returns(payload)
    except PredictionServiceError as exc:
        print(json.dumps(exc.detail, ensure_ascii=False, indent=2))
        raise SystemExit(1) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

