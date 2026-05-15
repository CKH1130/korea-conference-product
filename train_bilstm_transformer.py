import argparse
import json
import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parent))

from backend.services.prediction_service import PredictionServiceError, train_expected_return_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train expected-return models for ChipQ.")
    parser.add_argument("--model-type", choices=["lstm", "bilstm_transformer"], default="bilstm_transformer")
    parser.add_argument("--stocks", nargs="*", default=[], help="Ticker list. Defaults to the seeded universe.")
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--window-size", type=int, default=60)
    parser.add_argument("--forecast-horizon", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--transformer-heads", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--dim-feedforward", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = {
        "model_type": args.model_type,
        "stock_list": args.stocks,
        "start_date": args.start_date,
        "end_date": args.end_date,
        "window_size": args.window_size,
        "forecast_horizon": args.forecast_horizon,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "hidden_size": args.hidden_size,
        "num_layers": args.num_layers,
        "transformer_heads": args.transformer_heads,
        "transformer_layers": args.transformer_layers,
        "dropout": args.dropout,
        "dim_feedforward": args.dim_feedforward,
    }
    try:
        result = train_expected_return_model(payload)
    except PredictionServiceError as exc:
        print(json.dumps(exc.detail, ensure_ascii=False, indent=2))
        raise SystemExit(1) from exc
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

