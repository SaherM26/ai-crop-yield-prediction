from __future__ import annotations

from model_service import train_and_persist_model


def main() -> None:
    result = train_and_persist_model()
    metrics = result["metrics"]

    print("Crop Yield Prediction Model Results")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")


if __name__ == "__main__":
    main()
