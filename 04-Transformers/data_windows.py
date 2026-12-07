import csv
from datetime import datetime
from pathlib import Path

import numpy as np


CONTEXT_HOURS = 24
FORECAST_HOURS = 24
TRAIN_RATIO = 0.70
TIMESTAMP_FORMAT = "%d.%m.%Y %H:%M:%S"


def load_hourly_series(csv_path):
    """Agrega os registros existentes em médias horárias, em ordem cronológica."""
    hourly_sums = {}
    hourly_counts = {}

    with Path(csv_path).open("r", newline="", encoding="utf-8") as source:
        reader = csv.reader(source)
        header = next(reader, None)

        feature_names = tuple(header[1:])

        for row_number, row in enumerate(reader, start=2):

            timestamp = datetime.strptime(row[0], TIMESTAMP_FORMAT)
            hour = timestamp.replace(minute=0, second=0, microsecond=0)

            try:
                values = np.asarray([float(value) for value in row[1:]], dtype=np.float32)
            except ValueError as error:
                raise ValueError(f"Linha {row_number}: valor meteorológico inválido.") from error

            if hour not in hourly_sums:
                hourly_sums[hour] = np.zeros(len(feature_names), dtype=np.float64)
                hourly_counts[hour] = 0

            hourly_sums[hour] += values
            hourly_counts[hour] += 1

    timestamps = tuple(sorted(hourly_sums))
    values = np.stack([
        hourly_sums[timestamp] / hourly_counts[timestamp]
        for timestamp in timestamps
    ]).astype(np.float32)

    return timestamps, values, feature_names


def create_windows(values, context_hours=CONTEXT_HOURS, forecast_hours=FORECAST_HOURS):
    """Materializa todas as janelas contíguas da sequência fornecida."""
    if context_hours < 1 or forecast_hours < 1:
        raise ValueError("Os tamanhos de contexto e previsão devem ser positivos.")

    window_size = context_hours + forecast_hours
    if len(values) < window_size:
        feature_count = values.shape[1]
        return {
            "X": np.empty((0, context_hours, feature_count), dtype=values.dtype),
            "y_next": np.empty((0, 1, feature_count), dtype=values.dtype),
            "y_24h": np.empty((0, forecast_hours, feature_count), dtype=values.dtype),
        }

    all_windows = np.lib.stride_tricks.sliding_window_view(
        values,
        window_shape=window_size,
        axis=0,
    ).transpose(0, 2, 1).copy()

    return {
        "X": all_windows[:, :context_hours],
        "y_next": all_windows[:, context_hours:context_hours + 1],
        "y_24h": all_windows[:, context_hours:],
    }


def prepare_train_test(csv_path, train_ratio=TRAIN_RATIO):
    """Divide cronologicamente a série e materializa as janelas de treino e teste."""

    timestamps, values, feature_names = load_hourly_series(csv_path)
    split_index = int(len(values) * train_ratio)

    train = create_windows(values[:split_index])
    test = create_windows(values[split_index:])

    return {
        "feature_names": feature_names,
        "train_timestamps": timestamps[:split_index],
        "test_timestamps": timestamps[split_index:],
        "train": train,
        "test": test,
    }


if __name__ == "__main__":
    csv_path = Path(__file__).resolve().with_name("jena_climate_2009_2016.csv")
    data = prepare_train_test(csv_path)

    print(f"Variáveis: {len(data['feature_names'])}")
    for name in ("train", "test"):
        split = data[name]
        print(
            f"{name}: X={split['X'].shape}, "
            f"y_next={split['y_next'].shape}, "
            f"y_24h={split['y_24h'].shape}"
        )
