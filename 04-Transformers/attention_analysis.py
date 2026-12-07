import argparse
import json
from datetime import timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from data_windows import TRAIN_RATIO, create_windows, load_hourly_series
from transformer_model import TimeSeriesTransformer


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RUN_ID = "20261207T160506Z_67e204"


def select_contiguous_test_windows(test_timestamps, window_count, sample_count):
    candidates = []
    for start in range(window_count):
        context_and_target_times = test_timestamps[start:start + 25]
        if len(context_and_target_times) == 25 and all(
            current - previous == timedelta(hours=1)
            for previous, current in zip(context_and_target_times, context_and_target_times[1:])
        ):
            candidates.append(start)

    if not candidates:
        raise ValueError("Nenhuma janela de teste tem 24 timestamps horários consecutivos.")

    selected_positions = np.linspace(
        0,
        len(candidates) - 1,
        num=min(sample_count, len(candidates)),
        dtype=int,
    )
    return [candidates[position] for position in selected_positions]


def extract_attention(run_id, sample_count, layer_index, head_index, batch_size):
    run_dir = SCRIPT_DIR / "training_outputs" / run_id
    checkpoint_path = run_dir / "next_token_model.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint nao encontrado: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if checkpoint.get("task") != "next_token":
        raise ValueError("A analise de atencao deve usar o checkpoint da tarefa next_token.")

    config = checkpoint["model_config"]
    model = TimeSeriesTransformer(**config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    if not 0 <= layer_index < len(model.encoder_layers):
        raise ValueError(f"layer-index deve estar entre 0 e {len(model.encoder_layers) - 1}.")
    if not 0 <= head_index < config["num_heads"]:
        raise ValueError(f"head-index deve estar entre 0 e {config['num_heads'] - 1}.")

    timestamps, values, feature_names = load_hourly_series(SCRIPT_DIR / "jena_climate_2009_2016.csv")
    split_index = int(len(values) * TRAIN_RATIO)
    train_values = values[:split_index]
    test_values = values[split_index:]
    test_timestamps = timestamps[split_index:]

    mean = np.asarray(checkpoint["normalization_mean"], dtype=np.float32)
    std = np.asarray(checkpoint["normalization_std"], dtype=np.float32)
    normalized_test = (test_values - mean) / std
    test_windows = create_windows(normalized_test)

    selected_indices = select_contiguous_test_windows(
        test_timestamps,
        window_count=len(test_windows["X"]),
        sample_count=sample_count,
    )
    inputs = np.ascontiguousarray(test_windows["X"][selected_indices], dtype=np.float32)
    attention_samples = []

    with torch.no_grad():
        for start in range(0, len(inputs), batch_size):
            batch = torch.from_numpy(inputs[start:start + batch_size])
            outputs = model(batch, return_attention=True, forecast_steps=1)
            layer_attention = outputs["attention"][layer_index]
            attention_samples.append(layer_attention[:, head_index].cpu().numpy())

    attention_samples = np.concatenate(attention_samples, axis=0)
    mean_attention = attention_samples.mean(axis=0)

    output_dir = run_dir / "attention_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "attention_samples.npz",
        attention=attention_samples,
        mean_attention=mean_attention,
        test_window_indices=np.asarray(selected_indices, dtype=np.int64),
    )
    np.savetxt(
        output_dir / "attention_mean.csv",
        mean_attention,
        delimiter=",",
        fmt="%.8f",
        header=",".join(f"token_{index - 23:+d}h" for index in range(24)),
        comments="",
    )

    positions = np.arange(-23, 1)
    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(mean_attention, origin="upper", aspect="auto", cmap="magma")
    tick_positions = np.asarray([*range(0, 24, 2), 23])
    tick_labels = [f"{positions[index]:+d}" for index in tick_positions]
    axis.set_xticks(tick_positions, tick_labels)
    axis.set_yticks(tick_positions, tick_labels)
    axis.set_xlabel("Token consultado (hora relativa ao fim da janela)")
    axis.set_ylabel("Token que consulta (hora relativa ao fim da janela)")
    axis.set_title(f"Atencao media: camada {layer_index + 1}, cabeca {head_index}")
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("Peso medio de atencao")
    figure.tight_layout()
    figure.savefig(output_dir / "attention_heatmap.png", dpi=180)
    plt.close(figure)

    mean_by_key_position = mean_attention.mean(axis=0)
    sample_details = []
    for index in selected_indices:
        sample_details.append({
            "window_index_in_test": int(index),
            "window_start": test_timestamps[index].isoformat(),
            "window_end": test_timestamps[index + 23].isoformat(),
        })

    summary = {
        "run_id": run_id,
        "task_checkpoint": checkpoint["task"],
        "layer_index_zero_based": layer_index,
        "head_index_zero_based": head_index,
        "sample_count": len(selected_indices),
        "feature_count": len(feature_names),
        "context_tokens": 24,
        "selected_samples": sample_details,
        "mean_attention_row_sum_min": float(mean_attention.sum(axis=1).min()),
        "mean_attention_row_sum_max": float(mean_attention.sum(axis=1).max()),
        "mean_key_attention_by_relative_position": {
            f"{position:+d}h": float(weight)
            for position, weight in zip(positions, mean_by_key_position)
        },
        "most_attended_key_position": f"{positions[int(mean_by_key_position.argmax())]:+d}h",
        "mean_attention_on_main_diagonal": float(np.diag(mean_attention).mean()),
        "interpretation_scope": "Atencao descreve pesos do mecanismo, nao causalidade.",
    }
    (output_dir / "attention_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Amostras contiguas usadas: {len(selected_indices)}")
    print(f"Camada: {layer_index + 1}; cabeca: {head_index}")
    print(f"Soma das linhas da matriz media: {summary['mean_attention_row_sum_min']:.6f} a {summary['mean_attention_row_sum_max']:.6f}")
    print(f"Posicao consultada com maior peso medio: {summary['most_attended_key_position']}")
    print(f"Diagonal principal media: {summary['mean_attention_on_main_diagonal']:.6f}")
    print(f"Artefatos: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Extrai e agrega pesos de atencao do Transformer treinado.")
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--layer-index", type=int, default=1, help="Indice baseado em zero; padrao: ultima camada (2 camadas).")
    parser.add_argument("--head-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    if args.samples < 1 or args.batch_size < 1:
        raise SystemExit("samples e batch-size devem ser positivos.")
    extract_attention(args.run_id, args.samples, args.layer_index, args.head_index, args.batch_size)


if __name__ == "__main__":
    main()
