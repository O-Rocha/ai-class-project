import argparse
import csv
import json
import os
import random
import signal
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data_windows import TRAIN_RATIO, create_windows, load_hourly_series
from transformer_model import TimeSeriesTransformer


SCRIPT_DIR = Path(__file__).resolve().parent
OUTPUT_ROOT = SCRIPT_DIR / "training_outputs"
TASKS = (
    ("next_token", "y_next", "next_token"),
    ("next_24_hours", "y_24h", "forecast"),
)
HISTORY_FIELDS = ("task", "epoch", "train_mse_normalized")
INTERRUPTED = False


def utc_now():
    return datetime.now(timezone.utc)


def atomic_torch_save(payload, path):
    path = Path(path)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("wb") as output:
        torch.save(payload, output)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary_path, path)
    try:
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except OSError:
        pass


def atomic_json_save(payload, path):
    path = Path(path)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output:
        json.dump(payload, output, indent=2, ensure_ascii=False)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary_path, path)


def write_history(history, run_dir):
    path = run_dir / "training_history.csv"
    temporary_path = path.with_suffix(".csv.tmp")
    with temporary_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=HISTORY_FIELDS)
        writer.writeheader()
        writer.writerows(history)
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary_path, path)


def save_loss_plot(history, run_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 5))
    has_series = False
    for task_name, _, _ in TASKS:
        task_history = [row for row in history if row["task"] == task_name]
        if task_history:
            has_series = True
            axis.plot(
                [row["epoch"] for row in task_history],
                [row["train_mse_normalized"] for row in task_history],
                marker="o",
                label=task_name,
            )
    axis.set_xlabel("Época")
    axis.set_ylabel("MSE de treino (normalizado)")
    axis.set_title("Perda de treino por época")
    axis.grid(True, linestyle="--", alpha=0.4)
    if has_series:
        axis.legend()
    figure.tight_layout()

    path = run_dir / "training_loss.png"
    temporary_path = run_dir / "training_loss.tmp.png"
    figure.savefig(temporary_path, dpi=160)
    plt.close(figure)
    os.replace(temporary_path, path)


def save_run_state(state, run_dir):
    atomic_torch_save(state, run_dir / "resume_checkpoint.pt")


def request_stop(signum, frame):
    global INTERRUPTED
    INTERRUPTED = True


def install_signal_handlers():
    signal.signal(signal.SIGINT, request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, request_stop)


def remaining_seconds(deadline_utc):
    return (deadline_utc - utc_now()).total_seconds()


def create_model(inputs, args, device):
    return TimeSeriesTransformer(
        input_features=inputs.shape[-1],
        context_tokens=inputs.shape[1],
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_encoder_layers=args.encoder_layers,
        feedforward_dim=args.feedforward_dim,
        forecast_tokens=args.forecast_tokens,
        dropout=args.dropout,
    ).to(device)


def run_train_batch(model, optimizer, criterion, batch_inputs, batch_targets, output_key, device):
    batch_inputs = batch_inputs.to(device)
    batch_targets = batch_targets.to(device)
    optimizer.zero_grad(set_to_none=True)
    predictions = model(
        batch_inputs,
        return_attention=False,
        forecast_steps=batch_targets.shape[1],
    )[output_key]
    loss = criterion(predictions, batch_targets)
    loss.backward()
    optimizer.step()
    return loss.item(), len(batch_inputs)


def run_eval_batch(model, batch_inputs, batch_targets, output_key, device):
    batch_inputs = batch_inputs.to(device)
    batch_targets = batch_targets.to(device)
    with torch.no_grad():
        predictions = model(
            batch_inputs,
            return_attention=False,
            forecast_steps=batch_targets.shape[1],
        )[output_key]
    return predictions.cpu().numpy(), batch_inputs.cpu().numpy(), batch_targets.cpu().numpy()


def calibrate_runtime(train_data, test_data, args, device):
    """Estima épocas e avaliação cronometrando minibatches representativas."""
    train_times = {}
    eval_times = {}

    for task_index, (task_name, target_key, output_key) in enumerate(TASKS):
        model = create_model(train_data["X"], args, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        criterion = nn.MSELoss()
        x_batch = torch.from_numpy(np.ascontiguousarray(train_data["X"][:args.batch_size]))
        y_batch = torch.from_numpy(np.ascontiguousarray(train_data[target_key][:args.batch_size]))
        model.train()

        start = time.monotonic()
        run_train_batch(model, optimizer, criterion, x_batch, y_batch, output_key, device)
        train_times[task_name] = max(time.monotonic() - start, 0.001)

        eval_x = torch.from_numpy(np.ascontiguousarray(test_data["X"][:args.batch_size]))
        eval_y = torch.from_numpy(np.ascontiguousarray(test_data[target_key][:args.batch_size]))
        model.eval()
        start = time.monotonic()
        run_eval_batch(model, eval_x, eval_y, output_key, device)
        eval_times[task_name] = max(time.monotonic() - start, 0.001)

        del model, optimizer
        print(
            f"Calibração {task_name}: lote treino={train_times[task_name]:.2f}s, "
            f"lote teste={eval_times[task_name]:.2f}s",
            flush=True,
        )

    train_steps = {
        task_name: (len(train_data[target_key]) + args.batch_size - 1) // args.batch_size
        for task_name, target_key, _ in TASKS
    }
    test_steps = {
        task_name: (len(test_data[target_key]) + args.batch_size - 1) // args.batch_size
        for task_name, target_key, _ in TASKS
    }
    estimated_epoch_seconds = sum(
        train_times[task_name] * train_steps[task_name] * args.calibration_safety_factor
        for task_name, _, _ in TASKS
    )
    estimated_eval_seconds = sum(
        eval_times[task_name] * test_steps[task_name] * args.calibration_safety_factor
        for task_name, _, _ in TASKS
    )
    return estimated_epoch_seconds, estimated_eval_seconds


def model_config(model, args):
    return {
        "input_features": model.input_features,
        "context_tokens": model.context_tokens,
        "d_model": args.d_model,
        "num_heads": args.num_heads,
        "num_encoder_layers": args.encoder_layers,
        "feedforward_dim": args.feedforward_dim,
        "forecast_tokens": model.forecast_tokens,
        "dropout": args.dropout,
    }


def save_task_model(model, task_name, args, run_dir):
    payload = {
        "model_state_dict": model.state_dict(),
        "task": task_name,
        "model_config": model_config(model, args),
        "normalization_mean": args.normalization_mean.tolist(),
        "normalization_std": args.normalization_std.tolist(),
        "run_id": run_dir.name,
    }
    path = run_dir / f"{task_name}_model.pt"
    atomic_torch_save(payload, path)
    return path


def checkpoint_payload(
    phase,
    task_index,
    epoch_index,
    batch_offset,
    permutation,
    epoch_loss_sum,
    epoch_seen,
    model,
    optimizer,
    history,
    generator,
    eval_progress,
    deadline_iso,
    run_config,
):
    return {
        "phase": phase,
        "task_index": task_index,
        "epoch_index": epoch_index,
        "batch_offset": batch_offset,
        "permutation": permutation,
        "epoch_loss_sum": epoch_loss_sum,
        "epoch_seen": epoch_seen,
        "model_state_dict": model.state_dict() if model is not None else None,
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "history": history,
        "shuffle_generator_state": generator.get_state(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "eval_progress": eval_progress,
        "eval_task_index": 0,
        "eval_results": {},
        "deadline_utc": deadline_iso,
        "run_config": run_config,
    }


def restore_rng_state(state, generator):
    random.setstate(state["python_rng_state"])
    np.random.set_state(state["numpy_rng_state"])
    torch.set_rng_state(state["torch_rng_state"])
    if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    generator.set_state(state["shuffle_generator_state"])


def evaluate_task(model, task_name, target_key, output_key, test_data, args, device, deadline_utc, run_dir, state):
    x_all = test_data["X"]
    y_all = test_data[target_key]
    if args.max_test_samples:
        x_all = x_all[:args.max_test_samples]
        y_all = y_all[:args.max_test_samples]

    total_batches = (len(x_all) + args.batch_size - 1) // args.batch_size
    progress = state.get("eval_progress")
    if not progress or progress.get("task") != task_name:
        progress = {
            "task": task_name,
            "next_batch": 0,
            "squared_error": 0.0,
            "absolute_error": 0.0,
            "persistence_squared_error": 0.0,
            "persistence_absolute_error": 0.0,
            "element_count": 0,
            "sample_count": 0,
        }

    model.eval()
    for batch_index in range(progress["next_batch"], total_batches):
        if INTERRUPTED or remaining_seconds(deadline_utc) <= args.finalization_reserve_seconds:
            if progress["element_count"] == 0:
                return None, progress
            count = progress["element_count"]
            return {
                "model_mse": progress["squared_error"] / count,
                "model_mae": progress["absolute_error"] / count,
                "persistence_mse": progress["persistence_squared_error"] / count,
                "persistence_mae": progress["persistence_absolute_error"] / count,
                "test_examples": progress["sample_count"],
                "complete": False,
            }, progress

        start = batch_index * args.batch_size
        end = min(start + args.batch_size, len(x_all))
        prediction, batch_inputs, targets = run_eval_batch(
            model,
            torch.from_numpy(np.ascontiguousarray(x_all[start:end])),
            torch.from_numpy(np.ascontiguousarray(y_all[start:end])),
            output_key,
            device,
        )

        mean = args.normalization_mean.reshape(1, 1, -1)
        std = args.normalization_std.reshape(1, 1, -1)
        prediction = prediction * std + mean
        targets = targets * std + mean
        persistence = np.repeat(batch_inputs[:, -1:, :] * std + mean, targets.shape[1], axis=1)

        progress["squared_error"] += float(np.square(prediction - targets).sum())
        progress["absolute_error"] += float(np.abs(prediction - targets).sum())
        progress["persistence_squared_error"] += float(np.square(persistence - targets).sum())
        progress["persistence_absolute_error"] += float(np.abs(persistence - targets).sum())
        progress["element_count"] += int(targets.size)
        progress["sample_count"] += int(len(targets))
        progress["next_batch"] = batch_index + 1

        state.update({"phase": "evaluation", "eval_progress": progress})
        save_run_state(state, run_dir)
        print(
            f"Avaliação {task_name}: lote {batch_index + 1}/{total_batches}; "
            f"restam {max(remaining_seconds(deadline_utc), 0):.0f}s",
            flush=True,
        )

    count = progress["element_count"]
    metrics = {
        "model_mse": progress["squared_error"] / count,
        "model_mae": progress["absolute_error"] / count,
        "persistence_mse": progress["persistence_squared_error"] / count,
        "persistence_mae": progress["persistence_absolute_error"] / count,
        "test_examples": progress["sample_count"],
        "complete": progress["next_batch"] == total_batches,
    }
    return metrics, progress


def main():
    parser = argparse.ArgumentParser(description="Treinamento Transformer com deadline absoluto e retomada segura.")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--time-limit-minutes", type=float, default=60.0)
    parser.add_argument("--epochs", type=int, default=20, help="Alvo máximo de épocas por tarefa.")
    parser.add_argument("--min-epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--d-model", type=int, default=64)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--encoder-layers", type=int, default=2)
    parser.add_argument("--feedforward-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--checkpoint-every-batches", type=int, default=10)
    parser.add_argument("--evaluation-reserve-seconds", type=float, default=600.0)
    parser.add_argument("--finalization-reserve-seconds", type=float, default=120.0)
    parser.add_argument("--calibration-safety-factor", type=float, default=1.5)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    args = parser.parse_args()

    if args.epochs < 1 or args.min_epochs < 1 or args.min_epochs > args.epochs:
        raise SystemExit("Épocas inválidas: use 1 <= min-epochs <= epochs.")
    if args.batch_size < 1 or args.checkpoint_every_batches < 1:
        raise SystemExit("batch-size e frequência de checkpoint devem ser positivos.")
    if args.time_limit_minutes <= 0 or args.d_model % args.num_heads:
        raise SystemExit("Limite de tempo deve ser positivo e d-model divisível por num-heads.")

    torch.set_num_threads(args.threads)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_id = args.run_id or utc_now().strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:6]
    run_dir = OUTPUT_ROOT / run_id
    state_path = run_dir / "resume_checkpoint.pt"
    manifest_path = run_dir / "run_manifest.json"

    if args.resume:
        if not run_dir.is_dir() or not state_path.exists() or not manifest_path.exists():
            raise SystemExit(f"Não há execução retomável com run-id={run_id}.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        deadline_utc = datetime.fromisoformat(manifest["deadline_utc"])
        if utc_now() >= deadline_utc:
            raise SystemExit(f"Deadline absoluto expirado ({deadline_utc.isoformat()}); execução preservada.")
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        if state["run_config"] != manifest["run_config"]:
            raise SystemExit("Configuração da retomada não corresponde ao manifesto da execução.")
        args.epochs = manifest["effective_epochs"]
        run_config = manifest["run_config"]
        args.batch_size = run_config["batch_size"]
        args.learning_rate = run_config["learning_rate"]
        args.d_model = run_config["d_model"]
        args.num_heads = run_config["num_heads"]
        args.encoder_layers = run_config["encoder_layers"]
        args.feedforward_dim = run_config["feedforward_dim"]
        args.dropout = run_config["dropout"]
        args.seed = run_config["seed"]
        args.threads = run_config["threads"]
        args.max_train_samples = run_config["max_train_samples"]
        args.max_test_samples = run_config["max_test_samples"]
        args.checkpoint_every_batches = run_config["checkpoint_every_batches"]
        args.evaluation_reserve_seconds = manifest["runtime_estimate"]["evaluation_reserve_seconds"]
        args.finalization_reserve_seconds = run_config["finalization_reserve_seconds"]
        args.calibration_safety_factor = run_config["calibration_safety_factor"]
    else:
        if run_dir.exists():
            raise SystemExit(f"A pasta {run_dir} já existe; use --resume --run-id {run_id} ou escolha outro run-id.")
        run_dir.mkdir(parents=True)
        started_at = utc_now()
        deadline_utc = started_at + timedelta(minutes=args.time_limit_minutes)
        run_config = {
            "epochs_target": args.epochs,
            "min_epochs": args.min_epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "d_model": args.d_model,
            "num_heads": args.num_heads,
            "encoder_layers": args.encoder_layers,
            "feedforward_dim": args.feedforward_dim,
            "dropout": args.dropout,
            "seed": args.seed,
            "threads": args.threads,
            "max_train_samples": args.max_train_samples,
            "max_test_samples": args.max_test_samples,
            "checkpoint_every_batches": args.checkpoint_every_batches,
            "evaluation_reserve_seconds": args.evaluation_reserve_seconds,
            "finalization_reserve_seconds": args.finalization_reserve_seconds,
            "calibration_safety_factor": args.calibration_safety_factor,
        }
        manifest = {
            "run_id": run_id,
            "started_at_utc": started_at.isoformat(),
            "deadline_utc": deadline_utc.isoformat(),
            "run_config": run_config,
            "status": "preparing",
        }
        atomic_json_save(manifest, manifest_path)
        state = None

    install_signal_handlers()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    csv_path = SCRIPT_DIR / "jena_climate_2009_2016.csv"
    timestamps, values, feature_names = load_hourly_series(csv_path)
    split_index = int(len(values) * TRAIN_RATIO)
    train_raw = values[:split_index]
    test_raw = values[split_index:]
    mean = train_raw.mean(axis=0)
    std = train_raw.std(axis=0)
    std[std == 0] = 1.0

    train_data = create_windows((train_raw - mean) / std)
    test_data = create_windows((test_raw - mean) / std)
    if args.max_train_samples:
        train_data = {key: array[:args.max_train_samples] for key, array in train_data.items()}
    if args.max_test_samples:
        test_data = {key: array[:args.max_test_samples] for key, array in test_data.items()}

    args.forecast_tokens = train_data["y_24h"].shape[1]
    args.normalization_mean = mean
    args.normalization_std = std
    print(f"Execução: {run_id}; dispositivo: {device}; variáveis: {len(feature_names)}")
    print(f"Treino: {len(train_data['X'])}; teste: {len(test_data['X'])}")
    print(f"Período treino: {timestamps[0]} até {timestamps[split_index - 1]}")
    print(f"Período teste: {timestamps[split_index]} até {timestamps[-1]}")
    print(f"Deadline UTC: {deadline_utc.isoformat()}")

    if state is None:
        estimated_epoch_seconds, estimated_eval_seconds = calibrate_runtime(train_data, test_data, args, device)
        evaluation_reserve = max(args.evaluation_reserve_seconds, estimated_eval_seconds + args.finalization_reserve_seconds)
        remaining = remaining_seconds(deadline_utc)
        available_for_training = remaining - evaluation_reserve - args.finalization_reserve_seconds
        effective_epochs = min(args.epochs, int(available_for_training // max(estimated_epoch_seconds, 0.001)))
        manifest["runtime_estimate"] = {
            "seconds_per_combined_epoch": estimated_epoch_seconds,
            "estimated_test_evaluation_seconds": estimated_eval_seconds,
            "evaluation_reserve_seconds": evaluation_reserve,
            "remaining_after_calibration_seconds": remaining,
        }
        args.evaluation_reserve_seconds = evaluation_reserve
        manifest["effective_epochs"] = effective_epochs
        if effective_epochs < args.min_epochs:
            manifest["status"] = "insufficient_budget"
            atomic_json_save(manifest, manifest_path)
            raise SystemExit(
                f"Estimativa: {estimated_epoch_seconds:.1f}s por época conjunta e "
                f"{estimated_eval_seconds:.1f}s para teste. Só cabem {effective_epochs} épocas; "
                f"mínimo configurado é {args.min_epochs}. Nenhum treino foi iniciado."
            )
        args.epochs = effective_epochs
        atomic_json_save(manifest, manifest_path)
        generator = torch.Generator().manual_seed(args.seed)
        history = []
        task_index = 0
        epoch_index = 0
        batch_offset = 0
        permutation = None
        epoch_loss_sum = 0.0
        epoch_seen = 0
        model_state = None
        optimizer_state = None
        eval_progress = None
        eval_task_index = 0
        results = {}
        state = checkpoint_payload(
            "training", task_index, epoch_index, batch_offset, permutation,
            epoch_loss_sum, epoch_seen, None, None, history, generator,
            eval_progress, deadline_utc.isoformat(), run_config,
        )
        state["effective_epochs"] = args.epochs
        save_run_state(state, run_dir)
    else:
        if state.get("phase") == "complete":
            raise SystemExit("Esta execução já está concluída.")
        if state["run_config"] != run_config:
            raise SystemExit("Os parâmetros desta chamada não correspondem à execução salva.")
        generator = torch.Generator()
        restore_rng_state(state, generator)
        history = state["history"]
        task_index = state["task_index"]
        epoch_index = state["epoch_index"]
        batch_offset = state["batch_offset"]
        permutation = state["permutation"]
        epoch_loss_sum = state["epoch_loss_sum"]
        epoch_seen = state["epoch_seen"]
        model_state = state.get("model_state_dict")
        optimizer_state = state.get("optimizer_state_dict")
        eval_progress = state.get("eval_progress")
        eval_task_index = state.get("eval_task_index", 0)
        results = state.get("eval_results", {})
        write_history(history, run_dir)
        save_loss_plot(history, run_dir)

    criterion = nn.MSELoss()
    started_monotonic = time.monotonic()
    status = state.get("phase", "training")

    while status == "training" and task_index < len(TASKS) and remaining_seconds(deadline_utc) > args.evaluation_reserve_seconds + args.finalization_reserve_seconds:
        task_name, target_key, output_key = TASKS[task_index]
        inputs = train_data["X"]
        targets = train_data[target_key]
        model = create_model(inputs, args, device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        if model_state is not None:
            model.load_state_dict(model_state)
            optimizer.load_state_dict(optimizer_state)

        total_batches = (len(inputs) + args.batch_size - 1) // args.batch_size
        while epoch_index < args.epochs:
            if permutation is None:
                permutation = torch.randperm(len(inputs), generator=generator)
                batch_offset = 0
                epoch_loss_sum = 0.0
                epoch_seen = 0

            model.train()
            for batch_index in range(batch_offset, total_batches):
                if INTERRUPTED:
                    status = "interrupted"
                    break
                if remaining_seconds(deadline_utc) <= args.evaluation_reserve_seconds + args.finalization_reserve_seconds:
                    status = "training_incomplete"
                    break

                start = batch_index * args.batch_size
                indices = permutation[start:min(start + args.batch_size, len(inputs))].numpy()
                batch_inputs = torch.from_numpy(np.ascontiguousarray(inputs[indices]))
                batch_targets = torch.from_numpy(np.ascontiguousarray(targets[indices]))
                batch_loss, batch_count = run_train_batch(
                    model, optimizer, criterion, batch_inputs, batch_targets, output_key, device
                )
                epoch_loss_sum += batch_loss * batch_count
                epoch_seen += batch_count
                batch_offset = batch_index + 1

                if batch_offset % args.checkpoint_every_batches == 0:
                    state = checkpoint_payload(
                        "training", task_index, epoch_index, batch_offset, permutation,
                        epoch_loss_sum, epoch_seen, model, optimizer, history, generator,
                        eval_progress, deadline_utc.isoformat(), run_config,
                    )
                    state["effective_epochs"] = args.epochs
                    save_run_state(state, run_dir)
                    print(
                        f"Checkpoint {task_name}: época {epoch_index + 1}, "
                        f"lote {batch_offset}/{total_batches}, "
                        f"restam {max(remaining_seconds(deadline_utc), 0):.0f}s",
                        flush=True,
                    )

            model_state = model.state_dict()
            optimizer_state = optimizer.state_dict()
            if status in ("interrupted", "training_incomplete"):
                state = checkpoint_payload(
                    "training", task_index, epoch_index, batch_offset, permutation,
                    epoch_loss_sum, epoch_seen, model, optimizer, history, generator,
                    eval_progress, deadline_utc.isoformat(), run_config,
                )
                state["effective_epochs"] = args.epochs
                save_run_state(state, run_dir)
                break

            epoch_loss = epoch_loss_sum / max(epoch_seen, 1)
            history.append({
                "task": task_name,
                "epoch": epoch_index + 1,
                "train_mse_normalized": epoch_loss,
            })
            epoch_index += 1
            batch_offset = 0
            permutation = None
            epoch_loss_sum = 0.0
            epoch_seen = 0
            state = checkpoint_payload(
                "training", task_index, epoch_index, batch_offset, permutation,
                epoch_loss_sum, epoch_seen, model, optimizer, history, generator,
                eval_progress, deadline_utc.isoformat(), run_config,
            )
            state["effective_epochs"] = args.epochs
            save_run_state(state, run_dir)
            write_history(history, run_dir)
            save_loss_plot(history, run_dir)
            print(
                f"{task_name} | época {epoch_index}/{args.epochs} | "
                f"MSE treino normalizado: {epoch_loss:.6f} | "
                f"restam {max(remaining_seconds(deadline_utc), 0):.0f}s",
                flush=True,
            )

            if INTERRUPTED:
                status = "interrupted"
                break
        if status in ("interrupted", "training_incomplete"):
            break

        save_task_model(model, task_name, args, run_dir)
        task_index += 1
        epoch_index = 0
        batch_offset = 0
        permutation = None
        epoch_loss_sum = 0.0
        epoch_seen = 0
        model_state = None
        optimizer_state = None
        state = checkpoint_payload(
            "training", task_index, epoch_index, batch_offset, permutation,
            epoch_loss_sum, epoch_seen, None, None, history, generator,
            eval_progress, deadline_utc.isoformat(), run_config,
        )
        state["effective_epochs"] = args.epochs
        save_run_state(state, run_dir)

    if status == "training" and task_index < len(TASKS):
        status = "training_incomplete"

    if task_index == len(TASKS) and status == "training":
        status = "evaluating"
        state.update({
            "phase": "evaluation",
            "eval_task_index": 0,
            "eval_progress": None,
            "eval_results": {},
        })
        save_run_state(state, run_dir)

    if status == "evaluating" or state.get("phase") == "evaluation":
        status = "evaluation_incomplete"
        eval_task_index = state.get("eval_task_index", eval_task_index)
        results = state.get("eval_results", results)
        for current_index in range(eval_task_index, len(TASKS)):
            task_name, target_key, output_key = TASKS[current_index]
            checkpoint = torch.load(run_dir / f"{task_name}_model.pt", map_location=device, weights_only=False)
            model = create_model(train_data["X"], args, device)
            model.load_state_dict(checkpoint["model_state_dict"])
            task_state = state.copy()
            task_state["eval_progress"] = eval_progress
            metrics, eval_progress = evaluate_task(
                model, task_name, target_key, output_key, test_data, args, device,
                deadline_utc, run_dir, task_state,
            )
            if metrics is None:
                state.update({
                    "phase": "evaluation",
                    "eval_task_index": current_index,
                    "eval_progress": eval_progress,
                    "eval_results": results,
                })
                save_run_state(state, run_dir)
                break
            results[task_name] = metrics
            if not metrics["complete"]:
                state.update({
                    "phase": "evaluation",
                    "eval_task_index": current_index,
                    "eval_progress": eval_progress,
                    "eval_results": results,
                })
                save_run_state(state, run_dir)
                break
            eval_progress = None
            state.update({
                "phase": "evaluation",
                "eval_task_index": current_index + 1,
                "eval_progress": None,
                "eval_results": results,
            })
            save_run_state(state, run_dir)
            eval_task_index = current_index + 1
        if eval_task_index >= len(TASKS):
            status = "complete"
        atomic_json_save({"status": status, "metrics": results}, run_dir / "test_metrics.json")

    if status == "complete":
        state.update({"phase": "complete", "eval_task_index": len(TASKS), "eval_results": results})
        save_run_state(state, run_dir)

    manifest["status"] = status
    manifest["finished_at_utc"] = utc_now().isoformat()
    manifest["elapsed_seconds_this_process"] = time.monotonic() - started_monotonic
    manifest["total_elapsed_seconds"] = (
        datetime.fromisoformat(manifest["finished_at_utc"])
        - datetime.fromisoformat(manifest["started_at_utc"])
    ).total_seconds()
    atomic_json_save(manifest, manifest_path)
    print(f"Status: {status}; execução: {run_dir}")

    if INTERRUPTED:
        raise SystemExit("Interrompido com segurança; retome com --resume --run-id " + run_id)


if __name__ == "__main__":
    main()
