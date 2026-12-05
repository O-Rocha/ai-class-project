import argparse
import csv
import importlib.util
import math
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt


DEFAULT_TIMEOUT = 60.0
DEFAULT_PAIRS = 20
DEFAULT_SEED = 42
SCRIPT_DIR = Path(__file__).resolve().parent
RAW_CSV = SCRIPT_DIR / "benchmark_results.csv"
CHART_FILE = SCRIPT_DIR / "benchmark_chart.png"


def load_source_function(module_name, file_name, function_name):
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_DIR / file_name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return getattr(module, function_name)


greedy_flip = load_source_function("benchmark_greedy", "greedy.py", "greedy_flip")
bfs_bit_sequence = load_source_function("benchmark_bfs", "bfs-search.py", "bfs_bit_sequence")


def algorithm_worker(algorithm, start, target, connection):
    begin = time.perf_counter()
    try:
        if algorithm == "BFS":
            cost, operations = bfs_bit_sequence(start, target)
        else:
            cost, operations = greedy_flip(start, target)

        elapsed = time.perf_counter() - begin
        connection.send(("completed", elapsed, cost, len(operations)))
    except Exception as error:
        elapsed = time.perf_counter() - begin
        connection.send(("error", elapsed, str(error), 0))
    finally:
        connection.close()


def run_with_timeout(algorithm, start, target, timeout):
    receive_connection, send_connection = mp.Pipe(duplex=False)
    process = mp.Process(
        target=algorithm_worker,
        args=(algorithm, start, target, send_connection),
    )

    begin = time.perf_counter()
    process.start()

    if receive_connection.poll(timeout):
        status, elapsed, cost, operation_count = receive_connection.recv()
        elapsed = time.perf_counter() - begin
        process.join()
    else:
        elapsed = time.perf_counter() - begin
        process.terminate()
        process.join()
        status = "timeout"
        elapsed = math.inf
        cost = math.inf
        operation_count = math.inf

    receive_connection.close()
    send_connection.close()
    return status, elapsed, cost, operation_count

"""
File I/O functions written with the 'help' of coding agents, in a sense that the agent did all the work
"""
def write_raw_results(rows):
    fieldnames = [
        "length",
        "pair",
        "algorithm",
        "start",
        "target",
        "status",
        "elapsed_seconds",
        "cost",
        "operations",
    ]

    with RAW_CSV.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_results(raw_rows):
    algorithms = ("BFS", "Greedy")
    colors = {"BFS": "tab:red", "Greedy": "tab:blue"}

    figure, axes = plt.subplots(1, 3, figsize=(18, 5))

    metrics = (
        ("elapsed_seconds", "Tempo (segundos)", "Tempo por execução vs. L"),
        ("cost", "Custo", "Custo por execução vs. L"),
        ("operations", "Operações", "Operações por execução vs. L"),
    )

    for axis, (metric, y_label, title) in zip(axes, metrics):
        for algorithm_index, algorithm in enumerate(algorithms):
            points = [row for row in raw_rows if row["algorithm"] == algorithm]

            lengths = []
            values = []
            timeout_lengths = []

            for row in points:
                length = int(row["length"])
                value = float(row[metric])

                if math.isinf(value):
                    timeout_lengths.append(length)
                else:
                    lengths.append(length)
                    values.append(value)

            axis.scatter(
                lengths,
                values,
                s=25,
                alpha=0.65,
                color=colors[algorithm],
                label=algorithm,
            )

            if timeout_lengths:
                axis.scatter(
                    timeout_lengths,
                    [1] * len(timeout_lengths),
                    s=90,
                    marker="x",
                    linewidths=1.5,
                    color=colors[algorithm],
                    label=f"{algorithm} timeout (∞)",
                )

        axis.set_title(title)
        axis.set_xlabel("L")
        axis.set_ylabel(y_label)
        axis.set_xscale("log", base=2)
        axis.set_yscale("log")
        axis.grid(True, which="both", linestyle="--", alpha=0.45)
        axis.legend()

    figure.suptitle("Resultados brutos — BFS e Greedy")
    figure.tight_layout()
    figure.savefig(CHART_FILE, dpi=180)
    plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark comparativo BFS x Greedy")
    parser.add_argument("--pairs", "-n", type=int, default=DEFAULT_PAIRS)
    parser.add_argument("--timeout", "-t", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--start-length", type=int, default=2)
    return parser.parse_args()


def generate_lengths(start_length, max_length):
    lengths = []
    length = start_length
    while length <= max_length:
        lengths.append(length)
        length *= 2
    return lengths


def main():
    args = parse_args()
    random_generator = random.Random(args.seed)

    lengths = generate_lengths(args.start_length, args.max_length)
    raw_rows = []

    LARGE_ENOUGH_TIME = False
    GREEDY_LARGE_ENOUGH_TIME = False

    print(f"Benchmark: N={args.pairs}, timeout={args.timeout}s, seed={args.seed}")

    for length in lengths:
        print(f"L={length}:", end=" ", flush=True)

        for pair_index in range(args.pairs):
            start = "".join(random_generator.choice("01") for _ in range(length))
            target = "0" * length

            for algorithm in ("BFS", "Greedy"):
                if algorithm == "BFS" and LARGE_ENOUGH_TIME:
                    status, elapsed, cost, operation_count = (
                        "timeout",
                        math.inf,
                        math.inf,
                        math.inf,
                    )
                elif algorithm == "Greedy" and GREEDY_LARGE_ENOUGH_TIME:
                    status, elapsed, cost, operation_count = (
                        "timeout",
                        math.inf,
                        math.inf,
                        math.inf,
                    )
                else:
                    status, elapsed, cost, operation_count = run_with_timeout(
                        algorithm,
                        start,
                        target,
                        args.timeout,
                    )

                    if status == "timeout" and algorithm == "BFS":
                        LARGE_ENOUGH_TIME = True
                        print(" [BFS→∞]", end="", flush=True)

                    if status == "timeout" and algorithm == "Greedy":
                        GREEDY_LARGE_ENOUGH_TIME = True
                        print(" [Greedy→∞]", end="", flush=True)

                raw_rows.append({
                    "length": length,
                    "pair": pair_index,
                    "algorithm": algorithm,
                    "start": start,
                    "target": target,
                    "status": status,
                    "elapsed_seconds": elapsed,
                    "cost": cost,
                    "operations": operation_count,
                })

                write_raw_results(raw_rows)

                marker = "T" if status == "timeout" else ("!" if status == "error" else ".")
                print(marker, end="", flush=True)

        print()

    plot_results(raw_rows)

    print(f"Resultados brutos: {RAW_CSV}")
    print(f"Gráfico: {CHART_FILE}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
