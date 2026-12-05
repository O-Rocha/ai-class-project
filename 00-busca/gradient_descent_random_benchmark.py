import importlib.util
import random
from pathlib import Path

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent


def carregar_modulo(nome: str, arquivo: str):
    spec = importlib.util.spec_from_file_location(nome, SCRIPT_DIR / arquivo)
    modulo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(modulo)
    return modulo


def vetor_continuo(estado: np.ndarray, casas_decimais: int = 6) -> str:
    valores = np.round(estado, casas_decimais)
    return "[" + " ".join(format(valor, f".{casas_decimais}f") for valor in valores) + "]"


def calcular_perda_e_custo(start: str, target: str, historico_x: np.ndarray, eta: float):
    vetor_final = historico_x[-1]
    vetor_alvo = np.array([float(bit) for bit in target], dtype=float)
    perda = float(np.sum((vetor_final - vetor_alvo) ** 2))

    gradiente = 2.0 * (vetor_final - vetor_alvo)
    transformacao = -eta * gradiente
    custo = float(np.sum(np.diff(transformacao) ** 2)) if len(transformacao) > 1 else 0.0

    return perda, custo


def main():
    tamanho = 32
    seed = 42
    eta = 0.05
    lambda_param = 10.0

    gerador = random.Random(seed)
    inicial = "".join(gerador.choice("01") for _ in range(tamanho))
    alvo = "0" * tamanho

    modulo_basico = carregar_modulo("gradient_descent_basic", "gradient_descent.py")
    modulo_custo = carregar_modulo("gradient_descent_cost", "gradient_descent_w_cost.py")

    historico_basico, transformacoes_basicas = modulo_basico.basic_gradient_descent(
        inicial,
        alvo,
        eta=eta,
        max_iters=500,
        tol=1e-5,
    )

    historico_custo, perdas_custo, custos_custo = modulo_custo.gradiente_descente_com_custo(
        inicial,
        alvo,
        eta=eta,
        lambda_param=lambda_param,
        max_iters=500,
        tol=1e-5,
    )

    perda_basica, custo_basico = calcular_perda_e_custo(
        inicial,
        alvo,
        historico_basico,
        eta,
    )

    print("=== Configuração ===")
    print(f"Bits: {tamanho}")
    print(f"Semente: {seed}")
    print(f"eta: {eta}")
    print(f"lambda: {lambda_param}")
    print(f"Inicial: {inicial}")
    print(f"Alvo: {alvo}")

    print("\n=== Gradiente Descendente sem custo ===")
    print(f"Vetor inicial: {vetor_continuo(historico_basico[0])}")
    print(f"Vetor final: {vetor_continuo(historico_basico[-1])}")
    print(f"Perda final: {perda_basica:.10f}")
    print(f"Custo final: {custo_basico:.10f}")
    print(f"Iterações: {len(historico_basico) - 1}")

    print("\n=== Gradiente Descendente com custo ===")
    print(f"Vetor inicial: {vetor_continuo(historico_custo[0])}")
    print(f"Vetor final: {vetor_continuo(historico_custo[-1])}")
    print(f"Perda final: {float(perdas_custo[-1]):.10f}")
    print(f"Custo final: {float(custos_custo[-1]):.10f}")
    print(f"Iterações: {len(perdas_custo)}")


if __name__ == "__main__":
    main()
