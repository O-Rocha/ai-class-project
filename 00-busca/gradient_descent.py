import numpy as np

def string_to_vector(bit_str: str) -> np.ndarray:
    return np.array([float(b) for b in bit_str], dtype=float)


def loss_L(x: np.ndarray, y: np.ndarray) -> float:
    return np.sum((x - y) ** 2)


def grad_L(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 2.0 * (x - y)


def basic_gradient_descent(start_str: str, target_str: str, eta: float = 0.1, max_iters: int = 500, tol: float = 1e-6):
    """
    Minimiza L(x) usando o Descenso de Gradiente básico.
    Retorna o histórico dos estados contínuos x e os vetores de transformação delta_x.
    """
    x = string_to_vector(start_str)
    y = string_to_vector(target_str)
    
    history_x = [x.copy()]
    transformations = []
    
    for t in range(max_iters):
        # Calcula o gradiente
        g = grad_L(x, y)

        # Atualiza o estado pelo gradiente
        x_next = x - eta * g

        # Vetor de transformação entre estados consecutivos
        delta_x = x_next - x

        transformations.append(delta_x)
        history_x.append(x_next.copy())

        # Verifica convergência
        if loss_L(x_next, y) < tol:
            print(f"Convergiu em {t+1} iterações.")
            break
            
        x = x_next
        
    return np.array(history_x), np.array(transformations)


if __name__ == "__main__":
    start = "10110"
    target = "00000"
    
    """
    Executa o algoritmo básico de descenso de gradiente com os parâmetros padrão
    (eta=0.1, max_iters=50, tol=1e-4).
    """
    history_x, transformations = basic_gradient_descent(start, target)
    
    print(f"Estado Inicial: {start}")
    print(f"Estado Alvo:    {target}\n")
    print("Histórico de estados contínuos:")
    for step, state in enumerate(history_x):
        print(f" Passo {step}: {state}")
    
    print("\nTransformações (delta_x):")
    for step, delta in enumerate(transformations):
        print(f" Passo {step}: {delta}")

    """
    Executa o algoritmo básico de descenso de gradiente com uma taxa de aprendizado diferente (eta=0.6).
    Isso demonstra que, para eta > 0.5, o algoritmo ultrapassa o objetivo e produz valores negativos.
    """
    history_x, transformations = basic_gradient_descent(start, target, eta=0.6)
    
    print(f"Estado Inicial: {start}")
    print(f"Estado Alvo:    {target}\n")
    print("Histórico de estados contínuos:")
    for step, state in enumerate(history_x):
        print(f" Passo {step}: {state}")
    
    print("\nTransformações (delta_x):")
    for step, delta in enumerate(transformations):
        print(f" Passo {step}: {delta}")