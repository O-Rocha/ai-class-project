import numpy as np

def string_to_vector(bit_str: str) -> np.ndarray:
    return np.array([float(b) for b in bit_str], dtype=float)


def loss_L(x: np.ndarray, y: np.ndarray) -> float:
    return np.sum((x - y) ** 2)


def grad_L(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return 2.0 * (x - y)


def basic_gradient_descent(start_str: str, target_str: str, eta: float = 0.1, max_iters: int = 500, tol: float = 1e-6):
    """
    Minimizes L(x) using basic Gradient Descent.
    Returns the history of continuous states x and transformation step vectors delta_x.
    """
    x = string_to_vector(start_str)
    y = string_to_vector(target_str)
    
    history_x = [x.copy()]
    transformations = []
    
    for t in range(max_iters):
        # Calculate gradient
        g = grad_L(x, y)
        
        # Gradient update step
        x_next = x - eta * g
        
        # Transformation vector (difference between consecutive steps)
        delta_x = x_next - x
        
        transformations.append(delta_x)
        history_x.append(x_next.copy())
        
        # Check convergence
        if loss_L(x_next, y) < tol:
            print(f"Converged in {t+1} iterations.")
            break
            
        x = x_next
        
    return np.array(history_x), np.array(transformations)


if __name__ == "__main__":
    start = "10110"
    target = "00000"
    
    """
    Run the basic gradient descent algorithm with default parameters (eta=0.1, max_iters=50, tol=1e-4).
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
    Run the basic gradient descent algorithm with a different learning rate (eta=0.6). to prove that for
    eta > 0.5 the algorithm for theese values will overshoot to negative values.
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