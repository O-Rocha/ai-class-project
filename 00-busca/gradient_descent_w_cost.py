import numpy as np

def gradiente_descente_com_custo(
    start_str: str, 
    target_str: str, 
    eta: float = 0.05, 
    lambda_param: float = 0.1, 
    max_iters: int = 500, 
    tol: float = 1e-5
):
    """
    Executa o Gradiente Descendente minimizando J(x) = L(x) + lambda * C(z).
    
    Parâmetros:
    - start_str, target_str: Sequências de bits iniciais e finais.
    - eta: Taxa de aprendizado.
    - lambda_param: Peso da penalidade de descontinuidade C(z).
    """
    x = np.array([float(b) for b in start_str], dtype=float)
    y = np.array([float(b) for b in target_str], dtype=float)
    L = len(x)
    
    historico_x = [x.copy()]
    historico_perda_L = []
    historico_custo_C = []
    
    for t in range(max_iters):
        perda_L = np.sum((x - y) ** 2)
        historico_perda_L.append(perda_L)
        
        if perda_L < tol:
            break
            
        # 2. Gradiente da erro primária: dL/dx_i = 2 * (x_i - y_i)
        dL_dx = 2.0 * (x - y)
        
        # 3. Vetor de transformação z = -eta * dL/dx
        z = -eta * dL_dx
        
        # 4. Calcular C(z) = sum((z_{k+1} - z_k)^2) para monitoramento
        custo_C = np.sum(np.diff(z) ** 2) if L > 1 else 0.0
        historico_custo_C.append(custo_C)
        
        # 5. Derivada dC/dz_i (diferenças entre vizinhos)
        dC_dz = np.zeros(L)
        if L > 1:
            for i in range(L):
                if i == 0:
                    dC_dz[i] = 2.0 * (z[0] - z[1])
                elif i == L - 1:
                    dC_dz[i] = 2.0 * (z[L - 1] - z[L - 2])
                else:
                    dC_dz[i] = (
                        2.0 * (z[i] - z[i - 1])
                        - 2.0 * (z[i + 1] - z[i])
                    )

        # 6. Regra da cadeia: dz_i / dx_i = -2.0 * eta
        dz_dx = -2.0 * eta
        dC_dx = dC_dz * dz_dx
        
        # 7. Gradiente total dJ/dx = dL/dx + lambda * dC/dx
        dJ_dx = dL_dx + lambda_param * dC_dx
        
        # 8. Atualização do estado contínuo
        x_novo = x - eta * dJ_dx
        historico_x.append(x_novo.copy())
        x = x_novo
        
    return np.array(historico_x), np.array(historico_perda_L), np.array(historico_custo_C)

if __name__ == "__main__":
    start = "10111011"
    target = "00000000"

    for i in range(10):
        cost = 1.0 * i
        # Com penalidade moderada (lambda = 0.5)
        x_hist_p, loss_p, cost_p = gradiente_descente_com_custo(start, target, eta=0.05, lambda_param=cost)
        print(f" Passos com penalidade (lambda={cost}): {len(loss_p)}")