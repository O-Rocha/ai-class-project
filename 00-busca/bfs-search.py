from collections import deque

def get_neighbors(state: str):
    """
    Gera todos os estados vizinhos possíveis a partir do estado atual.
    As operações válidas são:
    - Flip de 1 bit (custo 1) [1]
    - Flip de n bits consecutivos (custo 1) [1]
    """
    neighbors = []
    L = len(state)
    state_list = list(state)
    
    # Percorre todos os intervalos possíveis [i..j]
    for i in range(L):
        for j in range(i, L):
            new_state = list(state_list)
            # Inverte os bits no intervalo [i..j]
            for k in range(i, j + 1):
                new_state[k] = '1' if new_state[k] == '0' else '0'
            
            op_name = f"Flip range [{i}..{j}]"
            neighbors.append((''.join(new_state), op_name))
            
    return neighbors


def bfs_bit_sequence(start_state: str, target_state: str):
    """
    Executa a busca BFS para encontrar o caminho de menor custo.
    Retorna o custo total e a lista de operações realizadas [1].
    """
    if start_state == target_state:
        return 0, []
    

    queue = deque([(start_state, [])])
    visited = {start_state}
    
    while queue:
        current_state, path = queue.popleft()
        
        for next_state, op in get_neighbors(current_state):
            if next_state == target_state:
                final_path = path + [(op, next_state)]
                return len(final_path), final_path  # Cada transição tem custo 1 [1]
            
            if next_state not in visited:
                visited.add(next_state)
                queue.append((next_state, path + [(op, next_state)]))
                
    return -1, []  # Caso não encontre solução


if __name__ == "__main__":
    start = "10110"
    target = "00000"
    
    cost, operations = bfs_bit_sequence(start, target)
    
    print(f"Estado Inicial: {start}")
    print(f"Estado Alvo:    {target}")
    print(f"Custo Total:    {cost}\n")
    print("Passos realizados:")
    for step, (op, state) in enumerate(operations, 1):
        print(f" Passo {step}: {op} -> {state}")