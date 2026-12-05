def greedy_flip(start: str, target: str):

    """
    Executa a busca gulosa para transformar a sequência de bits inicial na sequência alvo assumindo que essa é sempre
    uma sequencia de zeros do tamanho da sequencia inicial.
    """
    if start == target:
        return 0, []
    
    current_state = start
    operations = []
    cost = 0
    i = 0
    
    """
    Aparentemente o python não permite alterar o valor de 'i' se um 'for' com 'range' for utilizado :)
    """
    while i < len(start):
        j = 0
        if current_state[i] == '1':
            j = i
            while j < len(start) and start[j] == '1':
                j += 1
            # Inverte o intervalo [i..j-1]
            new_state = list(current_state)
            for k in range(i, j):
                new_state[k] = '0'
            current_state = ''.join(new_state)
            operations.append((f"Flip range [{i}..{j-1}]", current_state))
            cost += 1
            i = j + 1  # Move i para o final do intervalo invertido
            if current_state == target:
                break
    
    return cost, operations


if __name__ == "__main__":
    start = "10111"
    target = "00000"
    
    cost, operations = greedy_flip(start, target)
    
    print(f"Estado Inicial: {start}")
    print(f"Estado Alvo:    {target}")
    print(f"Custo Total:    {cost}\n")
    print("Passos realizados:")
    for step, (op, state) in enumerate(operations, 1):
        print(f" Passo {step}: {op} -> {state}")
