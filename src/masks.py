import numpy as np


def create_causal_mask(seq_len: int) -> np.ndarray:
    """
    Cria uma máscara causal (look-ahead mask) de tamanho [seq_len, seq_len].

    A ideia é:
    - posições "passadas" e a posição atual podem ser vistas normalmente (0.0)
    - posições "futuras" recebem -inf para que o softmax vire 0.0 nessas colunas
    """
    mask = np.zeros((seq_len, seq_len), dtype=float)

    upper_tri_indices = np.triu_indices(seq_len, k=1)
    mask[upper_tri_indices] = -np.inf

    return mask


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """
    Implementação simples de softmax para trabalhar com a máscara.
    """
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    sum_exp = np.sum(exp_x, axis=axis, keepdims=True)
    return exp_x / sum_exp


def demo_causal_mask():
    """
    "Prova real" de que a máscara zera probabilidades de posições futuras.
    """
    seq_len = 5

    rng = np.random.default_rng(seed=42)
    d_model = 4
    Q = rng.normal(size=(seq_len, d_model))
    K = rng.normal(size=(seq_len, d_model))

    d_k = Q.shape[-1]
    scores = (Q @ K.T) / np.sqrt(d_k)

    mask = create_causal_mask(seq_len)
    masked_scores = scores + mask

    attention_probs = softmax(masked_scores, axis=-1)

    print("Scores originais (sem máscara):")
    print(scores)
    print("\nMáscara causal (0 e -inf):")
    print(mask)
    print("\nScores mascarados:")
    print(masked_scores)
    print("\nProbabilidades após softmax (com máscara):")
    print(attention_probs)

    print("\nVerificando que posições futuras têm probabilidade ~0.0:")
    for i in range(seq_len):
        future_part = attention_probs[i, i + 1 :]
        print(f"Posição {i} -> futuros:", future_part)


if __name__ == "__main__":
    demo_causal_mask()

