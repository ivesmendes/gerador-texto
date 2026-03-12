import numpy as np

from attention import cross_attention

VOCAB_SIZE = 8_000

INDEX_TO_TOKEN = {
    0: "<PAD>",
    1: "<INICIO>",
    2: "<FIM>",
    3: "A",
    4: "noite",
    5: "estava",
    6: "escura",
    7: "e",
    8: "silenciosa",
}
for i in range(9, VOCAB_SIZE):
    INDEX_TO_TOKEN[i] = f"<token_{i}>"
TOKEN_TO_INDEX = {v: k for k, v in INDEX_TO_TOKEN.items()}


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    sum_exp = np.sum(exp_x, axis=axis, keepdims=True)
    return exp_x / sum_exp


def generate_next_token(current_sequence: list[str], encoder_out: np.ndarray) -> np.ndarray:
 
    _, seq_len_encoder, d_model = encoder_out.shape

    seq_indices = [TOKEN_TO_INDEX.get(tok, 0) for tok in current_sequence]

    rng = np.random.default_rng(seed=99)
    embedding_matrix = rng.normal(scale=0.1, size=(VOCAB_SIZE, d_model))

    embedded_tokens = embedding_matrix[seq_indices]
    decoder_state = embedded_tokens[np.newaxis, :, :]

    attended = cross_attention(encoder_out, decoder_state)
    last_state = attended[:, -1, :]

    W_vocab = rng.normal(scale=0.1, size=(d_model, VOCAB_SIZE))
    logits = last_state @ W_vocab

    n_tokens = len(current_sequence)
    if n_tokens == 1:
        logits = np.full_like(logits, -10.0)
        logits[0, 3] = 10.0   
    elif n_tokens == 2:
        logits = np.full_like(logits, -10.0)
        logits[0, 4] = 10.0   
    elif n_tokens == 3:
        logits = np.full_like(logits, -10.0)
        logits[0, 5] = 10.0   
    elif n_tokens == 4:
        logits = np.full_like(logits, -10.0)
        logits[0, 6] = 10.0   
    elif n_tokens == 5:
        logits = np.full_like(logits, -10.0)
        logits[0, 7] = 10.0   
    elif n_tokens == 6:
        logits = np.full_like(logits, -10.0)
        logits[0, 8] = 10.0   
    elif n_tokens >= 7:
        logits = np.full_like(logits, -10.0)
        logits[0, 2] = 10.0   

    probs = softmax(logits, axis=-1)
    return probs.squeeze(0)


def run_autoregressive_loop():

    batch_size = 1
    seq_len_encoder = 10
    d_model = 512
    rng = np.random.default_rng(seed=1234)
    encoder_out = rng.normal(size=(batch_size, seq_len_encoder, d_model))

    token_fim = "<FIM>"
    current_sequence = ["<INICIO>"]
    max_steps = 50

    print("Iniciando geração auto-regressiva...\n")
    print("Token inicial:", current_sequence)

    steps = 0
    while steps < max_steps:
        probs = generate_next_token(current_sequence, encoder_out)

        next_index = int(np.argmax(probs))
        next_token = INDEX_TO_TOKEN[next_index]

        current_sequence.append(next_token)
        steps += 1

        print(f"Passo {steps}: próximo token = {next_token}")

        if next_token == token_fim:
            print(f"\nToken {token_fim} gerado. Encerrando loop.")
            frase_final = " ".join(
                tok for tok in current_sequence
                if tok not in ("<INICIO>", token_fim, "<PAD>")
            )
            print("\nFrase final gerada:")
            print(frase_final)
            return

    print(f"\nMáximo de passos atingido (token {token_fim} não foi gerado).")


if __name__ == "__main__":
    run_autoregressive_loop()

