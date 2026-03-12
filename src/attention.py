import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    sum_exp = np.sum(exp_x, axis=axis, keepdims=True)
    return exp_x / sum_exp


def scaled_dot_product_attention(Q: np.ndarray, K: np.ndarray, V: np.ndarray) -> np.ndarray:

    d_k = Q.shape[-1]

    scores = (Q @ K.transpose(0, 2, 1)) / np.sqrt(d_k)

    attention_weights = softmax(scores, axis=-1)

    attended = attention_weights @ V
    return attended


def cross_attention(encoder_out: np.ndarray, decoder_state: np.ndarray) -> np.ndarray:

    batch_size, seq_len_encoder, d_model = encoder_out.shape
    _, seq_len_decoder, _ = decoder_state.shape

    rng = np.random.default_rng(seed=123)

    W_q = rng.normal(scale=0.1, size=(d_model, d_model))

    W_k = rng.normal(scale=0.1, size=(d_model, d_model))
    W_v = rng.normal(scale=0.1, size=(d_model, d_model))

    Q = decoder_state @ W_q
    K = encoder_out @ W_k
    V = encoder_out @ W_v

    attended = scaled_dot_product_attention(Q, K, V)
    return attended


def demo_cross_attention():
    batch_size = 1
    seq_len_frances = 10
    seq_len_ingles = 4
    d_model = 512

    rng = np.random.default_rng(seed=7)

    encoder_output = rng.normal(size=(batch_size, seq_len_frances, d_model))
    decoder_state = rng.normal(size=(batch_size, seq_len_ingles, d_model))

    attended = cross_attention(encoder_output, decoder_state)

    print("Forma de encoder_output:", encoder_output.shape)
    print("Forma de decoder_state:", decoder_state.shape)
    print("Forma da saída da cross_attention:", attended.shape)


if __name__ == "__main__":
    demo_cross_attention()

