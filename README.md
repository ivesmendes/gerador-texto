# Laboratório 3 - Decoder (Mock)

Este projeto implementa, em versão simplificada, os blocos principais do decoder de um Transformer, seguindo o enunciado do **Laboratório 3 - Implementando o decoder**.

Os objetivos são:

- Implementar a **máscara causal (look-ahead mask)**.
- Implementar a **ponte Encoder-Decoder (cross-attention)**.
- Simular um **loop de geração auto-regressivo**.


## Estrutura do projeto

- `src/`
  - `masks.py`: função `create_causal_mask` e uma prova simples de que a máscara zera as probabilidades de tokens futuros.
  - `attention.py`: implementação de uma atenção simplificada, incluindo a função `cross_attention`.
  - `generation.py`: simulação do loop auto-regressivo e função `generate_next_token`.
  - `__init__.py`: apenas para marcar a pasta como módulo Python.
- `requirements.txt`: dependências (apenas `numpy`).

## Como instalar e rodar

1. Criar/ativar um ambiente virtual (opcional, mas recomendado):

```bash
python -m venv .venv
.venv\Scripts\activate
```

2. Instalar as dependências:

```bash
pip install -r requirements.txt
```

3. Rodar os exemplos:

```bash
cd src
python masks.py
python attention.py
python generation.py
```

## O que cada parte faz

- `create_causal_mask(seq_len)`: cria uma matriz `seq_len x seq_len` com zeros na parte triangular inferior (incluindo a diagonal) e `-np.inf` na parte triangular superior.
- `cross_attention(encoder_out, decoder_state)`: aplica uma atenção do tipo Scaled Dot-Product onde a Query vem do decoder e as Keys/Values vêm do encoder.
- `generate_next_token(current_sequence, encoder_out)`: simula o próximo token baseado na sequência atual e na saída do encoder, retornando um vetor de probabilidades de tamanho V (vocabulário fictício; aqui V = 8.000). O loop para ao gerar o token de fim `<FIM>` e imprime a frase final.



