# -*- coding: utf-8 -*-
"""
RoPE em produção — três verificações que não dão erro quando falham
AI Roots · Ato 7 · NumPy + Matplotlib.

  1. Conversão de checkpoint: pesos escritos para a convenção interleaved,
     rodando num código split-half SEM permutar Wq/Wk -> carrega, roda, erra.
  2. Diff da configuração de RoPE: o que o runtime carregou × o checkpoint.
  3. A conta do partial RoPE: quanto a tabela cos/sin pesa perto do KV cache.
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(7)


def rope_params(head_dim, positions, base=10_000):
    inv_freq = base ** (-np.arange(0, head_dim, 2) / head_dim)
    ang = np.outer(positions, inv_freq)
    return np.cos(ang), np.sin(ang)

def rope_split_half(x, cos, sin):
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)

def rope_interleaved(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2], out[..., 1::2] = a * cos - b * sin, a * sin + b * cos
    return out


# ---------------------------------------------------------------------------
# 1. Conversão de checkpoint
# ---------------------------------------------------------------------------
T, d_model, d = 16, 64, 64
X = rng.normal(size=(T, d_model))
Wq = rng.normal(size=(d_model, d)) / np.sqrt(d_model)   # "treinados" p/ interleaved
Wk = rng.normal(size=(d_model, d)) / np.sqrt(d_model)
cos, sin = rope_params(d, np.arange(T))

ref = rope_interleaved(X @ Wq, cos, sin) @ rope_interleaved(X @ Wk, cos, sin).T

# a permutação que leva as colunas interleaved para o layout split-half:
# (0,1),(2,3),... -> metade "a" = pares pares, metade "b" = pares ímpares
perm = np.concatenate([np.arange(0, d, 2), np.arange(1, d, 2)])

sem_perm = rope_split_half(X @ Wq, cos, sin) @ rope_split_half(X @ Wk, cos, sin).T
com_perm = rope_split_half(X @ Wq[:, perm], cos, sin) @ rope_split_half(X @ Wk[:, perm], cos, sin).T

def atencao(S):
    S = S / np.sqrt(d) + np.triu(np.full((T, T), -np.inf), 1)   # máscara causal
    S = np.exp(S - S.max(axis=1, keepdims=True))
    return S / S.sum(axis=1, keepdims=True)

print("1. CONVERSÃO DE CHECKPOINT (interleaved -> split-half)")
print(f"  sem permutar Wq/Wk: erro máx no score = {np.abs(sem_perm - ref).max():.3f}")
print(f"                      pesos de atenção iguais ao original? "
      f"{np.allclose(atencao(sem_perm), atencao(ref))}  <- roda, não dá erro, está errado")
print(f"  com permutação:     erro máx no score = {np.abs(com_perm - ref).max():.1e}")


# ---------------------------------------------------------------------------
# 2. Diff da configuração de RoPE (dicionários de exemplo — troque pelos seus)
# ---------------------------------------------------------------------------
CHAVES_ROPE = ("rope_theta", "rope_scaling", "partial_rotary_factor",
               "max_position_embeddings", "head_dim")

def diff_rope(carregado: dict, checkpoint: dict) -> list:
    """Lista toda chave de RoPE que diverge entre runtime e checkpoint."""
    return [(k, checkpoint.get(k), carregado.get(k)) for k in CHAVES_ROPE
            if carregado.get(k) != checkpoint.get(k)]

# Caso real de 2024: lib antiga rejeitava o rope_scaling do Llama 3.1 com ValueError;
# o "conserto" que circulou foi editar o config para 2 campos. Carrega sem erro —
# com OUTRO escalonamento de RoPE.
checkpoint = {"rope_theta": 500_000.0, "max_position_embeddings": 131_072,
              "rope_scaling": {"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                               "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}}
carregado = {"rope_theta": 500_000.0, "max_position_embeddings": 131_072,
             "rope_scaling": {"type": "dynamic", "factor": 8.0}}   # o "conserto"

print("\n2. DIFF DE CONFIG DE ROPE")
for chave, esperado, real in diff_rope(carregado, checkpoint) or [("nenhuma", "-", "-")]:
    print(f"  {chave}: checkpoint={esperado} | runtime={real}")


# ---------------------------------------------------------------------------
# 3. A conta do partial RoPE (configuração ILUSTRATIVA — troque pelo seu modelo)
# ---------------------------------------------------------------------------
ctx = 2 ** 20              # ~1M tokens
n_layers, n_kv_heads, head_dim = 32, 8, 128
BYTES = 2                  # BF16
GiB = 2 ** 30

tabela_full = ctx * (head_dim // 2) * 2 * BYTES             # cos + sin, uma vez
tabela_partial = ctx * (head_dim // 4) * 2 * BYTES          # gira 64 de 128 dims
kv_cache = 2 * n_layers * n_kv_heads * head_dim * ctx * BYTES  # K e V, todas as camadas

print("\n3. PARTIAL ROPE: QUANTO PESA A TABELA (BF16, 2^20 tokens, 1 sequência)")
print(f"  tabela cos/sin, RoPE completo : {tabela_full / 2**20:8.0f} MiB")
print(f"  tabela cos/sin, partial 50%   : {tabela_partial / 2**20:8.0f} MiB")
print(f"  economia                      : {(tabela_full - tabela_partial) / 2**20:8.0f} MiB")
print(f"  KV cache (32 cam., 8 KV heads): {kv_cache / GiB:8.0f} GiB")
print(f"  a economia é ~1 parte em {kv_cache / (tabela_full - tabela_partial):,.0f} do KV cache")

fig, ax = plt.subplots(figsize=(8, 4.5))
rotulos = ["tabela cos/sin\nRoPE completo", "tabela cos/sin\npartial 50%", "KV cache"]
valores = np.array([tabela_full, tabela_partial, kv_cache]) / GiB
barras = ax.bar(rotulos, valores, color=["#2980b9", "#5dade2", "#c0392b"])
ax.set_yscale("log"); ax.set_ylabel("GiB (escala log)")
ax.set_title("Partial RoPE economiza na tabela — mas a memória está no KV cache",
             fontsize=12, fontweight="bold")
for b, v in zip(barras, valores):
    ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:.3g} GiB", ha="center", fontsize=10)
ax.grid(True, axis="y", alpha=0.3, which="both")
plt.tight_layout()
plt.savefig("rope_memoria_partial.png", dpi=130, bbox_inches="tight")
print("\nGráfico salvo: rope_memoria_partial.png")
