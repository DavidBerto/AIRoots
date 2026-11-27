# -*- coding: utf-8 -*-
"""
RoPE do zero — posição é um ângulo
AI Roots · Ato 6 · roda com NumPy + Matplotlib, sem torch.

Intuição: no RoPE, cada par de features da query e da key é um ponteiro de
relógio (um fasor). A posição m gira o ponteiro em m·θ. O produto escalar entre
query e key só enxerga a DIFERENÇA de ângulo — ou seja, a distância (n − m),
nunca o endereço absoluto. Este script prova isso em quatro partes:
  1. a conta de cabeça do Ato 4 (13 → 13 → 19,92)
  2. o teste do prefixo: +100 posições, mesmo score (RoPE) vs score diferente
     (posição SOMADA no embedding, estilo 2017)
  3. split-half e interleaved dão o mesmo resultado, se os pares baterem
  4. o gráfico: heatmap somada × heatmap RoPE × os quatro ponteiros

Versões testadas: Python 3.11, NumPy 2.x, Matplotlib 3.x.
"""
import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)  # semente fixa — reprodutibilidade


# ---------------------------------------------------------------------------
# O núcleo do RoPE: tabelas de cos/sin + rotação (convenção split-half)
# ---------------------------------------------------------------------------
def rope_params(head_dim, positions, base=10_000):
    """Tabelas cos/sin de shape (len(positions), head_dim // 2).
    θ_i = base^(-2i/d): um ponteiro rápido (i = 0) até um bem lento."""
    inv_freq = base ** (-np.arange(0, head_dim, 2) / head_dim)
    angles = np.outer(positions, inv_freq)          # m · θ_i
    return np.cos(angles), np.sin(angles)


def rope_split_half(x, cos, sin):
    """Gira x (..., T, d). Pareia a feature i com i + d/2 (convenção HF/Qwen3).
    a' = a·cos − b·sin ;  b' = a·sin + b·cos"""
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)


def rope_interleaved(x, cos, sin):
    """Mesma rotação, pareando vizinhas (0,1), (2,3)... — paper original e LLaMA original."""
    a, b = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = a * cos - b * sin
    out[..., 1::2] = a * sin + b * cos
    return out


def sinusoidal(positions, d_model):
    """Posição FIXA e SOMADA no embedding (Vaswani et al., 2017)."""
    i = np.arange(0, d_model, 2)
    ang = np.outer(positions, 10_000 ** (-i / d_model))
    P = np.zeros((len(positions), d_model))
    P[:, 0::2], P[:, 1::2] = np.sin(ang), np.cos(ang)
    return P


# ---------------------------------------------------------------------------
# PARTE 1 — A conta de cabeça do Ato 4
# ---------------------------------------------------------------------------
def girar(v, graus):
    t = np.deg2rad(graus)
    return np.array([v[0] * np.cos(t) - v[1] * np.sin(t),
                     v[0] * np.sin(t) + v[1] * np.cos(t)])

v = np.array([1.0, 5.0])        # |v|² = 26
theta = 20                      # graus por posição
score = lambda m, n: girar(v, m * theta) @ girar(v, n * theta)
print("PARTE 1 — conta de cabeça")
print(f"  query m=5, key n=2           -> score = {score(5, 2):.2f}   (26·cos60°)")
print(f"  as duas deslocadas em +3     -> score = {score(8, 5):.2f}   (mesma distância)")
print(f"  key aproxima para n=3        -> score = {score(5, 3):.2f}   (26·cos40°)")


# ---------------------------------------------------------------------------
# PARTE 2 — O teste do prefixo: 100 tokens de system prompt na frente
# ---------------------------------------------------------------------------
T, d_model, d_head = 6, 64, 64          # "a raposa vermelha pula sobre ..."
X = rng.normal(size=(T, d_model))       # embeddings dos 6 tokens (fixos)
Wq = rng.normal(size=(d_model, d_head)) / np.sqrt(d_model)
Wk = rng.normal(size=(d_model, d_head)) / np.sqrt(d_model)
pos = np.arange(T)

def scores_somada(offset):
    """Estilo 2017: posição somada ANTES da projeção."""
    H = X + sinusoidal(pos + offset, d_model)
    return (H @ Wq) @ (H @ Wk).T / np.sqrt(d_head)

def scores_rope(offset):
    """RoPE: posição entra girando q e k DEPOIS da projeção. v não gira."""
    cos, sin = rope_params(d_head, pos + offset)
    q, k = rope_split_half(X @ Wq, cos, sin), rope_split_half(X @ Wk, cos, sin)
    return q @ k.T / np.sqrt(d_head)

dif_somada = np.abs(scores_somada(100) - scores_somada(0)).max()
dif_rope = np.abs(scores_rope(100) - scores_rope(0)).max()
print("\nPARTE 2 — teste do prefixo (+100 posições, mesmos vetores de token)")
print(f"  posição somada: maior mudança no score = {dif_somada:.3f}")
print(f"  RoPE:           maior mudança no score = {dif_rope:.1e}")


# ---------------------------------------------------------------------------
# PARTE 3 — split-half vs interleaved: mesma matemática, outra ordem de pares
# ---------------------------------------------------------------------------
d = 8
q8, k8 = rng.normal(size=(4, d)), rng.normal(size=(4, d))
cos, sin = rope_params(d, np.arange(4))
# reordena as features: o par interleaved (0,1) vira o par split-half (0,4) etc.
ordem = np.array([0, 4, 1, 5, 2, 6, 3, 7])
s_split = rope_split_half(q8, cos, sin) @ rope_split_half(k8, cos, sin).T
s_inter = rope_interleaved(q8[:, ordem], cos, sin) @ rope_interleaved(k8[:, ordem], cos, sin).T
print("\nPARTE 3 — convenções")
print(f"  |split-half − interleaved (pares reordenados)| máx = {np.abs(s_split - s_inter).max():.1e}")


# ---------------------------------------------------------------------------
# PARTE 4 — GRÁFICO DIDÁTICO
# ---------------------------------------------------------------------------
N = 64                                   # posições 0..63
x_q, x_k = rng.normal(size=d_model), rng.normal(size=d_model)   # 1 token query, 1 token key
P = sinusoidal(np.arange(N), d_model)

# score(m, n) com posição SOMADA: depende de onde cada um está
S_somada = ((x_q + P) @ Wq) @ ((x_k + P) @ Wk).T

# score(m, n) com RoPE: só depende de n − m
cos, sin = rope_params(d_head, np.arange(N))
qs = rope_split_half(np.tile(x_q @ Wq, (N, 1)), cos, sin)
ks = rope_split_half(np.tile(x_k @ Wk, (N, 1)), cos, sin)
S_rope = qs @ ks.T

# quão constante é cada diagonal (n − m fixo)?
spread = lambda S: max(np.ptp(np.diag(S, o)) for o in range(-(N - 2), N - 1))
print("\nPARTE 4 — diagonais do heatmap (variação máxima ao longo de n − m fixo)")
print(f"  posição somada: {spread(S_somada):.3f}")
print(f"  RoPE:           {spread(S_rope):.1e}")

fig = plt.figure(figsize=(16, 5))
ax1, ax2, ax3 = fig.add_subplot(1, 3, 1), fig.add_subplot(1, 3, 2), fig.add_subplot(1, 3, 3)

for ax, S, titulo in [(ax1, S_somada, "Posição SOMADA (2017): o score\ndepende do endereço"),
                      (ax2, S_rope, "RoPE: o score só depende da\ndistância — diagonais constantes")]:
    im = ax.imshow(S, cmap="RdBu_r", origin="upper")
    ax.set_title(titulo, fontsize=12, fontweight="bold")
    ax.set_xlabel("posição da key (n)"); ax.set_ylabel("posição da query (m)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
ax2.annotate("cada diagonal = uma distância\nn − m: mesma cor do início ao fim",
             xy=(40, 30), xytext=(4, 58), fontsize=9, color="black",
             arrowprops=dict(arrowstyle="->", color="black"),
             bbox=dict(boxstyle="round", fc="white", alpha=0.85))

# os quatro ponteiros de uma cabeça d = 8: segundos, minutos, horas, dias
m = np.linspace(0, 60, 600)
inv8 = 10_000 ** (-np.arange(0, 8, 2) / 8)            # 1, 0.1, 0.01, 0.001 rad/posição
nomes = ["ponteiro 1 (1 rad/pos)", "ponteiro 2 (0,1)", "ponteiro 3 (0,01)", "ponteiro 4 (0,001)"]
for w, nome in zip(inv8, nomes):
    ax3.plot(m, np.cos(m * w), label=nome, linewidth=2)
ax3.set_title("Quatro ponteiros, quatro velocidades\n(cos do ângulo de cada par, d = 8)",
              fontsize=12, fontweight="bold")
ax3.set_xlabel("posição m"); ax3.set_ylabel("cos(m·θᵢ)")
ax3.legend(fontsize=8, loc="lower left"); ax3.grid(True, alpha=0.3)
ax3.annotate("o rápido distingue vizinhos;\no lento ainda nem andou", xy=(52, 1.0),
             xytext=(30, 0.25), fontsize=9, arrowprops=dict(arrowstyle="->", color="gray"),
             bbox=dict(boxstyle="round", fc="white", alpha=0.9))

plt.tight_layout()
plt.savefig("rope_posicao_e_angulo.png", dpi=130, bbox_inches="tight")
print("\nGráfico salvo: rope_posicao_e_angulo.png")
