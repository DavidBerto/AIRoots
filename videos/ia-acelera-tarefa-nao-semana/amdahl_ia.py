# -*- coding: utf-8 -*-
"""
Por que "80% mais rápido na tarefa" vira "poucos % no trabalho"
Lei de Amdahl + imposto de verificação, aplicada à semana de trabalho.

Intuição: a IA só acelera a fração p do trabalho que ela alcança. O resto
(1 - p) anda na velocidade de sempre. E toda saída da IA precisa ser
conferida: esse custo v é pago sobre a parte acelerada.

Tempo novo (fração da semana original):
    T = (1 - p) + p/s + v*p
    s = fator de aceleração da tarefa (80% menos tempo -> s = 5)
    v = custo de verificação, em fração do tempo ORIGINAL da tarefa
Ganho global = 1 - T
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

np.random.seed(42)  # sem aleatoriedade aqui, fixado por padrão do canal


def tempo_novo(p, s, v=0.0):
    """Fração do tempo original que a semana passa a ocupar."""
    return (1 - p) + p / s + v * p


s = 5.0  # "80% mais rápido" na tarefa = 1/5 do tempo
casos = [
    ("p=10%, sem verificação", 0.10, 0.00),
    ("p=10%, verificação 20%", 0.10, 0.20),
    ("p=30%, sem verificação", 0.30, 0.00),
    ("p=30%, verificação 20%", 0.30, 0.20),
    ("p=30%, verificação 50%", 0.30, 0.50),
    ("p=60%, verificação 20%", 0.60, 0.20),
]
print(f"Aceleração na tarefa: s = {s:.0f}x (80% menos tempo)\n")
for nome, p, v in casos:
    T = tempo_novo(p, s, v)
    print(f"{nome:<26} -> semana ocupa {T*100:5.1f}%  | ganho {100*(1-T):5.1f}%")

# limite teórico: mesmo com s -> infinito, o ganho máximo é p (sem verificação)
print("\nTeto (s infinito, sem verificação): ganho = p. Com p=30%, no máximo 30%.")

# ponto de empate: v tal que T = 1  ->  v = 1 - 1/s
print(f"Verificação que zera o ganho (qualquer p): v = 1 - 1/s = {1 - 1/s:.0%} do tempo original")

# ------------------------------------------------------------------
# Gráfico didático
# ------------------------------------------------------------------
ps = np.linspace(0, 1, 201)
fig, ax = plt.subplots(figsize=(9, 5.5))
for v, cor, estilo in [(0.0, "#2980b9", "-"), (0.2, "#e67e22", "-"), (0.5, "#c0392b", "-")]:
    ganho = 100 * (1 - tempo_novo(ps, s, v))
    ax.plot(ps * 100, ganho, estilo, color=cor, linewidth=2.3,
            label=f"verificação = {int(v*100)}% do tempo original da tarefa")
ax.axhline(80, color="gray", linestyle="--", linewidth=1)
ax.text(2, 82, "o '80%' da manchete (só vale se p = 100% e v = 0)", color="gray", fontsize=9)
ax.axhline(2.8, color="#7f8c8d", linestyle=":", linewidth=1.5)
ax.text(40, 4.2, "ganho médio de tempo relatado na Dinamarca: 2,8% (Humlum & Vestergaard)",
        color="#555", fontsize=8.5)
ax.set_xlabel("p = fração da semana que a IA alcança (%)", fontsize=11)
ax.set_ylabel("Ganho de tempo na semana (%)", fontsize=11)
ax.set_title("A tarefa fica 5x mais rápida. A semana, nem perto disso.", fontsize=12, fontweight="bold")
ax.set_xlim(0, 100); ax.set_ylim(0, 90)
ax.grid(True, alpha=0.3); ax.legend(fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.92))
plt.tight_layout()
plt.savefig("amdahl_ia.png", dpi=130, bbox_inches="tight")
print("\nGráfico salvo em amdahl_ia.png")
