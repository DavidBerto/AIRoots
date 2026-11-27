# -*- coding: utf-8 -*-
"""
Medidor de ganho real com IA — do registro de tarefas ao ganho da semana
(Ato 7 do vídeo "A IA acelera a tarefa, não a semana")

Ideia: em vez de perguntar "você sentiu que ficou mais rápido?" (o METR 2025
mostrou que a sensação erra o sinal), a gente sorteia, tarefa a tarefa, se ela
vai ser feita COM ou SEM IA e mede o relógio. O tempo COM IA já inclui conferir.

Por tipo de tarefa i:
    r_i = tempo médio COM IA / tempo médio SEM IA   (r < 1: ganhou; r > 1: perdeu)
Ganho da semana (Amdahl com verificação embutida em r):
    ganho = sum_i  w_i * (1 - r_i)        w_i = peso do tipo i na semana
Política "respeitar a fronteira": onde r_i > 1, a gente simplesmente não usa IA.

Os dados são SIMULADOS (parâmetros ilustrativos, não medidos em empresa real).
Testado com Python 3.13, numpy 2.5.3 e matplotlib 3.11.2 (ver requirements.txt).
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)  # reprodutibilidade

# tipo: (peso na semana, aceleração s quando a IA faz, verificação v em fração do tempo original)
tipos = {
    "Rascunho de e-mail/doc": (0.15, 4.0, 0.10),
    "Código boilerplate":     (0.10, 3.0, 0.25),
    "Análise exploratória":   (0.10, 2.0, 0.30),
    "Debug em código legado": (0.10, 0.85, 0.10),  # fora da fronteira: a IA atrapalha
    "Reunião/alinhamento":    (0.30, 1.0, 0.00),   # a IA não alcança
    "Revisão e decisão":      (0.25, 1.0, 0.00),   # a IA não alcança
}
N_POR_BRACO = 40      # ~2 semanas de registro de um time pequeno, por braço e por tipo
CV = 0.5              # variabilidade do tempo de cada tarefa (lognormal)


def simula_tempos(n, media, cv):
    """Tempos lognormais com média 'media' e coef. de variação 'cv'."""
    sigma2 = np.log(1 + cv**2)
    return rng.lognormal(np.log(media) - sigma2 / 2, np.sqrt(sigma2), n)


# Só entra no experimento o que a IA alcança (s != 1). O resto da semana
# (reunião, decisão) não tem braço "com IA": contribui ganho zero, por definição.
alcancaveis = {k: t for k, t in tipos.items() if t[1] != 1.0}
peso_fora = sum(t[0] for k, t in tipos.items() if t[1] == 1.0)

nomes, pesos, sem, com = [], [], [], []
for nome, (w, s, v) in alcancaveis.items():
    base = 1.0                                   # tempo médio sem IA (unidade arbitrária)
    nomes.append(nome); pesos.append(w)
    sem.append(simula_tempos(N_POR_BRACO, base, CV))
    com.append(simula_tempos(N_POR_BRACO, base / s + v * base, CV))
pesos = np.array(pesos)

# ---------------- estimativa pontual + bootstrap ----------------
B = 4000
r_boot = np.empty((B, len(nomes)))
for b in range(B):
    for i in range(len(nomes)):
        a = rng.choice(sem[i], N_POR_BRACO); c = rng.choice(com[i], N_POR_BRACO)
        r_boot[b, i] = c.mean() / a.mean()
r_hat = np.array([c.mean() / a.mean() for a, c in zip(sem, com)])
r_lo, r_hi = np.percentile(r_boot, [2.5, 97.5], axis=0)

ganho_usa_tudo = (pesos * (1 - r_boot)).sum(axis=1)
# política: só usa IA onde o r estimado (na amostra original) é < 1
usa = r_hat < 1
ganho_fronteira = (pesos * np.where(usa, 1 - r_boot, 0)).sum(axis=1)

def resumo(x):
    return f"{100*np.mean(x):5.1f}%  (IC 95%: {100*np.percentile(x,2.5):.1f}% a {100*np.percentile(x,97.5):.1f}%)"

print("Razão de tempo COM/SEM IA por tipo (r < 1 = ganho):")
for n, r, lo, hi in zip(nomes, r_hat, r_lo, r_hi):
    print(f"  {n:<24} r = {r:4.2f}  [{lo:4.2f}, {hi:4.2f}]")
print(f"\nFração da semana que a IA alcança (p): {pesos.sum():.0%}"
      f"  | fora do alcance (reunião, decisão): {peso_fora:.0%}")
print("Ganho da semana usando IA em tudo que ela alcança:", resumo(ganho_usa_tudo))
print("Ganho da semana respeitando a fronteira:          ", resumo(ganho_fronteira))

# ---------------- gráfico didático ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.4, 1]})
ordem = np.argsort(r_hat)
cores = ["#c0392b" if r_hat[i] > 1 else "#2980b9" for i in ordem]
y = np.arange(len(nomes))
ax1.barh(y, r_hat[ordem], color=cores, alpha=0.85)
ax1.errorbar(r_hat[ordem], y, xerr=[r_hat[ordem] - r_lo[ordem], r_hi[ordem] - r_hat[ordem]],
             fmt="none", ecolor="black", capsize=3, linewidth=1)
ax1.axvline(1, color="black", linestyle="--", linewidth=1)
ax1.set_yticks(y); ax1.set_yticklabels([nomes[i] for i in ordem], fontsize=9.5)
ax1.set_xlabel("Tempo COM IA / tempo SEM IA (já inclui conferir)", fontsize=10.5)
ax1.set_title("Tarefa por tarefa: onde a IA ganha e onde perde", fontsize=11.5, fontweight="bold")
ax1.text(1.05, len(nomes) - 1.75, "à direita da linha:\na IA atrapalha", fontsize=9, color="#c0392b")
ax1.grid(True, axis="x", alpha=0.3)

ax2.hist(100 * ganho_usa_tudo, bins=50, alpha=0.65, color="#e67e22", label="usa IA em tudo que alcança")
ax2.hist(100 * ganho_fronteira, bins=50, alpha=0.65, color="#27ae60", label="respeita a fronteira")
ax2.set_xlabel("Ganho de tempo na semana (%)", fontsize=10.5)
ax2.set_ylabel("Reamostragens (bootstrap)", fontsize=10.5)
ax2.set_title("O mapa da fronteira vale pontos de semana", fontsize=11.5, fontweight="bold")
ax2.legend(fontsize=9); ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("medidor_p_v.png", dpi=130, bbox_inches="tight")
print("\nGráfico salvo em medidor_p_v.png")