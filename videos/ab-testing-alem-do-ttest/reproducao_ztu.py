# -*- coding: utf-8 -*-
"""
AI Roots — Reprodução mínima do MECANISMO (não do paper)
Paper: Wei, Nguyen, Zelditch & Chen. "Beyond Basic A/B Testing: Improving
Statistical Efficiency for Business Growth". KDD '26. DOI 10.1145/3770854.3780326

Pergunta do episódio: por que o t-test "não vê" efeito em receita cheia de zeros
e com cauda pesada — e o que você paga quando troca ele por um teste de ranks.

Três partes:
  0) Eficiência de Pitman MWU vs t-test (fórmula do paper, Seção 3.1) conferida
     por integração numérica.
  1) Simulação de poder: t-test (Welch) vs Mann-Whitney U vs Zero-Trimmed U
     num A/B pequeno de receita zero-inflada (cenário ilustrativo, NÃO o do paper).
  2) A armadilha: um tratamento que DERRUBA a receita média e mesmo assim
     "ganha" no teste de ranks — porque o teste de ranks faz outra pergunta.

Versões testadas: numpy 2.5.3 · scipy 1.18.1 · matplotlib 3.11.2
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats, integrate

rng = np.random.default_rng(42)  # semente fixa: o espectador reproduz o mesmo número

# -------------------------------------------------------------------------
# PARTE 0 — Eficiência relativa assintótica (Pitman) do MWU contra o t-test
# r(U, t) = 12 * sigma^2 * (∫ f(x)^2 dx)^2      (paper, Seção 3.1)
# Leitura: r = 7 quer dizer que o t-test precisa de ~7x mais amostra para o
# mesmo poder — ASSINTOTICAMENTE e para um deslocamento pequeno de locação.
# -------------------------------------------------------------------------
def pitman_numerico(pdf, var, a, b):
    integral, _ = integrate.quad(lambda x: pdf(x) ** 2, a, b, limit=200)
    return 12 * var * integral ** 2

def pitman_lognormal_fechada(b):
    # fórmula fechada do paper para log-normal com parâmetro de escala b
    return 3 / (np.pi * b**2) * (np.exp(2.5 * b**2) - np.exp(1.5 * b**2))

are_normal = pitman_numerico(stats.norm.pdf, 1.0, -np.inf, np.inf)
are_laplace = pitman_numerico(stats.laplace.pdf, 2.0, -np.inf, np.inf)
b = 1.0
ln = stats.lognorm(s=b)
are_lognormal_num = pitman_numerico(ln.pdf, ln.var(), 0, np.inf)

# -------------------------------------------------------------------------
# PARTE 1 — Os três testes
# -------------------------------------------------------------------------
def z_ztu(y1, y0):
    """Zero-Trimmed U (paper, Seção 3.2). Retorna o z (positivo = tratamento acima).
    Ideia: tira dos dois grupos a MESMA proporção de zeros 'em excesso' e compara
    por ranks só a parte que sobrou (os positivos + os zeros 'residuais')."""
    n1, n0 = len(y1), len(y0)
    n1p, n0p = int((y1 > 0).sum()), int((y0 > 0).sum())
    p1, p0 = n1p / n1, n0p / n0
    p = max(p1, p0)
    if p == 0:
        return 0.0
    k1, k0 = int(round(n1 * p)), int(round(n0 * p))          # tamanhos residuais
    r1 = np.concatenate([y1[y1 > 0], np.zeros(max(k1 - n1p, 0))])
    r0 = np.concatenate([y0[y0 > 0], np.zeros(max(k0 - n0p, 0))])
    ranks = stats.rankdata(np.concatenate([r1, r0]))           # ranks ascendentes, empates na média
    W = ranks[: len(r1)].sum() - len(r1) * (len(r1) + len(r0) + 1) / 2
    # variância do paper: parte que vem da incerteza nas proporções de positivos
    # + parte que vem dos ranks entre os positivos
    var = (n1**2 * n0**2 / 4) * p**2 * (p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0) \
          + n1p * n0p * (n1p + n0p + 1) / 12
    return W / np.sqrt(var)

def rodar_testes(y1, y0, alpha=0.05):
    """Bicaudal nos três. Devolve (rejeitou?, direção +1/-1) para cada teste."""
    out = {}
    t = stats.ttest_ind(y1, y0, equal_var=False)
    out["t-test"] = (t.pvalue < alpha, np.sign(t.statistic))
    u = stats.mannwhitneyu(y1, y0, alternative="two-sided", method="asymptotic")
    u_dir = np.sign(u.statistic - len(y1) * len(y0) / 2)
    out["Mann-Whitney U"] = (u.pvalue < alpha, u_dir)
    z = z_ztu(y1, y0)
    out["Zero-Trimmed U"] = (2 * stats.norm.sf(abs(z)) < alpha, np.sign(z))
    return out

def gera_receita(n, p_conv, mu, sigma):
    """Receita por usuário: zero se não converteu; log-normal (cauda pesada) se converteu."""
    converteu = rng.random(n) < p_conv
    return np.where(converteu, rng.lognormal(mu, sigma, n), 0.0)

N_POR_BRACO = 400   # A/B de negócio: amostra pequena porque cada usuário custa
N_SIMS = 2000
CONTROLE = dict(p_conv=0.15, mu=0.0, sigma=1.5)   # 85 em cada 100 usuários com receita zero

CENARIOS = {
    "Sem efeito\n(erro tipo I)": dict(p_conv=0.15, mu=0.0, sigma=1.5),
    "Ticket sobe\n(+0,5 no log)": dict(p_conv=0.15, mu=0.5, sigma=1.5),
    "Conversão sobe\n(15→20 em 100)": dict(p_conv=0.20, mu=0.0, sigma=1.5),
    # ARMADILHA: mediana do ticket sobe, cauda encolhe → média CAI
    "Armadilha:\ncorta as baleias": dict(p_conv=0.15, mu=0.5, sigma=0.8),
}
TESTES = ["t-test", "Mann-Whitney U", "Zero-Trimmed U"]

def media_teorica(p_conv, mu, sigma):
    return p_conv * np.exp(mu + sigma**2 / 2)

resultados = {}
for nome, trat in CENARIOS.items():
    rej = {k: 0 for k in TESTES}
    rej_pos = {k: 0 for k in TESTES}   # rejeitou dizendo "tratamento MELHOR"
    for _ in range(N_SIMS):
        y0 = gera_receita(N_POR_BRACO, **CONTROLE)
        y1 = gera_receita(N_POR_BRACO, **trat)
        for k, (r, d) in rodar_testes(y1, y0).items():
            rej[k] += r
            rej_pos[k] += r and d > 0
    resultados[nome] = {k: (rej[k] / N_SIMS, rej_pos[k] / N_SIMS) for k in TESTES}

# Verdade de cada cenário: variação da receita média e P(tratado > controle | ambos converteram)
def p_superioridade_positivos(trat):
    d_mu = trat["mu"] - CONTROLE["mu"]
    return stats.norm.cdf(d_mu / np.sqrt(trat["sigma"]**2 + CONTROLE["sigma"]**2))

m0 = media_teorica(**CONTROLE)
verdade = {nome: (media_teorica(**t) / m0 - 1, p_superioridade_positivos(t))
           for nome, t in CENARIOS.items()}

# -------------------------------------------------------------------------
# GRÁFICOS DIDÁTICOS
# -------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5.3))

# Painel 1 — o formato do dado que quebra o t-test
ax = axes[0]
amostra = gera_receita(20000, **CONTROLE)
pos = amostra[amostra > 0]
ax.hist(np.log10(pos), bins=60, color="#2980b9", alpha=0.8)
ax.set_xlabel("Receita por usuário que converteu (log10)", fontsize=11)
ax.set_ylabel("Usuários", fontsize=11)
ax.set_title("O dado: 85 em 100 dão zero,\ne quem converte tem cauda longa", fontsize=12, fontweight="bold")
top1 = np.sort(amostra)[::-1][: len(amostra) // 100].sum() / amostra.sum()
ax.text(0.02, 0.95, f"{(amostra == 0).mean()*100:.0f}% dos usuários: receita zero\n"
                    f"1% dos usuários = {top1*100:.0f}% da receita",
        transform=ax.transAxes, va="top", fontsize=10,
        bbox=dict(boxstyle="round", fc="white", ec="gray"))
ax.grid(True, alpha=0.3)

# Painel 2 — poder nos três cenários "honestos"
ax = axes[1]
nomes = list(CENARIOS)[:3]
x = np.arange(len(nomes)); w = 0.26
cores = {"t-test": "#7f8c8d", "Mann-Whitney U": "#2980b9", "Zero-Trimmed U": "#c0392b"}
for i, k in enumerate(TESTES):
    vals = [resultados[n][k][0] for n in nomes]
    barras = ax.bar(x + (i - 1) * w, vals, w, label=k, color=cores[k])
    for bb, v in zip(barras, vals):
        ax.text(bb.get_x() + bb.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
ax.axhline(0.05, ls="--", color="black", lw=1)
ax.text(2.45, 0.065, "α = 0,05", fontsize=9, ha="right")
ax.set_xticks(x); ax.set_xticklabels(nomes, fontsize=10)
ax.set_ylabel(f"Taxa de rejeição em {N_SIMS} A/Bs simulados", fontsize=11)
ax.set_title(f"Mesmo dado, mesmo n={N_POR_BRACO} por braço:\no teste decide o que você enxerga",
             fontsize=12, fontweight="bold")
ax.legend(fontsize=9, loc="upper left"); ax.grid(True, axis="y", alpha=0.3)

# Painel 3 — a armadilha
ax = axes[2]
arm = list(CENARIOS)[3]
vals = [resultados[arm][k][1] for k in TESTES]
barras = ax.bar(TESTES, vals, color=[cores[k] for k in TESTES])
for bb, v in zip(barras, vals):
    ax.text(bb.get_x() + bb.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=10)
var_media, p_sup = verdade[arm]
ax.set_ylabel('Fração dos A/Bs que declaram "tratamento MELHOR"', fontsize=10.5)
ax.set_title(f"A armadilha: receita média caiu {abs(var_media)*100:.0f}%,\n"
             "e o teste de ranks diz que melhorou", fontsize=12, fontweight="bold")
ax.set_ylim(0, max(vals) * 1.35)
ax.text(0.03, 0.95, f"Entre quem converteu:\nP(tratado > controle) = {p_sup:.2f}\n"
                    f"Receita média: {var_media*100:+.0f}%",
        transform=ax.transAxes, ha="left", va="top", fontsize=10,
        bbox=dict(boxstyle="round", fc="#fdecea", ec="#c0392b"))
ax.grid(True, axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("ztu_vs_ttest.png", dpi=130, bbox_inches="tight")

# -------------------------------------------------------------------------
# OS NÚMEROS QUE FECHAM O ARGUMENTO
# -------------------------------------------------------------------------
print("PARTE 0 — Eficiência de Pitman MWU vs t-test (fórmula do paper, conferida)")
print(f"  Normal:              {are_normal:.3f}   (teórico 3/π = {3/np.pi:.3f})")
print(f"  Laplace:             {are_laplace:.3f}   (teórico 1,5)")
print(f"  Log-normal (b=1):    {are_lognormal_num:.2f}    (fórmula fechada do paper: {pitman_lognormal_fechada(1.0):.2f})")
print(f"  Log-normal (b=1,5):  fórmula fechada = {pitman_lognormal_fechada(1.5):.0f}")
print()
print(f"PARTE 1/2 — {N_SIMS} A/Bs simulados, n={N_POR_BRACO} por braço, bicaudal, α=0,05")
for nome in CENARIOS:
    vm, ps = verdade[nome]
    print(f"  {nome.replace(chr(10), ' ')}  | média real {vm*100:+.0f}% | P(trat>ctrl|positivos) {ps:.2f}")
    for k in TESTES:
        r, rp = resultados[nome][k]
        print(f"      {k:<15} rejeita {r:.3f}   (dizendo 'melhor': {rp:.3f})")