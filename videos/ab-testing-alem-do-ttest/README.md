# Seu A/B deu não-significativo. O teste fez a pergunta certa?

**AI Roots · episódio de paper** · [LINK: vídeo no YouTube — confirmar]

Paper discutido: Wei, Nguyen, Zelditch & Chen. *Beyond Basic A/B Testing: Improving Statistical Efficiency for Business Growth.* KDD '26 (ACM). [doi.org/10.1145/3770854.3780326](https://doi.org/10.1145/3770854.3780326) · preprint: [arXiv 2505.08128](https://arxiv.org/abs/2505.08128)

---

## Do que trata o vídeo

Em testes A/B de negócio, a métrica principal costuma ser receita: amostra pequena (cada unidade testada custa), muitos usuários com valor zero e uma cauda longa de poucos clientes que concentram o faturamento. Nesse cenário, o t-test, que é o teste padrão da indústria, não é uma escolha neutra.

**Ideia central:** o poder de um teste depende de *onde o efeito mora* (na conversão, no valor de quem compra ou na cauda). Trocar o t-test por um teste de ranks pode revelar efeitos que ele não vê, mas muda a pergunta que você está respondendo.

## Conclusões

1. **O t-test compara médias; o teste de Mann-Whitney (U) compara duelos.** O U estima a chance de um usuário do tratamento, sorteado ao acaso, superar um do controle, P(Y₁ > Y₀). Isso **não é** a diferença de médias. Um teste de ranks significativo não prova que a receita média subiu.
2. **A vantagem teórica dos ranks é real, mas tem condição.** A eficiência de Pitman do U contra o t-test é 0,955 em dado normal (o "seguro" custa pouco) e 7,35 em log-normal com b = 1. Esses valores são **assintóticos e para um deslocamento pequeno de locação**. Receita normalmente muda por conversão ou por escala, não por deslocamento.
3. **Na simulação do vídeo, o vencedor depende do tipo de efeito.** Dado sintético, n = 400 por braço, 85 em cada 100 usuários com receita zero, 2.000 A/Bs por cenário:
   - **Conversão sobe (de 15 para 20 em cada 100):** o U detecta o efeito em 46 de cada 100 A/Bs, o Zero-Trimmed U em 40 e o t-test em 11.
   - **Valor de quem compra sobe (média +65%):** o t-test ganha, com 16 em cada 100, contra 14 do Zero-Trimmed U e 5 do U.
   - **Armadilha:** com receita média −26%, o Zero-Trimmed U declara "o tratamento é melhor" em 19 de cada 100 A/Bs, porque o tratamento sobe o valor típico e corta a cauda.
4. **Existem dois jeitos de ganhar poder.** Ajuste por covariável (CUPED, regressão) e medida repetida (GEE) ganham poder **sem** mudar a pergunta. Testes de ranks ganham poder **mudando** a pergunta. Comece pelos primeiros.
5. **Escolha o teste antes de olhar o dado.** Rodar vários testes e reportar o que passou de 0,05 infla o erro tipo I.

### Regra de decisão

| Se… | Use | Pergunta respondida |
|---|---|---|
| Há histórico pré-experimento | CUPED / regressão, sempre primeiro | A mesma, com menos ruído |
| A métrica é medida todo dia e a amostra é pequena | GEE (medida repetida) | A mesma, com mais informação |
| A decisão é financeira (receita total) | Média: t-test ou bootstrap, com CUPED; ranks só como diagnóstico | "A receita subiu?" |
| A decisão é "mais gente comprou / o cliente típico melhorou?" | U ou Zero-Trimmed U | "O tratado tende a ficar acima?" |
| Randomização comprometida, cauda pesada e n pequeno | DRGU (biblioteca robustInfer dos autores) | Ranks com ajuste causal |

**Quando não usar ranks:** quando o tratamento pode mexer na cauda (cortar ou criar grandes clientes) e a decisão depende da receita total. Antes de confiar no U, compare os percentis 90, 99 e 99,9 entre os braços.

## O que o paper prova, sugere e não prova

- **Prova** (sob as hipóteses dele): as fórmulas de eficiência de regressão, GEE, U e Zero-Trimmed U; que o ganho do Zero-Trimmed U sobre o U depende da direção do efeito; que o DRGU é consistente se um dos dois modelos auxiliares estiver correto e atinge o limite de eficiência semiparamétrico se os dois estiverem.
- **Sugere:** que esses métodos deveriam ser aplicados a qualquer A/B, e que os ganhos dos três casos do LinkedIn se repetem em outros negócios.
- **Não prova:**
  - que trocar o t-test por ranks aumenta o poder no seu A/B, independentemente de onde está o efeito;
  - que o lift de +0,94% do caso de email é o que o teste de ranks detectou (o lift é uma variação de valor; o p-valor é de um teste de ranks);
  - o "ganho de 20 a 40% de poder" que aparece em resumos automáticos na internet. Esse número não está no paper.

Outros pontos que valem a leitura atenta:
- Na Tabela 2, com dado normal e n = 200, a regressão simples (OLS) tem poder 0,940 e o DRGU, 0,750. O método novo ganha nas caudas pesadas.
- No caso de busca paga (32 contra 32 campanhas), o GEE deu p = 0,051 e, em seguida, o DRGU no mesmo experimento deu p = 0,045.
- Os autores rodaram um teste A/A de 28 dias antes do experimento de busca paga (p = 0,82), o que é boa prática.

## Como reproduzir

O script reproduz o **mecanismo**, não o paper: dado sintético, escala de brinquedo, CPU.

**Requisitos:** Python 3.13 (testado em 3.13.18). As versões exatas das bibliotecas estão em `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python reproducao_ztu.py
```

**Tempo:** de 13 a 18 segundos numa CPU comum. **Semente fixa:** 42.

**Saídas:** `ztu_vs_ttest.png` (figura com 3 painéis) e o texto abaixo no terminal. Num ambiente limpo, com as versões do `requirements.txt`, a saída deve ser idêntica:

```
PARTE 0 — Eficiência de Pitman MWU vs t-test (fórmula do paper, conferida)
  Normal:              0.955   (teórico 3/π = 0.955)
  Laplace:             1.500   (teórico 1,5)
  Log-normal (b=1):    7.35    (fórmula fechada do paper: 7.35)
  Log-normal (b=1,5):  fórmula fechada = 105

PARTE 1/2 — 2000 A/Bs simulados, n=400 por braço, bicaudal, α=0,05
  Sem efeito (erro tipo I)  | média real +0% | P(trat>ctrl|positivos) 0.50
      t-test          rejeita 0.034   (dizendo 'melhor': 0.018)
      Mann-Whitney U  rejeita 0.047   (dizendo 'melhor': 0.023)
      Zero-Trimmed U  rejeita 0.046   (dizendo 'melhor': 0.023)
  Ticket sobe (+0,5 no log)  | média real +65% | P(trat>ctrl|positivos) 0.59
      t-test          rejeita 0.161   (dizendo 'melhor': 0.161)
      Mann-Whitney U  rejeita 0.050   (dizendo 'melhor': 0.030)
      Zero-Trimmed U  rejeita 0.137   (dizendo 'melhor': 0.134)
  Conversão sobe (15→20 em 100)  | média real +33% | P(trat>ctrl|positivos) 0.50
      t-test          rejeita 0.115   (dizendo 'melhor': 0.113)
      Mann-Whitney U  rejeita 0.459   (dizendo 'melhor': 0.458)
      Zero-Trimmed U  rejeita 0.399   (dizendo 'melhor': 0.398)
  Armadilha: corta as baleias  | média real -26% | P(trat>ctrl|positivos) 0.62
      t-test          rejeita 0.045   (dizendo 'melhor': 0.015)
      Mann-Whitney U  rejeita 0.050   (dizendo 'melhor': 0.040)
      Zero-Trimmed U  rejeita 0.191   (dizendo 'melhor': 0.190)
```

Com outras versões de numpy ou scipy, os números das Partes 1 e 2 podem variar na terceira casa decimal. As conclusões não mudam.

**Para testar com a sua métrica:** troque a função `gera_receita` pelo seu dado (um array por braço) e chame `rodar_testes(y_tratamento, y_controle)`.

### Arquivos

| Arquivo | O que é |
|---|---|
| `reproducao_ztu.py` | Script único: eficiência de Pitman por integração numérica, Zero-Trimmed U implementado do zero (Seção 3.2 do paper) e simulação de poder |
| `ztu_vs_ttest.png` | Figura gerada pelo script: o formato do dado, o poder por cenário e a armadilha |
| `requirements.txt` | Versões exatas das bibliotecas usadas |

### Limitações da reprodução

- O dado é sintético; os parâmetros (n, proporção de zeros, cauda) são escolhas do vídeo, não do paper. Com outro cenário, a ordem dos testes pode mudar.
- O DRGU, a contribuição nova do paper, **não** está reimplementado aqui. Para isso, use a biblioteca dos autores (veja as referências).
- Todos os testes são bicaudais com α = 0,05. O paper usa hipóteses direcionais.

## Referências

**Paper principal**
- Wei, C., Nguyen, P., Zelditch, B., & Chen, J. (2026). Beyond Basic A/B Testing: Improving Statistical Efficiency for Business Growth. *KDD '26*, 1530–1538. https://doi.org/10.1145/3770854.3780326
- Preprint com apêndices (provas, detalhes das simulações): https://arxiv.org/abs/2505.08128
- Código dos autores (robustInfer v0.1.0): https://doi.org/10.5281/zenodo.18064926

**Base do método**
- Mann, H. B., & Whitney, D. R. (1947). On a test of whether one of two random variables is stochastically larger than the other. *Annals of Mathematical Statistics*, 50–60.
- Hoeffding, W. (1948). A Class of Statistics with Asymptotically Normal Distribution. *Annals of Mathematical Statistics*, 19(3), 293–325.
- Liang, K.-Y., & Zeger, S. L. (1986). Longitudinal data analysis using generalized linear models. *Biometrika*, 73(1), 13–22.
- Deng, A., Xu, Y., Kohavi, R., & Walker, T. (2013). Improving the Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data (CUPED). *WSDM '13*.
- Hallstrom, A. P. (2010). A modified Wilcoxon test for non-negative distributions with a clump of zeros. *Statistics in Medicine*, 29(3), 391–400.
- Wang, W., Chen, E., & Li, H. (2023). Truncated rank-based tests for two-part models with excessive zeros and applications to microbiome data. *Annals of Applied Statistics*, 17(2), 1663–1680.
- Vermeulen, K., Thas, O., & Vansteelandt, S. (2015). Increasing the power of the Mann-Whitney test in randomized experiments through flexible covariate adjustment. *Statistics in Medicine*, 34(6), 1012–1030.

**Para ir além**
- Azevedo, E. M., Deng, A., Montiel Olea, J. L., Rao, J., & Weyl, E. G. (2020). A/B Testing with Fat Tails. *Journal of Political Economy*, 128(12), 4319–4377.
- Larsen, N., et al. (2024). Statistical challenges in online controlled experiments: A review of A/B testing methodology. *The American Statistician*, 78(2), 135–149.

---

O paper é de autoria de Wei et al., sob licença CC BY-NC-ND 4.0, e não é redistribuído neste repositório: acesse pelos links acima. O código deste diretório é do AI Roots.

**Próximo passo:** toda semana eu destrincho um paper assim na newsletter, com o que ele prova e o que ele não prova. [LINK: newsletter — confirmar]