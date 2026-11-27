# A IA acelera a tarefa, não a semana

**AI Roots · vídeo** · [LINK: vídeo — confirmar]
Artigo correspondente na newsletter: [LINK: newsletter — confirmar]

## Do que trata o vídeo

Os estudos sobre produtividade com IA parecem se contradizer: os que medem uma tarefa isolada encontram ganhos grandes, e os que medem a semana inteira ou o mercado de trabalho encontram ganhos pequenos. O vídeo mostra que os dois tipos de estudo estão medindo coisas diferentes e liga os dois com uma conta só, que serve para a área técnica (código, dados) e para a administrativa (atendimento, escritório, consultoria). É para quem decide onde usar IA num time, ou precisa justificar essa decisão.

**Ideia central:** a IA acelera a tarefa, não a semana. O ganho real é a Lei de Amdahl com um imposto de verificação: depende da fração do trabalho que a IA alcança (p) e de quanto custa conferir o que ela entrega (v).

## Conclusões

1. **A conta da semana.** Com p = fração da semana que a IA alcança, s = aceleração da tarefa e v = tempo de conferir em fração do tempo original da tarefa, a semana passa a ocupar T = (1 − p) + p/s + v·p do tempo antigo, e o ganho é 1 − T.
2. **O teto é p.** Mesmo com IA infinitamente rápida e sem nada para conferir, o ganho da semana não passa da fração que ela alcança: se a IA alcança 30 em cada 100 horas, o ganho máximo é 30%.
3. **80% na tarefa não é 80% na semana.** Com a tarefa 5x mais rápida (80% menos tempo), p = 30% e verificação de 20% do tempo original, o ganho da semana é 18%; com p = 10% e a mesma verificação, é 6%.
4. **A verificação pode zerar tudo.** Com a tarefa 5x mais rápida, se conferir custa 80% do tempo original da tarefa, o ganho da semana é zero, qualquer que seja p.
5. **A sensação erra o sinal.** No estudo do METR de 2025, 16 devs experientes trabalhando nos próprios repositórios levaram 19% mais tempo com IA e, depois, estimaram que tinham ficado cerca de 20% mais rápidos. Ganho se mede com relógio e sorteio, não com autoavaliação.
6. **Mapear a fronteira vale pontos de semana.** Na simulação deste repositório (dados sintéticos, parâmetros escolhidos para ilustrar), usar IA em todas as tarefas que ela alcança dá 13,5% de ganho na semana; deixar de usar no único tipo de tarefa em que ela atrapalha sobe o ganho para 15,7%, com intervalo de confiança mais estreito.

### Regra de decisão (por tipo de tarefa, depois de medir)

| Se a razão r = tempo com IA / tempo sem IA… | Use… | Porque… |
|---|---|---|
| tem o intervalo de confiança inteiro abaixo de 1 | IA nesse tipo de tarefa | o ganho já desconta o tempo de conferir |
| tem o intervalo de confiança inteiro acima de 1 | trabalho sem IA, ou redesenho da tarefa antes de tentar de novo | a tarefa está fora da fronteira: a IA atrapalha |
| tem o intervalo cruzando 1 | mais registros antes de decidir | duas semanas de dados não bastam para esse tipo |

**Quando não usar o medidor:** times com poucas tarefas por tipo (o intervalo fica largo demais para decidir), tarefas cujo tipo muda a cada semana, e quando o time não aceita o sorteio (quem escolhe quando usar IA tende a escolher as tarefas fáceis, e o ganho medido fica inflado). Revise o mapa a cada troca de modelo: a fronteira se mexe.

## Como reproduzir

Os dois scripts reproduzem os números e os gráficos dos Atos 4, 6 e 7 do vídeo. O `amdahl_ia.py` faz a conta da semana para alguns valores de p e v e desenha o ganho em função de p. O `medidor_p_v.py` simula duas semanas de registro de tarefas sorteadas com e sem IA, estima r por tipo de tarefa com bootstrap e compara o ganho da semana usando IA em tudo contra o ganho respeitando a fronteira.

**Requisitos:** Python 3.13 (testado em 3.13.18). Versões em `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python amdahl_ia.py
python medidor_p_v.py
```

**Tempo:** cerca de 1 s por script (medido no teste em ambiente limpo) · **Semente:** 42 nos dois scripts

**Saída esperada — `amdahl_ia.py`:**

```
Aceleração na tarefa: s = 5x (80% menos tempo)

p=10%, sem verificação     -> semana ocupa  92.0%  | ganho   8.0%
p=10%, verificação 20%     -> semana ocupa  94.0%  | ganho   6.0%
p=30%, sem verificação     -> semana ocupa  76.0%  | ganho  24.0%
p=30%, verificação 20%     -> semana ocupa  82.0%  | ganho  18.0%
p=30%, verificação 50%     -> semana ocupa  91.0%  | ganho   9.0%
p=60%, verificação 20%     -> semana ocupa  64.0%  | ganho  36.0%

Teto (s infinito, sem verificação): ganho = p. Com p=30%, no máximo 30%.
Verificação que zera o ganho (qualquer p): v = 1 - 1/s = 80% do tempo original

Gráfico salvo em amdahl_ia.png
```

**Saída esperada — `medidor_p_v.py`:**

```
Razão de tempo COM/SEM IA por tipo (r < 1 = ganho):
  Rascunho de e-mail/doc   r = 0.34  [0.29, 0.40]
  Código boilerplate       r = 0.68  [0.55, 0.85]
  Análise exploratória     r = 0.73  [0.58, 0.91]
  Debug em código legado   r = 1.21  [0.96, 1.54]

Fração da semana que a IA alcança (p): 45%  | fora do alcance (reunião, decisão): 55%
Ganho da semana usando IA em tudo que ela alcança:  13.5%  (IC 95%: 9.5% a 16.9%)
Ganho da semana respeitando a fronteira:            15.7%  (IC 95%: 13.1% a 17.9%)

Gráfico salvo em medidor_p_v.png
```

Com os parâmetros verdadeiros da simulação, a conta analítica dá 13,2% e 15,9%: a diferença para a saída acima é o ruído de 40 tarefas por braço. Outras versões de numpy podem mudar as casas decimais da simulação, porque o gerador aleatório não garante a mesma sequência entre versões; a conclusão (respeitar a fronteira ganha uns dois pontos e estreita o intervalo) se mantém.

**Para testar com o seu dado:**
- **`amdahl_ia.py`:** troque `s` e a lista `casos` pelos seus valores de p e v.
- **`medidor_p_v.py`:** registre, por tipo de tarefa, os tempos das tarefas sorteadas para o braço sem IA e para o braço com IA (o tempo com IA inclui conferir). Substitua as listas `sem` e `com` por esses tempos, um array por tipo, e `pesos` pela fração da semana de cada tipo. Os tipos que a IA não alcança (reunião, decisão) só entram pelo peso, como ganho zero.

### Arquivos

| Arquivo | O que é |
|---|---|
| `amdahl_ia.py` | A conta da semana (Amdahl + verificação) e o gráfico do Ato 6 |
| `medidor_p_v.py` | Simulação do registro de tarefas com sorteio, bootstrap e o gráfico do Ato 7 |
| `amdahl_ia.png` | Ganho da semana em função de p, para três níveis de verificação |
| `medidor_p_v.png` | Razão r por tipo de tarefa (com IC) e distribuição do ganho da semana nas duas políticas |
| `requirements.txt` | Versões exatas usadas no teste |

### Limitações da reprodução

- **Os dados do medidor são sintéticos.** Os pesos, as acelerações e os custos de verificação de cada tipo de tarefa foram escolhidos para ilustrar o método; não vêm de nenhuma empresa nem de nenhum dos estudos citados.
- **A conta supõe verificação proporcional à parte acelerada.** Não modela custos fixos (aprender a ferramenta, montar prompts), qualidade, retrabalho que aparece depois, nem o tempo que outra pessoa gasta consertando o que recebeu.
- **Os números da conta não foram ajustados aos estudos.** A ligação entre a Lei de Amdahl e os ganhos pequenos medidos no mercado de trabalho é uma ilustração da forma do problema, não uma estimativa do p e do v de nenhum estudo.
- **Nenhum experimento real foi reimplementado.** Os estudos de produtividade são citados pelos resultados publicados; os dados deles não fazem parte deste repositório.

## Referências

**Estudos citados no vídeo**
- METR. *Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity* (2025) e *We are Changing our Developer Productivity Experiment Design* (24/02/2026). https://metr.org/blog/2026-02-24-uplift-update/
- Cui, Demirer, Jaffe et al. *The Effects of Generative AI on High-Skilled Work: Evidence from Three Field Experiments with Software Developers*. https://economics.mit.edu/sites/default/files/inline-files/draft_copilot_experiments.pdf
- Google DORA. *State of AI-assisted Software Development 2025*. https://services.google.com/fh/files/misc/2025_state_of_ai_assisted_software_development.pdf
- Shen & Tamkin (Anthropic). *How AI assistance impacts the formation of coding skills* (29/01/2026). https://www.anthropic.com/research/AI-assistance-coding-skills
- Tamkin & McCrory (Anthropic). *Estimating AI productivity gains from Claude conversations* (25/11/2025). https://www.anthropic.com/research/estimating-productivity-gains
- Dillon, Jaffe et al. *Shifting Work Patterns with Generative AI*. NBER Working Paper 33795. https://www.nber.org/system/files/working_papers/w33795/w33795.pdf
- Brynjolfsson, Li, Raymond. *Generative AI at Work*. *Quarterly Journal of Economics* (2025); NBER Working Paper 31161. https://www.nber.org/papers/w31161 `[⚠️ conferir os números na versão publicada antes de publicar]`
- Dell'Acqua et al. *Navigating the Jagged Technological Frontier*. *Organization Science* 37(2), 2026. `[⚠️ conferir os números na versão publicada e acrescentar o DOI]`
- Humlum & Vestergaard. *Still Waters, Rapid Currents: Early Labor Market Transformation under Generative AI*. RFBerlin DP 078/26 (2026); versão anterior: *Large Language Models, Small Labor Market Effects*, NBER Working Paper 33777. https://www.rfberlin.com/wp-content/uploads/2026/03/26078.pdf `[⚠️ confirmar se os 2,8% continuam na versão 2026]`
- Niederhoffer et al. *AI-Generated "Workslop" Is Destroying Productivity*. *Harvard Business Review* (2025). `[⚠️ abrir o artigo e acrescentar o link]`
- Wiles, Krayer et al. *Generative AI and the temporary upskilling of knowledge workers*. *Nature Human Behaviour* (2026). https://www.nature.com/articles/s41562-026-02566-6 `[⚠️ paper não aberto; conferir autores]`

**Base do método**
- Amdahl, G. M. *Validity of the single processor approach to achieving large scale computing capabilities*. AFIPS Spring Joint Computer Conference, 1967, pp. 483–485. https://doi.org/10.1145/1465482.1465560
- Efron, B. *Bootstrap Methods: Another Look at the Jackknife*. *The Annals of Statistics* 7(1), 1–26, 1979. https://doi.org/10.1214/aos/1176344552

---

**Próximo passo:** essa conta saiu primeiro em texto na newsletter do AI Roots, com as fontes linkadas; é lá que sai esse tipo de análise toda semana. [LINK: newsletter — confirmar]