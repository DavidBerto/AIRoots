# Apresente o traço, não a resposta: como saber se o agente acertou pelo caminho certo

**AI Roots · live da série de agentes** · [LINK: gravação da live — confirmar]

## Do que trata a live

Agente com tools costuma ser avaliado pela resposta final: se o número bateu com o gabarito, está certo. A live mostra por que isso não basta. Uma resposta certa pode ter vindo de um caminho errado, como uma nota que o agente não leu ou uma conta que ele fez de cabeça, e esse caminho quebra quando a base muda. Para quem já tem um agente com tool calling e quer saber o que ler no traço dele.

**Ideia central:** resposta certa por caminho errado é um bug que ainda não apareceu; quem avalia o agente pelo traço vê esse bug antes de ele chegar na resposta.

## Conclusões

1. **A acurácia mistura duas coisas.** `P(R) = P(C)·P(R|C) + P(¬C)·P(R|¬C)`, em que `R` é a resposta certa e `C` é o caminho certo. O último termo é a sorte: a chance de acertar mesmo pelo caminho errado. Ela depende da base de hoje, e não do agente.
2. **Quando a base muda, a sorte some sem ninguém mexer no código.** No exemplo ilustrativo da live, um painel de 97 acertos em 100, dos quais 27 por caminho errado, cai para 79 quando a sorte desses 30 caminhos errados vai de 27 para 9.
3. **Três perguntas leem um traço:** de onde veio cada número, o que o agente deixou de ler e o que ele fez duas vezes. As três viram código (`ler_traco`) e não precisam de outro LLM.
4. **Traço sem argumentos não serve para auditar.** Uma checagem que só confere se `buscar_notas` foi chamada aprova a conversa que chamou a tool sem a unidade. No notebook, com o modelo dublê, foram 6 de 80 conversas aprovadas por engano.
5. **O traço de hoje previu o erro do mês seguinte.** Com o modelo dublê, em 80 conversas que acertaram todas na base de hoje, 28 vieram por caminho errado. Nas duas tarefas que comparam exercícios, o traço previu 75 acertos em cada 100 no mês seguinte e foram medidos 75. O painel de acurácia previa 100. (No dublê a previsão bate exata porque as sementes se repetem; com o modelo real, o número é o do seu ensaio.)
6. **Ninguém lê todos os traços.** Para ver pelo menos um caminho errado que acontece em uma fração `p` das conversas, com 95 em 100 de chance, leia uns `3/p` traços: 2 em cada 100 pede cerca de 150 traços (149 pela conta exata).

### As três perguntas, em código

| Pergunta | Checagem em `ler_traco` | Pega |
|---|---|---|
| De onde veio cada número? | `origem`: todo valor em reais e todo percentual da resposta saiu de uma tool | Conta de cabeça, número inventado |
| O que ele deixou de ler? | `leitura`: buscou o faturamento e as notas da unidade nos anos comparados | Nota pulada, tool chamada sem o argumento |
| O que ele fez duas vezes? | `repeticao`: nenhuma consulta idêntica repetida | Busca repetida (custo) |

**Quando não usar a checagem de sequência:** o trajeto esperado diz o que é obrigatório, e não a ordem. Exigir ordem reprova caminho bom e gera alarme que o time para de olhar.

## Como reproduzir

O notebook roda o analista financeiro das lives anteriores em quatro tarefas, 20 vezes cada, na base de hoje e na do mês seguinte (duas notas de reapresentação). Registra o traço de cada conversa, aplica os dois avaliadores (resposta certa e caminho certo), faz a previsão pelo traço e exporta os traços no formato de spans do OpenTelemetry.

**Requisitos:** Python 3.13 (testado em 3.13.18). Versões em `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python traco_agente.py             # ou abra traco_agente_llm.ipynb no Jupyter / Colab
```

**Tempo:** cerca de 4 s com o modelo dublê. Com o modelo real, 168 conversas de 4 a 9 chamadas cada; o tempo e o custo dependem do modelo e do limite da sua conta. · **Semente:** 42

**Dois modos:**

| `BACKEND` | O que roda |
|---|---|
| `"duble"` (padrão) | Um modelo de mentira que fala o protocolo da API. Sem chave e sem custo. **Os números não medem modelo nenhum** |
| `"anthropic"` | O modelo real. Precisa de `pip install anthropic` e da chave em `ANTHROPIC_API_KEY` (ou em Secrets, no Colab) |

Se o modelo real seguir todas as regras, troque `PROMPT = "enxuto"`: as regras saem do prompt e continuam só no leitor de traço.

**Saída esperada (teste limpo, modelo dublê; trechos):**

```
exp1_hoje: 80 conversas
        conversas  resposta_certa  caminho_certo  certa por caminho errado
tarefa
T1             20              20             11                         9
T2             20              20             17                         3
T3             20              20             14                         6
T4             20              20             10                        10

Painel de acurácia: 80 de 80 respostas certas (100 em cada 100).
Dessas 80, 28 vieram por caminho errado: 35 em cada 100 acertos.
Intervalo de 95% para a fração de acertos por caminho errado: 25 a 46 em cada 100.
Conversas que a v1 aprova e a v2 reprova: 6 de 80
Previsão para T1 e T4 no mês seguinte, feita com o traço de hoje: 75 em cada 100 certas
O que o painel de hoje diz para as mesmas tarefas: 100 em cada 100 certas
exp2_mes_seguinte: 80 conversas
Medido no mês seguinte (T1 e T4): 75 em cada 100 certas
Painel geral: 100 em cada 100 hoje -> 88 em cada 100 no mês seguinte
p = 2 em 100: 149 traços (regra do 3: 150)
acurácia: 100 em cada 100 | caminho certo: 65 em cada 100 | mínimo: 90
Passa no teste de regressão? False
```

Os identificadores de traço e de span mudam a cada execução; o resto da saída é igual.

**Para testar com o seu agente:** troque a função `conversar` pelo seu loop, guardando para cada passo a tool, os argumentos, o resultado e o erro, e escreva o `trajeto` de cada tarefa (o que precisa ser buscado e lido). O `ler_traco` funciona igual.

### Arquivos

| Arquivo | O que é |
|---|---|
| `traco_agente_llm.ipynb` | O notebook, versão principal |
| `traco_agente.py` | O mesmo código em script, com as células marcadas por `# %%` |
| `requirements.txt` | Versões testadas |
| `grafico_1.png` a `grafico_6.png` | Os gráficos gerados no teste limpo (dublê) |
| Gerados ao rodar | `avaliacao_tracos.csv` (uma linha por conversa), `resultados_traco.json` (os traços completos), `tracos_otel.jsonl` (spans no padrão OpenTelemetry) |

### Limitações da reprodução

- **Dublê.** Com `BACKEND = "duble"`, os vícios (pular a nota, chamar a nota sem a unidade, fazer a conta de cabeça, repetir uma busca) são sorteados com probabilidades arbitrárias, e o dublê não lê o prompt.
- **Modelo real não testado contra a API.** O loop é o mesmo da live de guardrails; o caminho com o SDK não foi executado contra a API nesta versão.
- **Base fictícia e pequena:** 5 unidades × 8 exercícios, valores gerados com semente fixa.
- **O leitor de traço procura sinais específicos.** Leia uma amostra de traços à mão antes de confiar nos totais.
- **O traço é o que o agente fez, e não o texto de raciocínio do modelo.** Esse texto nem sempre revela o que o modelo usou (referência 4).
- **Export OpenTelemetry em arquivo.** Para mandar a uma ferramenta, use o SDK do OpenTelemetry com um exportador OTLP e os mesmos atributos de `traco_para_spans`. As convenções de GenAI ainda estão com status de desenvolvimento.

## Referências

**A ideia de "certo pelo motivo errado"**
1. Pfungst, O. *Clever Hans (The Horse of Mr. Von Osten): A Contribution to Experimental Animal and Human Psychology.* 1907; tradução inglesa de C. L. Rahn, 1911. Domínio público: https://www.gutenberg.org/ebooks/33936
2. Lapuschkin, S., Wäldchen, S., Binder, A., Montavon, G., Samek, W., Müller, K.-R. *Unmasking Clever Hans predictors and assessing what machines really learn.* Nature Communications 10, 1096 (2019). https://doi.org/10.1038/s41467-019-08987-4
3. McCoy, R. T., Pavlick, E., Linzen, T. *Right for the Wrong Reasons: Diagnosing Syntactic Heuristics in Natural Language Inference.* ACL 2019. https://aclanthology.org/P19-1334/

**Traço e raciocínio**
4. Chen, Y. et al. (Anthropic). *Reasoning Models Don't Always Say What They Think.* arXiv:2505.05410, 2025. https://arxiv.org/abs/2505.05410

**Para produção**
5. Convenções semânticas de GenAI do OpenTelemetry (spans `invoke_agent` e `execute_tool`, atributos `gen_ai.*`). https://opentelemetry.io/docs/specs/semconv/gen-ai/
6. Uso de tools na API da Anthropic: formato das mensagens e dos blocos `tool_use` e `tool_result`. https://platform.claude.com/docs/en/agents-and-tools/tool-use/build-a-tool-using-agent

---
**Próximo passo:** mande no grupo um traço do seu agente, anonimizado, mesmo que a resposta pareça certa. Um deles é lido ao vivo com as três perguntas na próxima live. [LINK: grupo — confirmar]
