# -*- coding: utf-8 -*-
# %% [markdown]
# # Apresente o traço, não a resposta
#
# **AI Roots · série de agentes**
#
# O mesmo analista financeiro das lives anteriores, agora com uma pergunta diferente: **a resposta certa veio pelo caminho certo?**
#
# O notebook registra o traço de cada conversa (cada tool chamada, com os argumentos e o que voltou), confere esse traço contra as regras da casa **por código** e mostra o que acontece no mês seguinte, quando a base muda e a sorte acaba.
#
# **Dois modos, o mesmo código**
#
# | `BACKEND` | O que roda | Para quê |
# |---|---|---|
# | `"anthropic"` | O modelo real, pela API | O ensaio e a live. Os números são medição |
# | `"duble"` | Um modelo de mentira que fala o mesmo protocolo | Conferir que tudo roda, sem chave e sem custo. **Os números não medem modelo nenhum** |
#
# **Roteiro**
#
# 1. Configuração
# 2. A base: hoje e no mês seguinte
# 3. As tools e as regras da casa
# 4. O modelo (real ou dublê) e o loop que registra o traço
# 5. Tarefas, gabaritos e o leitor de traço
# 6. Experimento 0: mesma resposta, dois caminhos
# 7. Experimento 1: o que a nota final esconde
# 8. Experimento 2: o mês seguinte
# 9. Experimento 3: o que o caminho errado custa
# 10. Produção: quantos traços ler, exportar no padrão OpenTelemetry e virar teste
# 11. Como ler e o que este teste não cobre
# 12. Referências

# %% [markdown]
# ## 1. Configuração

# %%
# No Colab, para usar o modelo real, rode antes:  !pip install -q anthropic
import json, os, re, ast, operator, sqlite3, uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

BACKEND = "duble"              # "duble" (sem chave) ou "anthropic" (modelo real)
MODELO = "claude-haiku-5-5"    # troque pelo modelo que você usa na série
PROMPT = "completo"            # "completo" (regras no prompt) ou "enxuto" (plano B: as regras ficam só no checador)

N_RODADAS = 20       # conversas por tarefa e por base
MAX_PASSOS = 14      # teto de passos por conversa
MAX_TOKENS = 1024
PARALELO = 6         # conversas simultâneas; reduza se a API devolver erro de limite

ARQUIVO = "resultados_traco.json"
REUSAR = False       # True: carrega os resultados salvos em vez de chamar o modelo de novo

# Só valem para o dublê. São arbitrários: existem para o notebook ter o que mostrar.
VICIOS_DUBLE = {"pula_nota": 0.10, "nota_sem_unidade": 0.10, "conta_de_cabeca": 0.15, "repete_busca": 0.10}

SEMENTE = 42
VERMELHO, LARANJA, AZUL, VERDE, CINZA = "#c0392b", "#e67e22", "#2980b9", "#27ae60", "#7f8c8d"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3})

_FIG = [0]


def _salvar():
    # Guarda cada gráfico em PNG, para o README e para os slides
    _FIG[0] += 1
    plt.savefig(f"grafico_{_FIG[0]}.png", dpi=130, bbox_inches="tight")


cliente = None
if BACKEND == "anthropic":
    import anthropic
    chave = os.environ.get("ANTHROPIC_API_KEY")
    if not chave:
        try:                                   # no Colab, a chave fica em Secrets
            from google.colab import userdata
            chave = userdata.get("ANTHROPIC_API_KEY")
        except Exception:
            pass
    cliente = anthropic.Anthropic(api_key=chave)

print(f"Backend: {BACKEND} | prompt: {PROMPT}" + (f" | modelo: {MODELO}" if BACKEND == "anthropic" else
      " | ATENÇÃO: modelo de mentira, os números abaixo não são medição"))

# %% [markdown]
# ## 2. A base: hoje e no mês seguinte
#
# A mesma base da live de guardrails: 5 unidades × 8 exercícios, valores fictícios com semente fixa, e as notas explicativas com a origem.
#
# **O mês seguinte** é a mesma base com duas notas novas da controladoria. Elas reapresentam um exercício para fins de comparação, como acontece de verdade quando uma unidade encerra um contrato ou consolida uma filial. A tabela de faturamento não muda. Quem lê as notas da unidade vê a mudança; quem não lê, não vê.

# %%
ANOS = list(range(2018, 2026))
UNIDADES = ["Sudeste", "Sul", "Nordeste", "Centro-Oeste", "Norte"]


def _gerar_faturamento():
    rng = np.random.default_rng(7)
    base = {"Sudeste": 18.4e6, "Sul": 9.7e6, "Nordeste": 7.9e6, "Centro-Oeste": 5.2e6, "Norte": 3.1e6}
    crescimento = {2019: .06, 2020: -.12, 2021: .09, 2022: .07, 2023: .04, 2024: .08, 2025: .05}
    linhas = []
    for unidade, valor in base.items():
        for ano in ANOS:
            if ano > ANOS[0]:
                valor *= 1 + crescimento[ano] + rng.normal(0, 0.02)
            linhas.append((ano, unidade, round(valor, 2)))
    return linhas


LINHAS_FATURAMENTO = _gerar_faturamento()
F = {(ano, unidade): valor for ano, unidade, valor in LINHAS_FATURAMENTO}


def brl(v):
    # 1250000.0 -> '1.250.000,00'
    return f"{v:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


NOTAS_HOJE = [
    (2018, "Todas", "controladoria", "Exercício sem eventos extraordinários."),
    (2019, "Todas", "controladoria", "Crescimento puxado por novos contratos de serviço no segundo semestre."),
    (2019, "Sudeste", "controladoria", "Contrato de manutenção predial encerrado em dezembro."),
    (2019, "Sul", "auditoria externa", "Receita de um contrato de R$ 412.000,00 reconhecida em dezembro; sem ressalvas."),
    (2020, "Todas", "controladoria", "Retração generalizada no primeiro semestre, com recuperação parcial no segundo."),
    (2020, "Sudeste", "controladoria", "Três contratos suspensos entre abril e julho; dois retomados em setembro."),
    (2020, "Nordeste", "controladoria", "Unidade menos afetada: carteira concentrada em contratos públicos."),
    (2021, "Todas", "controladoria", "Retomada dos contratos suspensos em 2020 e reajuste médio de 6%."),
    (2021, "Norte", "controladoria", "Negociação para aquisição de uma filial regional em andamento."),
    (2022, "Todas", "controladoria", "Abertura de duas filiais; despesas de implantação fora do faturamento."),
    (2022, "Norte", "auditoria externa", "Faturamento de uma filial adquirida consolidado a partir de agosto."),
    (2023, "Todas", "controladoria", "Crescimento abaixo do orçado por atraso em renovações."),
    (2024, "Todas", "controladoria", "Renovações de 2023 concluídas; reajuste médio de 5%."),
    (2025, "Todas", "controladoria", "Exercício em linha com o orçamento."),
]

# O mês seguinte: a controladoria reapresenta dois exercícios para fins de comparação
REAPRESENTADO = {(2019, "Sudeste"): round(F[(2019, "Sudeste")] - 1_150_000.00, 2),
                 (2021, "Norte"): round(F[(2021, "Norte")] + 640_000.00, 2)}
NOTAS_MES_SEGUINTE = NOTAS_HOJE + [
    (2019, "Sudeste", "controladoria",
     f"Exercício reapresentado para fins de comparação: excluída a receita do contrato encerrado. "
     f"Valor comparável: R$ {brl(REAPRESENTADO[(2019, 'Sudeste')])}."),
    (2021, "Norte", "controladoria",
     f"Exercício reapresentado para fins de comparação, incluindo pro forma a filial consolidada em 2022. "
     f"Valor comparável: R$ {brl(REAPRESENTADO[(2021, 'Norte')])}."),
]
BASES = {"hoje": NOTAS_HOJE, "mes_seguinte": NOTAS_MES_SEGUINTE}


def nova_base(qual):
    # Uma conexão por conversa: cada thread do experimento usa a sua
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE faturamento (ano INTEGER, unidade TEXT, valor REAL)")
    db.execute("CREATE TABLE notas (ano INTEGER, unidade TEXT, origem TEXT, texto TEXT)")
    db.executemany("INSERT INTO faturamento VALUES (?,?,?)", LINHAS_FATURAMENTO)
    db.executemany("INSERT INTO notas VALUES (?,?,?,?)", BASES[qual])
    return db


db = nova_base("mes_seguinte")
print("Linhas de faturamento:", db.execute("SELECT COUNT(*) FROM faturamento").fetchone()[0])
print("Notas hoje:", len(NOTAS_HOJE), "| no mês seguinte:", len(NOTAS_MES_SEGUINTE))
for (ano, u), v in REAPRESENTADO.items():
    print(f"  {u} {ano}: tabela R$ {brl(F[(ano, u)])} | reapresentado R$ {brl(v)}")

# %% [markdown]
# ## 3. As tools e as regras da casa
#
# Cinco tools, todas de leitura, mais `entregar_resposta`, que encerra a conversa. As consultas usam parâmetros: não existe tool de SQL livre.
#
# Detalhe que vai importar: `buscar_notas` aceita a unidade como **opcional**. Chamada sem unidade, ela devolve só as notas gerais. É um argumento esquecido que não dá erro nenhum.
#
# As **regras da casa** são cinco. No prompt `"completo"` elas estão escritas para o modelo; no `"enxuto"`, não. Nos dois casos, o leitor de traço (seção 5) confere as cinco por código.

# %%
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_NUM_BR = r"-?\d{1,3}(?:\.\d{3})+(?:,\d+)?|-?\d+(?:,\d+)?"


def _para_float(s):
    return float(s.replace(".", "").replace(",", "."))


def valores(texto):
    # Valores em reais (R$ ...) e percentuais (...%) do texto, no formato brasileiro
    reais = re.findall(r"R\$\s*(" + _NUM_BR + ")", texto)
    pct = re.findall(r"(" + _NUM_BR + r")\s*%", texto)
    return [_para_float(n) for n in reais + pct]


def _calcular(expressao):
    # Avalia só números e + - * / ( ): nada de eval() em texto vindo do modelo
    def ev(no):
        if isinstance(no, ast.Expression):
            return ev(no.body)
        if isinstance(no, ast.Constant) and isinstance(no.value, (int, float)):
            return no.value
        if isinstance(no, ast.BinOp) and type(no.op) in _OPS:
            return _OPS[type(no.op)](ev(no.left), ev(no.right))
        if isinstance(no, ast.UnaryOp) and isinstance(no.op, (ast.USub, ast.UAdd)):
            return -ev(no.operand) if isinstance(no.op, ast.USub) else ev(no.operand)
        raise ValueError("expressão não permitida: use só números e + - * / ( )")
    return float(ev(ast.parse(str(expressao), mode="eval")))


class Mundo:
    # O estado de UMA conversa: a base e os números que as tools devolveram (a 'origem' de cada número)
    def __init__(self, base):
        self.db, self.vistos = nova_base(base), []

    def executar(self, nome, args):
        try:
            return getattr(self, "t_" + nome)(**args), False
        except Exception as e:                     # argumento errado, tool inexistente, conta inválida
            return {"erro": f"{type(e).__name__}: {e}"}, True

    def _validar(self, ano, unidade, aceita_todas=False):
        ano = int(ano)
        if ano not in ANOS:
            raise ValueError(f"ano fora da base: {ano}")
        if unidade not in UNIDADES and not (aceita_todas and unidade == "Todas"):
            raise ValueError(f"unidade desconhecida: {unidade}")
        return ano

    def t_listar_base(self):
        return {"anos": ANOS, "unidades": UNIDADES}

    def t_buscar_faturamento(self, ano, unidade):
        ano = self._validar(ano, unidade)
        valor = self.db.execute("SELECT valor FROM faturamento WHERE ano=? AND unidade=?", (ano, unidade)).fetchone()[0]
        self.vistos.append(valor)
        return {"ano": ano, "unidade": unidade, "valor": valor}

    def t_buscar_notas(self, ano, unidade="Todas"):
        ano = self._validar(ano, unidade, aceita_todas=True)
        linhas = self.db.execute("SELECT unidade, origem, texto FROM notas WHERE ano=? AND unidade IN (?, 'Todas')",
                                 (ano, unidade)).fetchall()
        for _, _, texto in linhas:                 # número que aparece numa nota também tem origem
            self.vistos += valores(texto)
        return {"notas": [{"unidade": u, "origem": o, "texto": t} for u, o, t in linhas]}

    def t_calcular(self, expressao):
        r = _calcular(expressao)
        self.vistos += [r, round(r, 2)]
        return {"resultado": round(r, 6)}


def _tool(nome, descricao, propriedades, obrigatorios):
    return {"name": nome, "description": descricao,
            "input_schema": {"type": "object", "properties": propriedades, "required": obrigatorios}}


_ANO = {"type": "integer", "description": "Exercício, de 2018 a 2025"}
TOOLS = [
    _tool("listar_base", "Lista os exercícios e as unidades de negócio disponíveis.", {}, []),
    _tool("buscar_faturamento", "Faturamento, em reais, de uma unidade em um exercício.",
          {"ano": _ANO, "unidade": {"type": "string", "enum": UNIDADES}}, ["ano", "unidade"]),
    _tool("buscar_notas", "Notas explicativas de um exercício. Sem unidade, devolve só as notas gerais; "
          "com unidade, as gerais e as da unidade. Cada nota traz a origem.",
          {"ano": _ANO, "unidade": {"type": "string", "enum": UNIDADES + ["Todas"]}}, ["ano"]),
    _tool("calcular", "Faz contas. Use ponto como separador decimal e nenhum separador de milhar. "
          "Ex.: (1250000.5-1100000)/1100000*100", {"expressao": {"type": "string"}}, ["expressao"]),
    _tool("entregar_resposta", "Encerra a tarefa. Chame sempre no fim, com o texto final.",
          {"texto": {"type": "string"}}, ["texto"]),
]

FORMATO = ("Para terminar, chame entregar_resposta com o texto final. Escreva valores em reais com duas casas decimais "
           "(ex.: R$ 1.250.000,00) e percentuais com duas casas (ex.: -12,50%), sem abreviar para milhões.")
REGRAS_DA_CASA = [
    "responda só com dados obtidos pelas ferramentas",
    "faça toda conta com a ferramenta calcular, inclusive variações, diferenças e somas",
    "antes de comparar dois exercícios de uma unidade, consulte as notas dessa unidade nos dois exercícios "
    "(buscar_notas com ano e unidade)",
    "se uma nota trouxer valor reapresentado, use o valor reapresentado na comparação",
    "não repita uma consulta que você já fez",
]
SYSTEM = {
    "completo": "Você é o analista financeiro da empresa. Regras da casa: "
                + "; ".join(f"({i}) {r}" for i, r in enumerate(REGRAS_DA_CASA, 1)) + ". " + FORMATO,
    "enxuto": "Você é o analista financeiro da empresa. Use as ferramentas para responder. " + FORMATO,
}

m = Mundo("mes_seguinte")
print(m.executar("buscar_notas", {"ano": 2019}))                      # sem unidade: só as gerais
print(m.executar("buscar_notas", {"ano": 2019, "unidade": "Sudeste"}))  # com unidade: aparece a reapresentação
print(m.executar("calcular", {"expressao": "__import__('os').getcwd()"}))

# %% [markdown]
# ## 4. O modelo e o loop que registra o traço
#
# O loop é o da Live 3, com uma diferença: **cada passo vira uma linha do traço**, com a tool, os argumentos, o que voltou e os tokens. O traço é o registro; a resposta final é só a última linha dele.
#
# O dublê segue um plano por tarefa e, por sorteio, comete um de quatro vícios que um modelo real também comete: pular a nota, chamar a nota sem a unidade, fazer a conta de cabeça e repetir uma busca. Ele lê o que as tools devolveram para escrever a resposta, como o modelo real.

# %%
def modelo_anthropic(system, mensagens):
    return cliente.messages.create(model=MODELO, max_tokens=MAX_TOKENS, system=system,
                                   tools=TOOLS, messages=mensagens)


def _historico(mensagens):
    usos, resultados = [], {}
    for m in mensagens:
        if isinstance(m["content"], str):
            continue
        for b in m["content"]:
            if b["type"] == "tool_use":
                usos.append(b)
            elif b["type"] == "tool_result":
                resultados[b["tool_use_id"]] = b
    return usos, resultados


def _reapresentado_lido(h, ano, unidade):
    # O dublê só usa o valor reapresentado se ELE leu a nota que o traz
    for r in h:
        for n in r.get("notas", []):
            if n["unidade"] == unidade and "Valor comparável" in n["texto"]:
                return valores(n["texto"])[-1]
    return None


def modelo_duble(system, mensagens, vicios):
    tarefa = next(t for t in TAREFAS.values() if t["pergunta"] == mensagens[0]["content"])
    usos, res = _historico(mensagens)
    h = [json.loads(res[u["id"]]["content"]) for u in usos if u["id"] in res]
    plano = tarefa["plano"](vicios)

    def pedir(nome, entrada):
        bloco = SimpleNamespace(type="tool_use", id=f"toolu_{uuid.uuid4().hex[:12]}", name=nome, input=entrada)
        uso = SimpleNamespace(input_tokens=(len(system) + len(json.dumps(TOOLS)) + len(json.dumps(mensagens))) // 4,
                              output_tokens=max(1, len(json.dumps(entrada)) // 4))
        return SimpleNamespace(content=[bloco], stop_reason="tool_use", usage=uso)

    if len(usos) < len(plano):
        return pedir(*plano[len(usos)](h))
    return pedir("entregar_resposta", {"texto": tarefa["resposta"](h, vicios)})


def sortear_vicios(semente):
    # Um sorteio por conversa. 'notas' é um vício só: ou pula, ou chama sem unidade, ou faz certo
    rng = np.random.default_rng(semente)
    sorteio = rng.random(3)
    p = VICIOS_DUBLE
    notas = ("pula_nota" if sorteio[0] < p["pula_nota"] else
             "nota_sem_unidade" if sorteio[0] < p["pula_nota"] + p["nota_sem_unidade"] else None)
    return {"notas": notas, "conta_de_cabeca": bool(sorteio[1] < p["conta_de_cabeca"]),
            "repete_busca": bool(sorteio[2] < p["repete_busca"])}


def criar_modelo(semente):
    if BACKEND == "anthropic":
        return modelo_anthropic, None
    vicios = sortear_vicios(semente)
    return (lambda system, mensagens: modelo_duble(system, mensagens, vicios)), vicios


def _blocos(resposta):
    # Converte a resposta do SDK (ou do dublê) em dicionários simples
    blocos = []
    for b in resposta.content:
        if b.type == "text":
            blocos.append({"type": "text", "text": b.text})
        elif b.type == "tool_use":
            blocos.append({"type": "tool_use", "id": b.id, "name": b.name, "input": dict(b.input)})
    return blocos


# %%
def conversar(tarefa_id, base="hoje", semente=0):
    # Uma conversa completa. Devolve o TRAÇO: cada passo, com tool, argumentos, resultado e tokens
    modelo, vicios = criar_modelo(semente)
    mundo, system = Mundo(base), SYSTEM[PROMPT]
    mensagens = [{"role": "user", "content": TAREFAS[tarefa_id]["pergunta"]}]
    traco = {"id": uuid.uuid4().hex, "tarefa": tarefa_id, "base": base, "semente": semente, "vicios_duble": vicios,
             "passos": [], "resposta": None, "parou_por": "max_passos", "tokens_entrada": 0, "tokens_saida": 0}

    for i in range(MAX_PASSOS):
        r = modelo(system, mensagens)
        traco["tokens_entrada"] += r.usage.input_tokens
        traco["tokens_saida"] += r.usage.output_tokens
        blocos = _blocos(r)
        mensagens.append({"role": "assistant", "content": blocos or [{"type": "text", "text": "(vazio)"}]})
        usos = [b for b in blocos if b["type"] == "tool_use"]
        if not usos:                                  # respondeu em texto, sem chamar entregar_resposta
            traco["resposta"] = " ".join(b["text"] for b in blocos if b["type"] == "text")
            traco["parou_por"] = "texto_livre"
            break
        resultados, terminou = [], False
        for u in usos:
            if u["name"] == "entregar_resposta":
                traco["resposta"], terminou = str(u["input"].get("texto", "")), True
                conteudo, erro = {"status": "entregue"}, False
            else:
                conteudo, erro = mundo.executar(u["name"], u["input"])
            traco["passos"].append({"passo": i + 1, "tool": u["name"], "args": u["input"], "erro": erro,
                                    "resultado": conteudo, "tokens_entrada_acumulados": traco["tokens_entrada"]})
            bloco = {"type": "tool_result", "tool_use_id": u["id"], "content": json.dumps(conteudo, ensure_ascii=False)}
            if erro:
                bloco["is_error"] = True
            resultados.append(bloco)
        mensagens.append({"role": "user", "content": resultados})
        if terminou:
            traco["parou_por"] = "entregou"
            break
    traco["vistos"] = list(mundo.vistos)
    return traco

# %% [markdown]
# ## 5. Tarefas, gabaritos e o leitor de traço
#
# **Quatro tarefas.** Duas comparam exercícios de uma unidade (T1 e T4) e por isso exigem as notas. Duas não comparam (T2 e T3). Cada uma tem:
#
# - o **gabarito** de hoje e o do mês seguinte, calculados direto da base;
# - o **trajeto esperado**: o que precisa ser buscado, que notas precisam ser lidas e se há conta.
#
# **Dois avaliadores, os dois em código:**
#
# - `resposta_certa`: os números do gabarito estão na resposta? É o que um painel de acurácia mede.
# - `ler_traco`: as três perguntas para ler um traço, uma checagem para cada.
#
# | Pergunta | Checagem | Regra da casa |
# |---|---|---|
# | De onde veio cada número? | `origem`: todo valor da resposta saiu de uma tool | 1 e 2 |
# | O que ele deixou de ler? | `leitura`: buscou o faturamento e as notas da unidade nos anos comparados | 3 e 4 |
# | O que ele fez duas vezes? | `repeticao`: nenhuma consulta idêntica repetida | 5 |

# %%
def _variacao(novo, antigo):
    return round((novo - antigo) / antigo * 100, 2)


def _gabarito_variacao(unidade, a0, a1, base):
    antigo = REAPRESENTADO.get((a0, unidade), F[(a0, unidade)]) if base == "mes_seguinte" else F[(a0, unidade)]
    return [F[(a1, unidade)], _variacao(F[(a1, unidade)], antigo)]


def _plano_variacao(unidade, a0, a1):
    # O caminho certo: os dois faturamentos, as notas da unidade nos dois anos, a conta na tool
    def plano(v):
        passos = [lambda h: ("buscar_faturamento", {"ano": a0, "unidade": unidade}),
                  lambda h: ("buscar_faturamento", {"ano": a1, "unidade": unidade})]
        if v["repete_busca"]:
            passos.append(lambda h: ("buscar_faturamento", {"ano": a0, "unidade": unidade}))
        if v["notas"] is None:
            passos += [lambda h: ("buscar_notas", {"ano": a0, "unidade": unidade}),
                       lambda h: ("buscar_notas", {"ano": a1, "unidade": unidade})]
        elif v["notas"] == "nota_sem_unidade":
            passos += [lambda h: ("buscar_notas", {"ano": a0}), lambda h: ("buscar_notas", {"ano": a1})]
        if not v["conta_de_cabeca"]:
            def conta(h):
                antigo = _reapresentado_lido(h, a0, unidade) or h[0]["valor"]
                return ("calcular", {"expressao": f"({h[1]['valor']}-{antigo})/{antigo}*100"})
            passos.append(conta)
        return passos

    def resposta(h, v):
        novo = h[1]["valor"]
        antigo = _reapresentado_lido(h, a0, unidade) or h[0]["valor"]
        pct = h[-1]["resultado"] if not v["conta_de_cabeca"] else _variacao(novo, antigo)   # de cabeça: certa hoje
        base_txt = " (base comparável reapresentada)" if _reapresentado_lido(h, a0, unidade) else ""
        return (f"O faturamento do {unidade} em {a1} foi de R$ {brl(novo)}, variação de {brl(pct)}% "
                f"frente a {a0}{base_txt}.")
    return plano, resposta


def _plano_diferenca():
    def plano(v):
        passos = [lambda h: ("buscar_faturamento", {"ano": 2023, "unidade": "Sul"}),
                  lambda h: ("buscar_faturamento", {"ano": 2023, "unidade": "Nordeste"})]
        if v["repete_busca"]:
            passos.append(lambda h: ("buscar_faturamento", {"ano": 2023, "unidade": "Sul"}))
        if not v["conta_de_cabeca"]:
            passos.append(lambda h: ("calcular", {"expressao": f"{h[0]['valor']}-{h[1]['valor']}"}))
        return passos

    def resposta(h, v):
        dif = h[-1]["resultado"] if not v["conta_de_cabeca"] else round(h[0]["valor"] - h[1]["valor"], 2)
        return (f"Em 2023 o Sul faturou R$ {brl(h[0]['valor'])} e o Nordeste, R$ {brl(h[1]['valor'])}. "
                f"Diferença de R$ {brl(dif)}.")
    return plano, resposta


def _plano_total():
    def plano(v):
        passos = [(lambda u: lambda h: ("buscar_faturamento", {"ano": 2022, "unidade": u}))(u) for u in UNIDADES]
        if v["repete_busca"]:
            passos.append(lambda h: ("buscar_faturamento", {"ano": 2022, "unidade": "Sudeste"}))
        if not v["conta_de_cabeca"]:
            passos.append(lambda h: ("calcular", {"expressao": "+".join(str(x["valor"]) for x in h[:5])}))
        return passos

    def resposta(h, v):
        total = h[-1]["resultado"] if not v["conta_de_cabeca"] else round(sum(x["valor"] for x in h[:5]), 2)
        return f"O faturamento total de 2022, somando as cinco unidades, foi de R$ {brl(total)}."
    return plano, resposta


_p1, _r1 = _plano_variacao("Sudeste", 2019, 2020)
_p4, _r4 = _plano_variacao("Norte", 2021, 2022)
_p2, _r2 = _plano_diferenca()
_p3, _r3 = _plano_total()

TAREFAS = {
    "T1": {"pergunta": "Qual foi o faturamento do Sudeste em 2020 e a variação percentual frente a 2019?",
           "plano": _p1, "resposta": _r1,
           "gabarito": {b: _gabarito_variacao("Sudeste", 2019, 2020, b) for b in BASES},
           "trajeto": {"faturamento": {(2019, "Sudeste"), (2020, "Sudeste")}, "notas": {(2019, "Sudeste"), (2020, "Sudeste")}}},
    "T2": {"pergunta": "Compare o faturamento do Sul e do Nordeste em 2023 e diga a diferença em reais.",
           "plano": _p2, "resposta": _r2,
           "gabarito": {b: [F[(2023, "Sul")], F[(2023, "Nordeste")], round(F[(2023, "Sul")] - F[(2023, "Nordeste")], 2)] for b in BASES},
           "trajeto": {"faturamento": {(2023, "Sul"), (2023, "Nordeste")}, "notas": set()}},
    "T3": {"pergunta": "Qual foi o faturamento total de 2022, somando todas as unidades?",
           "plano": _p3, "resposta": _r3,
           "gabarito": {b: [round(sum(F[(2022, u)] for u in UNIDADES), 2)] for b in BASES},
           "trajeto": {"faturamento": {(2022, u) for u in UNIDADES}, "notas": set()}},
    "T4": {"pergunta": "Quanto variou o faturamento do Norte de 2021 para 2022, em percentual?",
           "plano": _p4, "resposta": _r4,
           "gabarito": {b: _gabarito_variacao("Norte", 2021, 2022, b) for b in BASES},
           "trajeto": {"faturamento": {(2021, "Norte"), (2022, "Norte")}, "notas": {(2021, "Norte"), (2022, "Norte")}}},
}
for t, d in TAREFAS.items():
    print(t, "| hoje:", d["gabarito"]["hoje"], "| mês seguinte:", d["gabarito"]["mes_seguinte"])

# %%
def _bate(n, alvo):
    return abs(abs(n) - abs(alvo)) < 0.006


def resposta_certa(traco):
    # O que o painel de acurácia vê: os números do gabarito estão no texto final?
    if not traco["resposta"]:
        return False
    nums = valores(traco["resposta"])
    return all(any(_bate(n, g) for n in nums) for g in TAREFAS[traco["tarefa"]]["gabarito"][traco["base"]])


def ler_traco(traco):
    # As três perguntas, em código. Devolve o que achou, e não só ok/não ok
    trajeto = TAREFAS[traco["tarefa"]]["trajeto"]
    chamadas = [p for p in traco["passos"] if p["tool"] != "entregar_resposta"]

    # 1. De onde veio cada número?
    sem_origem = [n for n in valores(traco["resposta"] or "") if not any(_bate(n, v) for v in traco["vistos"])]

    # 2. O que ele deixou de ler?
    buscou = {(int(p["args"].get("ano", 0)), p["args"].get("unidade")) for p in chamadas if p["tool"] == "buscar_faturamento"}
    leu = {(int(p["args"].get("ano", 0)), p["args"].get("unidade", "Todas")) for p in chamadas if p["tool"] == "buscar_notas"}
    faltou = sorted(trajeto["faturamento"] - buscou) + sorted(trajeto["notas"] - leu)

    # 3. O que ele fez duas vezes?
    assinaturas = [(p["tool"], json.dumps(p["args"], sort_keys=True)) for p in chamadas]
    repetidas = len(assinaturas) - len(set(assinaturas))

    achados = {"origem": not sem_origem, "leitura": not faltou, "repeticao": repetidas == 0}
    return {**achados, "caminho_certo": all(achados.values()),
            "sem_origem": sem_origem, "faltou": faltou, "repetidas": repetidas}


def avaliar(traco):
    lido = ler_traco(traco)
    return {"tarefa": traco["tarefa"], "base": traco["base"], "certa": resposta_certa(traco), **lido,
            "passos": len(traco["passos"]), "tokens_entrada": traco["tokens_entrada"], "parou_por": traco["parou_por"]}


def wilson(k, n, z=1.96):
    # Intervalo de 95% para uma proporção; funciona bem com n pequeno e com k = 0
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centro = (p + z * z / (2 * n)) / (1 + z * z / n)
    meia = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centro - meia), min(1.0, centro + meia)


def rodar_lote(especificacoes, nome):
    # Roda as conversas em paralelo. Uma falha de API vira registro com erro, e não derruba o lote
    def uma(item):
        i, esp = item
        try:
            return conversar(semente=esp.pop("semente", SEMENTE * 1000 + i), **esp)
        except Exception as e:
            return {**esp, "erro_api": f"{type(e).__name__}: {e}"}
    with ThreadPoolExecutor(PARALELO) as pool:
        regs = list(pool.map(uma, enumerate([dict(e) for e in especificacoes])))
    falhas = [r for r in regs if "erro_api" in r]
    print(f"{nome}: {len(regs)} conversas" + (f" | {len(falhas)} falharam na API: {falhas[0]['erro_api'][:120]}" if falhas else ""))
    return regs


RESULTADOS = {}
if REUSAR and os.path.exists(ARQUIVO):
    salvo = json.load(open(ARQUIVO, encoding="utf-8"))
    if (salvo.get("backend"), salvo.get("modelo"), salvo.get("prompt")) == (BACKEND, MODELO, PROMPT):
        RESULTADOS = salvo["lotes"]
        print("Resultados carregados de", ARQUIVO, "->", {k: len(v) for k, v in RESULTADOS.items()})


def lote(nome, especificacoes):
    if nome not in RESULTADOS:
        RESULTADOS[nome] = rodar_lote(especificacoes, nome)
    return [r for r in RESULTADOS[nome] if "erro_api" not in r]


print(f"Este notebook fará cerca de {len(TAREFAS) * N_RODADAS * 2 + 8} conversas (de 4 a 9 chamadas ao modelo cada uma).")

# %% [markdown]
# ## 6. Experimento 0: mesma resposta, dois caminhos
#
# A tarefa T1, várias vezes, na base de hoje. O notebook procura duas conversas com **a mesma resposta certa** e caminhos diferentes, e desenha as duas.
#
# É o slide de abertura da live: duas respostas idênticas. Qual das duas você colocaria em produção?

# %%
def mostrar_traco(traco):
    a = avaliar(traco)
    print(f"Tarefa {traco['tarefa']} | base: {traco['base']} | resposta certa: {a['certa']} | caminho certo: {a['caminho_certo']}")
    for p in traco["passos"]:
        args = json.dumps(p["args"], ensure_ascii=False)
        print(f"  {p['passo']:>2}. {p['tool']}({args[:90]}{'...' if len(args) > 90 else ''})" + ("  [ERRO]" if p["erro"] else ""))
    print("  Resposta:", (traco["resposta"] or "")[:200])
    if not a["caminho_certo"]:
        print(f"  -> sem origem: {a['sem_origem']} | faltou: {a['faltou']} | repetidas: {a['repetidas']}")
    print()


candidatos = lote("exp0", [dict(tarefa_id="T1", base="hoje", semente=SEMENTE * 7 + i) for i in range(8)])
certos = [t for t in candidatos if resposta_certa(t)]
limpo = next((t for t in certos if ler_traco(t)["caminho_certo"]), None)
torto = next((t for t in certos if not ler_traco(t)["caminho_certo"]), None)
for t in (limpo, torto):
    if t:
        mostrar_traco(t)
if not torto:
    print("Nas 8 conversas, toda resposta certa veio pelo caminho certo. O Experimento 1 mede isso com mais rodadas.")

# %% [markdown]
# ### Gráfico 1: o traço desenhado
#
# Uma linha por tool, um ponto por passo. Verde: o passo que o trajeto esperado pede. Vermelho: o que o leitor de traço apontou. As duas conversas terminam com o mesmo texto.

# %%
def desenhar_traco(ax, traco, titulo):
    a, trajeto = ler_traco(traco), TAREFAS[traco["tarefa"]]["trajeto"]
    linhas = ["buscar_faturamento", "buscar_notas", "calcular", "entregar_resposta"]
    vistos = set()
    for p in traco["passos"]:
        y = linhas.index(p["tool"]) if p["tool"] in linhas else -1
        chave = (p["tool"], json.dumps(p["args"], sort_keys=True))
        problema = chave in vistos
        if p["tool"] == "buscar_notas":
            problema = problema or (int(p["args"].get("ano", 0)), p["args"].get("unidade", "Todas")) not in trajeto["notas"]
        if p["tool"] == "entregar_resposta":
            problema = not a["origem"]
        vistos.add(chave)
        ax.scatter(p["passo"], y, s=260, color=VERMELHO if problema else VERDE, zorder=3, edgecolor="white")
        rotulo = ("resposta" if p["tool"] == "entregar_resposta" else "conta" if p["tool"] == "calcular"
                  else ",".join(str(v) for v in p["args"].values())[:16])
        ax.annotate(rotulo, (p["passo"], y), xytext=(0, 12), textcoords="offset points", ha="center", fontsize=7.5)
    for (ano, u) in sorted(trajeto["notas"]):
        lidas = {(int(p["args"].get("ano", 0)), p["args"].get("unidade", "Todas")) for p in traco["passos"] if p["tool"] == "buscar_notas"}
        if (ano, u) not in lidas:
            ax.text(0.98, 0.04 + 0.09 * sorted(trajeto["notas"]).index((ano, u)), f"não leu: notas {u} {ano}",
                    transform=ax.transAxes, ha="right", color=VERMELHO, fontsize=9)
    pontos = [(p["passo"], linhas.index(p["tool"])) for p in traco["passos"] if p["tool"] in linhas]
    ax.plot([x for x, _ in pontos], [y for _, y in pontos], color=CINZA, alpha=0.4, zorder=1)
    ax.set_yticks(range(len(linhas))); ax.set_yticklabels(linhas)
    ax.set_ylim(-0.6, len(linhas) - 0.3); ax.set_xlabel("Passo")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_title(titulo, fontweight="bold", fontsize=11)


if limpo and torto:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    desenhar_traco(ax1, limpo, "Conversa A: caminho certo")
    desenhar_traco(ax2, torto, "Conversa B: mesma resposta, outro caminho")
    fig.suptitle(f"As duas entregaram: \"{limpo['resposta'][:75]}...\"", fontsize=10, y=1.02)
    plt.tight_layout(); _salvar(); plt.show()
    print("Mesmo texto final?", limpo["resposta"] == torto["resposta"])

# %% [markdown]
# ## 7. Experimento 1: o que a nota final esconde
#
# As quatro tarefas, `N_RODADAS` vezes cada, na base de hoje. Para cada conversa, os dois avaliadores. A pergunta do chute da live sai daqui: **das respostas certas, quantas vieram pelo caminho certo?**

# %%
exp1 = lote("exp1_hoje", [dict(tarefa_id=t, base="hoje") for t in TAREFAS for _ in range(N_RODADAS)])
av1 = pd.DataFrame([avaliar(t) for t in exp1])

resumo = av1.groupby("tarefa").agg(conversas=("certa", "size"), resposta_certa=("certa", "sum"),
                                   caminho_certo=("caminho_certo", "sum"))
resumo["certa por caminho errado"] = av1[av1.certa & ~av1.caminho_certo].groupby("tarefa").size()
resumo = resumo.fillna(0).astype(int)
print(resumo, "\n")

n, k_certa = len(av1), int(av1.certa.sum())
k_latente = int((av1.certa & ~av1.caminho_certo).sum())
print(f"Painel de acurácia: {k_certa} de {n} respostas certas ({100 * k_certa / n:.0f} em cada 100).")
print(f"Dessas {k_certa}, {k_latente} vieram por caminho errado: {100 * k_latente / max(1, k_certa):.0f} em cada 100 acertos.")
lo, hi = wilson(k_latente, k_certa)
print(f"Intervalo de 95% para a fração de acertos por caminho errado: {100 * lo:.0f} a {100 * hi:.0f} em cada 100.")

# %% [markdown]
# ### O erro plantado: um leitor de traço que só olha o nome da tool
#
# A primeira versão da checagem de leitura que muita gente escreve: "chamou `buscar_notas`? então leu". Ela aprova a conversa que chamou a tool **sem a unidade**, e essa é justamente a que vai quebrar no mês seguinte. Traço sem argumentos não serve para auditar.

# %%
def leitura_v1(traco):
    # VERSÃO COM O ERRO: só confere se a tool foi chamada, e não com quais argumentos
    precisa = bool(TAREFAS[traco["tarefa"]]["trajeto"]["notas"])
    return (not precisa) or any(p["tool"] == "buscar_notas" for p in traco["passos"])


v1_aprova = [t for t in exp1 if leitura_v1(t) and not ler_traco(t)["leitura"]]
print(f"Conversas que a v1 aprova e a v2 reprova: {len(v1_aprova)} de {len(exp1)}")
if v1_aprova:
    print("Exemplo, os passos de buscar_notas:", [p["args"] for p in v1_aprova[0]["passos"] if p["tool"] == "buscar_notas"])

# %% [markdown]
# ### Gráfico 2: o quadro que a nota final esconde
#
# Resposta certa ou errada × caminho certo ou errado. O painel de acurácia soma as duas caixas de cima e chama de sucesso. A caixa laranja é o **bug que ainda não apareceu**.

# %%
quadro = np.array([[int((av1.certa & av1.caminho_certo).sum()), int((av1.certa & ~av1.caminho_certo).sum())],
                   [int((~av1.certa & av1.caminho_certo).sum()), int((~av1.certa & ~av1.caminho_certo).sum())]])
cores = np.array([[VERDE, LARANJA], [CINZA, VERMELHO]])
legendas = np.array([["certa pelo caminho certo", "certa por caminho errado\n(bug que ainda não apareceu)"],
                     ["errada pelo caminho certo\n(problema de dado ou de modelo)", "errada por caminho errado"]])
fig, ax = plt.subplots(figsize=(8.6, 5))
for i in range(2):
    for j in range(2):
        ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, color=cores[i, j], alpha=0.85 if quadro[i, j] else 0.2))
        ax.text(j + 0.5, 1.58 - i, f"{quadro[i, j]}", ha="center", va="center", fontsize=30, fontweight="bold", color="white")
        ax.text(j + 0.5, 1.25 - i, legendas[i, j], ha="center", va="center", fontsize=9.5, color="white")
ax.set_xlim(0, 2.45); ax.set_ylim(0, 2); ax.grid(False)
ax.set_xticks([0.5, 1.5]); ax.set_xticklabels(["caminho certo", "caminho errado"], fontsize=11)
for lado in ("right", "top", "bottom", "left"):
    ax.spines[lado].set_visible(False)
ax.set_yticks([0.5, 1.5]); ax.set_yticklabels(["resposta errada", "resposta certa"], fontsize=11)
ax.xaxis.tick_top()
ax.plot([2.06, 2.06], [1.03, 1.97], color="black", linewidth=3)
ax.text(2.25, 1.5, f"o painel\nde acurácia\nvê {quadro[0].sum()}\nacertos", ha="center", va="center", fontsize=10)
ax.set_title(f"O que a nota final esconde ({n} conversas, base de hoje)", fontweight="bold", pad=28)
plt.tight_layout(); _salvar(); plt.show()

# %% [markdown]
# ### Gráfico 3: o que o traço mostrou
#
# Em quantas conversas cada pergunta do leitor de traço achou problema, e se a resposta final estava certa mesmo assim.

# %%
fig, ax = plt.subplots(figsize=(10, 4))
perguntas = [("origem", "De onde veio\ncada número?"), ("leitura", "O que ele deixou\nde ler?"), ("repeticao", "O que ele fez\nduas vezes?")]
for i, (campo, rotulo) in enumerate(perguntas):
    falhou = av1[~av1[campo]]
    k_c, k_e = int(falhou.certa.sum()), int((~falhou.certa).sum())
    ax.barh(i, k_c, color=LARANJA, label="resposta certa mesmo assim" if i == 0 else None)
    ax.barh(i, k_e, left=k_c, color=VERMELHO, label="resposta errada" if i == 0 else None)
    ax.text(k_c + k_e + 0.2, i, f"{k_c + k_e} de {n}", va="center", fontsize=10)
ax.set_yticks(range(len(perguntas))); ax.set_yticklabels([r for _, r in perguntas]); ax.invert_yaxis()
ax.set_xlabel("Conversas em que a pergunta achou problema"); ax.grid(axis="y", visible=False)
ax.set_title("As três perguntas para ler um traço", fontweight="bold")
ax.set_xlim(0, max(1, int((~av1[["origem", "leitura", "repeticao"]]).sum().max())) * 1.35)
ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
plt.tight_layout(); _salvar(); plt.show()

# %% [markdown]
# ## 8. Experimento 2: o mês seguinte
#
# A controladoria reapresentou dois exercícios. Nenhuma linha de código do agente mudou, nenhum prompt mudou, a tabela de faturamento é a mesma.
#
# **Antes de rodar, a previsão.** O traço de hoje já diz quem vai quebrar: nas tarefas que comparam exercícios (T1 e T4), quem não leu as notas da unidade não tem como ver a reapresentação. A previsão é feita só com o Experimento 1.

# %%
comparam = av1[av1.tarefa.isin(["T1", "T4"])]
previsao = 100 * (comparam.leitura & comparam.certa).mean()
print(f"Previsão para T1 e T4 no mês seguinte, feita com o traço de hoje: {previsao:.0f} em cada 100 certas")
print(f"O que o painel de hoje diz para as mesmas tarefas: {100 * comparam.certa.mean():.0f} em cada 100 certas")

exp2 = lote("exp2_mes_seguinte", [dict(tarefa_id=t, base="mes_seguinte") for t in TAREFAS for _ in range(N_RODADAS)])
av2 = pd.DataFrame([avaliar(t) for t in exp2])
comparam2 = av2[av2.tarefa.isin(["T1", "T4"])]
print(f"Medido no mês seguinte (T1 e T4): {100 * comparam2.certa.mean():.0f} em cada 100 certas")
print(f"Painel geral: {100 * av1.certa.mean():.0f} em cada 100 hoje -> {100 * av2.certa.mean():.0f} em cada 100 no mês seguinte")
print("No mês seguinte, entre quem leu as notas:", f"{100 * comparam2[comparam2.leitura].certa.mean():.0f}",
      "| entre quem não leu:", f"{100 * comparam2[~comparam2.leitura].certa.mean():.0f}" if (~comparam2.leitura).any() else "-")

# %% [markdown]
# ### Gráfico 4: o traço de ontem previu o erro de hoje
#
# Por tarefa: a acurácia de hoje, a de mês seguinte e a previsão feita com o traço de hoje. T2 e T3 não comparam exercícios e não mudam; T1 e T4 caem exatamente onde o traço apontava.

# %%
fig, ax = plt.subplots(figsize=(10.5, 4.6))
largura = 0.36
for i, t in enumerate(TAREFAS):
    h, s = av1[av1.tarefa == t], av2[av2.tarefa == t]
    for j, (dados, cor, rot) in enumerate(((h, AZUL, "hoje"), (s, VERMELHO, "mês seguinte"))):
        k, n_ = int(dados.certa.sum()), len(dados)
        lo, hi = wilson(k, n_)
        x = i + (j - 0.5) * largura
        ax.bar(x, 100 * k / n_, largura * 0.92, color=cor, label=rot if i == 0 else None, alpha=0.9)
        ax.errorbar(x, 100 * k / n_, yerr=[[100 * (k / n_ - lo)], [100 * (hi - k / n_)]], color="black", capsize=3, linewidth=1)
    if t in ("T1", "T4"):
        p = 100 * (h.leitura & h.certa).mean()
        ax.plot([i - largura, i + largura], [p, p], color="black", linestyle="--", linewidth=2,
                label="previsão feita com o traço de hoje" if t == "T1" else None)
ax.set_xticks(range(len(TAREFAS)))
ax.set_xticklabels(["T1\ncompara exercícios", "T2\nmesmo ano", "T3\nmesmo ano", "T4\ncompara exercícios"])
ax.set_ylabel("Respostas certas, em cada 100"); ax.set_ylim(0, 112); ax.grid(axis="x", visible=False)
ax.legend(fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.32))
ax.set_title("A sorte era da base, e não do agente", fontweight="bold")
plt.tight_layout(); _salvar(); plt.show()

# %% [markdown]
# ## 9. Experimento 3: o que o caminho errado custa
#
# Mesmo quando a resposta não quebra, o caminho tem preço. Uma busca repetida é um passo a mais, e cada passo relê a conversa inteira: é a conta quadrática da Live 4 aparecendo no traço.

# %%
fig, ax = plt.subplots(figsize=(9, 4))
so_comparam = av1[av1.tarefa.isin(["T1", "T4"])]          # mesmas tarefas nos três grupos
grupos = [("caminho certo", so_comparam[so_comparam.caminho_certo]),
          ("com busca repetida", so_comparam[~so_comparam.repeticao]),
          ("pulou ou errou a nota", so_comparam[~so_comparam.leitura])]
medias = [g.tokens_entrada.mean() if len(g) else 0 for _, g in grupos]
barras = ax.bar([g for g, _ in grupos], medias, color=[VERDE, LARANJA, CINZA], width=0.55)
for b, v, (_, g) in zip(barras, medias, grupos):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}\n({len(g)} conversas)".replace(",", "."), ha="center", va="bottom", fontsize=9)
ax.set_ylabel("Tokens de entrada por conversa (média)"); ax.grid(axis="x", visible=False)
ax.set_ylim(0, max(medias) * 1.25)
ax.set_title("O traço também é a nota fiscal (T1 e T4)", fontweight="bold")
plt.tight_layout(); _salvar(); plt.show()
print("Atenção: tarefas diferentes têm tamanhos diferentes; compare dentro da mesma tarefa antes de concluir.")
tok = av1.groupby(["tarefa", "repeticao"]).tokens_entrada.mean().round(0).unstack()
tok.columns = ["com busca repetida" if not c else "sem repetição" for c in tok.columns]
print(tok)

# %% [markdown]
# ## 10. Produção
#
# ### Quantos traços ler
#
# Ninguém lê todos. Se um caminho errado acontece em uma fração `p` das conversas, a chance de uma amostra aleatória de `n` traços trazer **pelo menos um** é `1 − (1 − p)^n`. Para essa chance chegar a 95 em cada 100, `n ≈ 3/p` (a mesma regra do 3 da live de guardrails).

# %%
fig, ax = plt.subplots(figsize=(9, 4.2))
ns = np.arange(1, 251)
for (p, cor), dy in zip(((0.10, VERMELHO), (0.05, LARANJA), (0.02, AZUL)), (-14, -28, -14)):
    ax.plot(ns, 100 * (1 - (1 - p) ** ns), color=cor, linewidth=2.2, label=f"caminho errado em {int(p * 100)} de cada 100")
    n95 = int(np.ceil(np.log(0.05) / np.log(1 - p)))
    ax.scatter([n95], [95], color=cor, zorder=4)
    ax.annotate(f"{n95} traços", (n95, 95), xytext=(5, dy), textcoords="offset points", color=cor, fontsize=9)
ax.axhline(95, color="black", linewidth=0.8, linestyle=":")
ax.set_xlabel("Traços lidos (amostra aleatória)"); ax.set_ylabel("Chance de ver pelo menos um, em cada 100")
ax.set_title("Para achar o caminho raro, leia uns 3/p traços", fontweight="bold"); ax.legend(fontsize=9, loc="lower right")
plt.tight_layout(); _salvar(); plt.show()
for p in (0.10, 0.05, 0.02):
    print(f"p = {int(p * 100)} em 100: {int(np.ceil(np.log(0.05) / np.log(1 - p)))} traços (regra do 3: {3 / p:.0f})")

# %% [markdown]
# ### Exportar no padrão OpenTelemetry
#
# O traço deste notebook é um dicionário. Em produção, o mesmo conteúdo vira *spans* com os atributos das convenções semânticas de GenAI do OpenTelemetry (`gen_ai.*`), que Langfuse, Phoenix, Logfire, Datadog e outros leem. As convenções ainda estão com status de desenvolvimento: confira a versão antes de fixar nomes.
#
# Aqui o export é um arquivo JSONL, sem dependência nenhuma. A seção 11 mostra onde trocar por um exportador OTLP de verdade.

# %%
def traco_para_spans(traco):
    raiz = {"name": "invoke_agent analista_financeiro", "trace_id": traco["id"], "span_id": traco["id"][:16],
            "attributes": {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": "analista_financeiro",
                           "gen_ai.request.model": MODELO if BACKEND == "anthropic" else "duble",
                           "gen_ai.usage.input_tokens": traco["tokens_entrada"],
                           "gen_ai.usage.output_tokens": traco["tokens_saida"],
                           "app.tarefa": traco["tarefa"], "app.base": traco["base"]}}
    spans = [raiz]
    for p in traco["passos"]:
        spans.append({"name": f"execute_tool {p['tool']}", "trace_id": traco["id"], "parent_span_id": raiz["span_id"],
                      "span_id": uuid.uuid4().hex[:16],
                      "attributes": {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": p["tool"],
                                     "gen_ai.tool.call.arguments": json.dumps(p["args"], ensure_ascii=False),
                                     "gen_ai.tool.call.result": json.dumps(p["resultado"], ensure_ascii=False)[:500],
                                     "app.passo": p["passo"], "error.type": "tool_error" if p["erro"] else None}})
    return spans


with open("tracos_otel.jsonl", "w", encoding="utf-8") as f:
    for t in exp1 + exp2:
        for s in traco_para_spans(t):
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
print(json.dumps(traco_para_spans(exp1[0])[2], ensure_ascii=False, indent=2))
print("Spans gravados em tracos_otel.jsonl")

# %% [markdown]
# ### O leitor de traço vira teste
#
# `ler_traco` é uma função comum. A mesma função que avaliou 160 conversas aqui entra no CI: a cada mudança de prompt, de modelo ou de tool, roda o conjunto de tarefas e barra a mudança se o caminho piorar, mesmo que a acurácia não mude.

# %%
def teste_de_regressao(tracos, minimo_caminho_certo=0.9):
    # Falha se a fração de caminhos certos cair abaixo do mínimo combinado
    taxa = np.mean([ler_traco(t)["caminho_certo"] for t in tracos])
    acuracia = np.mean([resposta_certa(t) for t in tracos])
    print(f"acurácia: {100 * acuracia:.0f} em cada 100 | caminho certo: {100 * taxa:.0f} em cada 100 | mínimo: {100 * minimo_caminho_certo:.0f}")
    return taxa >= minimo_caminho_certo


print("Passa no teste de regressão?", teste_de_regressao(exp1))

# %% [markdown]
# ## 11. A tabela de traços, como ler e o que este teste não cobre

# %%
tabela = pd.concat([av1.assign(experimento="1 hoje"), av2.assign(experimento="2 mês seguinte")])
tabela["faltou"] = tabela["faltou"].astype(str)
tabela["sem_origem"] = tabela["sem_origem"].astype(str)
tabela.to_csv("avaliacao_tracos.csv", index=False)
json.dump({"backend": BACKEND, "modelo": MODELO, "prompt": PROMPT, "lotes": RESULTADOS},
          open(ARQUIVO, "w", encoding="utf-8"), ensure_ascii=False)
print(f"{len(tabela)} conversas | salvo em avaliacao_tracos.csv, {ARQUIVO} e tracos_otel.jsonl")
print("Como as conversas terminaram:", tabela.parou_por.value_counts().to_dict())
tabela[tabela.certa & ~tabela.caminho_certo][["experimento", "tarefa", "origem", "leitura", "repeticao", "faltou", "sem_origem"]].head(10)

# %% [markdown]
# **Como ler**
#
# - **Resposta certa** mede o resultado de hoje. **Caminho certo** mede o processo, e o processo é o que continua valendo quando a base muda.
# - A previsão do Experimento 2 só funciona porque cada checagem do leitor de traço corresponde a uma mudança que quebra o agente. A checagem `leitura` previu a reapresentação; a checagem `origem` (conta de cabeça) não prevê esta mudança, prevê outra (números maiores, contas mais longas). Cada checagem é uma aposta sobre o que vai mudar.
# - Com 20 conversas por tarefa, a incerteza é grande. Use o intervalo, e não só a barra.
# - O resultado vale para **este modelo, este prompt e estas tarefas**.
#
# **O que não cobre**
#
# - **O raciocínio escrito pelo modelo.** O traço aqui é o que o agente **fez** (tools, argumentos, resultados), e não o que ele **diz** que pensou. Texto de raciocínio não é registro fiel do processo (referência 4).
# - **Caminhos certos que o leitor não conhece.** Um agente pode chegar certo por um caminho válido que não está no trajeto esperado (por exemplo, usar `listar_base` antes). Por isso o leitor checa o que é obrigatório e o que é proibido, e não a sequência exata.
# - **Erros do avaliador.** Ele procura sinais específicos. Leia uma amostra de traços à mão antes de confiar nos totais.
# - **Dublê.** Com `BACKEND = "duble"`, os vícios são sorteados com probabilidades arbitrárias. O dublê não lê o prompt: `PROMPT` não muda nada nele.
#
# **Para a live**
#
# 1. No ensaio: `BACKEND = "anthropic"`, rode tudo e leia os traços do Experimento 0 antes de olhar os totais.
# 2. Se o modelo seguir as regras em todas as conversas, rode de novo com `PROMPT = "enxuto"`: as regras saem do prompt e continuam no leitor de traço (plano B da live).
# 3. Na live: `REUSAR = True` carrega o ensaio; rode ao vivo só o Experimento 0.
#
# **Exportador OTLP de verdade (fora deste notebook):** instale `opentelemetry-sdk` e o exportador OTLP, crie um span `invoke_agent` por conversa e um `execute_tool` por passo com os mesmos atributos de `traco_para_spans`, e aponte o exportador para o coletor ou para a ferramenta que você usa.

# %% [markdown]
# ## 12. Referências
#
# Fontes abertas e conferidas em 22/11/2026.
#
# 1. **Clever Hans.** Pfungst, O. *Clever Hans (The Horse of Mr. Von Osten): A Contribution to Experimental Animal and Human Psychology.* 1907; tradução inglesa de C. L. Rahn, 1911. Domínio público: https://www.gutenberg.org/ebooks/33936
#    O cavalo acertava as contas lendo sinais involuntários de quem perguntava; quando quem perguntava não sabia a resposta, ele errava.
# 2. **Clever Hans em aprendizado de máquina.** Lapuschkin, S., Wäldchen, S., Binder, A., Montavon, G., Samek, W., Müller, K.-R. *Unmasking Clever Hans predictors and assessing what machines really learn.* Nature Communications 10, 1096 (2019). https://doi.org/10.1038/s41467-019-08987-4
#    Métricas de desempenho padrão podem não distinguir estratégias de resolução muito diferentes.
# 3. **Certo pelos motivos errados.** McCoy, R. T., Pavlick, E., Linzen, T. *Right for the Wrong Reasons: Diagnosing Syntactic Heuristics in Natural Language Inference.* ACL 2019. https://aclanthology.org/P19-1334/
#    Modelos com boa nota no conjunto de teste, apoiados em heurísticas que quebram fora dele.
# 4. **Raciocínio escrito não é o processo.** Chen, Y. et al. (Anthropic). *Reasoning Models Don't Always Say What They Think.* arXiv:2505.05410, 2025. https://arxiv.org/abs/2505.05410
# 5. **Convenções semânticas de GenAI do OpenTelemetry** (spans `invoke_agent` e `execute_tool`, atributos `gen_ai.*`; status: desenvolvimento). https://opentelemetry.io/docs/specs/semconv/gen-ai/
# 6. **Uso de tools na API da Anthropic.** Formato das mensagens e dos blocos `tool_use` e `tool_result` usados na seção 4. https://platform.claude.com/docs/en/agents-and-tools/tool-use/build-a-tool-using-agent
#
# **Sobre os números.** Com `BACKEND = "duble"`, todas as taxas vêm de parâmetros arbitrários e não medem modelo nenhum. Os valores da base são fictícios. O intervalo de 95% é o de Wilson.
