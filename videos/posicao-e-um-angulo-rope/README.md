# Posição é um ângulo: onde o LLM guarda a ordem das palavras (RoPE)

**AI Roots · vídeo** · [LINK: vídeo — confirmar]

## Do que trata o vídeo

Quem aprendeu transformer pelo diagrama de 2017 aprendeu que a posição de cada token é um vetor somado ao embedding na entrada do modelo. Na maior parte dos LLMs abertos desde o LLaMA não é mais assim: a posição entra dentro de cada camada de atenção, como uma rotação da query e da key (RoPE, *Rotary Position Embedding*). O vídeo explica essa rotação com a imagem de ponteiros de relógio, prova a propriedade central em código e mostra três falhas de produção que não geram erro nenhum quando acontecem. É para quem treina, converte ou serve modelos abertos.

**Ideia central:** nos LLMs abertos de hoje, a posição não é somada ao token: ela é um giro aplicado à query e à key. Por isso a atenção enxerga a distância entre duas palavras e nunca o endereço delas.

## Conclusões

1. **O score só depende da distância.** Girar a query pela posição m e a key pela posição n dá o mesmo produto escalar que girar só a key por n − m: ⟨R_m·q, R_n·k⟩ = ⟨q, R_(n−m)·k⟩. No exemplo de cabeça do vídeo (vetor (1, 5), 20° por posição), a query em 5 e a key em 2 dão score 13; deslocando as duas em 3 posições, o score continua 13; aproximando a key para a posição 3, sobe para 19,92.
2. **Um prefixo de 100 tokens não muda a regra de posição.** Com os mesmos vetores q e k, deslocar todas as posições em 100 muda o score em até 1,70 quando a posição é somada ao embedding (senoidal, estilo 2017) e em 4 × 10⁻¹⁵ com RoPE, que é zero de ponto flutuante. Num modelo de verdade, o prefixo ainda muda os próprios q e k, porque as camadas anteriores o enxergam; o que o RoPE garante é que a regra de posição, sozinha, não mexe no score.
3. **A tabela de posições aprendida tinha teto e custo.** No GPT-2 há 1.024 posições aprendidas, e a posição 1.025 não existe. No GPT-2 Medium, esses pesos são 3 em cada 1.000 parâmetros do modelo; esticados para 100 mil posições, passariam de 1 em cada 5. O RoPE não tem parâmetro de posição: a tabela de cos e sin é calculada, não treinada.
4. **Converter um checkpoint sem reordenar os pesos roda sem erro e erra.** Há duas convenções para formar os pares que giram juntos: features vizinhas (paper original, código original do LLaMA) ou a feature i com a i + d/2 (Hugging Face). Na simulação deste repositório, usar pesos de uma convenção no código da outra sem permutar Wq e Wk erra o score em até 21, sem nenhuma exceção; com a permutação, o erro cai para 10⁻¹⁴.
5. **Partial RoPE quase não economiza memória.** Girar só metade das dimensões de cada cabeça (como faz o MiniMax-M3, com 64 de 128) economiza 128 MiB de tabela cos/sin a 2²⁰ tokens em BF16. Com o formato de atenção do Llama 3 8B (32 camadas, 8 cabeças KV, head_dim 128), esticado hipoteticamente ao mesmo contexto, o KV cache de uma sequência ocupa 128 GiB: a economia é 1 parte em 1.024.

### Regra de decisão

| Se você… | Faça… | Porque… |
|---|---|---|
| converteu um checkpoint entre implementações | o teste de equivalência do `rope_producao.py` (mesma entrada, scores iguais antes e depois) | convenção de pares trocada não gera exceção, só atenção errada |
| atualizou a biblioteca de inferência ou editou o `config.json` | `diff_rope` entre o config que o runtime carregou e o do checkpoint | `rope_theta` e `rope_scaling` diferentes carregam sem erro, com outro escalonamento de posição |
| pensa em partial RoPE para economizar memória | a conta da tabela contra o KV cache do seu modelo | a tabela é ordem de MiB, o KV cache é ordem de GiB |
| quer usar contexto maior que o de treino | um método de extensão de contexto, avaliado no comprimento-alvo | a fórmula aceita qualquer posição; o modelo não passa a entendê-la por isso |

**Quando isto não se aplica:** modelos que não usam RoPE (o GPT-2 soma posições aprendidas; o Inkling, da Thinking Machines, usa um bias relativo aprendido) e camadas sem codificação explícita de posição em arquiteturas híbridas.

## Como reproduzir

Os dois scripts reproduzem os números e os gráficos dos Atos 4, 6 e 7 do vídeo, em NumPy puro, sem PyTorch e sem baixar modelo nenhum.

- **`rope_do_zero.py`** implementa o RoPE em 8 linhas de núcleo. Refaz a conta de cabeça, roda o teste do prefixo contra a posição somada, confere que as duas convenções de pares dão o mesmo resultado e desenha o gráfico de três painéis.
- **`rope_producao.py`** simula a conversão de checkpoint com e sem permutação, compara duas configurações de RoPE e faz a conta de memória do partial RoPE.

**Requisitos:** Python 3.13 (testado em 3.13.18). Versões em `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python rope_do_zero.py
python rope_producao.py
```

**Tempo:** cerca de 2 s e 1 s (medido no teste em ambiente limpo) · **Semente:** 42 em `rope_do_zero.py`, 7 em `rope_producao.py`

**Saída esperada — `rope_do_zero.py`:**

```
PARTE 1 — conta de cabeça
  query m=5, key n=2           -> score = 13.00   (26·cos60°)
  as duas deslocadas em +3     -> score = 13.00   (mesma distância)
  key aproxima para n=3        -> score = 19.92   (26·cos40°)

PARTE 2 — teste do prefixo (+100 posições, mesmos vetores de token)
  posição somada: maior mudança no score = 1.701
  RoPE:           maior mudança no score = 4.1e-15

PARTE 3 — convenções
  |split-half − interleaved (pares reordenados)| máx = 8.9e-16

PARTE 4 — diagonais do heatmap (variação máxima ao longo de n − m fixo)
  posição somada: 31.389
  RoPE:           2.5e-14

Gráfico salvo: rope_posicao_e_angulo.png
```

**Saída esperada — `rope_producao.py`:**

```
1. CONVERSÃO DE CHECKPOINT (interleaved -> split-half)
  sem permutar Wq/Wk: erro máx no score = 20.958
                      pesos de atenção iguais ao original? False  <- roda, não dá erro, está errado
  com permutação:     erro máx no score = 1.1e-14

2. DIFF DE CONFIG DE ROPE
  rope_scaling: checkpoint={'rope_type': 'llama3', 'factor': 8.0, 'low_freq_factor': 1.0, 'high_freq_factor': 4.0, 'original_max_position_embeddings': 8192} | runtime={'type': 'dynamic', 'factor': 8.0}

3. PARTIAL ROPE: QUANTO PESA A TABELA (BF16, 2^20 tokens, 1 sequência)
  tabela cos/sin, RoPE completo :      256 MiB
  tabela cos/sin, partial 50%   :      128 MiB
  economia                      :      128 MiB
  KV cache (32 cam., 8 KV heads):      128 GiB
  a economia é ~1 parte em 1,024 do KV cache

Gráfico salvo: rope_memoria_partial.png
```

A Parte 1 e a conta de memória não dependem de sorteio. Os demais números usam vetores aleatórios: outras versões de NumPy podem mudar as casas decimais, porque o gerador não garante a mesma sequência entre versões. A conclusão se mantém nos dois casos: com RoPE, as diferenças ficam na ordem de 10⁻¹⁴; com posição somada ou sem permutação, ficam na ordem das unidades.

**Para testar com o seu modelo:**
- **Conta de memória:** troque `ctx`, `n_layers`, `n_kv_heads`, `head_dim` e `BYTES` em `rope_producao.py` pelos valores do `config.json` do seu modelo e pelo dtype do KV cache que você usa.
- **Diff de config:** substitua os dicionários `checkpoint` e `carregado`. Para o checkpoint, use o `config.json` baixado (`json.load`). Para o carregado, use o config que o runtime efetivamente usou (no transformers, `model.config.to_dict()`).
- **Velocidade dos ponteiros:** em `rope_do_zero.py`, troque `base=10_000` por `base=500_000` (o valor do Llama 3) para ver o ponteiro mais lento ficar ainda mais lento.

### Arquivos

| Arquivo | O que é |
|---|---|
| `rope_do_zero.py` | RoPE em NumPy, teste do prefixo, equivalência das convenções e o gráfico do Ato 6 |
| `rope_producao.py` | Conversão com e sem permutação, `diff_rope` e a conta do partial RoPE (Ato 7) |
| `rope_posicao_e_angulo.png` | Heatmap do score com posição somada × com RoPE (diagonais constantes) e os quatro "ponteiros" de uma cabeça d = 8 |
| `rope_memoria_partial.png` | Tabela cos/sin completa e parcial contra o KV cache, em escala log |
| `requirements.txt` | Versões exatas usadas no teste |

### Limitações da reprodução

- **Nenhum modelo treinado é usado.** Os vetores de token e as matrizes Wq e Wk são aleatórios. Os testes isolam a regra de posição; não medem o efeito do RoPE na qualidade de um modelo.
- **O teste do prefixo mantém q e k fixos.** Num modelo real, o prefixo muda os próprios q e k nas camadas seguintes à primeira.
- **A conversão de checkpoint é simulada.** Nenhum checkpoint real é carregado; a permutação é a mesma ideia do script de conversão do LLaMA para o Hugging Face, aplicada a matrizes sintéticas.
- **O diff de config usa dicionários de exemplo.** O caso do `rope_scaling` reproduz um padrão documentado em discussões públicas sobre o Llama 3.1; não reproduz nenhum incidente específico.
- **A conta do KV cache é ilustrativa.** Usa o formato de atenção do Llama 3 8B num contexto de 2²⁰ tokens que esse modelo não suporta, para uma sequência, sem quantização do cache e sem o overhead de paginação dos servidores de inferência.
- **O treino com partial RoPE não foi reproduzido.** Os resultados de convergência e de perplexidade vêm do paper de Khan et al. citado abaixo.

## Referências

**Artigo que motivou o vídeo**
- Raschka, S. *Understanding Positional Embeddings in Modern LLMs*. Ahead of AI, 15/11/2026. https://magazine.sebastianraschka.com/p/understanding-positional-embeddings

**Base do método**
- Vaswani, A. et al. *Attention Is All You Need*. NeurIPS 2017. https://arxiv.org/abs/1706.03762
- Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., Liu, Y. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. *Neurocomputing* 568, 127063, 2024. https://arxiv.org/abs/2104.09864

**Citados no vídeo**
- Khan, M. A., Gummadi, K. P., Gupta, M., Ravichander, A. *Fractional Rotation, Full Potential? Investigating Performance and Convergence of Partial RoPE*. arXiv 2603.11611, 2026 (preprint). https://arxiv.org/abs/2603.11611
- DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*, seção 2.1.3 (RoPE desacoplado). arXiv 2405.04434, 2024. https://arxiv.org/abs/2405.04434
- Haviv, A., Ram, O., Press, O., Izsak, P., Levy, O. *Transformer Language Models without Positional Encodings Still Learn Positional Information*. Findings of EMNLP 2022. https://arxiv.org/abs/2203.16634
- Raffel, C. et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer* (T5). *JMLR* 21, 2020. https://arxiv.org/abs/1910.10683

**Para ir além**
- Kazemnejad, A., Padhi, I., Natesan Ramamurthy, K., Das, P., Reddy, S. *The Impact of Positional Encoding on Length Generalization in Transformers*. NeurIPS 2023. https://arxiv.org/abs/2305.19466
- Permutação de Wq/Wk na conversão LLaMA → Hugging Face (fórum da HF). https://discuss.huggingface.co/t/is-llama-rotary-embedding-implementation-correct/44509
- Erro de `rope_scaling` do Llama 3.1 em versões do transformers anteriores à 4.43 (discussão no Hugging Face). https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/discussions/15
- Partial RoPE no MiniMax-M3 (`rotary_dim=64` de `head_dim=128`), documentação do NeMo AutoModel. https://docs.nvidia.com/nemo/automodel/nemo-automodel/nemo_automodel/components/models/minimax_m3_vl/layers.md
- Inkling: atenção com bias relativo aprendido no lugar do RoPE (blog do vLLM). https://vllm.ai/blog/inkling

---

**Próximo passo:** na newsletter do AI Roots sai a continuação, sobre como esses modelos esticam o "relógio" para 1 milhão de tokens: interpolação, YaRN e o que muda no `rope_theta`. [LINK: newsletter — confirmar]
