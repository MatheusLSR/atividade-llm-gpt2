# Atividade 1 — GPT-2 do zero em português (trilha da pós-graduação)

Pergunta central: **o que um MoE ganha sobre o modelo denso, na mesma escala e com o mesmo orçamento?**

Quatro treinos completos, todos com o tokenizador de referência de 16k, 1 época do treino
(1.675 passos × 64 × 256 = 27,4M tokens), semente 123 e o mesmo cronograma de learning rate:

| Treino | Config | O que muda em relação ao vanilla |
|---|---|---|
| 1 | `configs/vanilla.json` | nada (GPT-2 do livro, configuração base, pipeline otimizado) |
| 2 | `configs/moe_ativos.json` | FFN → MoE 8 especialistas, top-2, cada um com largura 512: **mesmos parâmetros ativos** por token |
| 3 | `configs/moe_totais.json` | FFN → MoE 8 especialistas, top-2, cada um com largura 128: **mesmos parâmetros totais** |
| 4 | `configs/rope.json` | embedding posicional aprendido → **RoPE** (modificação escolhida), com teste de extrapolação em 512 e 1024 |

Parâmetros (conferidos em `testes.py`):

| Treino | Total | Ativos por token |
|---|---|---|
| vanilla | 11.414.016 | 11.414.016 |
| moe_ativos | 17.733.120 | 11.423.232 (+0,08%: roteador e vieses extras) |
| moe_totais | 11.429.376 (+0,13%) | 9.847.296 |
| rope | 11.348.480 (sem a tabela de 256 × 256 posições) | 11.348.480 |

## Organização do código por semana

Cada arquivo começa com um bloco dizendo a que semana pertence, e os trechos internos
são marcados com `# SEMANA N`.

| Semana | Entrega do enunciado | Onde está |
|---|---|---|
| 1 | Vanilla com treino otimizado; checkpoint: curva do vanilla e BPB de validação | `dados.py`, `modelo.py` (GPT-2 do livro + SDPA), `treino.py` (Apêndice D, fp16+GradScaler, AdamW fused, torch.compile, checkpoint/retomada), `benchmark.py`, `evaluate.py` |
| 2 | MoE implementado e testado | `modelo.py` (`CamadaMoE`), `treino.py` (loss auxiliar e log dos especialistas), `testes.py` (`semana2_*`) |
| 3 | Treinos das duas variantes de MoE e da modificação escolhida | `configs/moe_*.json`, `configs/rope.json`, `modelo.py` (RoPE), `analise_moe.py`, `extrapolacao.py`, `graficos.py` |
| 4 | Artigo, apresentação, oral; hashes dos checkpoints | seção *Entrega final* abaixo |

## Instalação

```bash
pip install -r requirements.txt
```
O corpus descompactado fica em `corpus/` (com `train.txt`, `val.txt`, `val.parquet` e `tokenizer_16k/`).
No Colab, o notebook `executar_colab.ipynb` faz tudo isso e roda os comandos abaixo na ordem.

## Reproduzir cada experimento (um comando cada)

```bash
python testes.py                                           # testes de correção (CPU, segundos)

# Semana 1
python benchmark.py   --data-dir corpus --saida runs       # tokens/s e memória antes/depois (200 passos por etapa)
python treino.py      --config configs/vanilla.json    --data-dir corpus --saida runs   # treino 1

# Semana 3
python treino.py      --config configs/moe_ativos.json --data-dir corpus --saida runs   # treino 2
python treino.py      --config configs/moe_totais.json --data-dir corpus --saida runs   # treino 3
python treino.py      --config configs/rope.json       --data-dir corpus --saida runs   # treino 4
python analise_moe.py --checkpoint runs/moe_ativos/final.pt --data-dir corpus --saida runs
python analise_moe.py --checkpoint runs/moe_totais/final.pt --data-dir corpus --saida runs
python extrapolacao.py --checkpoints runs/vanilla/final.pt runs/rope/final.pt --data-dir corpus --saida runs
python graficos.py    --saida runs                         # figuras + tabela de resultados

# BPB de um arquivo de texto qualquer (validação agora, teste depois do prazo)
python evaluate.py --checkpoint runs/vanilla/final.pt --texto corpus/val.txt
```

**Se a sessão cair**, rode de novo o mesmo comando de `treino.py`: ele retoma de
`runs/<nome>/ultimo.pt` (salvo a cada 500 passos) com modelo, otimizador, scheduler,
GradScaler, geradores aleatórios e posição no data loader. A retomada reproduz
exatamente o treino contínuo (conferido: mesmas losses de treino e validação).

## Decisões de implementação

**Loop de treino (Apêndice D).** Warmup linear de 1e-5 até 1e-3 em 5% dos passos,
cosine decay até 1e-4, gradient clipping em norma 1,0 a partir do fim do warmup (como no
livro), AdamW (betas padrão do PyTorch, como no livro) com weight decay 0,1 só nos parâmetros com 2 ou mais
dimensões (matrizes das camadas lineares e embeddings); vieses e parâmetros do LayerNorm
ficam sem decay. Validação completa a cada 10% do treino e no passo 0.

**Otimizações (obrigatória 1).** `benchmark.py` liga uma de cada vez, para que cada ganho
apareça separado: fp16 + GradScaler → `scaled_dot_product_attention` → AdamW fused →
`torch.compile`. Duas observações para a análise:
- A T4 é Turing (sm75). O FlashAttention do PyTorch exige Ampere ou mais nova; na T4 o
  `scaled_dot_product_attention` usa o kernel *memory-efficient*, que também evita
  materializar a matriz T × T de pesos de atenção. É esse o ganho medido.
- Com o GradScaler, o clipping precisa de `scaler.unscale_` antes, senão a norma medida é a
  dos gradientes escalados.

**MoE (obrigatória 2).** Roteador linear sem viés, softmax em fp32, top-2, pesos dos dois
escolhidos renormalizados (como no Mixtral e no Qwen3-MoE). Loss auxiliar do Switch Transformer,
`N · Σ f_i · P_i`, com `f_i` = fração das atribuições do top-k e `P_i` = probabilidade média
do roteador; média entre as camadas, com coeficiente 0,01. Não há capacity factor (nenhum
token é descartado). Cada especialista é o `FeedForward` do livro com outra largura. O
despacho percorre os 8 especialistas e processa só os tokens de cada um, então o custo
em FLOPs por token é o dos parâmetros ativos. Ainda assim, a vazão medida foi 21% (iso-ativos)
e 15% (iso-totais) menor que a do vanilla, por causa do gather/scatter e das 8 multiplicações
pequenas.

Análise dos especialistas:
- ao longo do treino: `runs/<moe>/especialistas.csv` (fração por especialista e camada a cada 10%), figura `utilizacao_<moe>.png`;
- no modelo final: `analise_moe.py` categoriza cada token da validação (citação no formato
  (AUTOR, ano), número, pontuação, palavra funcional, fim de documento, outros) e registra o
  centro do documento (`sigla_centro`). Gera P(especialista | categoria), P(especialista | centro),
  os tokens mais fiéis a cada especialista e a informação mútua normalizada por camada.

**RoPE (modificação à escolha).** Rotação em Q e K, convenção *rotate half* do Llama, base 10.000;
o modelo não tem `pos_emb`. O teste de extrapolação avalia o RoPE em janelas de 256, 512 e
1024 na validação e salva a loss por posição. O vanilla só pode ser avaliado em 256, porque
o embedding aprendido não tem posições além disso.

**BPB.** Soma das losses em nats / (ln 2 × bytes dos tokens-alvo avaliados), em janelas sem
sobreposição. Os bytes de cada token são contados pelo tamanho real do token BPE em nível
de byte; o notebook inicial decodificava token a token, o que conta 3 bytes para pedaços de
caracteres acentuados. Na validação a diferença é de 0,02% no total de bytes.

**Amostras.** Os 3 prompts fixos, com temperatura 0,8, top-k 50, 60 tokens novos e a mesma
semente para todos os modelos (`runs/<nome>/amostras.txt`).

## Logs

Todo número do artigo sai destes arquivos, versionados no repositório:

| Arquivo | Conteúdo |
|---|---|
| `runs/benchmark/benchmark.csv` | tokens/s, memória de pico e aceleração de cada otimização |
| `runs/<nome>/metricas.csv` | loss de treino, loss auxiliar, lr, tokens/s, memória de pico a cada 50 passos |
| `runs/<nome>/validacao.csv` | loss, perplexidade e BPB de validação a cada 10% |
| `runs/<nome>/especialistas.csv` | utilização dos especialistas (MoE) |
| `runs/<nome>/resumo.json` | parâmetros totais e ativos, ppl/BPB finais, tokens/s médio, memória de pico, tempo de parede |
| `runs/<nome>/amostras.txt` | textos gerados para os 3 prompts |
| `runs/analise_<moe>/` | tabelas da análise dos especialistas |
| `runs/extrapolacao/` | BPB por contexto e loss por posição |
| `runs/figuras/` | figuras e `tabela_resultados.md` |

Os `.pt` e o cache de tokens ficam fora do git (`.gitignore`).

## Entrega final (semana 4)

Hash SHA-256 dos checkpoints finais, registrado antes do prazo:

```bash
sha256sum runs/vanilla/final.pt runs/moe_ativos/final.pt runs/moe_totais/final.pt runs/rope/final.pt
```

| Checkpoint | SHA-256 |
|---|---|
| `runs/vanilla/final.pt` | `da9911c9835ce252a7d7bf37788f914f1b052f6715fbe1786f0560f7ca16f544` |
| `runs/moe_ativos/final.pt` | `f3073b679daedb6301e89a0529fd82598b7b80f332edf21a02ee66c013f4671e` |
| `runs/moe_totais/final.pt` | `07a5f01521c9378b148eff19c14627455bf543fc8b73f2ab30ad843a3cef5c82` |
| `runs/rope/final.pt` | `dcf55c11250016388fe6eabe82281901f6e8bd6c14428fc15876668a9b5194cf` |

Checkpoints entregues (os hashes acima conferem com estes arquivos):

- Melhor modelo (RoPE): [runs/rope/final.pt](https://drive.google.com/file/d/1O-vRApCWGm00nYLFAutWEY6NCQG5V9qV/view?usp=sharing)
- Vanilla: [runs/vanilla/final.pt](https://drive.google.com/file/d/1725ySD10XkcYvjkpPPnoopxrmkJhBBJS/view?usp=sharing)
- MoE iso-ativos: [runs/moe_ativos/final.pt](https://drive.google.com/file/d/1J7h7A7_3gzAh14uhTWMdTTnQjQkoN57a/view?usp=sharing)
- MoE iso-totais: [runs/moe_totais/final.pt](https://drive.google.com/file/d/1V989D3XZINPI--z5JUBJSOnzNiv3jYEO/view?usp=sharing)

Depois da liberação do teste:

```bash
for m in vanilla moe_ativos moe_totais rope; do
  python evaluate.py --checkpoint runs/$m/final.pt --texto corpus/test.txt
done
```

| Checkpoint | BPB no teste |
|---|---|
| vanilla | *(preencher)* |
| moe_ativos | *(preencher)* |
| moe_totais | *(preencher)* |
| rope | *(preencher)* |
