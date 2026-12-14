"""
graficos.py — figuras e tabela do artigo a partir dos logs versionados em runs/.

    python graficos.py --saida runs

=====================================================================
SEMANA 3 — comparação com o vanilla e análise (figuras para o artigo da semana 4)
=====================================================================
Gera em runs/figuras/:
  curvas_loss.png             loss de treino e de validação x tokens, todos os treinos
  utilizacao_<moe>.png        fração de tokens por especialista ao longo do treino (colapso?)
  benchmark.png               tokens/s e memória de pico por otimização
  extrapolacao.png            loss por posição na janela (RoPE em 256/512/1024 e vanilla em 256)
  analise_<moe>_*.png         P(esp | categoria) / P(esp) e P(esp | centro) / P(esp), última camada
  tabela_resultados.md        parâmetros, ppl, BPB, tokens/s, memória e tempo de cada treino
Tudo sai dos CSV/JSON gravados pelos scripts: nenhum número é digitado à mão.
"""
import argparse, glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

# Paleta categórica em ordem fixa; cada modelo tem sempre a mesma cor em todas as figuras.
PALETA = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COR_MODELO = {"vanilla": PALETA[0], "moe_ativos": PALETA[1], "moe_totais": PALETA[2], "rope": PALETA[3]}
DIVERGENTE = LinearSegmentedColormap.from_list("div", ["#f47230", "#efefef", "#257de0"])
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "lines.linewidth": 2, "font.size": 10, "savefig.dpi": 200, "savefig.bbox": "tight"})


def cor(nome, i):
    return COR_MODELO.get(nome, PALETA[(4 + i) % len(PALETA)])


def curvas(runs, pasta):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for i, r in enumerate(runs):
        tr = pd.read_csv(os.path.join(r, "metricas.csv"))
        va = pd.read_csv(os.path.join(r, "validacao.csv"))
        n = os.path.basename(r)
        a1.plot(tr.tokens / 1e6, tr.loss_treino.rolling(5, min_periods=1).mean(), color=cor(n, i), label=n)
        a2.plot(va.tokens / 1e6, va.loss_val, color=cor(n, i), marker="o", markersize=4, label=n)
    a1.set(title="Treino (média móvel de 5 registros)", xlabel="tokens de treino (milhões)", ylabel="loss (nats/token)")
    a2.set(title="Validação (a cada 10% do treino)", xlabel="tokens de treino (milhões)")
    lo = min(pd.read_csv(os.path.join(r, "validacao.csv")).loss_val.min() for r in runs)
    a1.set_ylim(lo - 0.3, lo + 3)
    a2.legend(frameon=False)
    fig.savefig(os.path.join(pasta, "curvas_loss.png")); plt.close(fig)


def utilizacao(run, pasta):
    df = pd.read_csv(os.path.join(run, "especialistas.csv"))
    cols = [c for c in df.columns if c.startswith("esp_")]
    camadas = sorted(df.camada.unique())
    fig, eixos = plt.subplots(1, len(camadas), figsize=(3.2 * len(camadas), 3.2), sharey=True)
    for ax, c in zip(np.atleast_1d(eixos), camadas):
        d = df[df.camada == c]
        for j, col in enumerate(cols):
            ax.plot(d.passo, d[col], color=PALETA[j % len(PALETA)], label=col.replace("esp_", "esp "))
        ax.axhline(1 / len(cols), color="#666666", linestyle="--", linewidth=1)
        ax.set(title=f"camada {c}", xlabel="passo")
    np.atleast_1d(eixos)[0].set_ylabel("fração das atribuições")
    np.atleast_1d(eixos)[-1].legend(frameon=False, fontsize=7, bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.suptitle(f"{os.path.basename(run)}: utilização dos especialistas (tracejado = uniforme)", y=1.03)
    fig.savefig(os.path.join(pasta, f"utilizacao_{os.path.basename(run)}.png")); plt.close(fig)


def benchmark(caminho, pasta):
    df = pd.read_csv(caminho)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.5))
    a1.barh(df.etapa, df.tokens_por_s / 1e3, color=PALETA[0], height=0.6)
    a2.barh(df.etapa, df.mem_pico_mb, color=PALETA[0], height=0.6)
    for ax in (a1, a2):
        ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    for y, (v, s) in enumerate(zip(df.tokens_por_s / 1e3, df.aceleracao_vs_livro)):
        a1.text(v, y, f" {v:,.0f}k ({s:.2f}x)", va="center", fontsize=8, color="#191919")
    for y, v in enumerate(df.mem_pico_mb):
        a2.text(v, y, f" {v:,.0f}", va="center", fontsize=8, color="#191919")
    a1.set(title="Throughput", xlabel="mil tokens/s")
    a2.set(title="Memória de pico", xlabel="MB")
    a2.set_yticklabels([])
    fig.savefig(os.path.join(pasta, "benchmark.png")); plt.close(fig)


def extrapolacao(caminho, pasta):
    df = pd.read_csv(caminho)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    estilos = {256: "-", 512: "--", 1024: ":"}
    for i, ((m, c), d) in enumerate(df.groupby(["modelo", "contexto"])):
        ax.plot(d.posicao, d.loss.rolling(16, min_periods=1).mean(), color=cor(m, i),
                linestyle=estilos.get(c, "-"), label=f"{m}, janela {c}")
    ax.axvline(256, color="#666666", linewidth=1)
    ax.text(258, ax.get_ylim()[1], " contexto do treino", va="top", fontsize=8, color="#666666")
    ax.set(xlabel="posição na janela", ylabel="loss (média móvel de 16 posições)",
           title="Extrapolação de contexto na validação")
    ax.legend(frameon=False)
    fig.savefig(os.path.join(pasta, "extrapolacao.png")); plt.close(fig)


def analise(pasta_analise, pasta):
    nome = os.path.basename(pasta_analise).replace("analise_", "")
    for arquivo, campo in [("categoria_x_especialista.csv", "categoria"), ("centro_x_especialista.csv", "centro")]:
        df = pd.read_csv(os.path.join(pasta_analise, arquivo))
        c = df.camada.max()          # última camada MoE
        d = df[df.camada == c]
        cols = [k for k in d.columns if k.startswith("esp_")]
        geral = d[d[campo] == "TODOS"][cols].values[0]
        d = d[d[campo] != "TODOS"]
        lift = d[cols].values / np.maximum(geral, 1e-9)   # >1: o grupo vai mais a esse especialista que a média
        fig, ax = plt.subplots(figsize=(6, 0.35 * len(d) + 1.2))
        im = ax.imshow(np.clip(lift, 0.25, 4), cmap=DIVERGENTE, norm=LogNorm(0.25, 4), aspect="auto")
        ax.set_xticks(range(len(cols)), [k.replace("esp_", "") for k in cols])
        ax.set_yticks(range(len(d)), [f"{v} (n={n:,})" for v, n in zip(d[campo], d.n_tokens)])
        ax.grid(False)
        for (y, x), v in np.ndenumerate(lift):
            ax.text(x, y, f"{v:.1f}", ha="center", va="center", fontsize=7, color="#191919")
        ax.set(xlabel="especialista", title=f"{nome}, camada {c}: P(esp | {campo}) / P(esp)")
        cb = fig.colorbar(im, ax=ax)
        cb.ax.minorticks_off()
        cb.set_ticks([0.25, 0.5, 1, 2, 4], labels=["0,25", "0,5", "1", "2", "4"])
        fig.savefig(os.path.join(pasta, f"analise_{nome}_{campo}.png")); plt.close(fig)


def tabela(runs, pasta):
    linhas = ["| treino | parâmetros totais | ativos por token | loss val | ppl val | BPB val | tokens/s | memória de pico (MB) | tempo de parede (min) |",
              "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        p = os.path.join(r, "resumo.json")
        if not os.path.exists(p):
            continue
        s = json.load(open(p, encoding="utf-8"))
        linhas.append(f"| {s['nome']} | {s['parametros_total']:,} | {s['parametros_ativos_por_token']:,} | "
                      f"{s['loss_val']:.4f} | {s['ppl_val']:.2f} | {s['bpb_val']:.4f} | "
                      f"{s['tokens_por_s_medio']:,.0f} | {s['mem_pico_mb']:,.0f} | {s['tempo_parede_s'] / 60:.1f} |")
    with open(os.path.join(pasta, "tabela_resultados.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print("\n".join(linhas))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="runs")
    args = ap.parse_args()
    pasta = os.path.join(args.saida, "figuras")
    os.makedirs(pasta, exist_ok=True)
    ordem = ["vanilla", "moe_ativos", "moe_totais", "rope"]
    runs = sorted((os.path.dirname(p) for p in glob.glob(os.path.join(args.saida, "*", "validacao.csv"))),
                  key=lambda r: (ordem.index(os.path.basename(r)) if os.path.basename(r) in ordem else 99, r))
    if runs:
        curvas(runs, pasta); tabela(runs, pasta)
    for r in runs:
        if os.path.exists(os.path.join(r, "especialistas.csv")):
            utilizacao(r, pasta)
    if os.path.exists(os.path.join(args.saida, "benchmark", "benchmark.csv")):
        benchmark(os.path.join(args.saida, "benchmark", "benchmark.csv"), pasta)
    if os.path.exists(os.path.join(args.saida, "extrapolacao", "loss_por_posicao.csv")):
        extrapolacao(os.path.join(args.saida, "extrapolacao", "loss_por_posicao.csv"), pasta)
    for a in glob.glob(os.path.join(args.saida, "analise_*")):
        analise(a, pasta)
    print("Figuras em", pasta)
