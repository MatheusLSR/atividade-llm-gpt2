"""
analise_moe.py — que tokens e que áreas cada especialista recebe.

    python analise_moe.py --checkpoint runs/moe_ativos/final.pt --data-dir corpus --saida runs
    python analise_moe.py --checkpoint runs/moe_totais/final.pt --data-dir corpus --saida runs

=====================================================================
SEMANA 3 — Obrigatória 2 da pós: análise dos especialistas
=====================================================================
(A utilização ao longo do treino — há colapso? — já fica registrada pelo
treino.py em runs/<nome>/especialistas.csv e é plotada por graficos.py.)

Este script roda o checkpoint final na validação inteira e, para cada token,
guarda o especialista principal (o top-1 do roteador) em cada camada MoE.
Cada token recebe:
  - uma categoria: citacao (dentro de "(AUTOR, ano)"), numero, pontuacao,
    funcional (artigos, preposições, contrações, conjunções, pronomes), fim_doc, outros;
  - o centro do documento (coluna sigla_centro do val.parquet).

Saídas em runs/analise_<nome>/:
  categoria_x_especialista.csv  P(especialista | categoria), por camada
  centro_x_especialista.csv     P(especialista | centro), por camada
  top_tokens.csv                tokens mais "fiéis" a cada especialista
  resumo.json                   informação mútua normalizada I(E;C)/H(C) por camada:
                                0 = o especialista não diz nada sobre a categoria/centro,
                                1 = determina completamente
"""
import argparse, csv, json, math, os, re, unicodedata
from collections import Counter
import numpy as np
import pandas as pd
import torch

import dados
from evaluate import carregar_modelo

FUNCIONAIS = set("""
a o as os um uma uns umas de do da dos das em no na nos nas num numa por pelo pela pelos pelas
para pra com sem sob sobre entre até ao aos à às após ante contra desde perante e ou mas nem
que se como porque quando pois porém contudo todavia entretanto embora logo portanto também
ele ela eles elas lhe lhes seu sua seus suas este esta estes estas esse essa esses essas aquele
aquela aqueles aquelas isto isso aquilo neste nesta nesse nessa naquele naquela deste desta desse
dessa daquele daquela qual quais cujo cuja onde não já mais muito muita muitos muitas
""".split())
RE_CITACAO = re.compile(r"\([A-ZÀ-Ý][^()]{0,200}?\b(1[89]|20)\d{2}[a-z]?\)")
CATEGORIAS = ["citacao", "numero", "pontuacao", "funcional", "fim_doc", "outros"]


def categorizar_documento(texto, offsets, ids, eot_id):
    """Categoria de cada token de um documento, a partir dos offsets do tokenizador."""
    marcado = np.zeros(len(texto) + 1, dtype=bool)
    for m in RE_CITACAO.finditer(texto):
        marcado[m.start():m.end()] = True
    cats = []
    for (s, e), i in zip(offsets, ids):
        pedaco = texto[s:e]
        s += len(pedaco) - len(pedaco.lstrip())   # o offset inclui o espaço inicial do token
        palavra_inteira = (s == 0 or not texto[s - 1].isalpha()) and (e >= len(texto) or not texto[e].isalpha())
        if i == eot_id:
            cats.append("fim_doc")
        elif e > s and marcado[s:e].any():
            cats.append("citacao")
        elif any(c.isdigit() for c in pedaco):
            cats.append("numero")
        elif pedaco.strip() and all(unicodedata.category(c)[0] in "PS" for c in pedaco.strip()):
            cats.append("pontuacao")
        elif palavra_inteira and pedaco.strip().lower() in FUNCIONAIS:
            cats.append("funcional")
        else:
            cats.append("outros")
    return cats


def info_mutua_normalizada(tabela):
    """tabela[c, e] = contagens. Devolve I(E;C) / H(C)."""
    p = tabela / tabela.sum()
    pc, pe = p.sum(1, keepdims=True), p.sum(0, keepdims=True)
    nz = p > 0
    mi = (p[nz] * np.log(p[nz] / (pc @ pe)[nz])).sum()
    hc = -(pc[pc > 0] * np.log(pc[pc > 0])).sum()
    return float(mi / hc) if hc > 0 else 0.0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--data-dir", default="corpus")
    ap.add_argument("--saida", default="runs")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--min-ocorrencias", type=int, default=50)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = carregar_modelo(args.checkpoint, device)
    nome = torch.load(args.checkpoint, map_location="cpu", weights_only=False).get("nome", "moe")
    moes = model.camadas_moe()
    assert moes, "o checkpoint não tem camadas MoE"
    n_cam, n_esp, ctx = len(moes), moes[0].n_especialistas, cfg["context_length"]
    tokenizer = dados.TokenizadorUFCG(os.path.join(args.data_dir, "tokenizer_16k", "tokenizer.json"))

    # 1. Tokeniza cada documento da validação, com categoria e centro de cada token
    df = pd.read_parquet(os.path.join(args.data_dir, "val.parquet"))
    ids_todos, cats_todas, centros_todos = [], [], []
    codificados = tokenizer.tok.encode_batch(df["texto"].tolist())
    for texto, centro, enc in zip(df["texto"], df["sigla_centro"], codificados):
        ids = enc.ids + [tokenizer.eot_id]
        offsets = enc.offsets + [(len(texto), len(texto))]
        ids_todos.extend(ids)
        cats_todas.extend(categorizar_documento(texto, offsets, ids, tokenizer.eot_id))
        centros_todos.extend([centro] * len(ids))
    ids_todos = np.asarray(ids_todos, dtype=np.int64)

    # 2. Janelas sem sobreposição, como no treino; guarda o top-1 de cada camada
    n_jan = (len(ids_todos) - 1) // ctx
    entrada = torch.from_numpy(ids_todos[:n_jan * ctx].reshape(n_jan, ctx))
    escolhas = np.zeros((n_cam, n_jan * ctx), dtype=np.int64)
    with torch.no_grad():
        for i in range(0, n_jan, args.batch_size):
            xb = entrada[i:i + args.batch_size].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                model(xb)
            for c, m in enumerate(moes):
                escolhas[c, i * ctx:i * ctx + xb.numel()] = m.ultima_escolha[:, 0].cpu().numpy()
    n = n_jan * ctx
    ids_aval = ids_todos[:n]
    cats = np.asarray(cats_todas[:n])
    centros = np.asarray(centros_todos[:n])

    pasta = os.path.join(args.saida, f"analise_{nome}")
    os.makedirs(pasta, exist_ok=True)
    resumo = {"modelo": nome, "tokens_analisados": int(n), "camadas": []}

    def tabela_por(rotulos, valores, arquivo, campo):
        linhas, mis = [], []
        for c in range(n_cam):
            tab = np.zeros((len(valores), n_esp))
            for r, v in enumerate(valores):
                tab[r] = np.bincount(escolhas[c][rotulos == v], minlength=n_esp)
            mis.append(info_mutua_normalizada(tab[tab.sum(1) > 0]))
            geral = tab.sum(0) / tab.sum()
            linhas.append({"camada": c, campo: "TODOS", "n_tokens": int(tab.sum()),
                           **{f"esp_{e}": geral[e] for e in range(n_esp)}})
            for r, v in enumerate(valores):
                tot = tab[r].sum()
                if tot:
                    linhas.append({"camada": c, campo: v, "n_tokens": int(tot),
                                   **{f"esp_{e}": tab[r, e] / tot for e in range(n_esp)}})
        with open(os.path.join(pasta, arquivo), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["camada", campo, "n_tokens"] + [f"esp_{e}" for e in range(n_esp)])
            w.writeheader(); w.writerows(linhas)
        return mis

    mi_cat = tabela_por(cats, CATEGORIAS, "categoria_x_especialista.csv", "categoria")
    mi_centro = tabela_por(centros, sorted(set(centros)), "centro_x_especialista.csv", "centro")

    # 3. Tokens mais fiéis a cada especialista: maior fração das ocorrências roteadas a ele
    contagem_tok = Counter(ids_aval.tolist())
    frequentes = np.array([t for t, k in contagem_tok.items() if k >= args.min_ocorrencias])
    linhas_top = []
    for c in range(n_cam):
        tab = np.zeros((tokenizer.n_vocab, n_esp))
        np.add.at(tab, (ids_aval, escolhas[c]), 1)
        frac = tab[frequentes] / tab[frequentes].sum(1, keepdims=True)
        for e in range(n_esp):
            ordem = np.argsort(-frac[:, e])[:20]
            linhas_top.append({"camada": c, "especialista": e,
                               "tokens": " | ".join(f"{tokenizer.decode([int(frequentes[j])])!r}:{frac[j, e]:.2f}"
                                                    for j in ordem)})
        util = tab.sum(0) / tab.sum()
        resumo["camadas"].append({
            "camada": c, "fracao_por_especialista": util.round(4).tolist(),
            "entropia_normalizada": float(-(util[util > 0] * np.log(util[util > 0])).sum() / math.log(n_esp)),
            "im_normalizada_categoria": mi_cat[c], "im_normalizada_centro": mi_centro[c]})
    with open(os.path.join(pasta, "top_tokens.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["camada", "especialista", "tokens"])
        w.writeheader(); w.writerows(linhas_top)
    with open(os.path.join(pasta, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    print("Salvo em", pasta)
