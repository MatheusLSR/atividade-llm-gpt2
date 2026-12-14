"""
extrapolacao.py — teste de extrapolação de contexto do RoPE.

    python extrapolacao.py --checkpoints runs/vanilla/final.pt runs/rope/final.pt --data-dir corpus --saida runs

=====================================================================
SEMANA 3 — Modificação escolhida (treino 4): RoPE treinado com contexto 256,
            avaliado em 256, 512 e 1024 na validação
=====================================================================
O vanilla só é avaliado em 256: o embedding posicional aprendido tem 256
linhas e simplesmente não existe posição 257. Essa é a própria limitação
que o teste expõe. Além do BPB por contexto, salva a loss média por posição
na janela: se o RoPE extrapola, a loss das posições > 256 não deve explodir.

Saídas: runs/extrapolacao/extrapolacao.csv e loss_por_posicao.csv
"""
import argparse, csv, os
import torch

import dados
from evaluate import carregar_modelo, calcular_bpb

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--data-dir", default="corpus")
    ap.add_argument("--saida", default="runs")
    ap.add_argument("--contextos", type=int, nargs="+", default=[256, 512, 1024])
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, _, val_ids = dados.carregar_tudo(args.data_dir, os.path.join(args.saida, "cache"))
    bytes_tok = dados.bytes_por_token(tokenizer)
    pasta = os.path.join(args.saida, "extrapolacao")
    os.makedirs(pasta, exist_ok=True)

    resultados, por_posicao = [], []
    for caminho in args.checkpoints:
        model, cfg = carregar_modelo(caminho, device)
        nome = torch.load(caminho, map_location="cpu", weights_only=False).get("nome", caminho)
        for ctx in args.contextos:
            if cfg.get("posicao", "aprendida") == "aprendida" and ctx > cfg["context_length"]:
                print(f"{nome}: contexto {ctx} impossível com embedding posicional aprendido de {cfg['context_length']}")
                continue
            r = calcular_bpb(model, val_ids, ctx, bytes_tok, device, args.batch_size, perda_por_posicao=True)
            print(f"{nome:12s} contexto {ctx:5d} | loss {r['loss']:.4f} | ppl {r['ppl']:.2f} | BPB {r['bpb']:.4f}")
            resultados.append({"modelo": nome, "contexto": ctx, "loss": r["loss"], "ppl": r["ppl"], "bpb": r["bpb"]})
            for pos, l in enumerate(r["loss_por_posicao"]):
                por_posicao.append({"modelo": nome, "contexto": ctx, "posicao": pos, "loss": l})

    with open(os.path.join(pasta, "extrapolacao.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["modelo", "contexto", "loss", "ppl", "bpb"])
        w.writeheader(); w.writerows(resultados)
    with open(os.path.join(pasta, "loss_por_posicao.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["modelo", "contexto", "posicao", "loss"])
        w.writeheader(); w.writerows(por_posicao)
    print("Salvo em", pasta)
