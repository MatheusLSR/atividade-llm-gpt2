"""
evaluate.py — recebe um arquivo de texto e devolve o BPB de um checkpoint.

    python evaluate.py --checkpoint runs/vanilla/final.pt --texto corpus/test.txt
    python evaluate.py --checkpoint runs/rope/final.pt --texto corpus/val.txt --contexto 1024

=====================================================================
SEMANA 1 — exigido na entrega (BPB de validação no checkpoint da semana 1
            e BPB de teste depois do prazo)
=====================================================================
O texto é tokenizado como no treino: documentos separados por "<|endoftext|>",
cada um codificado e terminado pelo token <|endoftext|>. Os ids são cortados em
janelas sem sobreposição de `contexto` tokens (o resto final, que não completa
uma janela, fica de fora) e

    BPB = soma das losses (nats) / (ln 2 x bytes UTF-8 dos tokens-alvo avaliados)
"""
import argparse, math
import torch
import torch.nn.functional as F

import dados
from modelo import GPTModel


def carregar_modelo(caminho, device):
    ck = torch.load(caminho, map_location=device, weights_only=False)
    cfg = dict(ck["config"])
    cfg["atencao"] = "sdpa"   # mesmo resultado numérico da atenção do livro, mais rápido
    model = GPTModel(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, cfg


@torch.no_grad()
def calcular_bpb(model, token_ids, contexto, bytes_tok, device, batch_size=32, perda_por_posicao=False):
    loader = dados.criar_dataloader(token_ids, batch_size, contexto, embaralhar=False, drop_last=False,
                                    num_workers=0)
    soma_loss, n_tokens, n_bytes = 0.0, 0, 0
    por_pos = torch.zeros(contexto, dtype=torch.float64)
    for xb, yb in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(xb.to(device))
        perdas = F.cross_entropy(logits.flatten(0, 1).float(), yb.to(device).flatten(),
                                 reduction="none").view(yb.shape)
        soma_loss += perdas.sum().item()
        por_pos += perdas.sum(dim=0).double().cpu()
        n_tokens += yb.numel()
        n_bytes += bytes_tok[yb].sum().item()
    r = {"bpb": soma_loss / (math.log(2) * n_bytes), "loss": soma_loss / n_tokens,
         "ppl": math.exp(soma_loss / n_tokens), "tokens": n_tokens, "bytes": n_bytes}
    if perda_por_posicao:
        r["loss_por_posicao"] = (por_pos / (n_tokens // contexto)).tolist()
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--texto", required=True)
    ap.add_argument("--tokenizer", default="corpus/tokenizer_16k/tokenizer.json")
    ap.add_argument("--contexto", type=int, default=None, help="padrão: o contexto do treino")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = dados.TokenizadorUFCG(args.tokenizer)
    model, cfg = carregar_modelo(args.checkpoint, device)
    ids = dados.tokenizar_documentos(dados.ler_documentos(args.texto), tokenizer)
    r = calcular_bpb(model, ids, args.contexto or cfg["context_length"], dados.bytes_por_token(tokenizer),
                     device, args.batch_size)
    print(f"tokens avaliados: {r['tokens']:,} | bytes: {r['bytes']:,} | loss {r['loss']:.4f} | ppl {r['ppl']:.2f}")
    print(f"BPB: {r['bpb']:.4f}")
