"""
benchmark.py — tokens/s e memória de pico antes e depois das otimizações.

    python benchmark.py --data-dir corpus --saida runs --passos 200

=====================================================================
SEMANA 1 — Obrigatória 1 da pós: medir cada otimização em rodadas curtas
=====================================================================
Roda o vanilla por `--passos` passos em 5 configurações cumulativas, para que
o ganho (ou a ausência de ganho) de cada otimização apareça separado:

    1. livro       fp32, atenção do livro, AdamW padrão, sem compile  ("antes")
    2. +fp16       precisão mista fp16 com GradScaler
    3. +sdpa       FlashAttention via scaled_dot_product_attention
    4. +fused      AdamW fused
    5. +compile    torch.compile                                         ("depois")

Os primeiros `--aquecimento` passos ficam fora da medida (compilação, alocação
inicial da memória, autotuning do cuDNN/cuBLAS). Resultado em runs/benchmark/benchmark.csv.
"""
import argparse, csv, os, time
import torch

import dados
from modelo import GPTModel
from treino import carregar_config, criar_otimizador, criar_scheduler, fixar_semente, passo_de_treino

ETAPAS = [
    ("1_livro_fp32", dict(amp=False, sdpa=False, adamw_fused=False, compile=False)),
    ("2_+fp16", dict(amp=True, sdpa=False, adamw_fused=False, compile=False)),
    ("3_+sdpa", dict(amp=True, sdpa=True, adamw_fused=False, compile=False)),
    ("4_+adamw_fused", dict(amp=True, sdpa=True, adamw_fused=True, compile=False)),
    ("5_+compile", dict(amp=True, sdpa=True, adamw_fused=True, compile=True)),
]


def medir(cfg, otim, train_ids, device, passos, aquecimento):
    t, ctx, bs = cfg["treino"], cfg["modelo"]["context_length"], cfg["treino"]["batch_size"]
    cfg_modelo = dict(cfg["modelo"], atencao="sdpa" if otim["sdpa"] else "livro")
    torch._dynamo.reset()
    fixar_semente(t["semente"])
    model = GPTModel(cfg_modelo).to(device)
    optimizer = criar_otimizador(model, t["lr_pico"], t["weight_decay"], otim["adamw_fused"] and device.type == "cuda")
    scheduler, warmup = criar_scheduler(optimizer, t, passos + aquecimento)
    scaler = torch.amp.GradScaler(device.type, enabled=otim["amp"] and device.type == "cuda")
    modelo_exec = torch.compile(model) if otim["compile"] else model
    loader = dados.criar_dataloader(train_ids, bs, ctx, semente=t["semente"])
    model.train()
    perdas = []
    for i, (x, y) in enumerate(loader):
        if i == aquecimento:
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
        loss, _ = passo_de_treino(model, modelo_exec, x, y, optimizer, scheduler, scaler, device,
                                  otim["amp"], t["coef_aux"], t["grad_clip"], aplicar_clip=i >= warmup)
        perdas.append(loss)
        if i + 1 == aquecimento + passos:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
    return {"tokens_por_s": passos * bs * ctx / dt, "mem_pico_mb": mem, "segundos": dt,
            "loss_final": torch.stack(perdas[-20:]).mean().item()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/vanilla.json")
    ap.add_argument("--data-dir", default="corpus")
    ap.add_argument("--saida", default="runs")
    ap.add_argument("--passos", type=int, default=200)
    ap.add_argument("--aquecimento", type=int, default=20)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = carregar_config(args.config)
    _, train_ids, _ = dados.carregar_tudo(args.data_dir, os.path.join(args.saida, "cache"))
    pasta = os.path.join(args.saida, "benchmark")
    os.makedirs(pasta, exist_ok=True)
    linhas = []
    for nome, otim in ETAPAS:
        r = medir(cfg, otim, train_ids, device, args.passos, args.aquecimento)
        linhas.append({"etapa": nome, **otim, **r})
        print(f"{nome:18s} {r['tokens_por_s']:>10,.0f} tok/s | {r['mem_pico_mb']:>8,.0f} MB | "
              f"loss {r['loss_final']:.3f}")
    base = linhas[0]["tokens_por_s"]
    for l in linhas:
        l["aceleracao_vs_livro"] = l["tokens_por_s"] / base
    with open(os.path.join(pasta, "benchmark.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        w.writeheader()
        w.writerows(linhas)
    print("Salvo em", os.path.join(pasta, "benchmark.csv"))
