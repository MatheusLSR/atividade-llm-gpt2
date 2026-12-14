"""
treino.py — um comando por experimento:

    python treino.py --config configs/vanilla.json   --data-dir corpus --saida runs
    python treino.py --config configs/moe_ativos.json --data-dir corpus --saida runs
    python treino.py --config configs/moe_totais.json --data-dir corpus --saida runs
    python treino.py --config configs/rope.json       --data-dir corpus --saida runs

Se a sessão cair, rodar o MESMO comando de novo: o treino retoma do último
checkpoint (runs/<nome>/ultimo.pt), com modelo, otimizador, scheduler, GradScaler,
estado dos geradores aleatórios e posição no data loader.

Saídas em runs/<nome>/ (os logs .csv/.json/.txt vão para o repositório):
    metricas.csv       loss de treino, lr, tokens/s, memória (a cada `log_cada` passos)
    validacao.csv      loss, perplexidade e BPB de validação (a cada 10% do treino)
    especialistas.csv  fração de tokens por especialista e camada (só MoE)
    amostras.txt       textos gerados para os 3 prompts fixos
    resumo.json        parâmetros, ppl/BPB finais, tokens/s médio, memória de pico, tempo de parede
    final.pt           checkpoint final (só pesos + config) -> sha256sum no README
    ultimo.pt          checkpoint de retomada (não versionar)

=====================================================================
SEMANA 1 — loop do Apêndice D (warmup linear, cosine decay, gradient clipping,
            AdamW com weight decay só nas matrizes) + as 4 otimizações
            (fp16 + GradScaler, SDPA, AdamW fused, torch.compile)
            + checkpoint/retomada + logs
SEMANA 2 — loss auxiliar do MoE somada à loss e log da utilização dos especialistas
=====================================================================
"""
import argparse, csv, json, math, os, time
import torch
import torch.nn.functional as F

import dados
from modelo import GPTModel, contar_parametros, gerar

PROMPTS_FIXOS = ["Nos últimos anos,", "Este trabalho tem como objetivo", "No contexto brasileiro,"]


# =====================================================================
# SEMANA 1 — utilidades
# =====================================================================
def carregar_config(caminho):
    with open(caminho, encoding="utf-8") as f:
        cfg = json.load(f)
    # As otimizações decidem qual atenção o modelo usa
    cfg["modelo"]["atencao"] = "sdpa" if cfg["otimizacoes"]["sdpa"] else "livro"
    return cfg


def fixar_semente(semente):
    torch.manual_seed(semente)
    torch.cuda.manual_seed_all(semente)


def criar_otimizador(model, lr, weight_decay, fused):
    """AdamW com weight decay só nas matrizes (dim >= 2: Linear e Embedding).

    Vieses, escalas e deslocamentos do LayerNorm (vetores) ficam sem decay:
    puxá-los para zero não regulariza nada de útil e atrapalha a normalização.
    """
    com_decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    sem_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    grupos = [{"params": com_decay, "weight_decay": weight_decay},
              {"params": sem_decay, "weight_decay": 0.0}]
    extra = {"fused": True} if fused else {}
    return torch.optim.AdamW(grupos, lr=lr, **extra)   # betas padrão (0,9 e 0,999), como no livro


def criar_scheduler(optimizer, t, total_passos):
    """Apêndice D: warmup linear de lr_inicial até lr_pico, depois cosine decay até lr_min.

    Implementado como LambdaLR (fator sobre lr_pico) para ter state_dict no checkpoint.
    """
    warmup = max(1, int(t["warmup_frac"] * total_passos))
    pico, inicial, minimo = t["lr_pico"], t["lr_inicial"], t["lr_min"]

    def fator(passo):
        if passo < warmup:
            return (inicial + passo * (pico - inicial) / warmup) / pico
        progresso = min(1.0, (passo - warmup) / max(1, total_passos - warmup))
        return (minimo + (pico - minimo) * 0.5 * (1 + math.cos(math.pi * progresso))) / pico

    return torch.optim.lr_scheduler.LambdaLR(optimizer, fator), warmup


def autocast(device, ativo):
    # fp16: a T4 não tem bf16 nativo. O GradScaler compensa o alcance menor do fp16.
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=ativo and device.type == "cuda")


def passo_de_treino(model, modelo_exec, x, y, optimizer, scheduler, scaler, device, amp,
                    coef_aux, clip, aplicar_clip):
    """Um passo de otimização. Devolve (loss de LM, loss auxiliar)."""
    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    with autocast(device, amp):
        logits = modelo_exec(x)
        loss_lm = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
        loss = loss_lm
        if model.loss_aux is not None:            # SEMANA 2 — MoE
            loss = loss + coef_aux * model.loss_aux
    scaler.scale(loss).backward()
    if aplicar_clip:
        # Apêndice D: o clipping só começa depois do warmup.
        scaler.unscale_(optimizer)               # com fp16, desfaz a escala antes de medir a norma
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    scaler.step(optimizer)                        # pula o passo se houver inf/NaN nos gradientes
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    scheduler.step()
    aux = model.loss_aux.detach() if model.loss_aux is not None else torch.zeros((), device=device)
    return loss_lm.detach(), aux


@torch.no_grad()
def avaliar(model, loader, device, amp, bytes_tok):
    """Loss média por token, perplexidade e bits por byte numa partição.

    BPB = soma das losses (nats) / (ln 2 x número de bytes dos tokens-alvo avaliados).
    """
    model.eval()
    soma_loss, n_tokens, n_bytes = 0.0, 0, 0
    for xb, yb in loader:
        with autocast(device, amp):
            logits = model(xb.to(device))
        soma_loss += F.cross_entropy(logits.flatten(0, 1).float(), yb.to(device).flatten(),
                                     reduction="sum").item()
        n_tokens += yb.numel()
        n_bytes += bytes_tok[yb].sum().item()
    model.train()
    loss = soma_loss / n_tokens
    return {"loss": loss, "ppl": math.exp(loss), "bpb": soma_loss / (math.log(2) * n_bytes)}


def gerar_amostras(model, tokenizer, device, contexto, semente, max_novos=60):
    """Amostras para os 3 prompts fixos. Mesma semente e decodificação em todos os modelos."""
    torch.manual_seed(semente)
    saida = []
    for prompt in PROMPTS_FIXOS:
        idx = torch.tensor([tokenizer.encode(prompt)], device=device)
        out = gerar(model, idx, max_novos, contexto, temperatura=0.8, top_k=50, eos_id=tokenizer.eot_id)
        saida.append(f"### {prompt}\n{tokenizer.decode(out[0].tolist())}\n")
    model.train()
    return "\n".join(saida)


class LogCSV:
    """CSV em modo append. Ao retomar, descarta linhas posteriores ao checkpoint
    (passos que foram refeitos), para o log final não ter linhas duplicadas."""

    def __init__(self, caminho, campos, passo_retomada=None):
        self.caminho, self.campos = caminho, campos
        if passo_retomada is not None and os.path.exists(caminho):
            with open(caminho, newline="") as f:
                linhas = [l for l in csv.DictReader(f) if int(l["passo"]) <= passo_retomada]
            self._reescrever(linhas)
        elif not os.path.exists(caminho) or passo_retomada is None:
            self._reescrever([])

    def _reescrever(self, linhas):
        with open(self.caminho, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.campos)
            w.writeheader()
            w.writerows(linhas)

    def escrever(self, **linha):
        with open(self.caminho, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=self.campos).writerow(linha)


# =====================================================================
# SEMANA 1 — checkpoint e retomada (modelo, otimizador, scheduler, scaler, posição)
# =====================================================================
def salvar_checkpoint(caminho, model, optimizer, scheduler, scaler, estado):
    tmp = caminho + ".tmp"
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
        "rng_cpu": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "estado": estado,
    }, tmp)
    os.replace(tmp, caminho)   # troca atômica: uma queda no meio do save não corrompe o anterior


def carregar_checkpoint(caminho, model, optimizer, scheduler, scaler, device):
    ck = torch.load(caminho, map_location=device, weights_only=False)
    model.load_state_dict(ck["model"])
    optimizer.load_state_dict(ck["optimizer"])
    scheduler.load_state_dict(ck["scheduler"])
    scaler.load_state_dict(ck["scaler"])
    torch.set_rng_state(ck["rng_cpu"])
    if ck["rng_cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ck["rng_cuda"])
    return ck["estado"]


def salvar_final(caminho, model, cfg):
    """Checkpoint de entrega: só pesos + config (é o que o evaluate.py lê e o que vai no hash)."""
    torch.save({"model": model.state_dict(), "config": cfg["modelo"], "nome": cfg["nome"]}, caminho)


# =====================================================================
# SEMANA 1 — loop principal
# =====================================================================
def treinar(cfg, data_dir, saida, device, max_passos=None):
    t, o = cfg["treino"], cfg["otimizacoes"]
    pasta = os.path.join(saida, cfg["nome"])
    os.makedirs(pasta, exist_ok=True)
    with open(os.path.join(pasta, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)

    tokenizer, train_ids, val_ids = dados.carregar_tudo(data_dir, os.path.join(saida, "cache"))
    bytes_tok = dados.bytes_por_token(tokenizer)
    ctx, bs = cfg["modelo"]["context_length"], t["batch_size"]

    fixar_semente(t["semente"])               # mesma semente => mesma inicialização em todos os modelos
    model = GPTModel(cfg["modelo"]).to(device)
    params = contar_parametros(model)
    print(f"[{cfg['nome']}] parâmetros: total {params['total']:,} | ativos por token {params['ativos_por_token']:,}")

    lotes_epoca = dados.lotes_por_epoca(train_ids, bs, ctx)
    total_passos = lotes_epoca * t["epocas"]
    if max_passos:                            # rodadas curtas (testes/benchmark)
        total_passos = min(total_passos, max_passos)
    optimizer = criar_otimizador(model, t["lr_pico"], t["weight_decay"], o["adamw_fused"] and device.type == "cuda")
    scheduler, warmup = criar_scheduler(optimizer, t, total_passos)
    scaler = torch.amp.GradScaler(device.type, enabled=o["amp"] and device.type == "cuda")

    # ---- retomada ----
    ck_path = os.path.join(pasta, "ultimo.pt")
    estado = {"passo": 0, "epoca": 0, "lote_na_epoca": 0, "tokens": 0, "tempo_treino": 0.0}
    retomando = os.path.exists(ck_path)
    if retomando:
        estado = carregar_checkpoint(ck_path, model, optimizer, scheduler, scaler, device)
        print(f"Retomando do passo {estado['passo']} (época {estado['epoca']}, lote {estado['lote_na_epoca']})")
    passo_ret = estado["passo"] if retomando else None

    log_treino = LogCSV(os.path.join(pasta, "metricas.csv"),
                        ["passo", "tokens", "lr", "loss_treino", "loss_aux", "tokens_por_s", "mem_pico_mb"], passo_ret)
    log_val = LogCSV(os.path.join(pasta, "validacao.csv"),
                     ["passo", "tokens", "fracao_treino", "loss_val", "ppl_val", "bpb_val"], passo_ret)
    moes = model.camadas_moe()
    log_esp = None
    if moes:   # SEMANA 2
        n_e = moes[0].n_especialistas
        log_esp = LogCSV(os.path.join(pasta, "especialistas.csv"),
                         ["passo", "camada"] + [f"esp_{i}" for i in range(n_e)], passo_ret)
        contagem_esp = torch.zeros(len(moes), n_e, device=device)

    # ---- SEMANA 1 (otimização): torch.compile ----
    modelo_exec = model
    if o["compile"]:
        if moes:
            # o despacho do MoE (torch.where) tem formato que depende dos dados
            torch._dynamo.config.capture_dynamic_output_shape_ops = True
        modelo_exec = torch.compile(model)

    val_loader = dados.criar_dataloader(val_ids, bs, ctx, embaralhar=False, drop_last=False)
    pontos_val = {round(total_passos * k / t["n_avaliacoes"]) for k in range(1, t["n_avaliacoes"] + 1)}
    if not retomando:   # ponto 0: modelo aleatório (loss ≈ ln 16000)
        m = avaliar(model, val_loader, device, o["amp"], bytes_tok)
        log_val.escrever(passo=0, tokens=0, fracao_treino=0.0, loss_val=m["loss"], ppl_val=m["ppl"], bpb_val=m["bpb"])

    model.train()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    soma_loss, soma_aux, n_loss = 0.0, 0.0, 0
    t_janela, tok_janela = time.time(), 0
    t_inicio_sessao = time.time()
    fim = False

    while estado["passo"] < total_passos and not fim:
        loader = dados.criar_dataloader(train_ids, bs, ctx, embaralhar=True, drop_last=True,
                                        semente=t["semente"], epoca=estado["epoca"],
                                        pular=estado["lote_na_epoca"])
        for x, y in loader:
            loss_lm, aux = passo_de_treino(model, modelo_exec, x, y, optimizer, scheduler, scaler, device,
                                           o["amp"], t["coef_aux"], t["grad_clip"],
                                           aplicar_clip=estado["passo"] >= warmup)
            estado["passo"] += 1
            estado["lote_na_epoca"] += 1
            estado["tokens"] += x.numel()
            tok_janela += x.numel()
            soma_loss += loss_lm          # tensor na GPU: sem .item() a cada passo (evita sincronizar)
            soma_aux += aux
            n_loss += 1
            if moes:
                contagem_esp += torch.stack([m.contagem for m in moes])
            p = estado["passo"]

            if p % t["log_cada"] == 0 or p == total_passos:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = time.time() - t_janela
                mem = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0.0
                log_treino.escrever(passo=p, tokens=estado["tokens"], lr=scheduler.get_last_lr()[0],
                                    loss_treino=(soma_loss / n_loss).item(), loss_aux=(soma_aux / n_loss).item(),
                                    tokens_por_s=tok_janela / dt, mem_pico_mb=mem)
                print(f"passo {p}/{total_passos} | loss {(soma_loss / n_loss).item():.3f} | "
                      f"lr {scheduler.get_last_lr()[0]:.2e} | {tok_janela / dt:,.0f} tok/s | {mem:,.0f} MB")
                soma_loss, soma_aux, n_loss = 0.0, 0.0, 0
                t_janela, tok_janela = time.time(), 0

            if p in pontos_val:          # a cada 10% do treino
                t_aval = time.time()
                m = avaliar(model, val_loader, device, o["amp"], bytes_tok)
                log_val.escrever(passo=p, tokens=estado["tokens"], fracao_treino=p / total_passos,
                                 loss_val=m["loss"], ppl_val=m["ppl"], bpb_val=m["bpb"])
                print(f"  validação: loss {m['loss']:.3f} | ppl {m['ppl']:.1f} | BPB {m['bpb']:.3f}")
                if moes:                 # SEMANA 2 — utilização desde a última avaliação
                    fracoes = contagem_esp / contagem_esp.sum(dim=1, keepdim=True)
                    for c in range(len(moes)):
                        log_esp.escrever(passo=p, camada=c,
                                         **{f"esp_{i}": fracoes[c, i].item() for i in range(n_e)})
                    contagem_esp.zero_()
                t_janela += time.time() - t_aval   # avaliação não entra no tokens/s

            if p % t["checkpoint_cada"] == 0 or p == total_passos:
                estado["tempo_treino"] += time.time() - t_inicio_sessao
                t_inicio_sessao = time.time()
                salvar_checkpoint(ck_path, model, optimizer, scheduler, scaler, estado)

            if p >= total_passos:
                fim = True
                break
        else:
            estado["epoca"] += 1
            estado["lote_na_epoca"] = 0

    # ---- final ----
    estado["tempo_treino"] += time.time() - t_inicio_sessao
    m = avaliar(model, val_loader, device, o["amp"], bytes_tok)
    salvar_final(os.path.join(pasta, "final.pt"), model, cfg)
    with open(os.path.join(pasta, "amostras.txt"), "w", encoding="utf-8") as f:
        f.write(gerar_amostras(model, tokenizer, device, ctx, t["semente"]))
    with open(os.path.join(pasta, "metricas.csv"), newline="") as f:
        linhas = list(csv.DictReader(f))
    vazoes = [float(l["tokens_por_s"]) for l in linhas[1:]] or [float(l["tokens_por_s"]) for l in linhas]
    resumo = {
        "nome": cfg["nome"], "parametros_total": params["total"],
        "parametros_ativos_por_token": params["ativos_por_token"],
        "passos": estado["passo"], "tokens_treino": estado["tokens"],
        "loss_val": m["loss"], "ppl_val": m["ppl"], "bpb_val": m["bpb"],
        # a 1a janela inclui a compilação; por isso fica fora da média
        "tokens_por_s_medio": sum(vazoes) / len(vazoes),
        "mem_pico_mb": max(float(l["mem_pico_mb"]) for l in linhas),
        "tempo_parede_s": estado["tempo_treino"],
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    with open(os.path.join(pasta, "resumo.json"), "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)
    print(json.dumps(resumo, indent=2, ensure_ascii=False))
    return resumo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", default="corpus")
    ap.add_argument("--saida", default="runs")
    ap.add_argument("--max-passos", type=int, default=None, help="só para testes rápidos")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    treinar(carregar_config(args.config), args.data_dir, args.saida, dev, args.max_passos)
