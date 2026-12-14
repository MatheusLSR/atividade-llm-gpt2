"""
modelo.py — GPT-2 do livro (caps. 3 e 4) com as variantes da trilha da pós.

O código segue o GPTModel do livro (llms_from_scratch.ch04) classe por classe,
para que cada componente possa ser explicado na oral. As variantes são ligadas
por chaves da configuração, de modo que o vanilla é exatamente o modelo do livro:

    "atencao":  "livro" (máscara explícita, cap. 3) | "sdpa" (scaled_dot_product_attention)
    "ffn":      "denso" (FeedForward do livro)       | "moe" (Mixture of Experts)
    "posicao":  "aprendida" (pos_emb do livro)      | "rope"

=====================================================================
SEMANA 1 — GPT-2 do livro + FlashAttention via scaled_dot_product_attention
SEMANA 2 — Camada MoE (top-k + loss de balanceamento estilo Switch)
SEMANA 3 — Modificação escolhida: RoPE no lugar do embedding posicional
=====================================================================
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# =====================================================================
# SEMANA 1 — Componentes do GPT-2 do livro (cap. 4)
# =====================================================================
class LayerNorm(nn.Module):
    """LayerNorm do livro: normaliza cada vetor e aplica escala e deslocamento treináveis."""

    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-5
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift


class GELU(nn.Module):
    """GELU com a aproximação por tanh usada no GPT-2 (cap. 4)."""

    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3))))


class FeedForward(nn.Module):
    """FFN do livro: expande para `dim_oculta` (4 x emb_dim no GPT-2), GELU e projeta de volta.

    `dim_oculta` é parâmetro para que os especialistas do MoE (semana 2) sejam
    este mesmo bloco, só com outra largura.
    """

    def __init__(self, emb_dim, dim_oculta):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(emb_dim, dim_oculta),
            GELU(),
            nn.Linear(dim_oculta, emb_dim),
        )

    def forward(self, x):
        return self.layers(x)


# =====================================================================
# SEMANA 3 — RoPE (Su et al., 2021, "RoFormer")
# =====================================================================
# Cada par de dimensões de Q e K é girado por um ângulo proporcional à posição
# (posição * theta_i, com theta_i = base^(-2i/d)). Assim o produto q_m . k_n
# depende só de (m - n): a posição entra como posição *relativa* dentro da
# atenção. V não é girado porque V não participa do produto que define os pesos
# de atenção; ele só é somado com esses pesos.
# Usa a convenção "rotate half" do Llama, a mesma de ch05/07_gpt_to_llama do repositório.
def calcular_rope(dim_cabeca, n_posicoes, base=10_000.0, device=None):
    assert dim_cabeca % 2 == 0, "a dimensão da cabeça precisa ser par para o RoPE"
    inv_freq = 1.0 / (base ** (torch.arange(0, dim_cabeca, 2, device=device).float() / dim_cabeca))
    posicoes = torch.arange(n_posicoes, device=device).float()
    angulos = posicoes[:, None] * inv_freq[None, :]         # (T, d/2)
    angulos = torch.cat([angulos, angulos], dim=-1)          # (T, d)
    return torch.cos(angulos), torch.sin(angulos)


def aplicar_rope(x, cos, sin):
    """x: (batch, cabeças, T, d_cabeça); cos e sin: (T, d_cabeça)."""
    metade = x.shape[-1] // 2
    x1, x2 = x[..., :metade], x[..., metade:]
    girado = torch.cat((-x2, x1), dim=-1)
    return (x * cos + girado * sin).to(x.dtype)


# =====================================================================
# SEMANA 1 — Atenção multi-cabeça causal (cap. 3) + versão SDPA
# =====================================================================
class MultiHeadAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False,
                 atencao="livro", usar_rope=False):
        super().__init__()
        assert d_out % num_heads == 0, "d_out precisa ser divisível por num_heads"
        self.d_out, self.num_heads = d_out, num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.p_dropout = dropout
        self.atencao = atencao
        # Máscara causal do livro: 1 acima da diagonal = posições futuras, que não podem ser vistas.
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1),
                             persistent=False)
        # SEMANA 3 — tabela de senos e cossenos do RoPE (recalculada se T passar do contexto)
        self.usar_rope = usar_rope
        if usar_rope:
            cos, sin = calcular_rope(self.head_dim, context_length)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x):
        b, T, _ = x.shape
        # (b, T, d_out) -> (b, cabeças, T, d_cabeça)
        q = self.W_query(x).view(b, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_key(x).view(b, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_value(x).view(b, T, self.num_heads, self.head_dim).transpose(1, 2)

        # SEMANA 3 — RoPE em Q e K (não em V)
        if self.usar_rope:
            if T > self.rope_cos.shape[0]:  # extrapolação: contexto maior que o do treino
                cos, sin = calcular_rope(self.head_dim, T, device=x.device)
            else:
                cos, sin = self.rope_cos[:T], self.rope_sin[:T]
            q, k = aplicar_rope(q, cos, sin), aplicar_rope(k, cos, sin)

        if self.atencao == "sdpa":
            # SEMANA 1 (otimização) — o PyTorch escolhe o kernel fundido: FlashAttention em
            # GPUs Ampere ou mais novas; na T4 (Turing, sm75) cai no kernel "memory-efficient",
            # que também não materializa a matriz T x T de pesos de atenção.
            contexto = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.p_dropout if self.training else 0.0, is_causal=True)
        else:
            # Versão do livro (cap. 3): materializa a matriz de scores, mascara o futuro com -inf.
            scores = q @ k.transpose(2, 3)
            if T <= self.mask.shape[0]:
                mascara = self.mask.bool()[:T, :T]
            else:
                mascara = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
            scores = scores.masked_fill(mascara, -torch.inf)
            pesos = torch.softmax(scores / self.head_dim ** 0.5, dim=-1)
            pesos = self.dropout(pesos)
            contexto = pesos @ v

        contexto = contexto.transpose(1, 2).contiguous().view(b, T, self.d_out)
        return self.out_proj(contexto)


# =====================================================================
# SEMANA 2 — Mixture of Experts
# =====================================================================
class CamadaMoE(nn.Module):
    """Substitui o FeedForward por `n_especialistas` FFNs e um roteador top-k.

    Para cada token:
      1. o roteador (uma camada linear) dá um logit por especialista;
      2. softmax -> probabilidades; escolhem-se os k especialistas mais prováveis;
      3. as k probabilidades escolhidas são renormalizadas para somar 1
         (como no Mixtral e no Qwen3-MoE);
      4. a saída é a soma das saídas dos k especialistas, ponderada por essas probabilidades.

    Loss auxiliar de balanceamento (Switch Transformer, Fedus et al., 2021, eq. 4):
        L_aux = N * sum_i f_i * P_i
    f_i = fração das atribuições (token, slot do top-k) que foram para o especialista i
    P_i = probabilidade média que o roteador deu ao especialista i
    O mínimo, 1, acontece com distribuição uniforme. Sem ela, o roteador tende a
    mandar quase tudo para poucos especialistas (colapso): os mais escolhidos
    treinam mais, ficam melhores e passam a ser ainda mais escolhidos.
    f_i não tem gradiente (vem de um argmax); o gradiente passa por P_i.
    """

    def __init__(self, emb_dim, n_especialistas, top_k, dim_especialista):
        super().__init__()
        self.n_especialistas, self.top_k = n_especialistas, top_k
        self.roteador = nn.Linear(emb_dim, n_especialistas, bias=False)
        self.especialistas = nn.ModuleList(
            [FeedForward(emb_dim, dim_especialista) for _ in range(n_especialistas)])
        # Preenchidos a cada forward, lidos pelo loop de treino e pela análise:
        self.loss_aux = None          # escalar
        self.contagem = None          # quantas atribuições cada especialista recebeu no lote
        self.ultima_escolha = None    # (n_tokens, top_k) índices escolhidos

    def forward(self, x):
        b, T, d = x.shape
        xs = x.reshape(-1, d)
        logits = self.roteador(xs).float()                     # roteamento em fp32, mais estável
        probs = torch.softmax(logits, dim=-1)                  # (N, E)
        pesos, escolhidos = probs.topk(self.top_k, dim=-1)     # (N, k)
        pesos = pesos / pesos.sum(dim=-1, keepdim=True)

        # Loss de balanceamento (Switch)
        atribuicoes = F.one_hot(escolhidos, self.n_especialistas).sum(dim=1).float()  # (N, E)
        f = atribuicoes.mean(dim=0) / self.top_k
        P = probs.mean(dim=0)
        self.loss_aux = self.n_especialistas * torch.sum(f * P)
        self.contagem = atribuicoes.sum(dim=0).detach()
        self.ultima_escolha = escolhidos.detach()

        # Despacho: cada especialista processa só os tokens que o escolheram.
        saida = torch.zeros_like(xs)
        for e, especialista in enumerate(self.especialistas):
            idx_token, slot = torch.where(escolhidos == e)
            y = especialista(xs[idx_token]) * pesos[idx_token, slot].unsqueeze(-1)
            saida.index_add_(0, idx_token, y.to(saida.dtype))
        return saida.view(b, T, d)


# =====================================================================
# SEMANA 1 — Bloco Transformer e GPTModel (cap. 4), com as variantes plugáveis
# =====================================================================
class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.att = MultiHeadAttention(
            d_in=cfg["emb_dim"], d_out=cfg["emb_dim"], context_length=cfg["context_length"],
            num_heads=cfg["n_heads"], dropout=cfg["drop_rate"], qkv_bias=cfg["qkv_bias"],
            atencao=cfg.get("atencao", "livro"), usar_rope=(cfg.get("posicao", "aprendida") == "rope"))
        if cfg.get("ffn", "denso") == "moe":   # SEMANA 2
            self.ff = CamadaMoE(cfg["emb_dim"], cfg["n_especialistas"], cfg["top_k"],
                                cfg["dim_especialista"])
        else:
            self.ff = FeedForward(cfg["emb_dim"], cfg.get("dim_ffn", 4 * cfg["emb_dim"]))
        self.norm1 = LayerNorm(cfg["emb_dim"])
        self.norm2 = LayerNorm(cfg["emb_dim"])
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])

    def forward(self, x):
        # Pre-LayerNorm + conexão residual, como no livro
        atalho = x
        x = self.drop_shortcut(self.att(self.norm1(x)))
        x = x + atalho
        atalho = x
        x = self.drop_shortcut(self.ff(self.norm2(x)))
        return x + atalho


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = dict(cfg)
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.usar_pos_emb = cfg.get("posicao", "aprendida") == "aprendida"
        if self.usar_pos_emb:  # com RoPE (semana 3) não há embedding posicional absoluto
            self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)
        self.loss_aux = None

    def camadas_moe(self):
        return [b.ff for b in self.trf_blocks if isinstance(b.ff, CamadaMoE)]

    def forward(self, in_idx):
        b, T = in_idx.shape
        x = self.tok_emb(in_idx)
        if self.usar_pos_emb:
            x = x + self.pos_emb(torch.arange(T, device=in_idx.device))
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        logits = self.out_head(self.final_norm(x))
        # SEMANA 2 — média da loss auxiliar das camadas MoE (lida pelo loop de treino)
        moes = self.camadas_moe()
        if moes:
            self.loss_aux = torch.stack([m.loss_aux for m in moes]).mean()
        return logits   # mesma interface do livro: forward devolve só os logits


# =====================================================================
# Contagem de parâmetros (total e ativos por token)
# =====================================================================
def contar_parametros(model):
    total = sum(p.numel() for p in model.parameters())
    inativos = 0
    for moe in model.camadas_moe():
        por_especialista = sum(p.numel() for p in moe.especialistas[0].parameters())
        inativos += (moe.n_especialistas - moe.top_k) * por_especialista
    return {"total": total, "ativos_por_token": total - inativos}


# =====================================================================
# Geração de texto (generate do cap. 5: temperatura + top-k)
# =====================================================================
@torch.no_grad()
def gerar(model, idx, max_novos_tokens, contexto, temperatura=0.0, top_k=None, eos_id=None):
    model.eval()
    for _ in range(max_novos_tokens):
        logits = model(idx[:, -contexto:])[:, -1, :].float()
        if top_k is not None:
            limiar = torch.topk(logits, top_k).values[:, -1:]
            logits = torch.where(logits < limiar, torch.full_like(logits, -torch.inf), logits)
        if temperatura > 0.0:
            proximo = torch.multinomial(torch.softmax(logits / temperatura, dim=-1), num_samples=1)
        else:
            proximo = torch.argmax(logits, dim=-1, keepdim=True)
        if eos_id is not None and (proximo == eos_id).all():
            break
        idx = torch.cat((idx, proximo), dim=1)
    return idx
