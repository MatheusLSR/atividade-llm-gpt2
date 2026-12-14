"""
testes.py — testes de correção (rodar antes de cada treino longo).

    python testes.py

Cada teste indica a semana em que o componente entra. Roda em CPU em poucos segundos.
"""
import copy
import torch
import torch.nn.functional as F

import dados
from modelo import GPTModel, CamadaMoE, MultiHeadAttention, contar_parametros, calcular_rope, aplicar_rope

BASE = {"vocab_size": 16000, "context_length": 256, "emb_dim": 256, "n_heads": 4, "n_layers": 4,
        "drop_rate": 0.0, "qkv_bias": False, "ffn": "denso", "dim_ffn": 1024, "posicao": "aprendida",
        "atencao": "livro"}
MOE_ATIVOS = dict(BASE, ffn="moe", n_especialistas=8, top_k=2, dim_especialista=512)
MOE_TOTAIS = dict(BASE, ffn="moe", n_especialistas=8, top_k=2, dim_especialista=128)
ROPE = dict(BASE, posicao="rope")


def teste(f):
    f()
    print("OK -", f.__name__)
    return f


# ----------------------------- SEMANA 1 -----------------------------
@teste
def semana1_formatos_e_parametros():
    m = GPTModel(BASE)
    x = torch.randint(0, 16000, (2, 256))
    assert m(x).shape == (2, 256, 16000)
    p = contar_parametros(m)
    assert p["total"] == 11_414_016 == p["ativos_por_token"], p   # mesmo número do notebook inicial


@teste
def semana1_mascara_causal():
    """Mudar o token t não pode alterar os logits das posições < t (as duas atenções)."""
    for atencao in ["livro", "sdpa"]:
        torch.manual_seed(0)
        m = GPTModel(dict(BASE, atencao=atencao)).eval()
        x = torch.randint(0, 16000, (1, 64))
        x2 = x.clone(); x2[0, 40] = (x[0, 40] + 1) % 16000
        with torch.no_grad():
            a, b = m(x), m(x2)
        assert torch.allclose(a[0, :40], b[0, :40], atol=1e-5), atencao
        assert not torch.allclose(a[0, 40:], b[0, 40:], atol=1e-5), atencao


@teste
def semana1_sdpa_igual_ao_livro():
    torch.manual_seed(0)
    m1 = GPTModel(BASE).eval()
    m2 = GPTModel(dict(BASE, atencao="sdpa")).eval()
    m2.load_state_dict(m1.state_dict())
    x = torch.randint(0, 16000, (2, 128))
    with torch.no_grad():
        assert torch.allclose(m1(x), m2(x), atol=1e-4)


@teste
def semana1_loss_inicial():
    torch.manual_seed(123)
    m = GPTModel(BASE).eval()
    x = torch.randint(0, 16000, (4, 256))
    with torch.no_grad():
        loss = F.cross_entropy(m(x).flatten(0, 1), x.flatten()).item()
    assert abs(loss - 9.68) < 0.6, loss   # ≈ ln(16000)


@teste
def semana1_dataset_e_retomada():
    ids = torch.arange(10_000).numpy()
    ds = dados.GPTDatasetTokens(ids, 64, 64)
    x, y = ds[3]
    assert torch.equal(x[1:], y[:-1]) and x[0].item() == 192
    completo = list(dados.AmostradorRetomavel(len(ds), 8, semente=123, epoca=0))
    retomado = list(dados.AmostradorRetomavel(len(ds), 8, semente=123, epoca=0, pular=5))
    assert completo[5:] == retomado            # retomar = mesma ordem, a partir do lote 5
    outra_epoca = list(dados.AmostradorRetomavel(len(ds), 8, semente=123, epoca=1))
    assert outra_epoca != completo              # cada época tem sua própria ordem


# ----------------------------- SEMANA 2 -----------------------------
@teste
def semana2_moe_parametros():
    """Treino 2: mesmos parâmetros ATIVOS; treino 3: mesmos parâmetros TOTAIS (diferença < 0,2%: roteador e vieses extras)."""
    v = contar_parametros(GPTModel(BASE))["total"]
    a = contar_parametros(GPTModel(MOE_ATIVOS))
    t = contar_parametros(GPTModel(MOE_TOTAIS))
    assert abs(a["ativos_por_token"] - v) / v < 2e-3, (a, v)
    assert abs(t["total"] - v) / v < 2e-3, (t, v)
    assert a["total"] > 1.15 * v and t["ativos_por_token"] < 0.9 * v


@teste
def semana2_moe_roteamento():
    torch.manual_seed(0)
    moe = CamadaMoE(32, n_especialistas=4, top_k=2, dim_especialista=16)
    x = torch.randn(3, 10, 32)
    y = moe(x)
    assert y.shape == x.shape
    assert moe.contagem.sum().item() == 3 * 10 * 2           # cada token vai a exatamente 2 especialistas
    # A saída é a combinação ponderada dos 2 especialistas escolhidos (conferência token a token)
    xs = x.reshape(-1, 32)
    probs = torch.softmax(moe.roteador(xs), -1)
    w, idx = probs.topk(2, -1); w = w / w.sum(-1, keepdim=True)
    esperado = torch.stack([sum(w[n, j] * moe.especialistas[idx[n, j]](xs[n]) for j in range(2))
                            for n in range(xs.shape[0])])
    assert torch.allclose(y.reshape(-1, 32), esperado, atol=1e-5)
    # Loss de balanceamento: 1 quando o roteamento é uniforme, maior quando concentrado
    with torch.no_grad():
        moe.roteador.weight.zero_()
    moe(x)
    assert abs(moe.loss_aux.item() - 1.0) < 1e-5
    with torch.no_grad():
        moe.roteador.weight.zero_(); moe.roteador.weight[0] = 5.0; moe.roteador.weight[1] = 4.0
    moe(x.abs())
    assert moe.loss_aux.item() > 1.5


@teste
def semana2_moe_gradiente_no_roteador():
    torch.manual_seed(0)
    m = GPTModel(dict(MOE_TOTAIS, n_layers=2, emb_dim=64, n_heads=2, dim_especialista=32, vocab_size=100))
    x = torch.randint(0, 100, (2, 16))
    loss = F.cross_entropy(m(x).flatten(0, 1), x.flatten()) + 0.01 * m.loss_aux
    loss.backward()
    for moe in m.camadas_moe():
        assert moe.roteador.weight.grad is not None and moe.roteador.weight.grad.abs().sum() > 0


# ----------------------------- SEMANA 3 -----------------------------
@teste
def semana3_rope_posicao_relativa():
    """q_m . k_n depende só de m - n."""
    cos, sin = calcular_rope(16, 64)
    q, k = torch.randn(16), torch.randn(16)
    def prod(m, n):
        return (aplicar_rope(q.view(1, 1, 1, 16), cos[m:m + 1], sin[m:m + 1]) *
                aplicar_rope(k.view(1, 1, 1, 16), cos[n:n + 1], sin[n:n + 1])).sum()
    assert torch.allclose(prod(10, 3), prod(40, 33), atol=1e-4)
    assert not torch.allclose(prod(10, 3), prod(10, 5), atol=1e-4)


@teste
def semana3_rope_modelo():
    m = GPTModel(ROPE).eval()
    assert not hasattr(m, "pos_emb")
    assert contar_parametros(m)["total"] == 11_414_016 - 256 * 256   # sem a tabela de posições
    with torch.no_grad():
        assert m(torch.randint(0, 16000, (1, 1024))).shape == (1, 1024, 16000)   # extrapola
    # causalidade continua valendo com RoPE
    x = torch.randint(0, 16000, (1, 64)); x2 = x.clone(); x2[0, 30] += 1
    with torch.no_grad():
        assert torch.allclose(m(x)[0, :30], m(x2)[0, :30], atol=1e-5)


print("\nTodos os testes passaram.")
