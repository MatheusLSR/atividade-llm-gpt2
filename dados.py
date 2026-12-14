"""
dados.py — tokenizador, pré-tokenização, Dataset e DataLoaders.

=====================================================================
SEMANA 1 — infraestrutura de dados
=====================================================================
É o código do notebook `atividade1_inicio.ipynb` (seções 3 a 6 e 9) passado
para um módulo, para que treino.py, benchmark.py, evaluate.py e os demais
scripts usem exatamente os mesmos dados. Duas mudanças em relação ao notebook:

1. O DataLoader usa um *batch sampler* retomável (AmostradorRetomavel): a ordem
   dos lotes de cada época é fixada pela semente, e retomar um treino é só
   começar a época a partir do lote k, sem ler os k lotes anteriores
   (o notebook fazia islice, que lê e descarta os lotes já vistos).
2. Os bytes de cada token são contados pelos bytes reais do token BPE
   (ver `bytes_por_token`), e não decodificando token a token.
"""
import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from tokenizers import Tokenizer

SEP = "\n<|endoftext|>\n"  # separador de documentos nos arquivos .txt do corpus


# ---------------------------------------------------------------------
# SEMANA 1 — Tokenizador de referência (16k) com a interface do tiktoken
# ---------------------------------------------------------------------
class TokenizadorUFCG:
    """Envolve o tokenizador da Hugging Face com a interface do tiktoken usada no livro."""

    def __init__(self, caminho):
        self.tok = Tokenizer.from_file(caminho)
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        self.n_vocab = self.tok.get_vocab_size()

    def encode(self, texto, allowed_special=None):
        # <|endoftext|> já é reconhecido como token especial pelo tokenizer.json
        return self.tok.encode(texto).ids

    def encode_batch(self, textos):
        return [e.ids for e in self.tok.encode_batch(textos)]

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)


def bytes_por_token(tokenizer):
    """Número de bytes UTF-8 que cada token do vocabulário representa.

    No BPE em nível de byte (estilo GPT-2) cada caractere da string do token é
    um byte do texto original, então len(id_to_token(i)) é o número exato de
    bytes. Decodificar token a token (como no notebook inicial) conta 3 bytes
    para tokens que guardam só um pedaço de um caractere acentuado, porque o
    pedaço vira o caractere de substituição "�".
    O <|endoftext|> conta 1 byte (uma quebra de linha), como no notebook.
    """
    n = torch.tensor([len(tokenizer.tok.id_to_token(i)) for i in range(tokenizer.n_vocab)])
    n[tokenizer.eot_id] = 1
    return n


# ---------------------------------------------------------------------
# SEMANA 1 — Pré-tokenização (uma vez só, salva em .npy)
# ---------------------------------------------------------------------
def ler_documentos(caminho_txt):
    with open(caminho_txt, encoding="utf-8") as f:
        return [d for d in f.read().split(SEP) if d.strip()]


def tokenizar_documentos(docs, tokenizer, tamanho_lote=1000):
    """Cada documento é codificado separadamente e recebe <|endoftext|> no fim."""
    pedacos = []
    for i in range(0, len(docs), tamanho_lote):
        for ids in tokenizer.encode_batch(docs[i:i + tamanho_lote]):
            pedacos.append(np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16))
    return np.concatenate(pedacos)  # 16k de vocabulário cabe em uint16


def pre_tokenizar(nome, data_dir, cache_dir, tokenizer):
    os.makedirs(cache_dir, exist_ok=True)
    destino = os.path.join(cache_dir, f"{nome}_ids.npy")
    if os.path.exists(destino):
        return np.load(destino)
    tokens = tokenizar_documentos(ler_documentos(os.path.join(data_dir, f"{nome}.txt")), tokenizer)
    np.save(destino, tokens)
    return tokens


def carregar_tudo(data_dir, cache_dir):
    tokenizer = TokenizadorUFCG(os.path.join(data_dir, "tokenizer_16k", "tokenizer.json"))
    train_ids = pre_tokenizar("train", data_dir, cache_dir, tokenizer)
    val_ids = pre_tokenizar("val", data_dir, cache_dir, tokenizer)
    return tokenizer, train_ids, val_ids


# ---------------------------------------------------------------------
# SEMANA 1 — Dataset: janela deslizante do GPTDatasetV1 do livro, sob demanda
# ---------------------------------------------------------------------
class GPTDatasetTokens(Dataset):
    """Mesmas janelas do GPTDatasetV1 (cap. 2), recortadas de um array de ids."""

    def __init__(self, token_ids, max_length, stride):
        self.ids = torch.from_numpy(np.asarray(token_ids).astype(np.int64))
        self.max_length, self.stride = max_length, stride
        self.n = len(range(0, len(token_ids) - max_length, stride))

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        i = idx * self.stride
        x = self.ids[i:i + self.max_length]
        y = self.ids[i + 1:i + self.max_length + 1]  # alvo = entrada deslocada 1 posição
        return x, y


# ---------------------------------------------------------------------
# SEMANA 1 — DataLoader com ordem reprodutível e retomada no meio da época
# ---------------------------------------------------------------------
class AmostradorRetomavel(Sampler):
    """Gera os lotes de uma época numa ordem fixada por (semente, época).

    `pular` descarta os primeiros lotes da época: é assim que o treino retoma
    exatamente do lote em que o checkpoint foi salvo.
    """

    def __init__(self, n_exemplos, batch_size, semente, epoca=0, pular=0,
                 embaralhar=True, drop_last=True):
        self.n, self.bs = n_exemplos, batch_size
        self.semente, self.epoca, self.pular = semente, epoca, pular
        self.embaralhar, self.drop_last = embaralhar, drop_last

    def _todos_os_lotes(self):
        if self.embaralhar:
            g = torch.Generator().manual_seed(self.semente + self.epoca)
            ordem = torch.randperm(self.n, generator=g)
        else:
            ordem = torch.arange(self.n)
        lotes = list(torch.split(ordem, self.bs))
        if self.drop_last and len(lotes) and len(lotes[-1]) < self.bs:
            lotes = lotes[:-1]
        return lotes

    def __iter__(self):
        for lote in self._todos_os_lotes()[self.pular:]:
            yield lote.tolist()

    def __len__(self):
        n_lotes = self.n // self.bs if self.drop_last else -(-self.n // self.bs)
        return max(0, n_lotes - self.pular)


def lotes_por_epoca(token_ids, batch_size, max_length):
    return len(GPTDatasetTokens(token_ids, max_length, max_length)) // batch_size


def criar_dataloader(token_ids, batch_size=64, max_length=256, stride=None, embaralhar=True,
                     drop_last=True, semente=123, epoca=0, pular=0, num_workers=2, pin_memory=None):
    """Equivalente ao create_dataloader_v1 do livro, com ids já tokenizados.

    stride = max_length (padrão) => janelas sem sobreposição: cada token é visto
    uma vez por época, que é o orçamento da atividade.
    """
    stride = stride or max_length
    ds = GPTDatasetTokens(token_ids, max_length, stride)
    amostrador = AmostradorRetomavel(len(ds), batch_size, semente, epoca, pular, embaralhar, drop_last)
    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    # generator próprio: sem ele, cada DataLoader novo sorteia a semente dos workers do gerador
    # global do torch, e a retomada mudaria as máscaras de dropout em relação ao treino contínuo.
    gerador = torch.Generator().manual_seed(semente + epoca)
    return DataLoader(ds, batch_sampler=amostrador, num_workers=num_workers, pin_memory=pin_memory,
                      generator=gerador)
