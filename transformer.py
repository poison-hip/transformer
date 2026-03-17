import math

import torch
import torch.nn as nn


class Embeddings(nn.Module):
    def __init__(self, vocab_size, d_model):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, : x.size(1)]


def attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)
    scores = query @ key.transpose(-2, -1) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))

    attn = torch.softmax(scores, dim=-1)

    if dropout is not None:
        attn = dropout(attn)

    return attn @ value, attn


class MutiHeadAttention(nn.Module):
    def __init__(self, d_model, head, dropout=0.1):
        super().__init__()
        assert d_model % head == 0

        self.d_model = d_model
        self.head = head
        self.d_h = d_model // head

        self.linear_q = nn.Linear(d_model, d_model)
        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, mask=None):
        batch_size = query.size(0)

        def transform(x, linear):
            x = linear(x)
            return x.view(batch_size, -1, self.head, self.d_h).transpose(1, 2)

        query = transform(query, self.linear_q)
        key = transform(key, self.linear_k)
        value = transform(value, self.linear_v)

        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)

        output, _ = attention(query, key, value, mask, self.dropout)
        output = output.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return self.linear_out(output)


class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x):
        return self.net(x)


class AddNorm(nn.Module):
    def __init__(self, size, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x)))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, feed_forward, dropout):
        super().__init__()
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = nn.ModuleList(
            [AddNorm(d_model, dropout), AddNorm(d_model, dropout)]
        )

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda y: self.self_attn(y, y, y, mask))
        x = self.sublayer[1](x, self.feed_forward)
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, self_attn, cross_attn, feed_forward, dropout):
        super().__init__()
        self.self_attn = self_attn
        self.cross_attn = cross_attn
        self.feed_forward = feed_forward
        self.sublayer = nn.ModuleList(
            [
                AddNorm(d_model, dropout),
                AddNorm(d_model, dropout),
                AddNorm(d_model, dropout),
            ]
        )

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.sublayer[0](x, lambda y: self.self_attn(y, y, y, tgt_mask))
        x = self.sublayer[1](x, lambda y: self.cross_attn(y, memory, memory, src_mask))
        x = self.sublayer[2](x, self.feed_forward)
        return x


class Transformer(nn.Module):
    def __init__(
        self,
        vocab,
        tag_vocab,
        d_model=512,
        max_len=2048,
        N=6,
        head=8,
        d_ff=2048,
        dropout=0.1,
    ):
        super().__init__()
        self.src_embed = Embeddings(vocab, d_model)
        self.tag_embed = Embeddings(tag_vocab, d_model)
        self.src_positionembed = PositionalEmbedding(d_model, max_len)
        self.tag_positionembed = PositionalEmbedding(d_model, max_len)

        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model,
                    MutiHeadAttention(d_model, head, dropout),
                    FeedForward(d_model, d_ff, dropout),
                    dropout,
                )
                for _ in range(N)
            ]
        )
        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(
                    d_model,
                    MutiHeadAttention(d_model, head, dropout),
                    MutiHeadAttention(d_model, head, dropout),
                    FeedForward(d_model, d_ff, dropout),
                    dropout,
                )
                for _ in range(N)
            ]
        )

        self.out = nn.Linear(d_model, tag_vocab)

    def encoder(self, x, mask=None):
        x = self.src_positionembed(self.src_embed(x))
        for layer in self.encoder_layers:
            x = layer(x, mask)
        return x

    def decoder(self, x, memory, src_mask=None, tag_mask=None):
        x = self.tag_positionembed(self.tag_embed(x))
        for layer in self.decoder_layers:
            x = layer(x, memory, src_mask, tag_mask)
        return x

    def forward(self, x, tag, src_mask=None, tag_mask=None):
        memory = self.encoder(x, src_mask)
        tag = self.decoder(tag, memory, src_mask, tag_mask)
        return self.out(tag)
