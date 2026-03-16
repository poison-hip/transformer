import torch 
import torch.nn as nn
import math

class Embeddings(nn.Module):
    def __init__(self, vocal_size, d_model):
        super().__init__()
        self.embeded = nn.Embedding(vocal_size, d_model)  
        self.d_model = d_model

    def forward(self, x):
        return self.embeded(x) * math.sqrt(self.d_model)
    
class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        self.pe = torch.zeros(max_len, d_model)
        self.position = torch.arange(0, max_len).float().unsqueeze(1)
        self.div_trem = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(1000)/d_model))

        self.pe[:, 0::2] = torch.sin(self.position * self.div_trem)
        self.pe[:, 1::2] = torch.cos(self.position * self.div_trem)
        self.pe = self.pe.unsqueeze(0)  

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]
    
def attention(query, key, value, mask=None, dropout=None):
    d_k = query.size(-1)      #[B, L, D]
    score = query @ key.transpose(-2, -1) / math.sqrt(d_k)   #[B, D, L]
    if mask:
        score = score.masked_fill(mask==0, float("-inf"))

    atten = nn.Softmax(score)

    if dropout:
        atten = nn.Dropout(atten)

    return atten @ value, atten
    
class MutiHeadAttention(nn.Module):
    def __init__(self, query, key, value, head, dropout=0.1):
        super().__init__()
        self.d_module = query.size(-1)
        assert self.d_module % head == 0
        self.d_h = self.d_module // head

        self.linear_q = nn.Linear(self.d_module, self.d_module)
        self.linear_k = nn.Linear(self.d_module, self.d_module)
        self.linear_v = nn.Linear(self.d_module, self.d_module)
        self.linear_out = nn.Linear(self.d_module, self.d_module)

    def forward(self, x, query, key, value, mask, dropout=0.1):
        batch_size = query.size(0)

        def transform(self, x, linear):
            x = linear(x)
            x = x.view(batch_size, -1, self.d_h, self.d_module).transpose(1, 2) 

        query = transform(query, self.linear_q)
        key = transform(key, self.linear_k)
        value = transform(value, self.linear_v)
        out_put, _ = attention(query,key,value,mask, dropout)
        out_put = out_put.transpose(1,2).contiguous().view(batch_size, -1, self.d_h, self.d_module)

        return self.linear_out(out_put)
    
class FeedForward(nn.Module):
    def __init__(self, d_module, d_diff, dropout = 0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_module, d_diff),
            nn.ReLU(d_diff),
            nn.Linear(d_diff),
            nn.Dropout(dropout)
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
    def __init__(self, d_module, self_atten, feed_forward, dropout):
        super().__init__()
        self.feed_forward = feed_forward
        self.self_atten = self_atten
        self.sublayer = nn.ModuleList(
            [
            AddNorm(d_module,dropout),
            AddNorm(d_module,dropout)
            ]
        )

    def forward(self, x, mask):
        x = self.sublayer[0](x, lambda y : self.self_atten(y,y,y,mask))
        x = self.sublayer[1](x, self.feed_forward)
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_module, self_atten, cross_atten, feed_forward, dropout):
        super().__init__()
        self.self_atten = self_atten
        self.cross_atten = cross_atten
        self.feed_ward = feed_forward
        self.sublayer = nn.ModuleList(
            [
            AddNorm(d_module,dropout),
            AddNorm(d_module,dropout),
            AddNorm(d_module,dropout)
            ]
        )

    def forward(self, x, memory, src_masker, tag_masked):
        x = self.sublayer[0](x, lambda y : self.self_atten(y, y, y, tag_masked))
        x = self.sublayer[1](x, lambda y, m : self.cross_atten(y, m, m, src_masker))
        x = self.sublayer[2](x, self.feed_ward)
        return x
    
class Transformer(nn.Module):
    def __init__(self, vocab, tag_vocab, d_model=512, max_len=2048, N=6, dropout=0.1):
        super().__init__()
        self.src_embed = Embeddings(vocab, d_model)
        self.tag_embed = Embeddings(vocab, d_model)

        atten = lambda : MutiHeadAttention()
        ff = lambda : FeedForward()

        self.Encoder = nn.Sequential(
            EncoderLayer(d_model, atten(), ff(), dropout) for _ in range(N)
        )
        self.Decoder = nn.Sequential(  
            DecoderLayer(d_model, atten(), atten(), ff(), dropout) for _ in range(N)
        )

        self.out = nn.Linear(d_model, tag_vocab)
        self.softmax = nn.Softmax(d_model)

    def encoder(self, x, mask=None):
        x = self.src_embed(x)
        for layer in self.Encoder:
            x = layer(x, mask)
        return x
    
    def decoder(self, x, memory, src_mask, tag_mask):
        x = self.tag_embed(x)
        for layer in self.Decoder:
            x = layer(x, memory, src_mask, tag_mask)
        return x
    
    def forward(self, x, tag, src_mask, tag_mask,):
        memory = self.encoder(x)
        tag = self.decoder(tag, memory, src_mask, tag_mask)
        return self.softmax(self.out(tag))
