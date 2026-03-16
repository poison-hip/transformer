import torch
import torch.nn as nn
import math


class Embedding(nn.Module):
    def __init__(self, vocal_size, d_model):
        super().__init__()
        self.vocal_size = vocal_size
        self.d_model = d_model
        self.embeded = nn.Embedding(self.vocal_size, self.d_model)

    def forward(self, x):
        return self.embeded(x) * math.sqrt(self.d_model)

class PositionEmbeding(nn.Module):
    def __init__(self , d_model, max_len=5000):
        super().__init__()
        self.max_len = max_len
        self.d_model = d_model
        self.position = torch.arange(0, max_len).float().unsqueeze(1)
        self.div_trem = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(1000)/d_model))
        self.pe = torch.zeros(max_len, d_model)

        self.pe[:, 0:2] = math.sin(self.position * self.div_trem)
        self.pe[:, 1:2] = math.cos(self.position * self.div_trem)
        self.pe.unsqueeze(0)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]
    

def attention(query, key, value, mask=None, dropout=0.1):
    score = query @ key.transpose(-2, -1) / math.sqrt(query.size(-1))
    if mask:
        mask = score.masked_fill(mask==0, float("inf"))
    atten = nn.Softmax(score)
    if dropout:
        atten = nn.Dropout(atten,dropout)

    return mask

class MutiHeadAttention(nn.Module):
    def __init__(self, query, key, value, masked, dropout=0.1):
        super().__init__()
        self.d_model = query.size(-1)
        assert query % self.d_model == 0
        self.d_h = query // self.d_model

        self.linear_q = nn.Linear(self.d_model, self.d_model)
        self.linear_k = nn.Linear(self.d_model, self.d_model)
        self.linear_v = nn.Linear(self.d_model, self.d_model)
        self.linear_out = nn.Linear(self.d_model, self.d_model)

    def forward(self, query, key, value, mask, dropout):
        batch_size = query.size(0)

        def transform(x, linear):
            x = linear(self.d_model, self.d_model)
            return x.view(batch_size, -1, self.d_h, self.d_model).transpose(1, 2)
        
        query = transform(query, self.linear_q)
        key = transform(key, self.linear_k)
        value = transform(value, self.linear_v)
        out = attention(query, key, value, mask=None)
        out = transform(out, self.linear_out)

        return out.transpose(1,2).contigious().view(batch_size, -1, self.d_h, self.d_model)

class FeedForward(nn.Module):
    def __init__(self, d_module, d_diff, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_module, d_diff),
            nn.ReLU(d_diff),
            nn.Linear(d_diff),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        return self.net(x)
    
