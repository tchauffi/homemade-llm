import torch
import torch.nn as nn
from torch.nn import functional as F

class MaskedAttention(nn.Module):
    def __init__(self, d_in, d_out, context_length, causal=False, bias=False, dropout=0.):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=bias)
        self.W_key = nn.Linear(d_in, d_out, bias=bias)
        self.W_value = nn.Linear(d_in, d_out, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.causal = causal
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        q = self.W_query(x)
        k = self.W_key(x)
        v = self.W_value(x)

        att: torch.Tensor = q @ k.transpose(1, 2)
        if self.causal:
            att.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        out = att @ v
        return out


if __name__ == "__main__":
    a = torch.ones(2, 4, 5)
    a = a.chunk(4, 2)
    print(a)
    att = MaskedAttention(4, 4, 200, True)
    x = torch.randn(2, 3, 4)
    out = att(x)
    print(out.shape)
