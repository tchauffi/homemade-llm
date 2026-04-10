import torch
import torch.nn as nn
from torch.nn import functional as F

class CausalAttention(nn.Module):
    def __init__(self, d_in: int, d_out: int, context_length: int, causal:bool=False, bias:bool=False, dropout:float=0.):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=bias)
        self.W_key = nn.Linear(d_in, d_out, bias=bias)
        self.W_value = nn.Linear(d_in, d_out, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.causal = causal
        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

        # KV caching
        self.register_buffer("k_caching", None, persistent=False)
        self.register_buffer("v_caching", None, persistent=False)

    def forward(self, x, use_caching=False):
        b, num_tokens, d_in = x.shape
        q = self.W_query(x)
        k = self.W_key(x)
        v = self.W_value(x)

        if use_caching:
            if self.k_caching is None or self.v_caching is None:
                self.k_caching = k
                self.v_caching = v
            else:
                self.k_caching = torch.cat([self.k_caching, k], dim=1)
                self.v_caching = torch.cat([self.v_caching, v], dim=1)

            k, v = self.k_caching, self.v_caching

        att: torch.Tensor = q @ k.transpose(1, 2) / torch.sqrt(torch.tensor(k.shape[-1], dtype=k.dtype))
        if self.causal:
            k_tokens = k.shape[1]
            att.masked_fill_(self.mask.bool()[k_tokens - num_tokens:k_tokens, :k_tokens], -torch.inf)
        att = F.softmax(att, dim=-1)
        att = self.dropout(att)
        out = att @ v
        return out
    
    def reset_cache(self):
        self.k_caching = None
        self.v_caching = None

class MultiHeadAttention(nn.Module):
    def __init__(self, 
        d_in: int, 
        d_out: int, 
        nb_heads: int ,
        context_length: int, causal:bool=False, bias:bool=False, dropout:float=0.
        ):
        super().__init__()
        assert d_out % nb_heads == 0 , "d_out must be divisible by nb_heads"
        self.head_dim = d_out // nb_heads
        self.nb_heads = nb_heads

        self.W_query = nn.Linear(d_in, d_out, bias=bias)
        self.W_key = nn.Linear(d_in, d_out, bias=bias)
        self.W_value = nn.Linear(d_in, d_out, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.causal = causal
        

        self.W_out = nn.Linear(d_out, d_out)

        self.register_buffer("mask", torch.triu(torch.ones(context_length, context_length), diagonal=1))

        # KV caching
        self.register_buffer("k_caching", None, persistent=False)
        self.register_buffer("v_caching", None, persistent=False)


    def forward(self, x, use_caching=False):
        b, num_tokens, d_in = x.shape
        q: torch.Tensor = self.W_query(x)
        k: torch.Tensor = self.W_key(x)
        v: torch.Tensor = self.W_value(x)

        q = q.view(b, num_tokens, self.nb_heads, self.head_dim)
        k = k.view(b, num_tokens, self.nb_heads, self.head_dim)
        v = v.view(b, num_tokens, self.nb_heads, self.head_dim)

        # We want our query, key and value to have shape [b, nb_heads, num_tokens, head_dim] for the attention computation
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if use_caching:
            if self.k_caching is not None and self.v_caching is not None:
                k = torch.cat([self.k_caching, k], dim=2)
                v = torch.cat([self.v_caching, v], dim=2)

            self.k_caching = k
            self.v_caching = v

        att_scores = q @ k.transpose(2, 3) / torch.sqrt(torch.tensor(self.head_dim, dtype=k.dtype))
        if self.causal:
            k_tokens = k.shape[2]
            att_scores.masked_fill_(self.mask.bool()[k_tokens - num_tokens:k_tokens, :k_tokens], -torch.inf)
        att_weights = F.softmax(att_scores, dim=-1)
        att_weights = self.dropout(att_weights)
        att_output = att_weights @ v  # [b, nb_heads, num_tokens, head_dim]
        att_output = att_output.transpose(1, 2).contiguous().view(b, num_tokens, self.nb_heads * self.head_dim)  # [b, num_tokens, d_out]
        out = self.W_out(att_output)
        return out
    
    def reset_cache(self):
        self.k_caching = None
        self.v_caching = None

if __name__ == "__main__":
    att = MultiHeadAttention(4, 6*4, 6, 200, True)
    x = torch.randn(2, 3, 4)
    out = att(x)
    print(out.shape)
