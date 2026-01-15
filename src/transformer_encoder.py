import math
import torch
import torch.nn as nn


class InputEmbedding(nn.Module):
    def __init__(self, vocab_size, d_model): # d_model: embedding dimension = num_heads X head_dimension
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.embedding = nn.Embedding(vocab_size, d_model)


    def forward(self, x):
        return self.embedding(x) * math.sqrt(self.d_model)
    

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len, dropout):
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.dropout = nn.Dropout(dropout)

        # create a matrix of shape (max_len, d_model) to hold the positional encodings
        pe = torch.zeros(max_len, d_model)
        # create a vector of shape (max_len, 1) to hold the position indices
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        # apply sin to even positions
        pe[:, 0::2] = torch.sin(position * div_term)
        # apply cos to odd positions
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # shape (1, max_len, d_model) 

        self.register_buffer('pe', pe) # register as buffer so that it is not considered a model parameter and is saved when we save the model

    def forward(self, x):
        x = x + (self.pe[:, :x.size(1), :])# add positional encoding to input embeddings
        return self.dropout(x)
    

class LayerNormalization(nn.Module):
    def __init__(self, d_model, eps = 1e-6):
        super().__init__()
        self.eps = eps
        self.alpha = nn.Parameter(torch.ones(d_model)) # multiplied
        self.bias = nn.Parameter(torch.zeros(d_model)) # added

    def forward(self, x):
        mean = x.mean(dim = -1, keepdim = True)
        std = x.std(dim = -1, keepdim = True)
        return self.alpha * (x - mean) / (std + self.eps) + self.bias
    

class FeedForwardBlock(nn.Module):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)
    
    def forward(self, x):
        x = self.linear1(x)
        x = torch.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, dropout):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads # dimension of each head

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model) # d_k = d_v
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def attention(query, key, value, mask, dropout):
        d_k = query.size(-1)

        attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k) # (batch_size, num_heads, seq_len, d_k) --> (batch_size, num_heads, seq_len, seq_len)
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9) # apply the mask(very small value) so softmax will be zero
        attention_scores = torch.softmax(attention_scores, dim = -1) # (batch_size, num_heads, seq_len, seq_len)
        if dropout is not None:
            attention_scores = dropout(attention_scores)
        
        return (attention_scores @ value), attention_scores # (batch_size, num_heads, seq_len, d_k), (batch_size, num_heads, seq_len, seq_len)


    def forward(self, q, k, v, mask = None):
        query = self.w_q(q) # (batch_size, seq_len, d_model) --> (batch_size, seq_len, d_model)
        key = self.w_k(k)
        value = self.w_v(v)

        query = query.view(query.size(0), query.size(1), self.num_heads, self.d_k).transpose(1, 2) # (batch_size, num_heads, seq_len, d_k)
        key = key.view(key.size(0), key.size(1), self.num_heads, self.d_k).transpose(1, 2)
        value = value.view(value.size(0), value.size(1), self.num_heads, self.d_k).transpose(1, 2)

        x, self.attention_scores = self.attention(query, key, value, mask, self.dropout) # x: (batch_size, num_heads, seq_len, d_k)

        # (batch_size, h, seq_len, d_k) --> (batch_size, seq_len, h, d_k) --> (batch_size, seq_len, d_model)
        x = x.transpose(1, 2).contiguous().view(x.size(0), x.size(2), self.num_heads * self.d_k)

        return self.w_o(x) # (batch_size, seq_len, d_model)


class ResidualConnection(nn.Module):
    def __init__(self, d_model, dropout):
        super().__init__()
        self.norm = LayerNormalization(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return x + self.dropout(sublayer(self.norm(x))) 


class EncoderBlock(nn.Module):
    def __init__(self, d_model, self_attention_block, feed_forward_block, dropout):
        super().__init__()
        self.self_attention_block = self_attention_block
        self.feed_forward_block = feed_forward_block
        self.residual_connections = nn.ModuleList([ResidualConnection(d_model, dropout) for _ in range(2)])

    def forward(self, x, src_mask):
        x = self.residual_connections[0](x, lambda x: self.self_attention_block(x, x, x, src_mask))
        x = self.residual_connections[1](x, self.feed_forward_block)
        return x


class Encoder(nn.Module):
    def __init__(self, d_model, layers):
        super().__init__()
        self.layers = layers
        self.norm = LayerNormalization(d_model)
    
    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class ClassificationHead(nn.Module):
    def __init__(self, d_model, num_classes):
        super().__init__()
        self.linear = nn.Linear(d_model, num_classes)
    
    def forward(self, x, mask):
        mask = mask.unsqueeze(-1)  # (batch_size, seq_len, 1)
        x = x * mask  # apply mask to the encoder output
        x = x.sum(dim=1)/mask.sum(dim=1)  # global average pooling over the sequence length
        return self.linear(x)


class Transformer(nn.Module):
    def __init__(self, encoder, src_embedding, src_pos_encoding, classifier):
        super().__init__()
        self.encoder = encoder
        self.src_embedding = src_embedding
        self.src_pos_encoding = src_pos_encoding
        self.classifier = classifier 
    
    def forward(self, src, src_mask):
        # src: (batch_size, seq_len)
        # expand src_mask to (batch_size, 1, 1, seq_len) for multi-head attention [batch_size, num_heads, query_tokens, key_tokens]
        attention_mask = src_mask.unsqueeze(1).unsqueeze(2)

        x = self.src_embedding(src)
        x = self.src_pos_encoding(x)
        x = self.encoder(x, attention_mask)
        logits = self.classifier(x, src_mask) # classifier needs the original src_mask for pooling
        return logits

def build_transformer(vocab_size, num_classes, d_model=512, num_heads=8, d_ff=2048, num_encoder_layers=6, max_len=512, dropout=0.1):
    # Input Embedding and Positional Encoding
    src_embedding = InputEmbedding(vocab_size, d_model)
    src_pos_encoding = PositionalEncoding(d_model, max_len, dropout)

    # Encoder Blocks
    encoder_layers = []
    for _ in range(num_encoder_layers):
        self_attention_block = MultiHeadAttention(d_model, num_heads, dropout)
        feed_forward_block = FeedForwardBlock(d_model, d_ff, dropout)
        encoder_block = EncoderBlock(d_model, self_attention_block, feed_forward_block, dropout)
        encoder_layers.append(encoder_block)    
    encoder = Encoder(d_model, nn.ModuleList(encoder_layers))

    # Classification Head
    classifier = ClassificationHead(d_model, num_classes)

    # Build Transformer
    transformer = Transformer(encoder, src_embedding, src_pos_encoding, classifier)

    for p in transformer.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    
    return transformer