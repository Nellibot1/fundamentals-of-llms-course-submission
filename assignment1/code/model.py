"""Small decoder: pre-RMSNorm, optional RoPE, SwiGLU and causal attention.

An educational PyTorch implementation, inspired by Karpathy's micro/nanoGPT and
CS336's component-based approach; not compatible with pretrained model weights.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F

from components import RMSNorm, rotate



@dataclass(frozen=True) 
class Config: # initializes the configs of hyperparameters 
    vocab_size: int
    context: int = 128
    layers: int = 4 #nr. of transformer blocks
    heads: int = 4 # attention heads --> they work parallel, so more heads = more parallelism, but less capacity per head
    width: int = 128
    activation: str = "silu" # in the feedforward network to learn non linear relationships smooths because it shrinks small negative numbers and fades negatuve numbers towards zero , big positive unchanged 
    position_encoding: str = "rope"

    def __post_init__(self):
        if min(self.vocab_size, self.context, self.layers, self.heads, self.width) < 1: #schauen ob es negative ist,dann error
            raise ValueError("All model dimensions must be positive")
        if self.width % self.heads or (self.width // self.heads) % 2: # die Anzahl der Dimensionen pro Kopfs muss gerade sein 
            raise ValueError("width must divide into heads with even head dimensions for RoPE")
        if self.activation not in ("silu", "gelu"): # activation function
            raise ValueError("Supported activations: silu, gelu")
        if self.position_encoding not in ("rope", "nope"): # position encoding 
            raise ValueError("Supported position encodings: rope, nope")

class Attention(nn.Module): # Attention as a module so it can be used later in other classes, so token has info of other tokens so it can learn relationships between token, like how we read a book and need info from whole book  
    def __init__(self, config): 
        super().__init__() # intialises parent class 
        self.heads = config.heads # nr of attention heads, 128/4 is 32 so nr per token per head 
        self.position_encoding = config.position_encoding # positional encoding , rotarion of Q, K according to token position
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False) # each token vector  times 3 so 384 features nr which is split into Q,K,V
        self.out = nn.Linear(config.width, config.width, bias=False)




    def forward(self, x, cos, sin):
        """TODO 1: causal attention. x is [B, T, C]; return [B, T, C].
        
        Project Q/K/V, split C into heads, apply rotate to Q and K,
        calculate scaled attention scores, mask future positions, normalize
        with softmax, combine values, merge heads and apply self.out.
        cos/sin contain positions up to the configured maximum context.
        See assignment.md for exact shapes, scaling and mask direction.
        """ 
         
        batch_size, sequence_length, width = x.shape
        head_count = self.heads # anzahl der attention heads 4
        head_size = width // head_count # 132 is width und 4 heads also 32 is head size 

        # 1. Project input into Q, K, V
        query, key, value = self.qkv(x).split(width, dim=-1)

        # 2. Split into attention heads 
        # changes shape of tensors without changing underlying values so 128 becomes, 4 heads of 32 each, so shape is [B, T, H, D] where H is head count and D is head size
        query = query.view(
            batch_size, sequence_length, head_count, head_size
        ).transpose(1, 2)
        key = key.view(
            batch_size, sequence_length, head_count, head_size
        ).transpose(1, 2)
        value = value.view(
            batch_size, sequence_length, head_count, head_size
        ).transpose(1, 2)

        # 3. Apply rotary positional embeddings for the RoPE variant. NoPE 
        # relies only on the causal mask for an implicit ordering signal
        # positional information is encoded in the attention scores, not the values, so we only rotate Q and K
        
        if self.position_encoding == "rope": # thepairs of cos and sin are used to rotate the query and key vectors according to their position in the sequence, which allows the model to capture relative positional information. The rotation is applied only to the first sequence_length elements of cos and sin, ensuring that the rotation is applied correctly for the current input sequence length.
            query = rotate(query, cos[:sequence_length], sin[:sequence_length])
            key = rotate(key, cos[:sequence_length], sin[:sequence_length])

        # 4. Calculate scaled attention scores  , @ is matrix multipli , results combination of each query and key , dot products get calulated 
        # the dot product is used to calculate simularity between q & k , dividing by square root so it snot that big 
        attention_scores = query @ key.transpose(-2, -1) / math.sqrt(head_size)

        # 5. Apply causal mask, setting the attention of future tokens to negative infinity
    
        causal_mask = torch.ones(
            sequence_length, sequence_length, dtype=torch.bool, device=x.device
        ).triu(diagonal=1) # only triangular part of matrix above diagonal 
        # ensures that the model just attend itself and previous tokens not future tokens 
        attention_scores = attention_scores.masked_fill(causal_mask, float("-inf"))

        # 6. Softmax in float32, then restore values so they become normalized weights between 0 and 1 and sum to 1  
        attention_weights = attention_scores.float().softmax(dim=-1).to(value.dtype)

        # 7. Calculate weighted sum of values, every token receives weighted combination of information from relevant tokens
        attention_output = attention_weights @ value

        # 8. Merge heads and apply output projection , concatenation from the different heads and multpply by output weight matrix to get representation 
       # transpose it to get original shape of (B,T,C) 
        attention_output = attention_output.transpose(1, 2).contiguous().view(
            batch_size, sequence_length, width
        )

        return self.out(attention_output)
    

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.activation = config.activation
        self.attn_norm, self.ffn_norm = RMSNorm(config.width), RMSNorm(config.width)
        self.attn = Attention(config)
        hidden = 64 * math.ceil((8 * config.width / 3) / 64)
        self.gate = nn.Linear(config.width, hidden, bias=False)
        self.up = nn.Linear(config.width, hidden, bias=False)
        self.down = nn.Linear(hidden, config.width, bias=False)

    def forward(self, x, cos, sin):
        """TODO 2: connect the supplied layers into a transformer block.

        Normalize before each sublayer. Keep both residual connections.
        Use self.activation to select silu (baseline) or gelu (easy variant).
        See assignment.md for the gated feed-forward equation.
        """
        # Attention with pre-normalization and residual
        # norm for consistent size 
        # vector goes into attention layer and then added to original vector so it can learn relationships between tokens, added not newly created 
        x = x + self.attn(self.attn_norm(x), cos, sin)

        #  Normalize before feed-forward network
        ffn_input = self.ffn_norm(x)

        # Select configured activation
        # lets the model learn non linear relationships between tokens, silu is smooth because it shrinks small negative numbers and fades negative numbers towards zero, big positive unchanged
        if self.activation == "silu":
            activation_fn = F.silu
        elif self.activation == "gelu":
            activation_fn = F.gelu
        else:
            raise ValueError(
                f"Unsupported activation: {self.activation}"
            )

        # Gated feed forward with residual
        x = x + self.down(
            activation_fn(self.gate(ffn_input)) * self.up(ffn_input)
        )

        return x
        
    

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(config.vocab_size, config.width)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = RMSNorm(config.width)
        head_dim = config.width // config.heads
        angles = torch.outer(torch.arange(config.context).float(),
                             10000.0 ** (-torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        # Scale residual projections to keep initial residual updates small at depth.
        for block in self.blocks:
            for projection in (block.attn.out, block.down):
                nn.init.normal_(projection.weight, std=0.02 / math.sqrt(2 * config.layers))

    def forward(self, ids, targets=None):
        """TODO 3: token IDs -> logits and optional next-token loss.

        ids: integer [B, T], 1 <= T <= context.
        targets: optional integer [B, T]; -100 means ignore this target.
        Return (logits [B, T, vocab_size], scalar loss or None).
        Use the blocks, final RMSNorm and tied embedding/output weights.
        The caller already shifts the targets; do not shift them again.
        """

        # Validate input dimensions, look if shape is correct
        if ids.ndim != 2:
            raise ValueError("ids must have shape [B, T]")

        batch_size, sequence_length = ids.shape

        if not 1 <= sequence_length <= self.config.context:
            raise ValueError(
                f"sequence length {sequence_length} must be in "
                f"1..{self.config.context}"
            )

        # Embed token IDs
        x = self.embedding(ids)

        #Apply all transformer blocks, attention and feedforward 
        for block in self.blocks:
            x = block(x, self.cos, self.sin)

        # Final RMSNorm, scaling to stabilize training 
        x = self.norm(x)

        # Project to vocabulary logits (weight tying), so the same weight matrix is used for both the input embedding and the output projection, which reduces the number of parameters and can improve generalization.
        logits = F.linear(x, self.embedding.weight)

        # Compute optional cross-entropy loss
        loss = None

        if targets is not None:
            if targets.shape != (batch_size, sequence_length):
                raise ValueError(
                    "Targets must have the same shape as ids"
                )

            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )

        return logits, loss
    


    @torch.no_grad()
    def generate(self, ids, count, temperature=0.8, top_k=40, stop=None):
        if not ids or count < 0 or temperature < 0 or top_k < 0:
            raise ValueError("Need a nonempty prompt and nonnegative sampling arguments")
        self.eval()
        tokens = torch.tensor([ids], device=self.embedding.weight.device)
        for _ in range(count):
            logits = self(tokens[:, -self.config.context:])[0][:, -1].float()
            if temperature == 0:
                next_id = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k:
                    cutoff = logits.topk(min(top_k, logits.shape[-1])).values[:, -1:]
                    logits = logits.masked_fill(logits < cutoff, float("-inf"))
                next_id = torch.multinomial(logits.softmax(-1), 1)
            tokens = torch.cat((tokens, next_id), dim=1)
            if next_id.item() == stop:
                break
        return tokens[0].tolist()
