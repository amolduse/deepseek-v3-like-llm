import torch
import torch.nn as nn
from torch.nn import functional as F
import math
import time
import tiktoken
import os

# --- Configuration ---
class Config:
    vocab_size = 50256  # Will be updated based on input.txt
    hidden_size = 512
    num_heads = 8
    num_layers = 12
    intermediate_size = 1024
    compression_ratio = 4
    num_experts = 8
    num_shared_experts = 1
    top_k = 2
    block_size = 512
    batch_size = 8
    learning_rate = 3e-4
    max_iters = 10000
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

# --- Components ---

class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

class LlamaRotaryEmbedding(nn.Module):
    def __init__(self, dim, max_position_embeddings=2048, base=10000, device=None):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float().to(device) / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._set_cos_sin_cache(max_position_embeddings, device=device, dtype=torch.get_default_dtype())

    def _set_cos_sin_cache(self, seq_len, device, dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos().to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin().to(dtype), persistent=False)

    def forward(self, x, seq_len=None):
        if seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)
        return (
            self.cos_cached[:seq_len].to(dtype=x.dtype),
            self.sin_cached[:seq_len].to(dtype=x.dtype),
        )

    def apply_rotary_emb(self, x, cos_sin):
        cos, sin = cos_sin
        # x: [bs, seq_len, num_heads, head_dim]
        # cos, sin: [seq_len, head_dim] -> unsqueeze for batch and heads
        cos = cos.unsqueeze(0).unsqueeze(2)
        sin = sin.unsqueeze(0).unsqueeze(2)
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        rotate_x = torch.cat((-x2, x1), dim=-1)
        return (x * cos) + (rotate_x * sin)

class MultiHeadLatentAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, compression_ratio=4):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        # Compression dimensions
        self.latent_dim = hidden_size // compression_ratio
        
        # Compressed KV Projection
        self.kv_proj_d = nn.Linear(hidden_size, self.latent_dim, bias=False)
        
        # Compressed Q Projection
        self.q_proj_d = nn.Linear(hidden_size, self.latent_dim, bias=False)
        
        # Uncompress KQV Projections
        self.k_proj_u = nn.Linear(self.latent_dim, hidden_size // 2, bias=False)
        self.v_proj_u = nn.Linear(self.latent_dim, hidden_size, bias=False)
        self.q_proj_u = nn.Linear(self.latent_dim, hidden_size // 2, bias=False)
        
        # RoPE Key Components
        self.rope_k = nn.Linear(hidden_size, hidden_size // 2, bias=False)
        self.rope_q = nn.Linear(self.latent_dim, hidden_size // 2, bias=False)
        
        # Output Projection
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        
        # RoPE Embeddings
        self.rotary_emb = LlamaRotaryEmbedding(self.head_dim // 2)

    def forward(self, x, attention_mask=None):
        batch_size, seq_len, _ = x.shape
        
        # Compressed Projections
        kv_d = self.kv_proj_d(x)
        q_d = self.q_proj_d(x)
        
        # Uncompress
        k_proj_2 = self.k_proj_u(kv_d)
        v = self.v_proj_u(kv_d)
        q_proj_2 = self.q_proj_u(q_d)
        
        # RoPE Components
        k_rope_2 = self.rope_k(x)
        q_rope_2 = self.rope_q(q_d)
        
        # Reshape
        k_proj_2 = k_proj_2.view(batch_size, seq_len, self.num_heads, self.head_dim // 2)
        k_rope_2 = k_rope_2.view(batch_size, seq_len, self.num_heads, self.head_dim // 2)
        q_proj_2 = q_proj_2.view(batch_size, seq_len, self.num_heads, self.head_dim // 2)
        q_rope_2 = q_rope_2.view(batch_size, seq_len, self.num_heads, self.head_dim // 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim)
        
        # Apply RoPE
        cos_sin = self.rotary_emb(x, seq_len)
        k_rope_2 = self.rotary_emb.apply_rotary_emb(k_rope_2, cos_sin)
        q_rope_2 = self.rotary_emb.apply_rotary_emb(q_rope_2, cos_sin)
        
        # Concatenate
        k = torch.cat([k_proj_2, k_rope_2], dim=-1)
        q = torch.cat([q_proj_2, q_rope_2], dim=-1)
        
        # Transpose for attention
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        
        # Attention
        attn_output = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_mask, is_causal=True
        )
        
        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        return self.o_proj(attn_output)

class DeepSeekExpertLayer(nn.Module):
    def __init__(self, hidden_size, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

class DeepSeekMoE(nn.Module):
    def __init__(self, hidden_size, intermediate_size, num_experts, num_shared_experts, top_k):
        super().__init__()
        self.num_experts = num_experts
        self.num_shared_experts = num_shared_experts
        self.num_routed_experts = num_experts - num_shared_experts
        self.top_k = top_k
        
        self.shared_experts = nn.ModuleList([
            DeepSeekExpertLayer(hidden_size, intermediate_size)
            for _ in range(num_shared_experts)
        ])
        
        self.routed_experts = nn.ModuleList([
            DeepSeekExpertLayer(hidden_size, intermediate_size)
            for _ in range(self.num_routed_experts)
        ])
        
        self.router = nn.Linear(hidden_size, self.num_routed_experts, bias=False)

    def forward(self, x):
        batch_size, seq_len, hidden_size = x.shape
        x_flat = x.view(-1, hidden_size)
        
        # Shared experts
        shared_output = sum(expert(x_flat) for expert in self.shared_experts)
        
        # Routing
        router_logits = self.router(x_flat)
        routing_weights = F.softmax(router_logits, dim=-1)
        top_k_weights, top_k_indices = torch.topk(routing_weights, self.top_k, dim=-1)
        
        # Normalize weights
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)
        
        # Expert computation
        routed_output = torch.zeros_like(x_flat)
        
        # Naive loop implementation for clarity (can be optimized)
        for i, expert in enumerate(self.routed_experts):
            # Find which tokens select this expert
            # top_k_indices: [total_tokens, top_k]
            mask = (top_k_indices == i) # [total_tokens, top_k]
            
            if mask.any():
                 # Get indices of tokens that selected this expert
                row_indices, col_indices = torch.where(mask)
                
                # Select inputs
                selected_inputs = x_flat[row_indices]
                
                # Compute expert output
                expert_out = expert(selected_inputs)
                
                # Scale by weight
                weights = top_k_weights[row_indices, col_indices].unsqueeze(-1)
                weighted_out = expert_out * weights
                
                # Scatter back
                routed_output.index_add_(0, row_indices, weighted_out)
        
        final_output = shared_output + routed_output
        return final_output.view(batch_size, seq_len, hidden_size)

class DeepSeekDecoderLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = MultiHeadLatentAttention(
            config.hidden_size, 
            config.num_heads, 
            config.compression_ratio
        )
        self.input_layernorm = LlamaRMSNorm(config.hidden_size)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size)
        self.mlp = DeepSeekMoE(
            config.hidden_size, 
            config.intermediate_size, 
            config.num_experts, 
            config.num_shared_experts, 
            config.top_k
        )

    def forward(self, x, attention_mask=None):
        residual = x
        x = self.input_layernorm(x)
        x = self.self_attn(x, attention_mask)
        x = residual + x
        
        residual = x
        x = self.post_attention_layernorm(x)
        x = self.mlp(x)
        x = residual + x
        return x

class DeepSeekV3(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([
            DeepSeekDecoderLayer(config) for _ in range(config.num_layers)
        ])
        self.norm = LlamaRMSNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Weight tying
        self.lm_head.weight = self.embed_tokens.weight
        
        # Initialize weights
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        b, t = idx.size()
        x = self.embed_tokens(idx)
        
        for layer in self.layers:
            x = layer(x)
            
        x = self.norm(x)
        logits = self.lm_head(x)
        
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
            
        return logits, loss

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

# --- Training Utils ---

def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)

def train():
    # Load Data
    try:
        with open('input.txt', 'r', encoding='utf-8') as f:
            text = f.read()
    except FileNotFoundError:
        print("Error: input.txt not found. Please create it with some text content.")
        return

    # Tokenizer
    enc = tiktoken.get_encoding("gpt2")
    vocab_size = enc.n_vocab
    encode = lambda s: enc.encode(s, allowed_special={"<|endoftext|>"})
    decode = lambda l: enc.decode(l)
    
    data = torch.tensor(encode(text), dtype=torch.long)
    
    # Config Update
    config = Config()
    config.vocab_size = vocab_size
    config.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # --- Colab Optimization Settings ---
    # To fit 1B params on T4 GPU:
    config.batch_size = 4        # Reduce physical batch size
    gradient_accumulation_steps = 8 # 4 * 8 = 32 effective batch size
    use_compile = False          # torch.compile can use extra memory
    # -----------------------------------

    print(f"Vocab size: {vocab_size}")
    print(f"Training on {config.device}")
    
    # Model
    model = DeepSeekV3(config).to(config.device)
    if use_compile and hasattr(torch, 'compile'):
        print("Compiling model...")
        model = torch.compile(model)
        
    # Print Parameter Count
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total Parameters: {total_params:,}")
        
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    scaler = torch.cuda.amp.GradScaler(enabled=(config.device == 'cuda'))
    
    # Checkpoint loading
    checkpoint_path = "/content/drive/MyDrive/model_checkpoint.pt"
    start_iter = 0
    if os.path.exists(checkpoint_path):
        print(f"Resuming from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=config.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        start_iter = checkpoint['iter'] + 1
        print(f"Resumed from iteration {start_iter}")

    # Train Loop
    print("Starting training...")
    start_time = time.time()
    for iter in range(start_iter, config.max_iters):
        optimizer.zero_grad(set_to_none=True)
        
        # Gradient Accumulation Loop
        for micro_step in range(gradient_accumulation_steps):
            xb, yb = get_batch(data, config.block_size, config.batch_size, config.device)
            
            with torch.cuda.amp.autocast(enabled=(config.device == 'cuda')):
                logits, loss = model(xb, yb)
                loss = loss / gradient_accumulation_steps # Scale loss
            
            scaler.scale(loss).backward()
        
        # Gradient Clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        
        scaler.step(optimizer)
        scaler.update()
        
        if iter % 10 == 0: # Print more often
            # Re-calculate raw loss for logging
            print(f"Iter {iter}: Loss {loss.item() * gradient_accumulation_steps:.4f}")
            
        # Save Checkpoint
        if iter > 0 and iter % 500 == 0:
            print(f"Saving checkpoint at iter {iter}...")
            torch.save({
                'iter': iter,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'config': config,
            }, checkpoint_path)
            
    print(f"Training finished in {time.time() - start_time:.2f}s")
    
    # Generation
    print("\nGenerating 5 samples:")
    model.eval() # Switch to eval mode
    for i in range(5):
        print(f"\n--- Sample {i+1} ---")
        context = torch.tensor([[enc.eot_token]], dtype=torch.long, device=config.device)
        with torch.no_grad():
            print(decode(model.generate(context, max_new_tokens=200)[0].tolist()))
    model.train() # Switch back to train mode

if __name__ == '__main__':
    train()
