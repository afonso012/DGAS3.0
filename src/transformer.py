import jax.numpy as jnp
from flax import linen as nn

class DGAS_TransformerBlock(nn.Module):
    num_heads: int
    
    @nn.compact
    def __call__(self, x):
        # Attention com Residual
        h = nn.LayerNorm()(x)
        attn = nn.MultiHeadDotProductAttention(num_heads=self.num_heads)(h, h)
        x = x + attn
        
        # Feed Forward com Residual
        h = nn.LayerNorm()(x)
        h = nn.Dense(x.shape[-1] * 4)(h)
        h = nn.gelu(h)
        h = nn.Dense(x.shape[-1])(h)
        return x + h

class DGAS_LatentTransformer(nn.Module):
    num_layers: int
    num_heads: int
    
    @nn.compact
    def __call__(self, x):
        # Positional Embeddings (Aprender a ordem do tempo)
        b, t, c = x.shape
        pos_emb = self.param('pos_emb', nn.initializers.normal(0.02), (1, t, c))
        x = x + pos_emb
        
        for _ in range(self.num_layers):
            x = DGAS_TransformerBlock(num_heads=self.num_heads)(x)
        return x