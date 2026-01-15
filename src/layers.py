import jax.numpy as jnp
from flax import linen as nn

class SirenLayer(nn.Module):
    features: int
    w0: float = 30.0  # Frequência base para áudio
    is_first: bool = False

    @nn.compact
    def __call__(self, x):
        dim = x.shape[-1]
        # Inicialização de Sitzmann para estabilidade
        w_std = jnp.sqrt(6.0 / dim) / self.w0 if not self.is_first else 1.0 / dim
        kernel_init = nn.initializers.uniform(scale=w_std)
        
        x = nn.Dense(self.features, kernel_init=kernel_init)(x)
        return jnp.sin(self.w0 * x) # Ativação Sinusoidal

class TimeEmbedding(nn.Module):
    dim: int
    @nn.compact
    def __call__(self, t):
        # Fourier Features para o tempo t [0, 1]
        half_dim = self.dim // 2
        freqs = jnp.exp(jnp.arange(half_dim) * -jnp.log(10000.0) / (half_dim - 1))
        args = t[:, None] * freqs[None, :]
        embedding = jnp.concatenate([jnp.cos(args), jnp.sin(args)], axis=-1)
        return nn.Dense(self.dim)(embedding)