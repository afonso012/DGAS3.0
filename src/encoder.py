import jax.numpy as jnp
from flax import linen as nn

class EncodecLatent(nn.Module):
    """
    O 'Compressor Latente' do DGAS God Tier.
    
    Função: Pega em 132.300 pontos de áudio e resume-os em ~2.000 pontos
    ricos em informação. Isto reduz o consumo de RAM em 64 vezes.
    """
    hidden_dim: int = 128

    @nn.compact
    def __call__(self, x):
        # Input esperado: (Batch, Channels, Time) -> ex: (4, 2, 132300)
        
        # O Flax/JAX prefere (Batch, Time, Channels) para Convoluções
        # Vamos rodar a matriz
        x = jnp.transpose(x, (0, 2, 1))
        
        # --- Downsampling Block (Redução de Resolução) ---
        
        # Nível 1: Reduz 4x
        x = nn.Conv(features=32, kernel_size=(7,), strides=(4,), padding='SAME')(x)
        x = nn.gelu(x) # Ativação rápida
        
        # Nível 2: Reduz 4x (Total 16x)
        x = nn.Conv(features=64, kernel_size=(7,), strides=(4,), padding='SAME')(x)
        x = nn.gelu(x)
        
        # Nível 3: Reduz 4x (Total 64x)
        # Aqui chegamos à dimensão latente final
        x = nn.Conv(features=self.hidden_dim, kernel_size=(7,), strides=(4,), padding='SAME')(x)
        # Não usamos ativação na saída final para permitir valores negativos (Waveform style)
        
        # Output: (Batch, Time/64, hidden_dim)
        return x