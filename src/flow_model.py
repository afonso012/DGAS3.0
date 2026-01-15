import jax
import jax.numpy as jnp
from flax import linen as nn
from src.layers import SirenLayer, TimeEmbedding
from src.transformer import DGAS_LatentTransformer

class DGAS_FlowNet(nn.Module):
    @nn.compact
    def __call__(self, x_t, t, condition):
        # x_t: (Batch, 2, Time)
        # condition: (Batch, 2, Time)
        
        # 1. Preparação e Transposição
        # O JAX gosta de (Batch, Time, Channels) para Convoluções
        x = jnp.transpose(x_t, (0, 2, 1))         # (B, T, 2)
        cond = jnp.transpose(condition, (0, 2, 1)) # (B, T, 2)
        
        # Concatenar entrada e condição
        h = jnp.concatenate([x, cond], axis=-1)   # (B, T, 4)
        
        # 2. ENCODER (Compressão Temporal para salvar RAM)
        # Vamos reduzir a dimensão T em 64x (4 * 4 * 4)
        
        # Nível 1: Redução /4
        h = nn.Conv(64, kernel_size=(7,), strides=(4,), padding='SAME')(h)
        h = nn.gelu(h)
        
        # Nível 2: Redução /16
        h = nn.Conv(128, kernel_size=(5,), strides=(4,), padding='SAME')(h)
        h = nn.gelu(h)
        
        # Nível 3: Redução /64 (Aqui T passa de 132k para ~2k)
        h = nn.Conv(256, kernel_size=(3,), strides=(4,), padding='SAME')(h)
        h = nn.gelu(h)
        
        # 3. INJEÇÃO DE TEMPO (No Espaço Latente)
        # O tempo 't' tem de ser injetado aqui, onde a dimensão é pequena
        t_emb = TimeEmbedding(dim=256)(t) # (Batch, 256)
        h = h + t_emb[:, None, :]         # Somar tempo ao vetor latente
        
        # 4. O CÉREBRO (Transformer)
        # Agora o Transformer só tem de lidar com ~2000 tokens.
        # Isto gasta ~500MB de RAM em vez de 500GB.
        h = DGAS_LatentTransformer(num_layers=4, num_heads=8)(h)
        
        # 5. DECODER (Reconstrução / Upsampling)
        # Temos de voltar ao tamanho original (x64)
        
        # Upsample 1 (x4)
        h = nn.ConvTranspose(128, kernel_size=(4,), strides=(4,), padding='SAME')(h)
        h = nn.gelu(h)
        
        # Upsample 2 (x4)
        h = nn.ConvTranspose(64, kernel_size=(4,), strides=(4,), padding='SAME')(h)
        h = nn.gelu(h)
        
        # Upsample 3 (x4) - Volta ao tamanho original
        h = nn.ConvTranspose(32, kernel_size=(4,), strides=(4,), padding='SAME')(h)
        # Usamos SIREN aqui para recuperar as altas frequências finais
        h = SirenLayer(features=32, w0=1.0)(h)
        
        # 6. Saída Final
        output = nn.Dense(2)(h) # (Batch, Time, 2)
        
        # Transpor de volta para (Batch, 2, Time)
        output = jnp.transpose(output, (0, 2, 1))
        
        # TRUQUE DE SEGURANÇA: Crop ou Pad para garantir tamanho exato
        # As convoluções podem mudar ligeiramente o tamanho (ex: 132300 -> 132304)
        # Forçamos o tamanho da saída a ser igual à entrada original
        if output.shape[2] != x_t.shape[2]:
            output = output[:, :, :x_t.shape[2]]
            
        return output