import jax
import jax.numpy as jnp
from flax import linen as nn

def cyclic_phase_embedding(waveform):
    """
    Versão M3 Metal Safe (Sem FFT complexo).
    """
    return waveform[..., None] 

def downsample_loss(pred, target, scale):
    """
    Calcula a perda numa escala reduzida (Downsampling).
    Inclui proteção contra erros de dimensão (Padding Automático).
    """
    if scale > 1:
        # --- BLOCO DE SEGURANÇA (NOVO) ---
        # Verifica se o tamanho do áudio é divisível pela escala (ex: 8, 64, 256)
        # Se não for, adiciona zeros no final para a matemática bater certo.
        time_dim = pred.shape[-1]
        remainder = time_dim % scale
        
        if remainder != 0:
            pad_amount = scale - remainder
            # Pad apenas na última dimensão (Tempo)
            # Formato: ((Batch_L, Batch_R), (Channel_L, Channel_R), (Time_L, Time_R))
            pred = jnp.pad(pred, ((0,0), (0,0), (0, pad_amount)))
            target = jnp.pad(target, ((0,0), (0,0), (0, pad_amount)))
        # ---------------------------------

        # Agora o reshape funciona sempre
        p_down = pred.reshape(pred.shape[0], pred.shape[1], -1, scale).mean(axis=-1)
        t_down = target.reshape(target.shape[0], target.shape[1], -1, scale).mean(axis=-1)
    else:
        p_down = pred
        t_down = target
        
    # L1 Loss na escala atual
    return jnp.mean(jnp.abs(p_down - t_down))

def multi_resolution_loss(pred, target):
    """
    A Soma de Todas as Físicas (Time-Domain).
    Compatível com Apple Silicon M3 (Sem erros de FFT ou Reshape).
    """
    
    # Escala 1: Detalhe Máximo
    loss_1 = downsample_loss(pred, target, 1)
    
    # Escala 2: Médios (Divisão por 8)
    loss_2 = downsample_loss(pred, target, 8)
    
    # Escala 3: Graves (Divisão por 64)
    loss_3 = downsample_loss(pred, target, 64)
    
    # Escala 4: Ritmo/Estrutura (Divisão por 256)
    loss_4 = downsample_loss(pred, target, 256)
    
    return loss_1 + loss_2 + loss_3 + loss_4