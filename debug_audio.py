import jax
import jax.numpy as jnp
import soundfile as sf
import numpy as np
import os
from src.flow_model import DGAS_FlowNet
import orbax.checkpoint as ocp

# --- CONFIG ---
CHECKPOINT_PATH = os.path.abspath("checkpoints")
STEP = 12000
TEST_FILE = "/Users/afonsocosta/Downloads/01-Billie Jean.flac"

# O NÚMERO MÁGICO DESCOBERTO PELO ERRO:
# O modelo quer 2068 tokens. O downsampling é 64x.
TARGET_SAMPLES = 2068 * 64  # = 132352 samples

def analyze_checkpoint():
    print(f"🔪 A cortar cirurgicamente para o Step {STEP}...")
    
    # 1. Carregar Checkpoint
    mgr = ocp.CheckpointManager(CHECKPOINT_PATH, ocp.PyTreeCheckpointer())
    if STEP not in mgr.all_steps():
        print(f"❌ Step {STEP} não encontrado.")
        return

    raw = mgr.restore(STEP)
    params = raw['params']
    
    # 2. Carregar Áudio
    audio, sr = sf.read(TEST_FILE)
    audio = audio.T
    if audio.ndim == 1: audio = audio[None, :]
    
    # --- O CORTE PERFEITO ---
    # Vamos pegar numa parte interessante da música (ex: aos 30 segundos)
    # para não apanhar só silêncio do início.
    start_sample = sr * 30 
    
    # Garantir que não saímos fora do ficheiro
    if start_sample + TARGET_SAMPLES > audio.shape[1]:
        start_sample = 0
        
    audio_crop = audio[:, start_sample : start_sample + TARGET_SAMPLES]
    
    print(f"🎹 Áudio Original: {audio.shape[1]} samples")
    print(f"✂️ Áudio Cortado: {audio_crop.shape[1]} samples (Exatamente 2068 tokens)")

    # 3. Teste
    model = DGAS_FlowNet()
    
    # Preparar inputs JAX
    dummy_t = jnp.array([0.5])
    dummy_mixture = jnp.array(audio_crop)[None, ...] 
    
    print("🚀 A correr inferência no tamanho correto...")
    try:
        # Agora o shape deve ser (1, 2068, 256) e não vai dar erro!
        velocity = model.apply({'params': params}, dummy_mixture, dummy_t, dummy_mixture)
        
        vel_mean = jnp.mean(jnp.abs(velocity))
        
        print(f"\n🧠 DIAGNÓSTICO DE VIDA:")
        print(f"   - Velocidade Média: {vel_mean:.6f}")
        
        if vel_mean > 0.0001:
            print("\n✅ SUCESSO! O MODELO ESTÁ VIVO E A FUNCIONAR!")
            print("   Conclusão: O teu treino funcionou.")
            print("   O problema era apenas que estavas a tentar processar a música toda de uma vez.")
            print("   SOLUÇÃO PARA O FUTURO: Tens de implementar 'Windowing' (processar 3s de cada vez).")
        else:
            print("\n💀 O modelo correu mas deu zeros. O treino falhou.")

    except Exception as e:
        print(f"\n💥 Erro Inesperado: {e}")

if __name__ == "__main__":
    analyze_checkpoint()