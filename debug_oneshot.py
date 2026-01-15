import jax
import jax.numpy as jnp
import numpy as np
import soundfile as sf
import os
from src.flow_model import DGAS_FlowNet
import orbax.checkpoint as ocp

# --- CONFIG ---
CHECKPOINT_STEP = 12000
INPUT_FILE = "BillieJean_Final_Corrected.wav" # Ou o original FLAC, tanto faz
OUTPUT_PREFIX = "debug_oneshot"

def run_autopsy():
    print(f"💀 A iniciar autópsia ao Step {CHECKPOINT_STEP}...")
    
    # 1. Carregar Modelo
    mgr = ocp.CheckpointManager(os.path.abspath("checkpoints"), ocp.PyTreeCheckpointer())
    raw = mgr.restore(CHECKPOINT_STEP)
    params = raw['params']
    model = DGAS_FlowNet()
    
    # 2. Preparar um pedaço de áudio PEQUENO (3 segundos exatos)
    # Vamos usar um audio limpo (FLAC original) para não haver dúvidas
    original_flac = "/Users/afonsocosta/Downloads/01-Billie Jean.flac"
    audio, sr = sf.read(original_flac)
    
    # Cortar 3 segundos onde há bateria (ex: 1:00)
    start = sr * 60
    end = start + 132352 # 2068 tokens * 64
    chunk = audio[start:end]
    
    # --- PONTO CRÍTICO: NORMALIZAÇÃO ---
    # No treino, como é que o DGASUniversalLoader normaliza?
    # Se ele não normaliza, e nós aqui dividirmos pelo pico, matamos o modelo.
    # Vamos testar 2 cenários.
    
    chunks_to_test = {
        "norm_peak": chunk / np.max(np.abs(chunk)),   # Normalizado -1 a 1
        "raw": chunk,                                 # Valor original do FLAC
        "boosted": chunk * 10.0                       # Volume aumentado (caso o treino fosse muito alto)
    }
    
    for name, test_chunk in chunks_to_test.items():
        print(f"\n🧪 A testar cenário: {name} ...")
        
        # Preparar input Stereo (1, 2, T)
        if test_chunk.ndim == 1:
            test_chunk = np.stack([test_chunk, test_chunk], axis=-1)
        x_in = jnp.array(test_chunk.T)[None, ...] 
        
        # O modelo recebe: (Mixture, Tempo=0, Condição=Mixture)
        t = jnp.zeros((1,)) # t = 0
        
        # Predição Direta
        # Vector v = O que falta para ser bateria
        v_pred = model.apply({'params': params}, x_in, t, x_in)
        
        # Resultado = Mixture + Vector
        # No teu treino: v_target = target - mixture
        # Logo: target = mixture + v_target
        prediction = x_in + v_pred
        
        # Salvar
        audio_out = np.array(prediction)[0].T
        sf.write(f"{OUTPUT_PREFIX}_{name}.wav", audio_out, sr)
        print(f"   -> Guardado: {OUTPUT_PREFIX}_{name}.wav")
        
        # Salvar também o VECTOR puro (o que ele quis remover/adicionar)
        vector_out = np.array(v_pred)[0].T
        sf.write(f"{OUTPUT_PREFIX}_{name}_VECTOR.wav", vector_out, sr)

if __name__ == "__main__":
    run_autopsy()