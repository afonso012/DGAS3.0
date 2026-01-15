import jax
import jax.numpy as jnp
import numpy as np
import soundfile as sf
import os
import argparse
from tqdm import tqdm
from src.flow_model import DGAS_FlowNet
from src.diffuser import DGAS_ODESolver
import orbax.checkpoint as ocp

# --- CONFIGURAÇÃO ---
WINDOW_SIZE = 132352  # ~3 segundos
OVERLAP = 0.5
BATCH_SIZE = 1

def inference(args):
    print(f"🎧 DGAS 3.0 STEREO INFERENCE | Checkpoint: {args.step}")
    
    # 1. Carregar Checkpoint
    checkpoints_dir = os.path.abspath("checkpoints")
    mgr = ocp.CheckpointManager(checkpoints_dir, ocp.PyTreeCheckpointer())
    if args.step not in mgr.all_steps():
        print(f"❌ Step {args.step} não encontrado!")
        return
    raw = mgr.restore(args.step)
    params = raw['params']
    model = DGAS_FlowNet()
    
    print("⚡ A compilar JIT (Modo Stereo)...")
    
    @jax.jit
    def process_window(window):
        # window shape esperado: (1, 2, 132352) -> Batch, Channels, Time
        
        # O Solver vai criar ruído com o mesmo shape (1, 2, T)
        # O Modelo vai receber concatenação (1, 4, T) -> Bate certo com o Kernel (4)!
        mixture = window 
        
        solver = DGAS_ODESolver(model, params)
        estimated_audio = solver.sample(mixture, steps=64)
        
        return estimated_audio # Retorna (1, 2, T)

    # 2. Carregar Áudio
    audio, sr = sf.read(args.input)
    print(f"🎤 Áudio Original Shape: {audio.shape}")

    # --- FORÇAR STEREO CORRETO ---
    # Queremos shape (Time, Channels=2) para o numpy, que depois viramos para (1, 2, Time)
    if audio.ndim == 1:
        print("⚠️ Mono detetado! A duplicar para Stereo...")
        # Duplicar canal: (T,) -> (T, 2)
        audio = np.stack([audio, audio], axis=-1)
    elif audio.shape[1] != 2:
        print(f"⚠️ Áudio tem {audio.shape[1]} canais. A usar apenas os primeiros 2.")
        audio = audio[:, :2]
    
    # Normalização (Global, preservando balanço estéreo)
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak
    
    total_samples = audio.shape[0]
    stride = int(WINDOW_SIZE * (1 - OVERLAP))
    
    # Buffers (Agora com 2 canais)
    output_audio = np.zeros((total_samples + WINDOW_SIZE, 2))
    weight_map = np.zeros((total_samples + WINDOW_SIZE, 2))
    
    # Janela de Hanning (broadcasting para 2 canais)
    fade_window = np.hanning(WINDOW_SIZE)[:, None] # (T, 1)
    
    num_windows = int(np.ceil((total_samples - WINDOW_SIZE) / stride)) + 1
    
    print(f"🎹 A processar {num_windows} janelas Stereo...")

    # TESTE DE SHAPE (O Tira-Teimas)
    # Dummy input: (Batch=1, Channels=2, Time=WINDOW_SIZE)
    dummy = jnp.zeros((1, 2, WINDOW_SIZE))
    print(f"🔍 Dummy Input Shape: {dummy.shape}")
    try:
        _ = process_window(dummy)
        print("✅ Check de Dimensões: SUCESSO! O modelo aceitou Stereo (4 canais internos).")
    except Exception as e:
        print(f"\n❌ ERRO DE DIMENSÕES: {e}")
        return

    # 3. Loop Principal
    for i in tqdm(range(num_windows)):
        start = i * stride
        end = start + WINDOW_SIZE
        
        chunk = audio[start:end, :] # (T, 2)
        
        # Padding
        if chunk.shape[0] < WINDOW_SIZE:
            pad_len = WINDOW_SIZE - chunk.shape[0]
            # Pad apenas no eixo do tempo (0), não nos canais (1)
            chunk = np.pad(chunk, ((0, pad_len), (0, 0)))
            
        # JAX Input: Transpor para (Batch, Channels, Time)
        # De (T, 2) para (2, T) para (1, 2, T)
        chunk_jax = jnp.array(chunk.T)[None, ...] 
        
        processed_chunk = process_window(chunk_jax)
        
        # Output: (1, 2, T) -> Transpor de volta para (T, 2) para somar
        processed_chunk = np.array(processed_chunk)[0].T 
        
        output_audio[start:end, :] += processed_chunk * fade_window
        weight_map[start:end, :] += fade_window

    # 4. Finalizar
    output_audio = output_audio[:total_samples, :]
    weight_map = weight_map[:total_samples, :]
    weight_map[weight_map < 1e-6] = 1.0
    final_audio = output_audio / weight_map
    
    sf.write(args.output, final_audio, sr)
    print(f"🎉 Áudio Stereo salvo em: {args.output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--step", type=int, default=12000)
    args = parser.parse_args()
    inference(args)