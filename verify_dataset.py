import webdataset as wds
import soundfile as sf
import io
import os
import json
import numpy as np

# --- CONFIGURAÇÃO ---
DATA_DIR = "/Volumes/DSAG DRIVE/DGAS_DATASET_FINAL"
OUTPUT_CHECK = "./verification_samples"

os.makedirs(OUTPUT_CHECK, exist_ok=True)

def verify_dataset():
    shard_path = os.path.join(DATA_DIR, "dgas_universe-000000.tar")
    if not os.path.exists(shard_path):
        print("❌ Shard 000000 não encontrado.")
        return

    print(f"🔍 A auditar INTELIGENTEMENTE o shard: {shard_path}...")
    dataset = wds.WebDataset(shard_path)
    
    print("\n---------------- RELATÓRIO DE AUDITORIA V2 ----------------")
    
    count = 0
    # Vamos verificar até 5 músicas, mas procurar partes com som
    for sample in dataset:
        if count >= 5: break
        
        key = sample['__key__']
        if 'json' not in sample: continue
        
        meta = json.loads(sample['json'])
        target_class = meta['target_class']
        
        # Ignorar 'Other' para este teste, queremos saber se Bateria/Voz funcionam
        # (Ou podes comentar isto para ver tudo)
        # if target_class == 'Other': continue

        print(f"\n🎵 Amostra #{count+1} | ID: {key}")
        print(f"   📝 Alvo: {target_class}")

        try:
            # 1. Ler os ficheiros completos para a RAM
            with io.BytesIO(sample['mixture.flac']) as b:
                mix, sr = sf.read(b)
            with io.BytesIO(sample['target.flac']) as b:
                tgt, sr = sf.read(b)

            # 2. Verificar se o ficheiro inteiro está vazio
            max_vol = np.max(np.abs(tgt))
            if max_vol < 0.01:
                print(f"   ⚠️ AVISO: Este instrumento ({target_class}) parece não tocar nesta música inteira.")
                # Não guardamos silêncio, passamos à próxima
                continue
            
            # 3. SMART CROP: Encontrar onde o instrumento toca mais alto
            # Dividimos em janelas de 5 segundos e escolhemos a mais alta
            window_size = sr * 5
            if len(tgt) > window_size:
                # Criar uma "envelope" simples
                tgt_abs = np.abs(tgt[:, 0] if tgt.ndim > 1 else tgt)
                # Encontrar o índice da maior amplitude média
                # (Simplificação: pega no pico absoluto e recua 2 segundos)
                peak_idx = np.argmax(tgt_abs)
                start_idx = max(0, peak_idx - (window_size // 2))
                end_idx = min(len(tgt), start_idx + window_size)
                
                mix_save = mix[start_idx:end_idx]
                tgt_save = tgt[start_idx:end_idx]
            else:
                mix_save = mix
                tgt_save = tgt

            # 4. Guardar
            filename_base = f"sample_{count}_{target_class}"
            sf.write(f"{OUTPUT_CHECK}/{filename_base}_MIX.wav", mix_save, sr)
            sf.write(f"{OUTPUT_CHECK}/{filename_base}_TARGET.wav", tgt_save, sr)
            print(f"   ✅ Snippet do momento mais alto guardado em {OUTPUT_CHECK}")
            
            count += 1

        except Exception as e:
            print(f"   ❌ ERRO: {e}")

    print("\n--------------------------------------------------------")
    print(f"🚀 Vai ouvir agora! Deves ouvir o {target_class} a tocar alto e bom som.")

if __name__ == "__main__":
    verify_dataset()