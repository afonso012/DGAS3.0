import soundfile as sf
import numpy as np

# O teu ficheiro gigante
INPUT_FILE = "teste_step12000_final.wav"
OUTPUT_FILE = "sample_diagnostico.wav"

# Duração do corte
START_SECOND = 60  # Começa no minuto 1:00 (refrão/batida forte)
DURATION = 15      # 15 segundos

print(f"✂️ A cortar 15s de {INPUT_FILE}...")

# Ler apenas o pedaço necessário (para não carregar 235MB se não for preciso)
# O soundfile permite 'seek'
with sf.SoundFile(INPUT_FILE) as f:
    sr = f.samplerate
    f.seek(int(START_SECOND * sr))
    data = f.read(int(DURATION * sr))
    
    sf.write(OUTPUT_FILE, data, sr)

print(f"✅ Feito! Envia o ficheiro '{OUTPUT_FILE}' (deve ter uns 5MB).")