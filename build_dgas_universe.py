import os
import glob
import yaml
import argparse
import json
import numpy as np
import soundfile as sf
import librosa
import webdataset as wds
from tqdm import tqdm

# --- CONFIGURAÇÃO FÍSICA ---
TARGET_SR = 44100
SHARD_SIZE = 500 * 1024 * 1024  # 500MB
# Mapeamento do Slakh para o formato standard (Stem -> Categoria DGAS)
SLAKH_MAP = {
    'Drums': 'Drums',
    'Bass': 'Bass',
    'Guitar': 'Other',
    'Piano': 'Other',
    'Strings': 'Other',
    'Synthesizer': 'Other',
    'Brass': 'Other',
    'Wind': 'Other'
}
MUSDB_TARGETS = ['vocals', 'drums', 'bass', 'other']

class DGASUniverseBuilder:
    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.pattern = os.path.join(output_dir, "dgas_universe-%06d.tar")
        self.writer = wds.ShardWriter(self.pattern, maxsize=SHARD_SIZE)
        self.count = 0
        self.errors = 0

    def add_sample(self, mixture, target, metadata):
        # 1. Validar tamanhos
        min_len = min(mixture.shape[1], target.shape[1])
        mixture = mixture[:, :min_len]
        target = target[:, :min_len]

        # 2. Chave Única Limpa
        key = f"{metadata['source']}_{metadata['id']}_{metadata['target_class']}_{metadata.get('sub_inst', '')}"
        key = "".join([c if c.isalnum() else "_" for c in key])

        def to_bytes(audio_array):
            import io
            buf = io.BytesIO()
            sf.write(buf, audio_array.T, TARGET_SR, format='FLAC')
            return buf.getvalue()

        sample = {
            "__key__": key,
            "mixture.flac": to_bytes(mixture),
            "target.flac": to_bytes(target),
            "json": json.dumps(metadata).encode("utf-8")
        }
        self.writer.write(sample)
        self.count += 1

    def close(self):
        self.writer.close()
        print(f"✨ Universo DGAS Criado! Total de amostras: {self.count}")
        print(f"💀 Erros ignorados: {self.errors}")

# --- PROCESSADOR SLAKH (AGORA EXTRAI TUDO) ---
def process_slakh(builder, root_dir):
    print(f"🚀 A processar SLAKH2100 COMPLETO (All Stems)...")
    tracks = sorted(glob.glob(os.path.join(root_dir, "Track*")))
    
    for track_path in tqdm(tracks, desc="Ingerindo Slakh"):
        try:
            yaml_path = os.path.join(track_path, "metadata.yaml")
            if not os.path.exists(yaml_path): continue
            with open(yaml_path, 'r') as f: meta = yaml.safe_load(f)

            # Carregar Mistura uma vez
            mix_path = os.path.join(track_path, "mix.flac")
            if not os.path.exists(mix_path): continue
            
            mix, _ = librosa.load(mix_path, sr=TARGET_SR, mono=False)
            if mix.ndim == 1: mix = np.stack([mix, mix], axis=0)
            mix = mix.astype(np.float32)

            # Iterar sobre TODOS os instrumentos da música
            for stem_key, info in meta['stems'].items():
                inst_class = info['inst_class']
                
                # Só processamos se estiver no nosso mapa (Ignora FX ou silêncio)
                if inst_class in SLAKH_MAP:
                    target_class = SLAKH_MAP[inst_class] # Ex: Guitar -> Other
                    
                    stem_path = os.path.join(track_path, "stems", f"{stem_key}.flac")
                    if not os.path.exists(stem_path): continue
                    
                    tgt, _ = librosa.load(stem_path, sr=TARGET_SR, mono=False)
                    if tgt.ndim == 1: tgt = np.stack([tgt, tgt], axis=0)
                    tgt = tgt.astype(np.float32)

                    dgas_meta = {
                        "source": "slakh",
                        "id": os.path.basename(track_path),
                        "target_class": target_class,     # Ex: "Other"
                        "sub_inst": inst_class,           # Ex: "Guitar" (Para sabermos o detalhe)
                        "plugin": info.get("plugin_name", "unknown")
                    }
                    
                    builder.add_sample(mix, tgt, dgas_meta)

        except Exception as e:
            # print(f"Erro Slakh: {e}") 
            builder.errors += 1

# --- PROCESSADOR MUSDB18-HQ ---
def process_musdb(builder, root_dir):
    print(f"💎 A processar MUSDB18-HQ (Full Band)...")
    song_folders = sorted(glob.glob(os.path.join(root_dir, "*")))
    
    for song_path in tqdm(song_folders, desc="Ingerindo MUSDB"):
        if not os.path.isdir(song_path): continue
        song_name = os.path.basename(song_path)
        mix_path = os.path.join(song_path, "mixture.wav")
        
        if not os.path.exists(mix_path): continue
        try:
            mix, _ = librosa.load(mix_path, sr=TARGET_SR, mono=False)
            if mix.ndim == 1: mix = np.stack([mix, mix], axis=0)
            mix = mix.astype(np.float32)

            for stem in MUSDB_TARGETS:
                stem_path = os.path.join(song_path, f"{stem}.wav")
                if not os.path.exists(stem_path): continue
                tgt, _ = librosa.load(stem_path, sr=TARGET_SR, mono=False)
                if tgt.ndim == 1: tgt = np.stack([tgt, tgt], axis=0)
                tgt = tgt.astype(np.float32)

                dgas_meta = {
                    "source": "musdb18hq",
                    "id": song_name,
                    "target_class": stem.capitalize(),
                    "quality": "studio"
                }
                builder.add_sample(mix, tgt, dgas_meta)
        except: builder.errors += 1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--slakh_dir", type=str, required=True)
    parser.add_argument("--musdb_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    args = parser.parse_args()
    
    builder = DGASUniverseBuilder(args.output_dir)
    
    if os.path.exists(args.musdb_dir): process_musdb(builder, args.musdb_dir)
    if os.path.exists(args.slakh_dir): process_slakh(builder, args.slakh_dir)

    builder.close()

if __name__ == "__main__":
    main()