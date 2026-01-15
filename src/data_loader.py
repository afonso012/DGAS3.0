import webdataset as wds
import jax.numpy as jnp
import numpy as np
import json
import random
import io
import soundfile as sf
import glob

def dgas_decoder(key, data):
    extension = key.split(".")[-1].lower()
    if extension == "flac":
        with io.BytesIO(data) as b:
            audio, _ = sf.read(b, dtype='float32')
            if audio.ndim == 1: audio = np.stack([audio, audio], axis=0)
            elif audio.shape[0] > 2: audio = audio.T
            return audio
    elif extension == "json":
        return json.loads(data.decode("utf-8"))
    return None

def dgas_collate(samples):
    batch_mix, batch_target = [], []
    CROP = 132300 
    
    for s in samples:
        if 'mixture.flac' not in s or 'target.flac' not in s: continue
        mix, tgt = s['mixture.flac'], s['target.flac']
        if mix.shape[1] < CROP: continue
        start = random.randint(0, mix.shape[1] - CROP)
        batch_mix.append(mix[:, start:start+CROP])
        batch_target.append(tgt[:, start:start+CROP])

    if not batch_mix: return None
    return {"mixture": jnp.array(batch_mix), "target": jnp.array(batch_target)}

# --- O SILENCIADOR ---
def silent_handler(exn):
    """
    Recebe o erro (ex: ficheiro duplicado), ignora-o (retorna True)
    e NÃO imprime nada no ecrã. Paz absoluta.
    """
    return True

def DGASUniversalLoader(url, batch_size=4, target_filter=None):
    def filter_fn(s):
        if target_filter is None: return True
        return s.get('json', {}).get('target_class') == target_filter

    if "*" in url:
        urls = sorted(glob.glob(url))
        if not urls:
            raise ValueError(f"❌ ERRO CRÍTICO: Nenhum ficheiro encontrado em: {url}")
        print(f"📂 Dataset Carregado: {len(urls)} Shards (.tar) encontrados.")
    else:
        urls = url

    # Usamos o silent_handler aqui
    ds = wds.WebDataset(
        urls, 
        handler=silent_handler,     # <--- MUDANÇA AQUI: Silêncio total
        shardshuffle=True
    ).shuffle(100).decode(dgas_decoder).select(filter_fn)
    
    return wds.WebLoader(ds, batch_size=batch_size, collate_fn=dgas_collate).repeat()