import jax
import jax.numpy as jnp
import optax
import orbax.checkpoint as ocp
from flax.training import train_state, orbax_utils
import argparse
import os
import csv
import time

# Importar módulos
from src.data_loader import DGASUniversalLoader
from src.encoder import EncodecLatent
from src.flow_model import DGAS_FlowNet
from src.math_core import multi_resolution_loss

# --- CONFIGURAÇÃO ---
LEARNING_RATE = 1e-5
BATCH_SIZE = 4
TOTAL_STEPS = 100000
SAVE_EVERY = 1000
LOG_FILE = "training_log.csv"

def create_train_state(rng, model, learning_rate):
    dummy_input = jnp.ones((1, 2, 132300))
    dummy_t = jnp.ones((1,))
    dummy_cond = jnp.ones((1, 2, 132300))
    params = model.init(rng, dummy_input, dummy_t, dummy_cond)['params']
    tx = optax.adam(learning_rate)
    return train_state.TrainState.create(apply_fn=model.apply, params=params, tx=tx)

def flow_loss_fn(state, params, batch, rng):
    mixture = batch['mixture']
    target = batch['target']
    batch_size = mixture.shape[0]
    t = jax.random.uniform(rng, (batch_size,))
    x_t = t[:, None, None] * target + (1 - t[:, None, None]) * mixture
    v_target = target - mixture
    v_pred = state.apply_fn({'params': params}, x_t, t, mixture)
    return jnp.mean((v_pred - v_target)**2) + 0.1 * multi_resolution_loss(v_pred, v_target)

@jax.jit
def train_step(state, batch, rng):
    step_rng, dropout_rng = jax.random.split(rng)
    grad_fn = jax.value_and_grad(lambda p: flow_loss_fn(state, p, batch, step_rng))
    loss, grads = grad_fn(state.params)
    state = state.apply_gradients(grads=grads)
    return state, loss

def log_to_csv(step, loss):
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, mode='a', newline='') as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(['step', 'loss'])
        writer.writerow([step, loss])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True)
    parser.add_argument("--target", type=str, default="Drums")
    args = parser.parse_args()

    print(f"🌌 DGAS 3.0 GOD TIER | Target: {args.target}")
    
    loader = DGASUniversalLoader(args.data, batch_size=BATCH_SIZE, target_filter=args.target)
    model = DGAS_FlowNet()
    rng = jax.random.PRNGKey(42)
    state = create_train_state(rng, model, LEARNING_RATE)
    
    ckpt_dir = os.path.abspath("checkpoints")
    options = ocp.CheckpointManagerOptions(max_to_keep=3, create=True)
    orbax_checkpointer = ocp.PyTreeCheckpointer()
    ckpt_mgr = ocp.CheckpointManager(ckpt_dir, orbax_checkpointer, options)

    # --- CORREÇÃO DO CÁLCULO DE STEPS ---
    start_step = 0
    if ckpt_mgr.latest_step() is not None:
        start_step = ckpt_mgr.latest_step()
        print(f"🔄 A restaurar checkpoint do passo {start_step}...")
        
        # Restauramos os parâmetros
        raw_restored = ckpt_mgr.restore(start_step)
        
        # Criamos um novo TrainState com a nova LR, mas com os parâmetros antigos
        # Isto limpa o momentum antigo e garante que o Adam começa do zero com 1e-5
        new_tx = optax.adam(LEARNING_RATE) 
        state = train_state.TrainState.create(
            apply_fn=model.apply, 
            params=raw_restored['params'], 
            tx=new_tx
        )
        print(f"⚠️ Learning Rate resetada para {LEARNING_RATE} para polimento.")

    try:
        # start_step é fixo agora. Não muda a meio do loop.
        for step_offset, batch in enumerate(loader):
            current_step = start_step + step_offset + 1 # +1 para começar no próximo
            
            rng, step_rng = jax.random.split(rng)
            state, loss = train_step(state, batch, step_rng)
            loss_val = float(loss)

            if current_step % 10 == 0:
                print(f"Step {current_step} | Loss: {loss_val:.5f}")
                log_to_csv(current_step, loss_val)
                
            if current_step % SAVE_EVERY == 0:
                print(f"💾 A guardar checkpoint no passo {current_step}...")
                save_args = orbax_utils.save_args_from_target(state)
                ckpt_mgr.save(current_step, state, save_kwargs={'save_args': save_args})

            if current_step >= TOTAL_STEPS:
                break
                
    except KeyboardInterrupt:
        print("\n🛑 Treino interrompido.")
        save_args = orbax_utils.save_args_from_target(state)
        # Usamos current_step para salvar o progresso real
        ckpt_mgr.save(current_step, state, save_kwargs={'save_args': save_args})
        print("✅ Guardado.")

if __name__ == "__main__":
    main()