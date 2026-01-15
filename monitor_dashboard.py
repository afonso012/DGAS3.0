import matplotlib.pyplot as plt
import matplotlib.animation as animation
import pandas as pd
import numpy as np
import os

# --- ESTILO ---
plt.style.use('dark_background')
# Cores Cyberpunk
COLOR_REAL = '#00ffff'      # Cyan
COLOR_TREND = '#ff0055'     # Magenta Neon
COLOR_TARGET = '#00ff00'    # Verde Hacker
COLOR_VELOCITY = '#ffff00'  # Amarelo Aviso

# Criar layout com 2 andares (O de cima é 3x maior que o de baixo)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 9), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
plt.subplots_adjust(hspace=0.1) # Colar os dois gráficos

LOG_FILE = "training_log.csv"
TARGET_LOSS = 0.010

def animate(i):
    if not os.path.exists(LOG_FILE):
        return
    
    try:
        # 1. CARREGAR DADOS
        data = pd.read_csv(LOG_FILE)
        if len(data) < 10: return
        
        # Converter steps para milhares (ex: 1k, 2k) para ler melhor
        x = data['step']
        y = data['loss']
        
        # 2. CALCULAR TENDÊNCIA (Suavizada)
        # Usamos uma janela maior (50) para ignorar o ruído
        trend = data['loss'].ewm(span=50, adjust=False).mean()
        
        # 3. CALCULAR VELOCIDADE (Derivada)
        # "Quanto é que a loss mudou nos últimos 50 steps?"
        # Multiplicamos por 1000 para ser legível (Mudança por 1k steps)
        velocity = trend.diff(periods=5) * -1000 
        # (Nota: Multipliquei por -1 para que "Subir" no gráfico signifique "Melhorar/Descer Loss")
        velocity_smooth = velocity.rolling(window=20).mean() # Suavizar a velocidade
        
        # --- GRÁFICO 1: A LOSS (O Principal) ---
        ax1.clear()
        ax1.plot(x, y, color=COLOR_REAL, alpha=0.15, linewidth=0.5, label='Ruído (Batch)')
        ax1.plot(x, trend, color=COLOR_TREND, linewidth=2.5, label='Tendência (Média)')
        ax1.axhline(y=TARGET_LOSS, color=COLOR_TARGET, linestyle='--', alpha=0.6, label='God Tier')
        
        # HUD DE ESTATÍSTICAS
        last_step = x.iloc[-1]
        last_loss = trend.iloc[-1]
        last_vel = velocity_smooth.iloc[-1]
        
        # Cor do texto muda se estivermos a ganhar
        status_color = COLOR_TARGET if last_loss <= TARGET_LOSS else 'white'
        
        stats = (
            f"📊 DGAS 3.0 MONITOR\n"
            f"Step: {int(last_step)}\n"
            f"Loss: {last_loss:.5f}\n"
            f"Meta: {TARGET_LOSS}"
        )
        ax1.text(0.02, 0.95, stats, transform=ax1.transAxes, fontsize=12, color=status_color,
                 bbox=dict(facecolor='#111', alpha=0.8, edgecolor='#333'), verticalalignment='top')

        ax1.set_ylabel("Erro (Loss)", fontsize=10)
        ax1.grid(True, alpha=0.1)
        ax1.legend(loc='upper right', fontsize=8)

        # --- GRÁFICO 2: A VELOCIDADE (O Novo) ---
        ax2.clear()
        
        # Preencher a área da velocidade
        ax2.plot(x, velocity_smooth, color=COLOR_VELOCITY, linewidth=1.5)
        ax2.fill_between(x, velocity_smooth, 0, color=COLOR_VELOCITY, alpha=0.2)
        
        # Linha zero (Ponto morto)
        ax2.axhline(y=0, color='white', linestyle='-', alpha=0.3)
        
        # Anotações inteligentes
        if last_vel > 0.001:
            status_msg = "🚀 A MELHORAR RÁPIDO"
            msg_color = COLOR_TARGET
        elif last_vel > 0:
            status_msg = "🐢 A MELHORAR DEVAGAR"
            msg_color = COLOR_VELOCITY
        else:
            status_msg = "⚠️ ESTAGNADO / A PIORAR"
            msg_color = '#ff3333'
            
        ax2.text(0.02, 0.85, f"Velocidade: {status_msg}", transform=ax2.transAxes, 
                 fontsize=10, color=msg_color, fontweight='bold')
        
        ax2.set_ylabel("Ganho / 1k Steps", fontsize=9)
        ax2.set_xlabel("Steps", fontsize=10)
        ax2.grid(True, alpha=0.1)
        
    except Exception as e:
        print(f"A processar... {e}")

ani = animation.FuncAnimation(fig, animate, interval=1000)
print("🚀 Dashboard Avançado Iniciado!")
plt.show()