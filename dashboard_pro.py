import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import time
import os

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(
    page_title="DGAS 3.0 | God Tier Monitor",
    page_icon="🥁",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# CSS para esconder menus e estabilizar o layout
st.markdown("""
    <style>
        .block-container {padding-top: 1rem; padding-bottom: 5rem;}
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        .stMetric {background-color: #111; border: 1px solid #333; padding: 10px; border-radius: 5px;}
    </style>
""", unsafe_allow_html=True)

LOG_FILE = "training_log.csv"
TARGET_LOSS = 0.010

def load_data():
    """Lê o ficheiro CSV de forma segura."""
    if not os.path.exists(LOG_FILE):
        return None
    try:
        df = pd.read_csv(LOG_FILE)
        if len(df) < 5: return None
        
        # Calcular Tendência (EWM 50)
        df['trend'] = df['loss'].ewm(span=50, adjust=False).mean()
        
        # Calcular Velocidade (Derivada) - Invertida (Positivo = Bom)
        df['velocity'] = df['trend'].diff(periods=5) * -1000
        df['velocity_smooth'] = df['velocity'].rolling(window=20).mean()
        
        return df
    except:
        return None

# --- LÓGICA DO DASHBOARD (Sem Loop While) ---
# O Streamlit corre este script de cima a baixo uma vez.
# No final, mandamos ele recomeçar (Rerun).

df = load_data()

if df is None:
    st.warning("⏳ A aguardar dados do treino...")
    time.sleep(2)
    st.rerun() # Tenta de novo

else:
    # --- DADOS ATUAIS ---
    last_step = int(df['step'].iloc[-1])
    last_loss = df['trend'].iloc[-1]
    real_loss = df['loss'].iloc[-1]
    last_vel = df['velocity_smooth'].iloc[-1]
    
    # Calcular delta
    delta_loss = last_loss - df['trend'].iloc[-50] if len(df) > 50 else 0

    # --- CABEÇALHO ---
    st.markdown(f"### 🥁 DGAS 3.0 GOD TIER MONITOR")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(label="👣 STEP ATUAL", value=f"{last_step}")
        
    with col2:
        st.metric(label="📉 MÉDIA (LOSS)", value=f"{last_loss:.5f}", delta=f"{delta_loss:.5f}", delta_color="inverse")
        
    with col3:
        distancia = last_loss - TARGET_LOSS
        if distancia < 0: distancia = 0
        st.metric(label="🎯 DISTÂNCIA P/ META", value=f"{distancia:.5f}", delta="Falta pouco!" if distancia < 0.003 else "A treinar...")

    with col4:
        vel_label = "🚀 Rápido" if last_vel > 0.5 else ("🐢 Lento" if last_vel > 0 else "🛑 Estagnado")
        st.metric(label="⚡ VELOCIDADE", value=f"{last_vel:.2f}", delta=vel_label)

    # --- BARRA DE PROGRESSO ---
    progresso = 1 - ((last_loss - TARGET_LOSS) / (0.020 - TARGET_LOSS))
    progresso = max(0.0, min(1.0, progresso))
    
    st.write(f"Preenchimento God Tier: **{progresso*100:.1f}%**")
    st.progress(progresso)

    # --- GRÁFICO 1: LOSS ---
    fig_loss = go.Figure()
    
    fig_loss.add_trace(go.Scatter(
        x=df['step'], y=df['loss'],
        mode='lines', name='Ruído Real',
        line=dict(color='#00ffff', width=1), opacity=0.2
    ))
    
    fig_loss.add_trace(go.Scatter(
        x=df['step'], y=df['trend'],
        mode='lines', name='Média (Tendência)',
        line=dict(color='#ff0055', width=3)
    ))
    
    fig_loss.add_trace(go.Scatter(
        x=[df['step'].min(), df['step'].max() + 500], 
        y=[TARGET_LOSS, TARGET_LOSS],
        mode='lines', name='GOD TIER (0.010)',
        line=dict(color='#00ff00', width=2, dash='dash')
    ))

    fig_loss.update_layout(
        title="Curva de Aprendizagem (Zoom Disponível)",
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="white"),
        xaxis=dict(showgrid=True, gridcolor='#333'),
        yaxis=dict(showgrid=True, gridcolor='#333'),
        height=400, margin=dict(l=0, r=0, t=30, b=0)
    )
    # KEY ESTÁTICA: Isto resolve o salto e o erro de ID duplicado
    st.plotly_chart(fig_loss, use_container_width=True, key="main_loss_chart")

    # --- GRÁFICO 2: VELOCIDADE ---
    fig_vel = go.Figure()
    
    fig_vel.add_trace(go.Scatter(
        x=df['step'], y=df['velocity_smooth'],
        mode='lines', name='Velocidade',
        fill='tozeroy', line=dict(color='#ffff00', width=1.5)
    ))
    
    fig_vel.update_layout(
        title="Velocidade de Aprendizagem ( > 0 é bom )",
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color="white"),
        xaxis=dict(showgrid=True, gridcolor='#333'),
        yaxis=dict(showgrid=True, gridcolor='#333'),
        height=200, margin=dict(l=0, r=0, t=30, b=0)
    )
    # KEY ESTÁTICA
    st.plotly_chart(fig_vel, use_container_width=True, key="velocity_chart")

    # --- AUTO-REFRESH ---
    # Espera 2 segundos e depois recarrega a página automaticamente
    time.sleep(2)
    st.rerun()