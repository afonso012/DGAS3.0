import jax
import jax.numpy as jnp

class DGAS_ODESolver:
    def __init__(self, model, params):
        self.model = model
        self.params = params

    def sample(self, mixture, steps=16):
        """
        CORREÇÃO SOURCE-TO-TARGET:
        O modelo aprendeu a viajar da MISTURA (t=0) para a BATERIA (t=1).
        
        Não usamos ruído aleatório! O ponto de partida é a própria música suja.
        """
        
        # 1. O Ponto de Partida (x_t) é a Mistura Original
        # (Antes estava a gerar ruído aleatório aqui, o que causou o estrondo)
        x_t = mixture 
        
        # A condição também é a mistura (o mapa)
        condition = mixture
        
        dt = 1.0 / steps
        
        # Loop de Euler: Viajar de t=0 (Mistura) até t=1 (Bateria)
        for i in range(steps):
            # Tempo atual (ex: 0.0, 0.1, 0.2...)
            t_scalar = i / steps
            
            # Criar vetor de tempo para o batch
            # Shape: (Batch,)
            t = jnp.ones((mixture.shape[0],)) * t_scalar
            
            # O modelo prevê a direção: "O que tenho de subtrair para virar bateria?"
            v = self.model.apply({'params': self.params}, x_t, t, condition)
            
            # Atualizar o áudio
            x_t = x_t + v * dt
            
        return x_t