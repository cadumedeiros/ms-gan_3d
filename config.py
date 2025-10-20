# config.py (Versão para a MS-GAN)

# =============================================================================
# PARÂMETROS GERAIS
# =============================================================================
# O número de escalas e suas respectivas resoluções.
# A primeira escala é a mais grossa (menor resolução).
SCALES = [8, 32]

# Vamos manter um batch size menor, pois estaremos treinando múltiplas redes.
BATCH_SIZE = 8
NUM_WORKERS = 8

# =============================================================================
# PARÂMETROS DA ARQUITETURA DOS MODELOS
# =============================================================================
# O número de canais nos nossos dados 3D (1 para objetos binários).
NC = 1      
# Tamanho do vetor de ruído (latent vector) que inicia a cadeia.
NZ = 128    
# Profundidade das feature maps do Gerador. Usaremos um valor robusto.
NGF = 64    
# Profundidade das feature maps do Discriminador.
NDF = 64    

# =============================================================================
# PARÂMETROS DO TREINAMENTO
# =============================================================================
# A tarefa é mais complexa, então um bom número de épocas é necessário.
NUM_EPOCHS = 200 
# Usaremos a taxa de aprendizado baixa que se mostrou mais estável.
LR = 0.0001       
BETA1 = 0.5       

# =============================================================================
# CAMINHOS E DIRETÓRIOS
# =============================================================================
RESULTS_PATH = 'results'
MODELS_PATH = 'saved_models'