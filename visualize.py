# visualize.py

import torch
import pyvista as pv
import numpy as np
import os

# Importar as nossas classes e configurações
import config as cfg
from models import MSGAN_G

# =============================================================================
# --- CONFIGURAÇÕES DE VISUALIZAÇÃO ---
# Altere estes valores para analisar diferentes resultados.
# =============================================================================
# O número da época do modelo que você quer carregar.
EPOCH_TO_LOAD = 10

# Olhe para a sua imagem 2D e escolha qual amostra (de 0 a 63) você quer ver em 3D.
# 0 é o canto superior esquerdo, 7 é o final da primeira linha, etc.
IDX_TO_VISUALIZE = 0 

# =============================================================================
# --- CÓDIGO PRINCIPAL ---
# =============================================================================
if __name__ == '__main__':
    # Construir o caminho para o modelo da época escolhida
    model_file = f'generator_epoch_{EPOCH_TO_LOAD}.pth'
    MODEL_PATH = os.path.join(cfg.MODELS_PATH, model_file)
    NOISE_PATH = 'fixed_noise.pt'

    # Verificar se os arquivos necessários existem
    if not os.path.exists(MODEL_PATH):
        print(f"Erro: Arquivo do modelo não encontrado em '{MODEL_PATH}'")
        print("Verifique se o número da época está correto e se o treinamento já salvou este checkpoint.")
        exit()
    if not os.path.exists(NOISE_PATH):
        print(f"Erro: Arquivo de ruído '{NOISE_PATH}' não encontrado.")
        print("Certifique-se de que o script de treino foi executado e salvou o ruído fixo.")
        exit()

    # Decidir qual dispositivo usar
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # 1. Carregar a equipa de Geradores (MSGAN_G) treinada
    netG = MSGAN_G(cfg.NZ, cfg.NGF, cfg.NC, cfg.SCALES).to(device)
    netG.load_state_dict(torch.load(MODEL_PATH))
    netG.eval() # Colocar o modelo em modo de avaliação

    # 2. Carregar a "chave" de ruído exata usada no treinamento
    fixed_noise = torch.load(NOISE_PATH).to(device)
    print(f"Modelo da época {EPOCH_TO_LOAD} e ruído fixo carregados com sucesso.")

    # 3. Gerar a LISTA de objetos em todas as escalas
    print("Gerando o objeto 3D...")
    with torch.no_grad():
        generated_objects_list = netG(fixed_noise)

    # 4. Selecionar o resultado da MAIOR escala (o produto final)
    # A nossa MSGAN_G retorna uma lista [resultado_8x8x8, resultado_32x32x32].
    # Pegamos o último item [-1] para a melhor qualidade.
    highest_res_objects = generated_objects_list[-1].detach().cpu()
    
    # 5. Escolher a amostra específica que queremos inspecionar do lote
    amostra_escolhida = highest_res_objects[IDX_TO_VISUALIZE]
    print(f"Visualizando a amostra de índice {IDX_TO_VISUALIZE} com PyVista...")

    # 6. Preparar os dados e visualizar com PyVista
    voxel_grid = amostra_escolhida.squeeze().numpy()
    voxel_grid_bool = voxel_grid > 0.0 # Binariza para ter True/False

    grid = pv.ImageData()
    grid.dimensions = np.array(voxel_grid_bool.shape) + 1
    grid.cell_data["values"] = voxel_grid_bool.flatten(order="F")
    
    plotter = pv.Plotter(window_size=[800, 800])
    # Filtra o grid para mostrar apenas os voxels "ligados"
    plotter.add_mesh(grid.threshold(0.5), show_edges=True, color='cyan')
    plotter.show_grid()
    
    plotter.show()