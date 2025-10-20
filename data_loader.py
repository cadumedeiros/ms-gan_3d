# data_loader.py (Versão para a MS-GAN)

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from scipy.ndimage import zoom # Ferramenta para redimensionar arrays 3D

# --- As "Máquinas" que criam as formas em alta resolução ---

def criar_cubo_3d(grid_size=32):
    """Cria um cubo sólido de tamanho e posição aleatórios."""
    mundo_3d = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)
    tamanho_cubo = np.random.randint(grid_size // 2, (grid_size // 2) + 5) # Cubos um pouco maiores
    limite = grid_size - tamanho_cubo
    x_start, y_start, z_start = np.random.randint(0, limite, size=3)
    mundo_3d[z_start:z_start+tamanho_cubo, y_start:y_start+tamanho_cubo, x_start:x_start+tamanho_cubo] = 1.0
    return mundo_3d

def criar_esfera_3d(grid_size=32):
    """Cria uma esfera sólida de tamanho e posição aleatórios."""
    mundo_3d = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)
    raio = np.random.randint(grid_size // 5, grid_size // 3) # O raio máximo é agora 1/3 do grid
    limite = grid_size - (2 * raio)
    centro_x, centro_y, centro_z = np.random.randint(raio, limite, size=3)
    z, y, x = np.ogrid[-centro_z:grid_size-centro_z, -centro_y:grid_size-centro_y, -centro_x:grid_size-centro_x]
    mascara = x*x + y*y + z*z <= raio*raio
    mundo_3d[mascara] = 1.0
    return mundo_3d

# --- A Nova Lógica Multi-Escala ---

def criar_amostra_multiescala(scales):
    """
    Gera uma forma (cubo ou esfera) na resolução mais alta e, em seguida,
    cria versões de resolução mais baixa a partir dela.
    """
    highest_res = scales[-1] # A maior resolução é a última da lista (ex: 32)
    
    # 1. Decide aleatoriamente qual forma criar na resolução máxima.
    #    Para garantir que a GAN aprenda as duas, vamos forçar um equilíbrio 50/50.
    if np.random.rand() < 0.5:
        amostra_hr = criar_cubo_3d(highest_res)
    else:
        amostra_hr = criar_esfera_3d(highest_res)

    # 2. Cria uma lista para guardar as versões de todas as escalas.
    amostras_multiescala = []
    
    # 3. Gera as versões de cada escala por downsampling.
    for scale_size in scales:
        if scale_size == highest_res:
            amostras_multiescala.append(amostra_hr)
        else:
            # Calcula o fator de zoom (ex: 8 / 32 = 0.25)
            zoom_factor = scale_size / highest_res
            # Redimensiona o array 3D. order=1 é um método de interpolação rápido (linear).
            amostra_lr = zoom(amostra_hr, zoom_factor, order=1)
            # Garante que os valores continuem binários (0 ou 1) após a interpolação.
            amostra_lr = (amostra_lr > 0.5).astype(np.float32)
            amostras_multiescala.append(amostra_lr)
            
    # Retorna a lista de amostras, da escala mais grossa para a mais fina.
    return amostras_multiescala

# --- A Classe Dataset e o DataLoader ---

class Dataset3DMultiEscala(Dataset):
    def __init__(self, num_amostras=20000, scales=[8, 32]):
        self.num_amostras = num_amostras
        self.scales = scales
        
    def __len__(self):
        return self.num_amostras

    def __getitem__(self, idx):
        # Gera uma lista de arrays NumPy, um para cada escala.
        lista_de_amostras_numpy = criar_amostra_multiescala(self.scales)
        
        # Converte cada array NumPy para um Tensor PyTorch e adiciona o canal.
        lista_de_tensores = [torch.from_numpy(amostra).unsqueeze(0) for amostra in lista_de_amostras_numpy]
        
        # O DataLoader agora vai retornar uma LISTA de tensores.
        return lista_de_tensores, 0

def get_dataloader(batch_size, scales, num_workers):
    dataset = Dataset3DMultiEscala(scales=scales)
    dataloader = DataLoader(dataset, 
                          batch_size=batch_size, 
                          shuffle=True, 
                          num_workers=num_workers,
                          pin_memory=True)
    return dataloader