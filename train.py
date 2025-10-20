# train.py (Versão para a MS-GAN)

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
import os
import time

# Importar as classes e configurações do nosso projeto MS-GAN
import config as cfg
from models import MSGAN_G, MSGAN_D
from data_loader import get_dataloader

# =============================================================================
# A LÓGICA PRINCIPAL DO SCRIPT
# =============================================================================
if __name__ == '__main__':
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Usando o dispositivo: {device}")

    # --- 1. PREPARAÇÃO ---
    os.makedirs(cfg.RESULTS_PATH, exist_ok=True)
    os.makedirs(cfg.MODELS_PATH, exist_ok=True)

    # Obter o DataLoader multi-escala
    dataloader = get_dataloader(cfg.BATCH_SIZE, cfg.SCALES, cfg.NUM_WORKERS)

    # Criar as EQUIPES de redes Multi-Escala
    netG = MSGAN_G(cfg.NZ, cfg.NGF, cfg.NC, cfg.SCALES).to(device)
    netD = MSGAN_D(cfg.NC, cfg.NDF, cfg.SCALES).to(device)

    if torch.cuda.device_count() > 1:
        print(f"A usar {torch.cuda.device_count()} GPUs!")
        netG = nn.DataParallel(netG)
        netD = nn.DataParallel(netD)

    # (A função de inicialização de pesos não precisa ser chamada, pois
    # a arquitetura DCGAN padrão já tem uma boa inicialização, mas se
    # quisesse, você a aplicaria aqui)

    # Definir função de perda e otimizadores
    criterion = nn.BCELoss()
    # Os otimizadores agora recebem os parâmetros de TODAS as sub-redes
    # contidas em netG e netD, graças ao nn.ModuleList.
    optimizerD = optim.Adam(netD.parameters(), lr=cfg.LR, betas=(cfg.BETA1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=cfg.LR, betas=(cfg.BETA1, 0.999))

    # Criar ruído fixo para visualização (a entrada para a MS-GAN é a mesma)
    fixed_noise = torch.randn(64, cfg.NZ, 1, 1, 1, device=device)
    torch.save(fixed_noise, 'fixed_noise.pt')
    print("Tensor de ruído fixo salvo em 'fixed_noise.pt'")

    real_label = 0.9
    fake_label = 0.1

    print("Iniciando o treinamento do modelo MS-GAN 3D...")
    start_time = time.time()

    # --- 2. O LOOP DE TREINAMENTO ---
    for epoch in range(cfg.NUM_EPOCHS):
        for i, data in enumerate(dataloader, 0):
            
            # --- (1) Atualizar a EQUIPE de Discriminadores ---
            netD.zero_grad()
            
            # Os dados reais chegam como uma LISTA de tensores, um para cada escala
            real_data_list = data[0]
            real_cubes_all_scales = [d.to(device) for d in real_data_list]
            b_size = real_cubes_all_scales[0].size(0)
            
            # --- Treinar com o lote de cubos REAIS ---
            label = torch.full((b_size,), real_label, dtype=torch.float, device=device)
            predictions_real = netD(real_cubes_all_scales) # netD retorna uma LISTA de previsões
            
            errD_real_total = 0
            # Calcula a perda para cada escala e soma
            for pred_real in predictions_real:
                errD_real_total += criterion(pred_real.view(-1), label)
                
            errD_real_total.backward()

            # --- Treinar com o lote de cubos FALSOS ---
            noise = torch.randn(b_size, cfg.NZ, 1, 1, 1, device=device)
            fake_cubes_all_scales = netG(noise) # netG retorna uma LISTA de cubos gerados
            label.fill_(fake_label)
            
            # Usamos detach em CADA tensor da lista para não treinar o gerador agora
            predictions_fake = netD([f.detach() for f in fake_cubes_all_scales])
            
            errD_fake_total = 0
            for pred_fake in predictions_fake:
                errD_fake_total += criterion(pred_fake.view(-1), label)

            errD_fake_total.backward()
            
            errD = errD_real_total + errD_fake_total
            optimizerD.step()

            # --- (2) Atualizar a EQUIPE de Geradores ---
            netG.zero_grad()
            label.fill_(real_label)
            
            # Passa a lista de cubos falsos (sem detach!) para o netD
            predictions_fake_for_G = netD(fake_cubes_all_scales)
            
            errG_total = 0
            # O Gerador é penalizado pela soma dos erros em TODAS as escalas
            for pred_fake in predictions_fake_for_G:
                errG_total += criterion(pred_fake.view(-1), label)
                
            errG_total.backward()
            optimizerG.step()
            
            # Relatório de Progresso (mostrando as perdas totais)
            if i % 50 == 0:
                print(f'[{epoch+1}/{cfg.NUM_EPOCHS}][{i}/{len(dataloader)}] '
                      f'Loss_D: {errD.item():.4f} Loss_G: {errG_total.item():.4f}')

        # --- Visualização e Checkpoints ---
        with torch.no_grad():
            fake_samples_list = netG(fixed_noise).detach().cpu()
        
        # Visualizamos a fatia do resultado da MAIOR escala (o último da lista)
        highest_res_samples = fake_samples_list[-1]
        central_slice = highest_res_samples[:, :, cfg.SCALES[-1] // 2, :, :]
        vutils.save_image(central_slice, f"{cfg.RESULTS_PATH}/fake_samples_epoch_{epoch+1}.png", normalize=True)
        
        if (epoch + 1) % 10 == 0: # Salva a cada 10 épocas
            torch.save(netG.state_dict(), f'{cfg.MODELS_PATH}/generator_epoch_{epoch+1}.pth')
            print(f"*** Checkpoint do Gerador da época {epoch+1} salvo! ***")

    # --- FIM DO LOOP DE TREINAMENTO ---

    end_time = time.time()
    print("Treinamento finalizado.")

    # --- Calcular e exibir o tempo total de treinamento ---
    total_seconds = end_time - start_time
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    print(f"Tempo total de treinamento: {int(hours):02d}h {int(minutes):02d}m {int(seconds):02d}s")

    # --- Salvar o modelo final ---
    # É uma boa prática salvar o estado final do modelo, além dos checkpoints.
    final_model_path = os.path.join(cfg.MODELS_PATH, 'generator_final.pth')
    torch.save(netG.state_dict(), final_model_path)
    print(f"Modelo final do Gerador salvo em {final_model_path}")