# models.py (Versão Final - Explícita e Robusta)

import torch
import torch.nn as nn

# =============================================================================
# BLOCOS DE CONSTRUÇÃO EXPLÍCITOS
# =============================================================================

class Generator_8(nn.Module):
    """Gerador específico para a escala 8x8x8."""
    def __init__(self, in_channels, ngf, nc):
        super(Generator_8, self).__init__()
        self.main = nn.Sequential(
            # Entrada (in_channels) x 1x1x1 -> Saída (ngf*2) x 4x4x4
            nn.ConvTranspose3d(in_channels, ngf * 2, 4, 1, 0, bias=False),
            nn.BatchNorm3d(ngf * 2),
            nn.ReLU(True),
            # Entrada (ngf*2) x 4x4x4 -> Saída (nc) x 8x8x8
            nn.ConvTranspose3d(ngf * 2, nc, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    def forward(self, input):
        return self.main(input)

class Generator_32(nn.Module):
    """Gerador específico para a escala 32x32x32."""
    def __init__(self, in_channels, ngf, nc):
        super(Generator_32, self).__init__()
        self.main = nn.Sequential(
            # Entrada (in_channels) x 1x1x1 -> Saída (ngf*8) x 4x4x4
            nn.ConvTranspose3d(in_channels, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm3d(ngf * 8),
            nn.ReLU(True),
            # Saída: (ngf*4) x 8x8x8
            nn.ConvTranspose3d(ngf * 8, ngf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm3d(ngf * 4),
            nn.ReLU(True),
            # Saída: (ngf*2) x 16x16x16
            nn.ConvTranspose3d(ngf * 4, ngf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm3d(ngf * 2),
            nn.ReLU(True),
            # Saída: (nc) x 32x32x32
            nn.ConvTranspose3d(ngf * 2, nc, 4, 2, 1, bias=False),
            nn.Tanh()
        )
    def forward(self, input):
        return self.main(input)

class Discriminator_8(nn.Module):
    """Discriminador específico para a escala 8x8x8."""
    def __init__(self, nc, ndf):
        super(Discriminator_8, self).__init__()
        self.main = nn.Sequential(
            # Entrada (nc) x 8x8x8 -> Saída (ndf) x 4x4x4
            nn.Conv3d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # Entrada (ndf) x 4x4x4 -> Saída 1x1x1
            nn.Conv3d(ndf, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )
    def forward(self, input):
        return self.main(input)

class Discriminator_32(nn.Module):
    """Discriminador específico para a escala 32x32x32."""
    def __init__(self, nc, ndf):
        super(Discriminator_32, self).__init__()
        self.main = nn.Sequential(
            # Entrada (nc) x 32x32x32 -> Saída (ndf) x 16x16x16
            nn.Conv3d(nc, ndf, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            # Saída: (ndf*2) x 8x8x8
            nn.Conv3d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm3d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),
            # Saída: (ndf*4) x 4x4x4
            nn.Conv3d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm3d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),
            # Saída: 1x1x1
            nn.Conv3d(ndf * 4, 1, 4, 1, 0, bias=False),
            nn.Sigmoid()
        )
    def forward(self, input):
        return self.main(input)

# =============================================================================
# CLASSES PRINCIPAIS DA MS-GAN (que agora usam os blocos explícitos)
# =============================================================================

class MSGAN_G(nn.Module):
    def __init__(self, nz, ngf, nc, scales):
        super(MSGAN_G, self).__init__()
        self.scales = scales
        
        # Cria a lista de geradores com base nas classes explícitas
        self.generators = nn.ModuleList()
        # Primeiro gerador (escala 8) recebe o ruído
        self.generators.append(Generator_8(nz, ngf, nc))
        # Segundo gerador (escala 32) recebe a saída do anterior (nc canais)
        self.generators.append(Generator_32(nc, ngf, nc))
            
        self.upsample = nn.Upsample(scale_factor=4, mode='trilinear', align_corners=False)

    def forward(self, noise):
        # A primeira escala (a mais grossa) recebe o ruído
        previous_output = self.generators[0](noise)
        all_outputs = [previous_output]
        
        # Upsample de 8x8x8 para 32x32x32 (scale_factor=4)
        # Atenção: O upsample aqui é de 8 para 32, então o fator é 4, não 2.
        # Isto é uma correção importante da lógica anterior.
        upsampled_output = self.upsample(previous_output)
        current_output = self.generators[1](upsampled_output)
        all_outputs.append(current_output)
            
        return all_outputs

class MSGAN_D(nn.Module):
    def __init__(self, nc, ndf, scales):
        super(MSGAN_D, self).__init__()
        self.scales = scales
        
        # Cria a lista de discriminadores com base nas classes explícitas
        self.discriminators = nn.ModuleList()
        self.discriminators.append(Discriminator_8(nc, ndf))
        self.discriminators.append(Discriminator_32(nc, ndf))

    def forward(self, images):
        predictions = []
        for i in range(len(self.scales)):
            prediction = self.discriminators[i](images[i])
            predictions.append(prediction)
            
        return predictions