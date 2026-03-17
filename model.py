import torch
from torch.nn import (Module, Sequential, Conv2d, BatchNorm2d, ReLU, Linear, ConvTranspose2d, Sigmoid)
from torch.distributions.normal import Normal
from torch.functional import F

__all__ = [
    'VariationalEncoder',
    'Decoder'
    'VariationalAE'
]

class ConvolutionalEncoder(Module):
    def __init__(self):
        super().__init__()
        self.encoder = Sequential(
            Conv2d(in_channels=1, out_channels=8, kernel_size=3, stride=2, padding=1),
            BatchNorm2d(8),
            ReLU(True),
            Conv2d(in_channels=8, out_channels=16, kernel_size=3, stride=2, padding=1),
            BatchNorm2d(16),
            ReLU(True),
            Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=2, padding=1),
            BatchNorm2d(32),
            ReLU(True),
            Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=1),
            BatchNorm2d(64),
            ReLU(True)
        )
        self.fc1 = Linear(in_features=69696, out_features=2)

    def forward(self, x):
        q_z = self.encoder(x)
        f_z = torch.flatten(q_z, start_dim=1)
        z = self.fc1(f_z)
        return z

class ConvolutionalDecoder(Module):
    def __init__(self):
        super().__init__()
        self.decoder = Sequential(
            ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=3, stride=2, padding=1),
            BatchNorm2d(32),
            ReLU(True),
            ConvTranspose2d(in_channels=32, out_channels=16, kernel_size=3, stride=2, padding=1),
            BatchNorm2d(16),
            ReLU(True),
            ConvTranspose2d(in_channels=16, out_channels=8, kernel_size=3, stride=2, padding=1),
            BatchNorm2d(8),
            ReLU(True),
            ConvTranspose2d(in_channels=8, out_channels=1, kernel_size=3, stride=2, padding=0),
            Sigmoid()
        )
        self.fc2 = Linear(in_features=2, out_features=69696)

    def forward(self, z):
        z = self.fc2(z)
        z_reshaped = z.view(-1,64,33,33)
        x_hat = self.decoder(z_reshaped)
        return x_hat

class ConvolutionalAE(Module):
    def __init__(self):
        super().__init__()
        self.encoder = ConvolutionalEncoder()
        self.decoder = ConvolutionalDecoder()
    
    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z
    
    def encoder_forward(self, x):
        z = self.encoder(x)
        return z









class VariationalEncoder(Module):
    def __init__(self):
        super().__init__()
        self.encoder = Sequential(
            Conv2d(in_channels=1, out_channels=8, kernel_size=3, stride=2, padding=1),
            BatchNorm2d(8),
            ReLU(True)

        )
    def reparameterise(self, q_z):
        mu = torch.flatten(q_z, start_dim=1)
        logvar = torch.flatten(q_z, start_dim=1)
        sigma = torch.exp(0.5*logvar)
        z = Normal(mu, sigma).rsample()
        return z, mu, sigma

    def forward(self, x):
        q_z = self.encoder(x)
        z, mu, sigma = self.reparameterise(q_z)
        return z, mu, sigma

class Decoder(Module):
    def __init__(self):
        super().__init__()
        self.decoder = Sequential(
            ConvTranspose2d(in_channels=8, out_channels=1, kernel_size=3, stride=2, padding=1),
            Sigmoid()
        )

    def forward(self, z):
        x_hat = self.decoder(z)
        return x_hat

class VariationalAE(Module):
    def __init__(self):
        super().__init__()
        self.encoder = VariationalEncoder()
        self.decoder = Decoder()
    
    def forward(self, x):
        #compute full forward pass of VAE
        x = x
        # encode parameters of latent distribution and # reparameterise using samples from a normal distribution
        z, mu, sigma = self.encoder(x)
        # reshape and decode sample & generate reconstruction
        deconv_input = z.view(-1,8,258,258)
        x_hat = self.decoder(deconv_input)
        # return step outputs reshaped
        return x_hat, z, mu, sigma
    
    def encoder_forward(self, x):
        x = x
        z, mu, sigma = self.encoder(x)
        return z, mu, sigma