'''
Author  : Rupesh Garsondiya
github  : @Rupesh garsondiya
Email   : rupeshgarsondiya.edu@gmail.com
Tpoic   : Variational AutoEncoder From Scratch
'''


# import require module 

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets , transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


# set if cuda is avilable 
device = torch.device("cuda" if torch.cuda.is_available else 'cpu')

print(f"---------- Training ON {device} -----------")
print()

# Cerate batcher

BATCH_SIZE = 64
print(f"Batch Size :  {BATCH_SIZE}")


transform_data = transforms.Compose([transforms.ToTensor()])


train_dataset = datasets.MNIST(root='./data',
                                      train=True,
                                      download=True,
                                      transform=transform_data)


train_loader = DataLoader(dataset=train_dataset,batch_size=BATCH_SIZE,shuffle=True)


# Define the Architechture of VAE

latent_dim = 64

class VAE(nn.Module):

    def __init__(self,input_dim = 788,
                 hidden_dim = 256,
                 latent_dim = latent_dim):
        super().__init__()
        
        #Encoder
        self.fc1 = nn.Linear(input_dim,hidden_dim)
        self.fcmu = nn.Linear(hidden_dim,latent_dim)
        self.fc_log_var = nn.Linear(hidden_dim,latent_dim)

        #Decoder

        self.fc2 = nn.Linear(latent_dim,hidden_dim)
        self.fc3 = nn.Linear(hidden_dim,input_dim)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def encode(self,x):
        h = self.relu(self.fc1(x))
        mu = self.fcmu(h)
        logvar = self.fc_log_var(h)

        return mu , logvar

    def decode(self,z):
        h = self.relu(self.fc2(z))
        out = self.sigmoid(self.fc3(h))
        return out

    def reparameterize(self,mu , log_var):
        std = torch.exp(0.5*log_var)
        eps = torch.randn_like(std)
        z = mu+eps*std
        return z


    def forward(self,x):
        mu,logvar = self.encode(x)
        z = self.reparameterize(mu,log_var=logvar)
        x_recon = self.decode(z)

        return x_recon , mu , logvar

# Define the loss function

def VAE_Loss(x_recon,x,mu,logvar):
    
    recon_loss = nn.functional.mse_loss(x_recon,x)
    kl_loss = 0.5 * torch.sum(mu**2 + logvar.exp()-logvar-1)

    return recon_loss+kl_loss



model  = VAE()
optimizer = optim.AdamW(model.parameters(),lr=0.001)

epoch = 5

model.train()

for epochs in range(epoch):

    total_loss = 0

    for x,_ in train_loader :

        x = x.view(-1,784)

        optimizer.zero_grad()

        recon ,mu,logvar = model(x)

        loss = VAE_Loss(recon,x,mu,logvar)

        loss.backward()

        optimizer.step()

        total_loss = total_loss + loss.item()
    
    avg_loss = total_loss/len(train_dataset)
    print(f"Epochs : [{epochs+1}/{epoch}] , Loss : {avg_loss:.4f}")