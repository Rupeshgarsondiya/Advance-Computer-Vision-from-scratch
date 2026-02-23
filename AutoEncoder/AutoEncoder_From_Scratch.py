'''
Name : Rupesh Garsondiya
Email : rupeshgarsondiya.edu@gmail.com
github : @Rupeshgarsondiya
Topic : AutoEncoder From scratch
'''

#Import require module 

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets , transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt


# Check the GPU is avilable or not 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Config Parameter

BATCH_SIZE = 16
LEARNING_RATE = 0.001
tranform_data = transforms.Compose([transforms.ToTensor()])

# Data Loading 


train_dataset = datasets.FashionMNIST("./data",train=True,transform= tranform_data,download=True)

train_loader = DataLoader(dataset=train_dataset,batch_size=BATCH_SIZE,shuffle=True)




# Define the Architechture 


class AutoEncoder(nn.Module):

    def __init__(self,latent_dimension = 32,hidden_dimension=32):

        super().__init__()

        #Encoder
        self.encoder = nn.Sequential(
            nn.Linear(784,hidden_dimension),
            nn.ReLU(),
            nn.Linear(hidden_dimension,latent_dimension),
            nn.ReLU()

        )

        #Decoder

        self.decoder = nn.Sequential(
            nn.Linear(latent_dimension,hidden_dimension),
            nn.ReLU(),
            nn.Linear(hidden_dimension,784),
            nn.Sigmoid()
            
        )

    def forward(self,x):

        z = self.encoder(x)
        x_reconstracted = self.decoder(z)
        return x_reconstracted
    



# Define the model,loss

model = AutoEncoder()

criterion = nn.MSELoss()
optimizer =  optim.AdamW(model.parameters(),lr=LEARNING_RATE)

EPOCH = 20

model.train()

for epoch in range(EPOCH) : 

    # Calculate the total loss of per epochs
    total_loss = 0

    for x,_ in train_loader:

        x = x.view(-1,784).to(device)

        optimizer.zero_grad()

        x_recon = model(x)

        loss = criterion(x_recon,x)

        loss.backward()
        optimizer.step()

        total_loss = total_loss + loss.item()

    avg_loss = total_loss/len(train_loader)

    print(f"Epoch : [{epoch+1}/{EPOCH}] , Loss : {avg_loss:.6f}")


model.eval()


with torch.no_grad():

    x,_ = next(iter(train_loader))
    x = x.view(-1,784).to(device)

    x_recon = model(x)
    # x = x.cpu()

    n = 10

    plt.figure(figsize=(12,3))

    for i in range(n):
        plt.subplot(2,n,i+1)
        plt.imshow(x[i].view(28,28),cmap='gray')
        plt.axis("off")

        plt.subplot(2,n,i+1+n)
        plt.imshow(x_recon[i].view(28,28),cmap="gray")
        plt.axis("off")