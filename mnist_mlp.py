import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device: ",device)

transform =transforms.ToTensor()
train_data=datasets.MNIST(root="data",train=True,download=True,transform=transform)
test_data=datasets.MNIST(root="data",train=False,download=True,transform=transform)

train_loader=DataLoader(train_data, batch_size=64, shuffle=True)
test_loader=DataLoader(test_data, batch_size=1000)

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten=nn.Flatten()
        self.layer1=nn.Linear(784,128)
        self.relu=nn.ReLU()
        self.layer2=nn.Linear(128,64)
        self.layer3=nn.Linear(64,10)

    def forward(self, x):
        x=self.flatten(x)
        x=self.layer1(x)
        #x=self.relu(x)
        x=self.layer2(x)
        #x=self.relu(x)
        x=self.layer3(x)
        return x

model = MLP().to(device)
print("parameters: ", sum(p.numel() for p in model.parameters()))

loss_fn = nn.CrossEntropyLoss()
optimizer=torch.optim.SGD(model.parameters(), lr=0.1)

def evaluate():
    model.eval()
    correct = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(dim=1) == labels).sum().item()

        return correct/len(test_data)

for epoch in range(15):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device),labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss+=loss.item()

    avg_loss = running_loss/len(train_loader)
    print(f"epoch {epoch+1} loss={avg_loss:.4f} test accuracy={evaluate():.4f}")

