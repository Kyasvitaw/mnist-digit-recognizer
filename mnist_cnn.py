import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
print("device: ", device)

transform = transforms.ToTensor()
train_data = datasets.MNIST(root="data", train=True, download=True,transform=transform)
test_data = datasets.MNIST(root="data", train=False, download=True,transform=transform)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=1000)

class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(1,32,kernel_size=3,padding=1)
        self.conv2=nn.Conv2d(32,64,kernel_size=3,padding=1)
        self.pool=nn.MaxPool2d(2)
        self.relu=nn.ReLU()
        self.flatten=nn.Flatten()
        self.fc1=nn.Linear(3136,128)
        self.fc2=nn.Linear(128,10)

    def forward(self,x):
        x=self.conv1(x)
        x=self.relu(x)
        x=self.pool(x)
        x=self.conv2(x)
        x=self.relu(x)
        x=self.pool(x)
        x=self.flatten(x)
        x=self.fc1(x)
        x=self.relu(x)
        x=self.fc2(x)
        return x

model = CNN().to(device)
for name, p in model.named_parameters():
    print(f"{name:12s} {str(tuple(p.shape)):20s} {p.numel():>8}")
print("total: ", f"{sum(p.numel() for p in model.parameters()):,}")

loss_fn = nn.CrossEntropyLoss()
optimizer=torch.optim.Adam(model.parameters(), lr=0.001)

def evaluate():
    model.eval()
    correct=0
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            correct += (model(images).argmax(dim=1) == labels).sum().item()

    return correct/ len(test_data)

for epoch in range(5):
    model.train()
    running_loss = 0.0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = loss_fn(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    print(f"epoch {epoch + 1}  loss={avg_loss:.4f}  test accuracy={evaluate():.4f}")

torch.save(model.state_dict(), "mnist_cnn.pt")
print("saved mnist_cnn.pt")      