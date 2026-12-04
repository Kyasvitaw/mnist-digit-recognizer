import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

# paste your CNN class definition here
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

    
model = CNN()
model.load_state_dict(torch.load("mnist_cnn.pt", map_location="cpu"))
model.eval()

img = Image.open("digit_2.png").convert("L").resize((28, 28))
x = transforms.ToTensor()(img).unsqueeze(0)      # unsqueeze adds the batch dimension

with torch.no_grad():
    probs = torch.softmax(model(x), dim=1)[0]

print("predicted:", probs.argmax().item())
for d, p in enumerate(probs):
    print(f"  {d}: {p:.3f}")