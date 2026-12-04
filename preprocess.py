import glob, os
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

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

def load_model(path="mnist_cnn.pt"):
    model=CNN()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    model.eval()
    return model

def naive(img):
    """The broken version - baseline for comparsion"""
    arr=np.array(img.convert("L").resize((28,28)),dtype=np.float32)/255
    return torch.tensor(arr)[None, None]

def preprocess(img):
    arr=np.array(img.convert("L"), dtype=np.float32)
    arr=255.0-arr
    arr[arr<50]=0
    #step 3 - bounding box
    if(arr.max()==0):
        return None
    rows= np.any(arr>0, axis=1)
    cols= np.any(arr>0, axis=0)
    y0, y1=np.where(rows)[0][[0,-1]]
    x0, x1=np.where(cols)[0][[0,-1]]
    cropped = arr[y0:y1+1, x0:x1+1]

    #step 4 - resize
    h, w = cropped.shape
    scale = 20.0 / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    small = np.array(Image.fromarray(cropped.astype(np.uint8)).resize((nw, nh), Image.LANCZOS), dtype=np.float32)

    #step 5
    canvas = np.zeros((28, 28), dtype=np.float32)
    y0, x0 = (28 - nh) // 2, (28 - nw) // 2
    canvas[y0:y0+nh, x0:x0+nw] = small

    ys, xs = np.indices(canvas.shape)
    total_mass = canvas.sum()
    cy = (ys * canvas).sum() / total_mass
    cx = (xs * canvas).sum() / total_mass
    canvas = np.roll(canvas, (round(13.5 - cy), round(13.5 - cx)), axis=(0, 1))

    return torch.tensor(canvas / 255.0, dtype=torch.float32)[None, None]

def predict(model, x):
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0]
    return probs.argmax().item(), probs.max().item()


if __name__ == "__main__":
    model = load_model()
    n_naive = n_pre = total = 0

    for path in sorted(glob.glob("test_digits/*.png")):
        truth = int(os.path.basename(path)[0])
        img = Image.open(path)

        pn, cn = predict(model, naive(img))
        pp, cp = predict(model, preprocess(img))

        n_naive += (pn == truth)
        n_pre += (pp == truth)
        total += 1
        print(f"{os.path.basename(path):12s} truth={truth}  naive={pn} ({cn:.2f})  pre={pp} ({cp:.2f})")

    print(f"\nnaive: {n_naive}/{total}   preprocessed: {n_pre}/{total}")