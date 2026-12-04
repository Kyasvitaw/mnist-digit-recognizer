import numpy as np, torch, onnxruntime as ort
from preprocess import load_model

model = load_model()
sess = ort.InferenceSession("mnist_cnn.onnx")

x = torch.randn(1, 1, 28, 28)
torch_out = model(x).detach().numpy()
onnx_out = sess.run(None, {"input": x.numpy()})[0]

print("max difference:", np.abs(torch_out - onnx_out).max())