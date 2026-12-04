import torch
from preprocess import CNN, load_model

model = load_model()
dummy = torch.randn(1, 1, 28, 28)

torch.onnx.export(
    model, dummy, "mnist_cnn.onnx",
    input_names=["input"],
    output_names=["logits"],
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    opset_version=17,
    dynamo=False,
)
print("exported mnist_cnn.onnx")