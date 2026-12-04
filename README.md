# MNIST Digit Recognizer

Draw a digit, get a prediction. The model runs entirely in your browser — no server, no API calls.

**Live demo:** https://kyasvitaw.github.io/mnist-digit-recognizer/

## Results

| model | parameters | test accuracy |
|---|---|---|
| MLP (784→128→64→10), best over 15 epochs | 109,386 | 98.05% |
| CNN (2 conv blocks + classifier head), 5 epochs | 421,642 | **99.10%** |

The CNN more than halved the error rate — 195 mistakes per 10,000 down to 90. The MLP plateaued around 98% no matter how long it trained, and adding a fourth layer made it *worse* (96.45%): the extra depth slowed convergence without adding useful capacity.

On hand-drawn input through the browser: **10/10** on a pass of the digits 0–9.

## The preprocessing is the actual project

A model with 99.1% test accuracy scored **3 out of 7** on my own hand-drawn digits. Nothing was wrong with the model — the input didn't look like what it was trained on.

MNIST digits aren't raw drawings. Each one is size-normalized to fit a 20×20 box preserving aspect ratio, then centred in a 28×28 frame **by centre of mass**, as white strokes on black. A canvas drawing is none of those things: it's black on white, arbitrary size, arbitrary position.

So the pipeline reproduces that normalization:

1. Greyscale and invert
2. Threshold out background noise
3. Crop to the digit's bounding box
4. Scale the longest side to 20px, preserving aspect ratio
5. Paste into 28×28, shifted so the centre of mass lands at the centre
6. Normalize to [0, 1]

Same weights, same model: **3/7 → 7/7**. Confidence went from ~0.30 — effectively guessing on a 10-class problem — to 0.98+ on most digits.

The model was never the hard part.

## Model

```
Conv2d(1, 32, 3, padding=1)  → ReLU → MaxPool2d(2)    [1,28,28] → [32,14,14]
Conv2d(32, 64, 3, padding=1) → ReLU → MaxPool2d(2)              → [64,7,7]
Flatten → Linear(3136, 128) → ReLU → Linear(128, 10)
```

421,642 parameters, 95% of them in the first fully-connected layer — the convolutions do the visual work with under 19,000 between them.

Adam at lr=0.001, cross-entropy loss, 5 epochs. Exported to ONNX (1.7 MB) and run client-side with `onnxruntime-web`, verified against the PyTorch original to within 4e-6.

## Layout

```
foundations/      a single neuron with backprop derived by hand and verified
                  against a numerical gradient check, before any framework
mnist_mlp.py      baseline MLP
mnist_cnn.py      the CNN: training and weight export
preprocess.py     the pipeline, with a test harness over test_digits/
export_onnx.py    PyTorch → ONNX, plus a parity check
docs/             the deployed site (index.html + model)
```

## Running locally

```bash
pip install torch torchvision onnx onnxruntime
python mnist_cnn.py        # trains, saves mnist_cnn.pt
python export_onnx.py      # exports docs/mnist_cnn.onnx
cd docs && python -m http.server 8000
```

## Stack

PyTorch · ONNX · onnxruntime-web · vanilla JavaScript · GitHub Pages
