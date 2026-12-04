import numpy as np

def sigmoid(z):
    return 1/(1+np.exp(-z))

def neuron(x,w,b):
    return sigmoid(np.dot(w,x)+b)

inputs = [
    np.array([0.0,0.0]),
    np.array([0.0,1.0]),
    np.array([1.0,0.0]),
    np.array([1.0,1.0]),
]

def test_gate(name, w, b):
    print(f"{name}: w={w}, b={b}")
    for x in inputs:
        print(f"  x={x} -> {neuron(x, w, b):.4f}")
    print()


test_gate("AND",  np.array([10.0, 10.0]), -15)
test_gate("OR", np.array([10.0,10.0]), -5)
test_gate("NAND", np.array([-10.0, -10.0]), 15)
test_gate("HALF", np.array([0.0, 0.0]), 0)