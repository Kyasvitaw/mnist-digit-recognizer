import numpy as np
x=2.0 #single input
y=0.8 #single output

def sigmoid(z):
    return 1/(1+np.exp(-z))

def sigmoid_prime(z):
    x=sigmoid(z)
    return x*(1-x)

def forward(w,b):
    z=w*x+b
    a=sigmoid(z)
    loss=(a-y)**2
    return z,a,loss

def gradients(w,b):
    z,a,loss=forward(w,b)
    dl_da=2*(a-y)
    da_dz=sigmoid_prime(z)
    dz_dw=x
    dl_dw=dl_da*da_dz*dz_dw
    dl_db=dl_da*da_dz
    return dl_dw,dl_db

#----training----
w,b=0,0
lr=0.5
for step in range(50):
    _,a,loss=forward(w,b)
    dl_dw, dl_db=gradients(w,b)
    w=w-lr*dl_dw
    b=b-lr*dl_db
    if step%10==0:
        print(f"step {step:4d} loss={loss:.6f} a={a:.4f} w={w:.4f} b={b:.4f}")

 # --- gradient check ---
print()
h = 1e-5
w, b = 0.3, -0.2        # arbitrary test point, nothing special about it
ana_w, ana_b = gradients(w, b)
num_w = (forward(w + h, b)[2] - forward(w - h, b)[2]) / (2 * h)
num_b = (forward(w, b + h)[2] - forward(w, b - h)[2]) / (2 * h)
print(f"dL/dw  analytical={ana_w:.8f}  numerical={num_w:.8f}")
print(f"dL/db  analytical={ana_b:.8f}  numerical={num_b:.8f}")      