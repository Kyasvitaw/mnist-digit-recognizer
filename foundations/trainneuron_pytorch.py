import torch 
x=torch.tensor(2.0)
y=torch.tensor(0.8)
w=torch.tensor(0.3, requires_grad=True)
b=torch.tensor(-0.2, requires_grad=True)

lr=0.1
for steps in range(501):
    z=w*x + b
    a=torch.sigmoid(z)
    loss = (a-y)**2

    loss.backward()

    # print(w.grad, b.grad)
    
    with torch.no_grad():
        w-=w.grad*lr
        b-=b.grad*lr
    w.grad=None
    b.grad=None
    if steps%100==0:
        print(f"step {steps:4d} loss={loss.item():.6f} a={a.item():.4f}")

print(w, b)