def f(x):
    return x**2

def grad(x):
    return 2*x

def descend(start, lr, steps):
    x=start
    for i in range(steps):
        x=x-lr*grad(x)
        if i%10 == 0 :
            print(f"step {i}: x={x:.4f}")
    return x

for lr in [0.01,0.1,0.5,1.0,1.1]:
    final= descend(start=5.0, lr =lr, steps=50)
    print(f"lr={lr} -> final x = {final:.6f}")
