import torch

c = torch.tensor([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
c = c / c.max()               

f = 1.8 * (c * 100) + 32     

m = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

for i in range(10000):
    pred = m * c + b
    loss = ((pred - f) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        m -= 0.01 * m.grad  
        b -= 0.01 * b.grad
        m.grad.zero_()
        b.grad.zero_()
    if i % 500 == 0:
        print(f"step {i:4d} | loss={loss.item():.4f} | m={m.item():.4f} b={b.item():.4f}")

print(f"\nDiscovered: F = {m.item():.4f} * C_norm + {b.item():.4f}")
print(f"True:       F = 180.0000 * C_norm + 32.0000")

# Predict 37°C → normalize
c_new = torch.tensor([37.0 / 100.0])
print(f"\n37°C → {(m * c_new + b).item():.2f}°F")   