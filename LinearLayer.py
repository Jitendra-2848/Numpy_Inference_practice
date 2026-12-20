import numpy as np
# Linear layer — implement y = x @ W.T + b and check it against torch.nn.Linear (once you have torch) or just verify shapes by hand.

## Yet to learn and implement so we will skip the torch part as of now 

x = np.random.randn(4,7)
w = np.random.randn(3,7)
b = np.arange(3)


y = x @ w.T + b ## it should give the result of shape as 4,3

try:
    print(y)
except Exception as e:
    print(e)

print(y.shape)