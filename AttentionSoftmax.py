# Attention scores — implement softmax(QKᵀ/√d + mask) for random Q, K with a causal mask, verify each row sums to 1 and future positions are zeroed
import numpy as np


np.random.seed(42)
Q = np.random.rand(12).reshape(4,3)
K = np.random.rand(12).reshape(4,3)
d = Q.shape[-1]
print(d)
Score = np.matmul(Q , K.T) / np.sqrt(d)
def softmax(x,axis=-1):
    a = np.exp(x - np.max(x,axis=axis,keepdims=True))
    a = np.where(np.isneginf(a),0.0,a)
    return a / a.sum(axis=-1,keepdims=True)

upper = np.triu(np.ones(Score.shape),k = 1)
mask = np.where(upper == 1, -np.inf, 0.0)

masked_scores = Score + mask

print(masked_scores.shape)     

try:
    print(softmax(masked_scores))
    print(np.sum(softmax(masked_scores),axis=-1))
except Exception as e:
    print(e)
print(masked_scores)

# how will you do here softmax

