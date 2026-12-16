# Softmax + sampling — implement temperature, top-k, top-p sampling from a random logits vector. Compare greedy vs. sampled.
import numpy as np


logits = np.random.randn(12).reshape(12,)
# logits = np.arange(12).reshape(3,4)
x = np.array(["apple", "banana", "cherry", "date", "grape", "kiwi","lemon", "mango", "orange", "peach", "raspberry", "watermelon"])
dictionary = {
    "apple":0, 
    "banana":0, 
    "cherry":0, 
    "date":0, 
    "grape":0,
    "kiwi":0,
    "lemon":0, 
    "mango":0, 
    "orange":0,
    "peach":0, 
    "raspberry":0, 
    "watermelon":0
}

def Softmax(x,axis=-1,temp=1):
    if temp <= 0:
        raise ValueError("Temp is invalid")
    x = x - x.max(axis=axis,keepdims=True)
    a = np.exp(x/temp)
    total = a.sum(axis=axis,keepdims=True)
    return a/total


probablity = Softmax(logits.flatten(),temp=1)

def top_k_sample(logits, k=4, temp=1.0):
    prob = Softmax(logits)
    reverse = np.argsort(prob)[::-1][:k]
    filter = np.zeros_like(prob)
    filter[reverse] = prob[reverse]
    return filter / filter.sum()

def top_p_sample(logits, p=0.9, temp=1.0):
    prob = Softmax(logits)
    reverse = np.sort(prob)[::-1]
    accumalte = np.cumsum(reverse)
    consideration = np.searchsorted(accumalte,p)+1
    x = np.argsort(prob)[::-1][:consideration]
    filter = np.zeros_like(prob)
    filter[x] = prob[x]
    return filter / filter.sum()

def greedy(x)->int:
    return int(np.argmax(x))

def sample(logits, temp=1.0):
    probs = Softmax(logits, temp=temp)
    return int(np.random.choice(len(probs), p=probs))  # ← use local   


a = top_k_sample(logits)
b = top_p_sample(logits)
print(a)
print(b)
print(x[greedy(logits)])
print(x[sample(a)])
print(x[sample(b)])
