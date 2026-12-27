import torch

x = torch.tensor([1., 2., 3.],dtype=torch.int8)

# print(x)
# print(x.shape)
# print(x.dtype)
# print(x.device)

x = torch.zeros(2, 3)
# print(x)

x = torch.zeros((2,3),dtype=torch.int8)
x = torch.randn(2,3)
x = torch.arange(5,10)

if torch.cuda.is_available():
    # print(True)
    x = x.to("cuda")
    

a = torch.randn(1,5,2)    
b = torch.randn(2,2)    
x = (a @ b).cuda()      
c = a.view(5,2)
# print(c.base)
# print(a.base)

y = x.permute(2, 0, 1)

# print(b.ravel())
# print(b)

if torch.cuda.is_available():
    # print(True)
    pass


# x = torch.tensor([3.0], requires_grad=True, dtype=torch.float16).view(2,3,5)
# y = torch.tensor(torch.arange(10))
# print(y)

x = torch.tensor([1.0, 2.0])              # requires_grad=False (data)
w = torch.tensor([3.0], requires_grad=True)
y = (x * w).sum()

print(y.backward())



for i in range(2):
    print(2 * x + 1)

# c = torch.tensor([0.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0])
# f = c * 1.8 + 32  
# m = torch.tensor(0.0, requires_grad=True)  
# b = torch.tensor(0.0, requires_grad=True)   
# pred = m * c + b
# loss = ((pred - f) ** 2).mean()
# print(loss)
# loss.backward()
# print(loss)

w = torch.tensor(3.0,requires_grad=True)
y = w ** 2
loss = y - w
loss2 = y - 0
loss.backward(retain_graph=True)
print(a := w.grad.clone()) 
loss2.backward()
print(w.grad - a) 

