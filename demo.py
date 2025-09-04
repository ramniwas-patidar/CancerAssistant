import torch 

print("Hello, PyTorch!")
print("PyTorch version:", torch.__version__)


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

if device.type == 'mps':
    print("MPS is available. Using MPS device.")
else:
    print("MPS is not available. Using CPU device.")
    
    
x = torch.tensor([[1, 2], [3, 4]],device=device,dtype=torch.float32)
y = torch.tensor([[5, 6], [7, 8]], device=device,dtype=torch.float32)
z = torch.matmul(x, y)  
# print("Result of matrix multiplication:\n", z)


# a = torch.arange(2,10, device=device)
# a = torch.linspace(0,2,10, device=device)
# print("Empty tensor:\n", a)
# print("data type:", a.dtype)

# a = torch.tensor([[1,2,3],[4,5,6]], device=device)
# a = a * 3

# print("Original tensor:\n", a)
# print("data type:", b.dtype)  


# print("data type:", z.dtype)


x  = torch.tensor(3.0, device=device , requires_grad=True)
y = x**2

print("y:", y)


y.backward()
print("dy/dx:", x.grad)  # Should print 6.0 since dy/dx = 2*x and x=3.0
 