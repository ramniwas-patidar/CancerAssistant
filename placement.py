import torch
import torch.nn.functional as f


# Forward pass
#  x == 6.7, y = 0
x = torch.tensor(6.7)
y = torch.tensor(0.0)
w = torch.tensor(1.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
z = w * x + b # linear function /transformation
y_pred = torch.sigmoid(z) # activation function
loss =  f.binary_cross_entropy(y_pred, y) # loss function

#backward pass
loss.backward()

print("x:", x)
print("y:", y)
print("w:", w)
print("b:", b)
print("z", z)
print("loss", loss)
print("y_pred:", y_pred)


print("dy/dx:", w.grad)  # Should print 6.7 since dy/dx = w and w=6.7   
print("dy/db:", b.grad)  # Should print 1 since dy/db = 1