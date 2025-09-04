import torch
import torch.nn.functional as F

class Trainer:
    def __init__(self, model, learning_rate=0.1, epochs=25, batch_size=10):
        self.model = model
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size

    def train(self, X_train, y_train):
        for epoch in range(self.epochs):
            y_pred = self.model.forward(X_train)
            loss = F.binary_cross_entropy(y_pred.squeeze(), y_train)

            # Backprop
            loss.backward()
            with torch.no_grad():
                self.model.weights -= self.learning_rate * self.model.weights.grad
                self.model.bias -= self.learning_rate * self.model.bias.grad

                # Reset gradients
                self.model.weights.grad.zero_()
                self.model.bias.grad.zero_()

            # print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")