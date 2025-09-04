
import torch

class Evaluator:
    def __init__(self, model):
        self.model = model

    def evaluate(self, X_test, y_test):
        with torch.no_grad():
            y_pred = self.model.forward(X_test)
            y_pred = (y_pred.squeeze() >= 0.5).int()
            accuracy = (y_pred == y_test.int()).float().mean()
            print(f"Test Accuracy: {accuracy.item() * 100:.2f}%")