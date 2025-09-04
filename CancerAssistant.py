class CancerAssistant:
    def __init__(self, model, scaler, encoder):
        self.model = model
        self.scaler = scaler
        self.encoder = encoder

    def predict_from_dict(self, patient_data: dict):
        """
        patient_data: dictionary of feature_name -> value
        """
        import numpy as np
        import torch

        # Convert dict to numpy array
        features = np.array(list(patient_data.values())).reshape(1, -1)

        # Scale like training data
        features_scaled = self.scaler.transform(features)

        # Convert to tensor
        X_tensor = torch.from_numpy(features_scaled).float()

        # Predict
        with torch.no_grad():
            y_pred = self.model.forward(X_tensor).item()
            result = "Malignant" if y_pred >= 0.5 else "Benign"
            confidence = round(y_pred if y_pred >= 0.5 else 1 - y_pred, 2)

        return {"prediction": result, "confidence": confidence}
