import torch
import pandas as pd


class CancerAssistant:
    def __init__(self, model, dataHandler):
        self.model = model
        self.scaler = dataHandler.scaler
        self.encoder = dataHandler.encoder



    def predict_from_dict(self, patient_data: dict):
        features_df = pd.DataFrame([patient_data], columns=self.scaler.feature_names_in_)
        features_scaled = self.scaler.transform(features_df)
        X_tensor = torch.from_numpy(features_scaled).float()
        with torch.no_grad():
            y_pred = self.model.model.forward(X_tensor).item()
            result = "Malignant" if y_pred >= 0.9 else "Benign"
            confidence = round(y_pred if y_pred >= 0.5 else 1 - y_pred, 2)
            print(f"Prediction: {result} (Confidence: {confidence*100:.2f}%)")
            return {"prediction": result, "confidence": confidence}
