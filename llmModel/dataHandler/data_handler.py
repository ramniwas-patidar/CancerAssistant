
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pandas as pd
import torch


class DataHandler:
    def __init__(self, url):
        self.url = url
        self.scaler = StandardScaler()
        self.encoder = LabelEncoder()

    def load_and_preprocess(self, test_size=0.2):
        df = pd.read_csv(self.url)
        df.drop(columns=['id', 'Unnamed: 32'], inplace=True)

        X_train, X_test, y_train, y_test = train_test_split(
            df.iloc[:, 1:], df.iloc[:, 0], test_size=test_size
        )

        # Scale features
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)

        # Encode labels
        y_train = self.encoder.fit_transform(y_train)
        y_test = self.encoder.transform(y_test)
        
        print("Data loaded and preprocessed.")

        # Convert to tensors
        return (
            torch.from_numpy(X_train).float(),
            torch.from_numpy(X_test).float(),
            torch.from_numpy(y_train).float(),
            torch.from_numpy(y_test).float(),
        )