import torch
from torch.utils.data import Dataset
import pandas as pd
from sklearn.preprocessing import StandardScaler

class TelemetryDataset(Dataset):

    def __init__(self, csv_file):

        self.data = pd.read_csv(csv_file)

        X = self.data.drop("failure", axis=1).values
        y = self.data["failure"].values

        scaler = StandardScaler()
        X = scaler.fit_transform(X)

        self.features = torch.tensor(
            X,
            dtype=torch.float32
        )

        self.labels = torch.tensor(
            y,
            dtype=torch.long
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):

        return (
            self.features[idx],
            self.labels[idx]
        )