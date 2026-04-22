import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader

def load_data(config: dict) -> tuple[DataLoader, DataLoader]:
    df = pd.read_csv(config["dataset"]["path"])
    X = torch.tensor(df.drop(columns=["target"]).values, dtype=torch.float32)
    y = torch.tensor(df["target"].values, dtype=torch.float32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config["dataset"]["test_split"], random_state=42
    )

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=config["dataset"]["batch_size"],
        shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(X_test, y_test),
        batch_size=config["dataset"]["batch_size"],
        shuffle=False
    )
    return train_loader, test_loader