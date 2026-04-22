import yaml
import torch
import mlflow
from models.model import SimpleNN
from src.data_loader import load_data
from src.utils import set_seed, setup_logger

def train(config: dict) -> None:
    set_seed(config["experiment"]["seed"])
    logger = setup_logger("train")
    logger.info("Memulai training...")

    train_loader, _ = load_data(config)
    model = SimpleNN(
        input_dim=config["model"]["input_dim"],
        hidden_dim=config["model"]["hidden_dim"]
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config["model"]["lr"])
    criterion = torch.nn.MSELoss()

    with mlflow.start_run(run_name=config["experiment"]["name"]):
        mlflow.log_params({
            "batch_size": config["dataset"]["batch_size"],
            "lr": config["model"]["lr"],
            "hidden_dim": config["model"]["hidden_dim"],
            "epochs": config["model"]["epochs"]
        })

        for epoch in range(1, config["model"]["epochs"] + 1):
            model.train()
            total_loss = 0.0
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            avg_loss = total_loss / len(train_loader)
            mlflow.log_metric("train_loss", avg_loss, step=epoch)
            logger.info(f"Epoch {epoch}/{config['model']['epochs']} | Loss: {avg_loss:.4f}")

        # Simpan model
        model_path = f"{config['experiment']['log_dir']}/{config['experiment']['name']}.pth"
        torch.save(model.state_dict(), model_path)
        mlflow.pytorch.log_model(model, "model")
        logger.info(f"Model disimpan di {model_path}")

if __name__ == "__main__":
    with open("configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)
    train(config)