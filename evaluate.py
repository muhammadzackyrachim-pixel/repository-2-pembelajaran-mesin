import yaml
import torch
from models.model import SimpleNN
from src.data_loader import load_data
from src.utils import setup_logger

def evaluate(config: dict) -> float:
    logger = setup_logger("evaluate")
    _, test_loader = load_data(config)

    model = SimpleNN(
        input_dim=config["model"]["input_dim"],
        hidden_dim=config["model"]["hidden_dim"]
    )
    model_path = f"{config['experiment']['log_dir']}/{config['experiment']['name']}.pth"
    model.load_state_dict(torch.load(model_path, map_location="cpu", weights_only=True))
    model.eval()

    criterion = torch.nn.MSELoss()
    total_loss = 0.0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            preds = model(X_batch)
            total_loss += criterion(preds, y_batch).item()

    avg_loss = total_loss / len(test_loader)
    logger.info(f"✅ Test Loss: {avg_loss:.4f}")
    return avg_loss

if __name__ == "__main__":
    with open("configs/default.yaml", "r") as f:
        config = yaml.safe_load(f)
    evaluate(config)