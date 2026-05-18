import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader

import wandb

from tqdm import tqdm

from dataset import TelemetryDataset
from model import FailurePredictor
from utils import calculate_accuracy


def main():

    # -----------------------------------
    # Initialize WandB
    # -----------------------------------

    wandb.init(
        project="enterprise-failure-prediction",
        name="mlp-telemetry-model"
    )

    # -----------------------------------
    # Device Configuration
    # -----------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Using Device: {device}")

    # -----------------------------------
    # Load Dataset
    # -----------------------------------

    dataset = TelemetryDataset(
        "telemetry_data.csv"
    )

    train_loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    # -----------------------------------
    # Initialize Model
    # -----------------------------------

    input_size = dataset.features.shape[1]

    model = FailurePredictor(
        input_size
    ).to(device)

    # -----------------------------------
    # Loss Function
    # -----------------------------------

    criterion = nn.CrossEntropyLoss()

    # -----------------------------------
    # Optimizer
    # -----------------------------------

    optimizer = optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=1e-5
    )

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        patience=3,
        factor=0.5
    )

    # -----------------------------------
    # Training Loop
    # -----------------------------------

    epochs = 20

    for epoch in range(epochs):

        model.train()

        total_loss = 0
        total_accuracy = 0

        loop = tqdm(train_loader)

        for features, labels in loop:

            features = features.to(device)
            labels = labels.to(device)

            # Forward Pass
            outputs = model(features)

            # Loss Calculation
            loss = criterion(
                outputs,
                labels
            )

            # Backpropagation
            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            accuracy = calculate_accuracy(
                outputs,
                labels
            )

            total_loss += loss.item()
            total_accuracy += accuracy

            loop.set_description(
                f"Epoch [{epoch+1}/{epochs}]"
            )

            loop.set_postfix(
                loss=loss.item(),
                accuracy=accuracy
            )

        avg_loss = total_loss / len(train_loader)
        avg_accuracy = total_accuracy / len(train_loader)

        scheduler.step(avg_loss)

        # -----------------------------------
        # WandB Logging
        # -----------------------------------

        wandb.log({
            "epoch": epoch + 1,
            "loss": avg_loss,
            "accuracy": avg_accuracy
        })

        print(
            f"Epoch {epoch+1} "
            f"Loss: {avg_loss:.4f} "
            f"Accuracy: {avg_accuracy:.4f}"
        )

    # -----------------------------------
    # Save Model
    # -----------------------------------

    torch.save(
        model.state_dict(),
        "failure_predictor.pth"
    )

    print("Model Saved Successfully")

    wandb.finish()


if __name__ == "__main__":
    main()