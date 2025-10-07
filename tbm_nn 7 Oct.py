import ast
import os
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --------------------------
# Model definition
# --------------------------
class MLP(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_layers=[128, 256, 128, 64, 16], activation=nn.Tanh()):
        super(MLP, self).__init__()
        layers = []
        prev_dim = input_dim
        for h in hidden_layers:
            layers.append(nn.Linear(prev_dim, h))
            layers.append(activation)
            layers.append(nn.Dropout(0.02))
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# --------------------------
# Metrics
# --------------------------
def evaluate_metrics(y_true, y_pred):
    mse = np.mean((y_true - y_pred) ** 2)
    rmse = np.sqrt(mse)
    mae = np.mean(np.abs(y_true - y_pred))
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - ss_res / ss_tot
    return mse, rmse, mae, r2

# --------------------------
# Main
# --------------------------
def main(args):
    # --------------------------
    # Create log directory
    # --------------------------
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_dir = f"runs/log {timestamp}_{args.epochs}-{args.batch_size}-{args.lr:.4f}[{args.exp_name}]"
    os.makedirs(log_dir, exist_ok=True)

    # --------------------------
    # Load dataset
    # --------------------------
    x_train = pd.read_csv("data/x_training.csv", header=None).values
    y_train = pd.read_csv("data/y_training.csv", header=None).values
    x_test = pd.read_csv("data/x_test.csv", header=None).values
    y_test = pd.read_csv("data/y_test.csv", header=None).values

    input_dim = x_train.shape[1]
    output_dim = y_train.shape[1]

    train_dataset = TensorDataset(torch.tensor(x_train, dtype=torch.float32),
                                  torch.tensor(y_train, dtype=torch.float32))
    test_dataset = TensorDataset(torch.tensor(x_test, dtype=torch.float32),
                                 torch.tensor(y_test, dtype=torch.float32))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # --------------------------
    # Device, model, loss, optimizer
    # --------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MLP(input_dim, output_dim, hidden_layers=args.hidden_layers).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    step_size = max(1, args.epochs // 10)
    gamma = 0.95
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    # --------------------------
    # Save training configuration
    # --------------------------
    metrics_file = os.path.join(log_dir, "metrics.txt")
    with open(metrics_file, "w") as f:
        f.write("=== Training Configuration ===\n")
        f.write(f"Experiment name : {args.exp_name}\n")
        f.write(f"Epochs          : {args.epochs}\n")
        f.write(f"Batch size      : {args.batch_size}\n")
        f.write(f"Learning rate   : {args.lr}\n")
        f.write(f"Hidden layers   : {args.hidden_layers}\n")
        f.write(f"Step size (LR)  : {step_size}\n")
        f.write(f"Gamma (LR decay): {gamma}\n")
        f.write(f"Log directory   : {log_dir}\n\n")
        f.write("=== Final Results ===\n")

    # --------------------------
    # Training loop
    # --------------------------
    history = []
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()

        avg_loss = total_loss / len(train_loader)
        history.append(avg_loss)

        # Print progress every 10 epochs
        if (epoch + 1) % 10 == 0 or epoch == 0 or (epoch + 1) == args.epochs:
            print(f"[{epoch+1}/{args.epochs}] Training Loss: {avg_loss:.6f}")

    # --------------------------
    # Evaluation
    # --------------------------
    model.eval()
    true_labels = []
    predictions = []
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            true_labels.append(y_batch.numpy())
            predictions.append(outputs.cpu().numpy())

    y_true = np.vstack(true_labels)
    y_pred = np.vstack(predictions)

    mse, rmse, mae, r2 = evaluate_metrics(y_true, y_pred)
    final_loss = mse  # same as average criterion

    print("\nFinal Results:")
    print(f"Loss: {final_loss:.6f}")
    print(f"MSE: {mse:.6f}")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE: {mae:.6f}")
    print(f"R²: {r2:.6f}")

    # Save results to metrics.txt
    with open(metrics_file, "a") as f:
        f.write(f"Loss: {final_loss:.6f}\n")
        f.write(f"MSE: {mse:.6f}\n")
        f.write(f"RMSE: {rmse:.6f}\n")
        f.write(f"MAE: {mae:.6f}\n")
        f.write(f"R²: {r2:.6f}\n")

    # --------------------------
    # Save training history
    # --------------------------
    df_history = pd.DataFrame({
        "epoch": list(range(1, args.epochs + 1)),
        "loss": history
    })
    df_history.to_excel(os.path.join(log_dir, "training_log.xlsx"), index=False)

    # --------------------------
    # Save predictions
    # --------------------------
    df_pred = pd.DataFrame(np.hstack([y_true, y_pred]),
                           columns=[f"true_{i+1}" for i in range(y_true.shape[1])] +
                                   [f"pred_{i+1}" for i in range(y_pred.shape[1])])
    df_pred.to_excel(os.path.join(log_dir, "predictions.xlsx"), index=False)

    # --------------------------
    # Set global font to Times New Roman
    # --------------------------
    plt.rcParams['font.family'] = 'Times New Roman'

    # --------------------------
    # Plot training loss
    # --------------------------
    plt.figure()
    plt.plot(range(1, args.epochs + 1), history, label="Training Loss")
    plt.xlabel("Epoch", fontname='Times New Roman')
    plt.ylabel("Loss", fontname='Times New Roman')
    plt.title("Training Loss Curve", fontname='Times New Roman')
    plt.legend(prop={'family': 'Times New Roman'})
    plt.xticks(fontname='Times New Roman')
    plt.yticks(fontname='Times New Roman')
    plt.savefig(os.path.join(log_dir, "loss_curve.png"))
    plt.close()

    # --------------------------
    # Plot true vs predicted for each output
    # --------------------------
    for i in range(y_true.shape[1]):
        plt.figure()
        plt.scatter(y_true[:, i], y_pred[:, i], alpha=0.6)
        plt.plot([y_true[:, i].min(), y_true[:, i].max()],
                 [y_true[:, i].min(), y_true[:, i].max()],
                 'r--')
        plt.xlabel("True", fontname='Times New Roman')
        plt.ylabel("Predicted", fontname='Times New Roman')
        plt.title(f"True vs Predicted - Output {i + 1}", fontname='Times New Roman')
        plt.xticks(fontname='Times New Roman')
        plt.yticks(fontname='Times New Roman')
        plt.savefig(os.path.join(log_dir, f"true_vs_pred_{i + 1}.png"))
        plt.close()

    # --------------------------
    # Save model checkpoint
    # --------------------------
    torch.save(model.state_dict(), os.path.join(log_dir, "model.pt"))

    # --------------------------
    # Update global runs.xlsx
    # --------------------------
    # --------------------------
    # Update global runs.xlsx inside runs/
    # --------------------------
    summary_file = os.path.join("runs", "runs.xlsx")
    run_data = {
        "Timestamp": [timestamp],
        "Experiment": [args.exp_name],
        "Epochs": [args.epochs],
        "Batch size": [args.batch_size],
        "Learning rate": [args.lr],
        "Hidden layers": [str(args.hidden_layers)],
        "Loss": [final_loss],
        "MSE": [mse],
        "RMSE": [rmse],
        "MAE": [mae],
        "R²": [r2],
    }
    df_run = pd.DataFrame(run_data)

    if os.path.exists(summary_file):
        df_existing = pd.read_excel(summary_file)
        df_all = pd.concat([df_existing, df_run], ignore_index=True)
    else:
        df_all = df_run

    df_all.to_excel(summary_file, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a PyTorch MLP model.")
    parser.add_argument("--epochs", type=int, default=200, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--exp_name", type=str, default="exp", help="Experiment name")
    parser.add_argument("--hidden_layers", type=str, default="[128,256,128,64,16]", help="Hidden layer configuration")

    args = parser.parse_args()

    # Convert string argument (like "[64,32,16]") into a Python list
    args.hidden_layers = ast.literal_eval(args.hidden_layers)

    main(args)