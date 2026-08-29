import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

from network import TrajectoryNet

# --- Configuration Paths ---
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(os.path.dirname(MODEL_DIR), 'dataset', 'flight_data.csv')
SCALER_X_PATH = os.path.join(MODEL_DIR, 'scaler_X.pkl')
SCALER_Y_PATH = os.path.join(MODEL_DIR, 'scaler_Y.pkl')
BEST_MODEL_PATH = os.path.join(MODEL_DIR, 'best_trajectory_net.pth')

# --- Hyperparameters ---
BATCH_SIZE = 512
EPOCHS = 300
LEARNING_RATE = 1e-3
EARLY_STOPPING_PATIENCE = 20

class TrajectoryDataset(Dataset):
    """Custom PyTorch Dataset for Trajectory Data."""
    def __init__(self, X, Y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.Y = torch.tensor(Y, dtype=torch.float32)
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

def main():
    print("=======================================")
    print("  AI Trajectory Engine - Model Training")
    print("=======================================")
    
    # Determine the available device (GPU or CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[*] Hardware Device: {device}")
    
    # 1. Load Dataset
    if not os.path.exists(DATASET_PATH):
        print(f"[!] Error: Dataset not found at {DATASET_PATH}")
        print("    Please run Step 1 (generate_dataset.py) first to generate the CSV.")
        return
        
    print(f"[*] Loading dataset from {DATASET_PATH}...")
    df = pd.read_csv(DATASET_PATH)
    print(f"    Loaded {len(df)} samples.")
    
    # Extract Features and Targets
    feature_cols = ['landing_x', 'landing_y', 'landing_z', 'wind_x', 'wind_y']
    
    # Trigonometric Embedding for Azimuth to prevent angular discontinuity
    df['label_az_sin'] = np.sin(np.radians(df['label_azimuth']))
    df['label_az_cos'] = np.cos(np.radians(df['label_azimuth']))
    
    target_cols = ['label_az_sin', 'label_az_cos', 'label_elevation']
    
    X_raw = df[feature_cols].values
    Y_raw = df[target_cols].values
    
    # 2. Train & Validation Split
    # We use an 80/20 split
    X_train_raw, X_val_raw, Y_train_raw, Y_val_raw = train_test_split(
        X_raw, Y_raw, test_size=0.2, random_state=42
    )
    print(f"[*] Dataset split into {len(X_train_raw)} training and {len(X_val_raw)} validation samples.")
    
    # 3. Data Normalization
    print("[*] Normalizing data distributions...")
    scaler_X = StandardScaler()
    scaler_Y = StandardScaler()
    
    # Fit the scalers strictly on training data to prevent data leakage
    X_train = scaler_X.fit_transform(X_train_raw)
    X_val = scaler_X.transform(X_val_raw)
    
    Y_train = scaler_Y.fit_transform(Y_train_raw)
    Y_val = scaler_Y.transform(Y_val_raw)
    
    # Save scalers for Inference (Step 3)
    joblib.dump(scaler_X, SCALER_X_PATH)
    joblib.dump(scaler_Y, SCALER_Y_PATH)
    print(f"    Saved Input Scaler: {SCALER_X_PATH}")
    print(f"    Saved Target Scaler: {SCALER_Y_PATH}")
    
    # 4. Prepare PyTorch DataLoaders
    train_dataset = TrajectoryDataset(X_train, Y_train)
    val_dataset = TrajectoryDataset(X_val, Y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # 5. Initialize Model, Optimizer, Scheduler, and Loss Function
    model = TrajectoryNet().to(device)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    criterion = nn.MSELoss()  # Mean Squared Error
    
    # 6. Training Loop
    print(f"[*] Commencing Training for {EPOCHS} Epochs...")
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    for epoch in range(EPOCHS):
        # --- Training Phase ---
        model.train()
        train_loss = 0.0
        
        for batch_X, batch_Y in train_loader:
            # Move data to target device (GPU/CPU)
            batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            predictions = model(batch_X)
            loss = criterion(predictions, batch_Y)
            
            # Backward pass & Optimizer Step
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * batch_X.size(0)
            
        train_loss /= len(train_loader.dataset)
        
        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        
        with torch.no_grad():
            for batch_X, batch_Y in val_loader:
                batch_X, batch_Y = batch_X.to(device), batch_Y.to(device)
                
                predictions = model(batch_X)
                loss = criterion(predictions, batch_Y)
                val_loss += loss.item() * batch_X.size(0)
                
        val_loss /= len(val_loader.dataset)
        
        # --- Model Checkpointing & Early Stopping ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            checkpoint_msg = " (Best model saved!)"
            epochs_no_improve = 0
        else:
            checkpoint_msg = ""
            epochs_no_improve += 1
            
        # Step the Learning Rate Scheduler
        scheduler.step(val_loss)
            
        # Logging progress every 5 epochs
        if (epoch + 1) % 5 == 0 or epoch == 0:
            current_lr = optimizer.param_groups[0]['lr']
            print(f"    Epoch [{epoch+1:03d}/{EPOCHS}] | LR: {current_lr:.6f} | Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f}{checkpoint_msg}")
            
        # Evaluate Early Stopping condition
        if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
            print(f"\n[!] Early stopping triggered. Validation loss has plateaued for {EARLY_STOPPING_PATIENCE} consecutive epochs.")
            break
            
    print(f"[*] Training Sequence Complete.")
    print(f"    Best Validation MSE: {best_val_loss:.6f}")
    print(f"    Optimal weights saved to: {BEST_MODEL_PATH}")

if __name__ == '__main__':
    main()
