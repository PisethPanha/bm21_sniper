import torch
import torch.nn as nn

class TrajectoryNet(nn.Module):
    """
    Neural Network to predict launch angles (Azimuth, Elevation)
    based on landing coordinates and environmental winds.
    """
    def __init__(self):
        super(TrajectoryNet, self).__init__()
        
        # Input features (5): landing_x, landing_y, landing_z, wind_x, wind_y
        # Output targets (3): az_sin, az_cos, elevation
        
        # We use a Multi-Layer Perceptron (MLP) architecture
        # with Batch Normalization and SiLU activation for smoother physical dynamics.
        self.network = nn.Sequential(
            nn.Linear(5, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(),
            
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(),
            
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(),
            
            nn.Linear(1024, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(),
            
            nn.Linear(1024, 3)
        )
        
    def forward(self, x):
        """
        Forward pass of the neural network.
        
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 5)
            
        Returns:
            torch.Tensor: Output tensor of shape (batch_size, 3)
        """
        return self.network(x)
