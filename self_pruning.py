# -*- coding: utf-8 -*-
"""
# Self-Pruning Neural Network (CIFAR-10)

## Part 1: The "Prunable" Linear Layer
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

"""
    Custom Linear layer with learnable gates.

    Each weight has a gate (0 to 1).
    If gate → 0 → weight is pruned."""
class PrunableLinear(nn.Module):

    def __init__(self, in_features, out_features):
        super().__init__()

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))

         # Random init helps pruning (not all gates start near 1)
        self.gate_scores = nn.Parameter(torch.randn(out_features, in_features))

        nn.init.kaiming_uniform_(self.weight, nonlinearity='relu')

    def forward(self, x):
        # Convert gate scores → (0,1)
        gates = torch.sigmoid(self.gate_scores)
        # Apply pruning via element-wise multiplication
        return F.linear(x, self.weight * gates, self.bias)

    def sparsity_loss(self):
        # Strong sparsity pressure (IMPORTANT)
        return torch.sigmoid(self.gate_scores).sum()

"""## Part 2: Sparsity Regularization Loss"""

class SelfPruningNet(nn.Module):
    """
    Feed-forward neural network using PrunableLinear layers.

    Architecture:
    Input (3x32x32) → Flatten → 512 → 256 → 10

    All layers use learnable gates, allowing the network
    to dynamically prune unnecessary weights during training.
    """
    def __init__(self):
        super().__init__()
        self.fc1 = PrunableLinear(3*32*32, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

    def total_sparsity_loss(self):
        """
        Computes total sparsity penalty across all prunable layers.

        This encourages the model to push gate values toward 0,
        effectively removing less important weights.
        """
        return sum(
            l.sparsity_loss()
            for l in self.modules()
            if isinstance(l, PrunableLinear)
        )

    def summary(self, threshold=1e-2):
        """
        Prints a summary of pruning statistics.

        - Total parameters
        - Number of pruned parameters
        - Overall sparsity level
        """
        total_params = 0
        pruned_params = 0

        for layer in self.modules():
            if isinstance(layer, PrunableLinear):
                gates = torch.sigmoid(layer.gate_scores).detach()
                pruned = (gates < threshold).sum().item()
                total = gates.numel()

                total_params += total
                pruned_params += pruned

        sparsity = pruned_params / total_params

        print("\nModel Summary")
        print("="*40)
        print(f"Total Parameters : {total_params}")
        print(f"Pruned Parameters: {pruned_params}")
        print(f"Sparsity Level   : {sparsity:.4f}")
        print("="*40)

"""## Part 3: Training and Evaluation

In this section, we train the model and evaluate:
- Classification performance (accuracy)
- Sparsity level (percentage of pruned weights)
"""

import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.optim as optim

def get_data():
    """
    Loads CIFAR-10 dataset and applies basic normalization.

    Returns:
        train_loader, test_loader
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        # Normalize pixel values for stable training
        transforms.Normalize((0.5,), (0.5,))
    ])
    # Load training data
    train = torchvision.datasets.CIFAR10('./data', train=True, download=True, transform=transform)
    # Load test data
    test = torchvision.datasets.CIFAR10('./data', train=False, download=True, transform=transform)

    return DataLoader(train, batch_size=128, shuffle=True), DataLoader(test, batch_size=256)
# Initialize loaders
train_loader, test_loader = get_data()

def train(model, loader, optimizer, lam, device):
    """
    Performs one full training epoch.

    Args:
        model: neural network
        loader: training data loader
        optimizer: optimization algorithm
        lam: sparsity regularization strength
        device: cpu/gpu

    Returns:
        average loss for the epoch
    """
    model.train()
    total_loss = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        # Forward pass
        out = model(x)
        # Classification loss
        ce_loss = F.cross_entropy(out, y)
        # Sparsity loss (encourages pruning)
        sp_loss = model.total_sparsity_loss()
        # Combined loss
        loss = ce_loss + lam * sp_loss
        # Backpropagation
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)

def evaluate(model, loader, device):
    """
    Computes model accuracy on test dataset.
    """
    model.eval()
    correct = total = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)

    return correct / total


def compute_sparsity(model, threshold=1e-2):
    """
    Calculates fraction of weights effectively pruned.

    A weight is considered pruned if its gate value < threshold.
    """
    total = 0
    pruned = 0

    for layer in model.modules():
        if isinstance(layer, PrunableLinear):
            gates = torch.sigmoid(layer.gate_scores).detach()
            pruned += (gates < threshold).sum().item()
            total += gates.numel()

    return pruned / total

"""## Training Loop"""

# Select device (GPU if available)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Different lambda values to observe sparsity vs accuracy trade-off
lambdas = [1e-3, 5e-3, 1e-2]
results = []

EPOCHS = 15

for lam in lambdas:
    print(f"\n{'='*50}")
    print(f"Training with lambda = {lam}")
    print(f"{'='*50}")

    model = SelfPruningNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(EPOCHS):
      # Train model
      loss = train(model, train_loader, optimizer, lam, device)
      # Evaluate performance
      acc = evaluate(model, test_loader, device)
      # Compute sparsity
      sparsity = compute_sparsity(model)

      # Debug: track average gate value (helps verify pruning)
      gate_mean = torch.sigmoid(model.fc1.gate_scores).mean().item()

      print(f"Epoch {epoch+1:02d} | Loss: {loss:.4f} | Acc: {acc:.4f} | Sparsity: {sparsity:.4f} | GateMean: {gate_mean:.4f}")

    print("\nFinal Model Summary:")
    model.summary()

    results.append((lam, acc, sparsity, model))

"""## Results"""

# Display final comparison of lambda values
print("\nFinal Results Summary")
print("="*50)
print("Lambda\t\tAccuracy\tSparsity")

for lam, acc, sparsity, _ in results:
    print(f"{lam:.0e}\t\t{acc:.4f}\t\t{sparsity:.4f}")

"""## Gate Distribution Plot"""

import matplotlib.pyplot as plt

# Select best model (highest accuracy)
best = max(results, key=lambda x: x[1])
best_lam, best_acc, best_sparsity, best_model = best

print(f"\nBest Model -> Lambda: {best_lam}, Acc: {best_acc:.4f}, Sparsity: {best_sparsity:.4f}")

# Collect all gate values
gates = []
for layer in best_model.modules():
    if isinstance(layer, PrunableLinear):
        gates.extend(torch.sigmoid(layer.gate_scores).detach().cpu().numpy())

# Plot distribution of gate values
plt.hist(gates, bins=100)

# Ideal plot: spike near 0 (pruned) + cluster away from 0 (important weights)
plt.title("Gate Value Distribution")
plt.xlabel("Gate Value")
plt.ylabel("Frequency")
plt.savefig("gate_distribution.png")
plt.show()