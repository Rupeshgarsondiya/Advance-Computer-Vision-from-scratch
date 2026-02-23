# Complete DDPM Code Explanation - Line by Line

## Header Section (Lines 1-6)
```python
'''
Author : Rupesh Garsondiya
Email  : rupeshgarsondiya.edu@gmail.com
github : @Rupeshgarsondiya
Topic  : Denoising Diffusion Probabilistic Model (DDPM) Coding
'''
```
**Explanation:** Documentation string (docstring) containing author information and topic.

---

## Import Section (Lines 9-15)

```python
import torch
```
- Imports PyTorch library for tensor operations and neural networks

```python
import torch.nn as nn
```
- Imports neural network module (contains layers like Conv2d, Linear, etc.)

```python
import torch.optim as optim
```
- Imports optimization algorithms (like Adam, SGD for training)

```python
from torchvision import datasets, transforms
```
- `datasets`: Pre-built datasets (MNIST, CIFAR, etc.)
- `transforms`: Image preprocessing operations

```python
from torch.utils.data import DataLoader
```
- DataLoader: Efficiently loads data in batches during training

```python
import matplotlib.pyplot as plt
```
- For plotting and visualization (not used in current code)

```python
import math
```
- Mathematical functions (sqrt, log, exp, etc.)

---

## Configuration Parameters (Lines 18-25)

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```
- Checks if GPU is available, uses GPU if yes, otherwise CPU
- `torch.cuda.is_available()` returns True if CUDA GPU exists

```python
T = 1500
```
- Total number of diffusion timesteps
- DDPM gradually adds noise over 1500 steps

```python
img_size = 28
```
- Image dimensions (28x28 for FashionMNIST)

```python
batch_size = 128
```
- Number of images processed together in one training iteration

```python
epochs = 20
```
- Complete passes through entire dataset

```python
lr = 1e-3
```
- Learning rate (0.001) - controls how much weights change during training

```python
base_channels = 64
```
- Base number of feature channels in the U-Net architecture

---

## Data Preprocessing (Lines 28-42)

```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambd=lambda x: x*2-1)
])
```
**Explanation:**
- `transforms.Compose`: Chains multiple transformations
- `transforms.ToTensor()`: Converts PIL image to PyTorch tensor (values 0-1)
- `transforms.Lambda`: Custom transformation
  - `lambda x: x*2-1`: Scales values from [0,1] to [-1,1]
  - Why? DDPM works better with normalized data centered at 0

```python
train_dataset = datasets.FashionMNIST(
    root='./data',
    train=True,
    download=True,
    transform=transform
)
```
**Explanation:**
- `root='./data'`: Directory to store dataset
- `train=True`: Load training split (not test split)
- `download=True`: Download if not already present
- `transform=transform`: Apply our preprocessing

```python
train_loader = DataLoader(
    train_dataset,
    shuffle=True,
    batch_size=batch_size
)
```
**Explanation:**
- Creates iterator that returns batches of data
- `shuffle=True`: Randomizes order each epoch (prevents overfitting)
- Returns batches of size 128

---

## Forward Diffusion Parameters (Lines 45-48)

```python
beta = torch.linspace(1e-4, 0.02, T).to(device)
```
**Explanation:**
- Creates noise schedule: β₁, β₂, ..., β_T
- `torch.linspace(start, end, steps)`: Creates T evenly spaced values
- Starts at 0.0001, ends at 0.02
- `.to(device)`: Moves tensor to GPU/CPU
- β controls how much noise to add at each step

```python
alpha = 1 - beta
```
**Explanation:**
- α_t = 1 - β_t
- Represents signal retention at each step

```python
alpha_bar = torch.cumprod(alpha, dim=0)
```
**Explanation:**
- `torch.cumprod`: Cumulative product
- ᾱ_t = α₁ × α₂ × ... × α_t
- Example: [0.9, 0.8, 0.7] → [0.9, 0.72, 0.504]
- Used to add noise directly at any timestep t

---

## Forward Diffusion Function (Lines 51-61)

```python
def forward_diffusion(x0, t):
```
- Takes original image `x0` and timestep `t`
- Returns noisy image at timestep t

```python
    noise = torch.randn_like(x0)
```
- Creates random Gaussian noise with same shape as x0
- `randn_like`: Samples from normal distribution N(0,1)

```python
    sqrt_ab = torch.sqrt(alpha_bar[t])[:, None, None, None]
```
**Explanation:**
- Computes √(ᾱ_t) for each sample in batch
- `alpha_bar[t]`: Gets ᾱ values for timesteps in batch
- `[:, None, None, None]`: Reshapes from [B] to [B, 1, 1, 1]
  - B = batch size
  - Allows broadcasting with image shape [B, C, H, W]

```python
    sqrt_one_minus_ab = torch.sqrt(1 - alpha_bar[t])[:, None, None, None]
```
- Computes √(1 - ᾱ_t)
- Same reshaping for broadcasting

```python
    xt = sqrt_ab * x0 + sqrt_one_minus_ab * noise
```
**Mathematical Formula:**
```
x_t = √(ᾱ_t) × x₀ + √(1 - ᾱ_t) × ε
```
- Adds noise to original image in one step
- As t increases, first term decreases, second increases
- At t=T, image is pure noise

```python
    return xt, noise
```
- Returns noisy image and the noise added
- Model learns to predict this noise

---

## Time Embedding Class (Lines 64-81)

```python
class TimeEmbedding(nn.Module):
```
- Converts timestep integer to continuous vector representation

```python
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
```
- `dim`: Embedding dimension (64 in our case)
- `super().__init__()`: Initializes parent nn.Module class

```python
    def forward(self, t):
        half = self.dim // 2
```
- `//`: Integer division
- Splits dimension in half for sin and cos

```python
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )
```
**Explanation:**
- Creates frequency components for positional encoding
- Similar to Transformer positional encoding
- Formula: freq_i = exp(-log(10000) × i/(half-1))
- Lower indices = higher frequencies, higher indices = lower frequencies

```python
        args = t[:, None] * freqs[None, :]
```
**Broadcasting Explanation:**
- `t[:, None]`: shape [B, 1] - batch of timesteps
- `freqs[None, :]`: shape [1, half] - frequencies
- Result: [B, half] - each timestep × each frequency

```python
        output = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
```
- Applies sin and cos to arguments
- Concatenates along dimension 1
- Final shape: [B, dim] (half sin + half cos = dim)

```python
        return output
```
- Returns time embedding vector for each sample in batch

---

## Residual Block Class (Lines 84-115)

```python
class ResidualBlock(nn.Module):
```
- Core building block of the U-Net
- Processes features with skip connections

```python
    def __init__(self, in_ch, out_ch, time_dim):
```
- `in_ch`: Input channels
- `out_ch`: Output channels
- `time_dim`: Time embedding dimension

```python
        self.norm1 = nn.GroupNorm(32, in_ch)
```
- **GroupNorm**: Normalizes features in groups
- 32: number of groups
- Stabilizes training, reduces internal covariate shift

```python
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
```
- **Conv2d**: 2D Convolution
- `in_ch → out_ch`: Changes channel dimension
- `kernel_size=3`: 3×3 filter
- `padding=1`: Maintains spatial dimensions

```python
        self.norm2 = nn.GroupNorm(32, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
```
- Second normalization and convolution
- Maintains output channels

```python
        self.time_projection = nn.Linear(time_dim, out_ch)
```
- **Linear layer**: Fully connected layer
- Projects time embedding to match feature channels
- Allows adding time information to features

```python
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
```
**Explanation:**
- **Skip connection**: Directly passes input to output
- If channels differ: Use 1×1 conv to match dimensions
- If channels same: Use Identity (does nothing)
- Helps gradient flow in deep networks

```python
    def forward(self, x, t):
```
- `x`: Feature maps [B, in_ch, H, W]
- `t`: Time embedding [B, time_dim]

```python
        h = self.norm1(x)
        h = torch.relu(h)
```
- Normalize and apply ReLU activation
- **ReLU**: max(0, x) - removes negative values

```python
        h = self.conv1(h)
```
- Apply first convolution
- Changes channels: in_ch → out_ch

```python
        h = h + self.time_projection(t)[:, :, None, None]
```
**Explanation:**
- `self.time_projection(t)`: [B, out_ch]
- `[:, :, None, None]`: Reshapes to [B, out_ch, 1, 1]
- Broadcasting adds time info to all spatial positions
- Model now knows "what timestep am I at?"

```python
        h = self.norm2(h)
        h = torch.relu(h)
        h = self.conv2(h)
```
- Second normalization, activation, and convolution

```python
        return h + self.skip(x)
```
- Adds skip connection: output = processed_features + input
- Residual learning: Learn difference instead of full mapping

---

## Attention Block Class (Lines 118-144)

```python
class AttentionBlock(nn.Module):
```
- Self-attention mechanism
- Allows model to focus on relevant image regions

```python
    def __init__(self, ch):
        super().__init__()
        self.norm = nn.GroupNorm(32, ch)
        self.q = nn.Conv2d(ch, ch, 1)
        self.k = nn.Conv2d(ch, ch, 1)
        self.v = nn.Conv2d(ch, ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)
```
**Explanation:**
- `q`: Query - "what am I looking for?"
- `k`: Key - "what information do I have?"
- `v`: Value - "what information to pass?"
- `proj`: Output projection
- All use 1×1 convolutions (like pointwise operations)

```python
    def forward(self, x):
        B, C, H, W = x.shape
```
- Unpacks shape:
  - B: Batch size
  - C: Channels
  - H: Height
  - W: Width

```python
        h = self.norm(x)
        q = self.q(h).reshape(B, C, H * W)
        k = self.k(h).reshape(B, C, H * W)
        v = self.v(h).reshape(B, C, H * W)
```
**Explanation:**
- Generates Q, K, V from input
- `.reshape(B, C, H * W)`: Flattens spatial dimensions
- Treats each pixel as a token
- Shape: [B, C, 784] for 28×28 images

```python
        attention = torch.softmax(q.transpose(1, 2) @ k / math.sqrt(C), dim=-1)
```
**THE @ OPERATOR - DETAILED EXPLANATION:**

**What is `@`?**
- `@`: Matrix multiplication operator in Python/PyTorch
- Introduced in Python 3.5 (PEP 465)
- Same as `torch.matmul()` or `torch.mm()`

**Breaking down the attention computation:**

1. `q.transpose(1, 2)`: 
   - Original q: [B, C, H*W]
   - After transpose: [B, H*W, C]
   - Swaps dimensions 1 and 2

2. `q.transpose(1, 2) @ k`:
   - Shape: [B, H*W, C] @ [B, C, H*W]
   - Result: [B, H*W, H*W]
   - Each position compares with every other position

3. `/ math.sqrt(C)`:
   - Scaled dot-product attention
   - Prevents extremely large values
   - Stabilizes gradients

4. `torch.softmax(..., dim=-1)`:
   - Converts scores to probabilities
   - Each row sums to 1
   - Shows "how much to attend to each position"

**Mathematical Meaning:**
```
Attention(Q,K,V) = softmax(QKᵀ/√d) V

Where:
- Q: Query matrix
- K: Key matrix  
- V: Value matrix
- d: Dimension (for scaling)
```

**Example of @ operator:**
```python
A = [[1, 2],    B = [[5, 6],
     [3, 4]]         [7, 8]]

A @ B = [[1×5+2×7, 1×6+2×8],   = [[19, 22],
         [3×5+4×7, 3×6+4×8]]      [43, 50]]
```

```python
        h = (attention @ v.transpose(1, 2)).transpose(1, 2).reshape(B, C, H, W)
```
**Step-by-step breakdown:**

1. `v.transpose(1, 2)`: [B, C, H*W] → [B, H*W, C]

2. `attention @ v.transpose(1, 2)`:
   - [B, H*W, H*W] @ [B, H*W, C]
   - Result: [B, H*W, C]
   - Weighted sum of values based on attention

3. `.transpose(1, 2)`: [B, H*W, C] → [B, C, H*W]

4. `.reshape(B, C, H, W)`: Back to spatial format

**What this does:**
- Each pixel now contains information from ALL other pixels
- Weighted by attention scores
- Pixels attend more to relevant regions

```python
        return x + self.proj(h)
```
- Projects attended features back
- Adds skip connection (residual)

---

## U-Net Architecture (Lines 147-205)

```python
class DDPMUNET(nn.Module):
```
- Complete denoising network
- **U-Net**: Encoder-decoder with skip connections

```python
    def __init__(self):
        super().__init__()
        time_dim = base_channels * 4
```
- Time embedding dimension: 64 × 4 = 256

```python
        self.time_mlp = nn.Sequential(
            TimeEmbedding(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.ReLU(),
            nn.Linear(time_dim, time_dim)
        )
```
**Explanation:**
- **nn.Sequential**: Chains layers together
- Flow: timestep → embedding (64) → linear (256) → ReLU → linear (256)
- Processes time information for the network

```python
        self.conv_in = nn.Conv2d(1, base_channels, 3, padding=1)
```
- Initial convolution
- Input: 1 channel (grayscale)
- Output: 64 channels

**ENCODER (Downsampling):**

```python
        self.down1 = ResidualBlock(base_channels, base_channels, time_dim=time_dim)
```
- First down block: 64 → 64 channels
- Maintains spatial size: 28×28

```python
        self.down2 = ResidualBlock(base_channels, 2*base_channels, time_dim=time_dim)
```
- Second down block: 64 → 128 channels
- Still 28×28

```python
        self.pool = nn.AvgPool2d(2)
```
- **AvgPool2d**: Average pooling with 2×2 kernel
- Reduces spatial size by half: 28×28 → 14×14
- Downsamples feature maps

**BOTTLENECK:**

```python
        self.mid1 = ResidualBlock(base_channels*2, 2*base_channels, time_dim=time_dim)
        self.attn = AttentionBlock(base_channels*2)
        self.mid2 = ResidualBlock(base_channels*2, 2*base_channels, time_dim=time_dim)
```
- Processes at lowest resolution (14×14)
- 128 channels
- Attention helps model focus on important features

**DECODER (Upsampling):**

```python
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
```
- **Upsample**: Increases spatial size
- 14×14 → 28×28
- "nearest": Nearest neighbor interpolation

```python
        self.up1 = ResidualBlock(base_channels*4, base_channels*2, time_dim)
```
- Input: 256 channels (128 upsampled + 128 from skip)
- Output: 128 channels

```python
        self.up2 = ResidualBlock(base_channels*3, base_channels, time_dim)
```
- Input: 192 channels (128 + 64 from skip)
- Output: 64 channels

```python
        self.conv_out = nn.Conv2d(base_channels, 1, 3, padding=1)
```
- Final convolution: 64 → 1 channel
- Predicts noise

**FORWARD PASS:**

```python
    def forward(self, x, t):
        t = self.time_mlp(t.float())
```
- Converts timestep to embedding
- `.float()`: Ensures float32 datatype

```python
        x = self.conv_in(x)
        d1 = self.down1(x, t)
        d2 = self.down2(d1, t)
        h = self.pool(d2)
```
**Shapes:**
- x: [B, 1, 28, 28] → [B, 64, 28, 28] after conv_in
- d1: [B, 64, 28, 28]
- d2: [B, 128, 28, 28]
- h: [B, 128, 14, 14] after pooling

```python
        h = self.mid1(h, t)
        h = self.attn(h)
        h = self.mid2(h, t)
```
- Bottleneck processing at [B, 128, 14, 14]

```python
        h = self.up(h)
        h = torch.cat([h, d2], dim=1)
        h = self.up1(h, t)
```
**Explanation:**
- `self.up(h)`: [B, 128, 14, 14] → [B, 128, 28, 28]
- `torch.cat([h, d2], dim=1)`: Concatenates along channel dimension
  - h: [B, 128, 28, 28]
  - d2: [B, 128, 28, 28]
  - Result: [B, 256, 28, 28]
- **Skip connection**: Combines high-level and low-level features
- `up1`: [B, 256, 28, 28] → [B, 128, 28, 28]

```python
        h = torch.cat([h, d1], dim=1)
        h = self.up2(h, t)
```
- Concatenate with d1: [B, 128, 28, 28] + [B, 64, 28, 28] = [B, 192, 28, 28]
- up2: [B, 192, 28, 28] → [B, 64, 28, 28]

```python
        h = self.conv_out(h)
        return h
```
- Final output: [B, 1, 28, 28]
- Same shape as input noisy image
- Predicts the noise that was added

---

## Training Loop (Lines 208-234)

```python
model = DDPMUNET().to(device)
optimizer = optim.AdamW(model.parameters(), lr=lr)
```
- Creates model and moves to GPU
- **AdamW**: Adam optimizer with weight decay
- Better generalization than regular Adam

```python
for epoch in range(epochs):
    epoch_loss = 0
    num_batches = 0
```
- Loops 20 times through entire dataset
- Tracks loss for monitoring

```python
    for x, _ in train_loader:
```
- Iterates through batches
- `x`: images, `_`: labels (unused)

```python
        x = x.to(device)
```
- Moves batch to GPU

```python
        t = torch.randint(0, T, (x.shape[0],), device=device)
```
- Randomly samples timesteps for each image
- Shape: [batch_size]
- Each image gets different noise level

```python
        xt, noise = forward_diffusion(x, t)
```
- Adds noise to images
- Returns noisy images and the noise added

```python
        noise_pred = model(xt, t)
```
- Model predicts the noise
- Input: noisy image + timestep
- Output: predicted noise

```python
        loss = ((noise_pred - noise)**2).mean()
```
**Loss Function - MSE (Mean Squared Error):**
- `(noise_pred - noise)**2`: Squared difference
- `.mean()`: Average over all pixels and batch
- Measures how well model predicts noise

**Mathematical Formula:**
```
Loss = (1/N) Σ(predicted_noise - actual_noise)²
```

```python
        optimizer.zero_grad()
```
- Clears previous gradients
- Must be done before each backward pass

```python
        loss.backward()
```
- **Backpropagation**: Computes gradients
- Calculates ∂Loss/∂(each weight)

```python
        optimizer.step()
```
- Updates weights using gradients
- weight = weight - learning_rate × gradient

```python
        epoch_loss += loss.item()
        num_batches += 1
```
- `.item()`: Converts tensor to Python number
- Accumulates loss for averaging

```python
    avg_loss = epoch_loss / num_batches
    print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f}")
```
- Prints average loss per epoch
- `:.4f`: Format to 4 decimal places

```python
torch.save(model.state_dict(), 'ddpm_model.pth')
print("Training complete! Model saved as 'ddpm_model.pth'")
```
- Saves trained weights to file
- Can load later for inference/sampling

---

# Summary of Key Concepts

## 1. The @ Operator (Matrix Multiplication)

**Basic Examples:**
```python
# Example 1: Simple matrix multiplication
A = torch.tensor([[1, 2], [3, 4]])  # 2×2
B = torch.tensor([[5, 6], [7, 8]])  # 2×2
C = A @ B  # Result: 2×2

# Example 2: Batch matrix multiplication
A = torch.randn(10, 3, 4)  # 10 matrices of 3×4
B = torch.randn(10, 4, 5)  # 10 matrices of 4×5
C = A @ B  # Result: 10 matrices of 3×5

# Example 3: Attention mechanism
Q = torch.randn(1, 196, 64)  # [batch, positions, dims]
K = torch.randn(1, 64, 196)  # [batch, dims, positions]
attention_scores = Q @ K      # [1, 196, 196]
```

**Where @ is used in our code:**
1. Attention mechanism: `q.transpose(1, 2) @ k`
2. Weighted sum: `attention @ v.transpose(1, 2)`

## 2. DDPM Training Process

**Step-by-step:**
1. Take clean image x₀
2. Sample random timestep t
3. Add noise: x_t = √(ᾱ_t)x₀ + √(1-ᾱ_t)ε
4. Model predicts noise: ε_θ(x_t, t)
5. Compute loss: ||ε - ε_θ||²
6. Update weights to minimize loss

## 3. U-Net Architecture Flow

```
Input Image (1×28×28)
    ↓
  conv_in (64×28×28)
    ↓
  down1 (64×28×28) ────────────┐
    ↓                           │
  down2 (128×28×28) ────────┐  │
    ↓                        │  │
  pool (128×14×14)           │  │
    ↓                        │  │
  mid1+attn+mid2 (128×14×14) │  │
    ↓                        │  │
  upsample (128×28×28)       │  │
    ↓                        │  │
  concat ←────────────────────┘ │
    ↓                           │
  up1 (128×28×28)               │
    ↓                           │
  concat ←──────────────────────┘
    ↓
  up2 (64×28×28)
    ↓
  conv_out (1×28×28)
    ↓
Predicted Noise
```

## 4. Key Mathematical Formulas

**Forward Diffusion:**
```
x_t = √(ᾱ_t) × x₀ + √(1 - ᾱ_t) × ε

Where:
- x_t: Noisy image at step t
- x₀: Original clean image
- ᾱ_t: Cumulative product of alphas
- ε: Gaussian noise
```

**Attention:**
```
Attention(Q, K, V) = softmax(QKᵀ/√d) V

Where:
- Q: Query (what to look for)
- K: Key (what's available)
- V: Value (what to output)
- d: Dimension for scaling
```

**Loss Function:**
```
L = 𝔼[||ε - ε_θ(x_t, t)||²]

Minimize: difference between actual noise and predicted noise
```

## 5. Why This Architecture Works

**Residual Blocks:**
- Skip connections help gradient flow
- Network learns residuals (differences)
- Easier to train deep networks

**Attention:**
- Model focuses on relevant regions
- Each pixel can attend to any other pixel
- Captures long-range dependencies

**Time Embedding:**
- Model knows "how noisy is the image?"
- Different processing for different noise levels
- Sinusoidal encoding captures temporal information

**U-Net Skip Connections:**
- Combines low-level details (edges, textures)
- With high-level semantics (objects, structure)
- Preserves spatial information during reconstruction

---

# Common Questions Answered

**Q: Why normalize images to [-1, 1]?**
A: DDPM theory assumes data is centered. Better gradient flow and training stability.

**Q: Why use cumulative product (alpha_bar)?**
A: Allows adding noise directly at any timestep without iterating through all previous steps.

**Q: What is the @ operator doing in attention?**
A: Computing similarity scores between all positions (QKᵀ), then using those to weight values (softmax(QKᵀ)V).

**Q: Why squared error loss?**
A: Measures prediction error. Minimizing it means model learns to accurately predict noise.

**Q: How does the model generate images after training?**
A: Start with pure noise, iteratively denoise for T steps using learned model. Each step removes a bit of noise.

---

This completes the comprehensive explanation! Let me know if you need clarification on any specific part.
