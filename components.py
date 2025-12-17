import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPHead(nn.Module):
    """
    Multilayer Perceptron (MLP) Head for feature processing and dimensionality reduction.
    """

    def __init__(self, input_dim, hidden_dim):
        super(MLPHead, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        return x


class DynamicConv1d(nn.Module):
    """
    1D Convolution with symmetric padding using reflection mode.
    """

    def __init__(self, in_channels, out_channels, kernel_size):
        super().__init__()
        self.padding = (kernel_size - 1) // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=0)

    def forward(self, x):
        x = F.pad(x, (self.padding, self.padding), mode='reflect')
        return self.conv(x)


class ChannelAttention(nn.Module):
    """
    Squeeze-and-Excitation (SE) based Channel Attention.
    """

    def __init__(self, num_channels):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(num_channels, num_channels // 4),
            nn.ReLU(),
            nn.Linear(num_channels // 4, num_channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        # Global Average Pooling along sequence length (last dimension)
        y = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        y = self.fc(y).unsqueeze(-1)
        return x * y


class MultiScaleEnhanceBlock(nn.Module):
    """
    Multi-Scale Feature Enhancement Block using 1D Convolutions and Channel Attention.
    """

    def __init__(self):
        super().__init__()
        # Convolutions for 3, 5, and 7 kernel sizes
        self.conv3 = DynamicConv1d(1, 48, kernel_size=3)
        self.conv5 = DynamicConv1d(1, 48, kernel_size=5)
        self.conv7 = DynamicConv1d(1, 48, kernel_size=7)

        # Channel Attention on the concatenated features
        self.attn = ChannelAttention(48 * 3)

        # 1x1 Convolution to reduce dimensionality
        self.reduce = nn.Conv1d(48 * 3, 64, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        # Ensure input is (B, 1, L)
        if x.dim() == 2:
            x = x.unsqueeze(1)

        out3 = self.conv3(x)
        out5 = self.conv5(x)
        out7 = self.conv7(x)

        out = torch.cat([out3, out5, out7], dim=1)  # (B, 144, L)
        out = self.attn(out)
        out = self.reduce(out)  # (B, 64, L)
        return self.relu(out)


class CrossModalTransformer(nn.Module):
    """
    Single-layer Cross-Modal Attention mechanism.
    """

    def __init__(self, embed_dim):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        # Use standard MultiheadAttention
        self.attn = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True, dropout=0.3)

    def forward(self, q, k, v, need_weights=False):
        # Apply normalization to the input tokens
        q = self.norm(q)
        k = self.norm(k)
        v = self.norm(v)

        # Call MultiheadAttention
        try:
            # Try to unpack 3 values (output, weights, mask/None)
            out, attn_weights, _ = self.attn(q, k, v, need_weights=need_weights)
        except ValueError:
            # If only 2 values are returned, unpack 2 values
            out, attn_weights = self.attn(q, k, v, need_weights=need_weights)

        return out, attn_weights