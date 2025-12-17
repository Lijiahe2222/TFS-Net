import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

# ==== 基础功能模块 ====

class DynamicConv1d(nn.Module):
    """
    动态填充的 1D 卷积层，使用反射填充 (reflect mode) 保持序列长度不变。
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int):
        super().__init__()
        # 计算保持序列长度所需的填充量
        self.padding = (kernel_size - 1) // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 使用 'reflect' 模式进行填充
        x = F.pad(x, (self.padding, self.padding), mode='reflect')
        return self.conv(x)


class ChannelAttention(nn.Module):
    """
    通道注意力机制 (SENet 风格)，对特征图的通道进行加权。
    """
    def __init__(self, num_channels: int):
        super().__init__()
        # 降维比例设置为 1/4
        reduced_dim = max(num_channels // 4, 1)
        self.fc = nn.Sequential(
            nn.Linear(num_channels, reduced_dim),
            nn.ReLU(),
            nn.Linear(reduced_dim, num_channels),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. 全局平均池化 (B, C, L) -> (B, C, 1) -> (B, C)
        y = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        # 2. 激励与恢复 (B, C) -> (B, C) -> (B, C, 1)
        y = self.fc(y).unsqueeze(-1)
        # 3. 通道加权
        return x * y


class SelfAttention(nn.Module):
    """
    简单的全连接层上的自注意力机制，用于特征增强。
    输入 x 形状为 (B, D)。
    """
    def __init__(self, dim: int):
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.scale = dim ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D = x.size()
        # 1. 计算 QKV 并拆分
        qkv = self.qkv(x).chunk(3, dim=-1)
        # 2. 增加序列维度 L=1: (B, 1, D)
        q, k, v = [t.view(B, 1, D) for t in qkv]
        # 3. 计算注意力权重: (B, 1, 1)
        attn = torch.softmax((q @ k.transpose(-2, -1)) * self.scale, dim=-1)
        # 4. 加权求和并移除序列维度: (B, D)
        out = (attn @ v).squeeze(1)
        # 5. 残差连接和层归一化
        return self.norm(x + self.out(out))


class ResidualBlock(nn.Module):
    """
    全连接层上的残差连接块。
    """
    def __init__(self, dim: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.norm1 = nn.BatchNorm1d(dim)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(dim, dim)
        self.norm2 = nn.BatchNorm1d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.norm1(self.fc1(x))
        out = self.relu(out)
        out = self.norm2(self.fc2(out))
        return identity + out


class MultiScaleEnhanceBlock(nn.Module):
    """
    多尺度特征增强块，用于处理光谱数据。
    使用 3, 5, 7 三种核大小的 1D 卷积，然后进行通道注意力。
    """
    def __init__(self):
        super().__init__()
        # 三个尺度的卷积 (输入通道1, 输出通道48)
        self.conv3 = DynamicConv1d(1, 48, kernel_size=3)
        self.conv5 = DynamicConv1d(1, 48, kernel_size=5)
        self.conv7 = DynamicConv1d(1, 48, kernel_size=7)
        # 通道注意力 (输入通道 48*3 = 144)
        self.attn = ChannelAttention(48 * 3)
        # 通道降维 (144 -> 64)
        self.reduce = nn.Conv1d(48 * 3, 64, kernel_size=1)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 确保输入是 (B, 1, L)
        if x.dim() == 2:
            x = x.unsqueeze(1)
        # 多尺度特征提取
        out3 = self.conv3(x)
        out5 = self.conv5(x)
        out7 = self.conv7(x)
        # 通道拼接: (B, 144, L)
        out = torch.cat([out3, out5, out7], dim=1)
        # 通道注意力加权
        out = self.attn(out)
        # 通道降维: (B, 64, L)
        out = self.reduce(out)
        return self.relu(out)


class MLPHead(nn.Module):
    """
    高层特征提取头，包含自注意力和残差块。
    用于将输入特征映射到统一的隐藏维度 (hidden_dim)。
    """
    def __init__(self, input_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim * 2, hidden_dim)
        )
        self.attn = SelfAttention(hidden_dim)
        self.res = ResidualBlock(hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.attn(x)
        x = self.res(x)
        return x


class CrossModalTransformer(nn.Module):
    """
    单层的跨模态注意力，使用 MultiheadAttention。
    用于计算一个模态对另一个模态的注意力。
    """
    def __init__(self, embed_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(embed_dim)
        # MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads=4, batch_first=True)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        # 1. Layer Norm (先对 Q, K, V 进行归一化)
        q = self.norm(q)
        k = self.norm(k)
        v = self.norm(v)
        # 2. Multi-head Attention
        out, _ = self.attn(q, k, v)
        return out


# ==== 主模型定义 (Trinity_SimpleFusion) ====
class Trinity_SimpleFusion(nn.Module):
    """
    三模态简单融合模型，包含高层MLP Head、低层多尺度增强和融合模块。
    核心特点：高层特征使用跨模态注意力，并提供可切换的特征聚合策略 (Transformer/Mean Pool/Last Token)。
    """
    def __init__(self, input_dims: List[int], hidden_dim: int = 128, num_classes: int = 2,
                 transformer_layers: int = 4, aggregation_type: str = 'transformer'):
        super(Trinity_SimpleFusion, self).__init__()
        self.hidden_dim = hidden_dim
        self.aggregation_type = aggregation_type.lower()  # 特征聚合策略
        self.num_classes = num_classes

        # --- 1. 高层通路 (MLP Heads) ---
        self.r_head = MLPHead(input_dims[0], hidden_dim)  # Raman
        self.f_head = MLPHead(input_dims[1], hidden_dim)  # FTIR
        self.m_head = MLPHead(input_dims[2], hidden_dim)  # Meta
        self.dropout = nn.Dropout(0.3)
        self.cross_attn = CrossModalTransformer(hidden_dim)

        # 聚合模块：仅当 aggregation_type 为 'transformer' 时使用
        if self.aggregation_type == 'transformer':
            encoder_layer = nn.TransformerEncoderLayer(d_model=hidden_dim, nhead=4, batch_first=True, dropout=0.3)
            self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        elif self.aggregation_type not in ['mean_pool', 'last_token']:
             raise ValueError(f"Unknown aggregation_type: {self.aggregation_type}")

        # --- 2. 底层通路 (多尺度增强) ---
        self.r_enhance = MultiScaleEnhanceBlock()
        self.f_enhance = MultiScaleEnhanceBlock()
        self.r_bn = nn.BatchNorm1d(64)
        self.f_bn = nn.BatchNorm1d(64)

        # 元数据 MLP (直接用于低层融合)
        self.m_mlp = nn.Sequential(
            nn.Linear(input_dims[2], 128),
            nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, 32)
        )

        # 低层融合模块
        self.fusion_conv_reducer = nn.Conv1d(64 * 2, 64, kernel_size=1)
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)

        # --- 3. 最终分类器 ---
        # 融合特征维度: 高层 (hidden_dim) + 低层光谱 (64) + 低层代谢 (32)
        classifier_input_dim = hidden_dim + 64 + 32
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, 128),
            nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64), nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x_r: torch.Tensor, x_f: torch.Tensor, x_m: torch.Tensor,
                shuffle_tokens: bool = False) -> torch.Tensor:
        """
        前向传播。
        Args:
            x_r: Raman 特征 (B, L_r)
            x_f: FTIR 特征 (B, L_f)
            x_m: Meta 特征 (B, L_m)
            shuffle_tokens: 是否随机打乱 Cross-Attention Tokens 的顺序 (用于顺序敏感性测试)
        """
        # --- 1. 高层通路：特征提取 ---
        # (B, L_x) -> (B, hidden_dim)
        z_r = self.dropout(self.r_head(x_r))
        z_f = self.dropout(self.f_head(x_f))
        z_m = self.dropout(self.m_head(x_m))

        # 增加序列维度 L=1: (B, 1, hidden_dim)
        z_r_u, z_f_u, z_m_u = z_r.unsqueeze(1), z_f.unsqueeze(1), z_m.unsqueeze(1)

        # 跨模态注意力计算 (共 6 种组合: A_ij = Q=i, K=j, V=j)
        A_rf = self.cross_attn(z_r_u, z_f_u, z_f_u) # Q=R, K/V=F
        A_rm = self.cross_attn(z_r_u, z_m_u, z_m_u) # Q=R, K/V=M
        A_fr = self.cross_attn(z_f_u, z_r_u, z_r_u) # Q=F, K/V=R
        A_fm = self.cross_attn(z_f_u, z_m_u, z_m_u) # Q=F, K/V=M
        A_mr = self.cross_attn(z_m_u, z_r_u, z_r_u) # Q=M, K/V=R
        A_mf = self.cross_attn(z_m_u, z_f_u, z_f_u) # Q=M, K/V=F

        # 将所有跨模态交互结果拼接: (B, 6, hidden_dim)
        concat = torch.cat([A_rf, A_rm, A_fr, A_fm, A_mr, A_mf], dim=1)

        # --- 高层特征聚合阶段 ---
        if shuffle_tokens:
            # 随机打乱 6 个 Token 的顺序 (沿序列维度 dim=1)
            B, L, D = concat.shape
            indices = torch.randperm(L).to(concat.device) # 确保 indices 在同一设备
            concat = concat[:, indices, :]

        if self.aggregation_type == 'transformer':
            # 聚合策略 1: Transformer 编码器 + 最后一个 Token
            encoded = self.transformer_encoder(concat)
            h = encoded[:, -1, :]  # (B, hidden_dim)
        elif self.aggregation_type == 'mean_pool':
            # 聚合策略 2: 平均池化
            h = torch.mean(concat, dim=1)  # (B, hidden_dim)
        elif self.aggregation_type == 'last_token':
            # 聚合策略 3: 直接使用最后一个 Cross-Attention Token (A_mf)
            h = concat[:, -1, :]  # (B, hidden_dim)

        # --- 2. 底层通路：光谱特征增强与融合 ---
        # (B, L_x) -> (B, 1, L_x) -> (B, 64, L')
        x_r_en = self.r_enhance(x_r)
        x_f_en = self.f_enhance(x_f)
        x_r_en = self.r_bn(x_r_en)
        x_f_en = self.f_bn(x_f_en)

        # 长度对齐 (确保两个特征图长度一致才能拼接)
        min_len = min(x_r_en.size(-1), x_f_en.size(-1))
        x_r_en = F.interpolate(x_r_en, size=min_len, mode='nearest')
        x_f_en = F.interpolate(x_f_en, size=min_len, mode='nearest')

        # 光谱特征融合: (B, 128, L') -> (B, 64, L') -> (B, 64)
        fusion_feat_spectra = torch.cat([x_r_en, x_f_en], dim=1)
        fusion_feat_spectra = self.fusion_conv_reducer(fusion_feat_spectra)
        # 全局平均池化: (B, 64, L') -> (B, 64)
        fusion_feat_spectra = self.adaptive_pool(fusion_feat_spectra).flatten(start_dim=1)

        # 元数据 MLP 通路: (B, L_m) -> (B, 32)
        fusion_feat_meta = self.m_mlp(x_m)

        # --- 3. 最终融合与分类 ---
        # 拼接所有特征: (B, hidden_dim + 64 + 32)
        final_feat = torch.cat([h, fusion_feat_spectra, fusion_feat_meta], dim=1)
        return self.classifier(final_feat)