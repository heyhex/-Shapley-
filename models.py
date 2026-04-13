import torch
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self, forward_passes: int = 20, mode: str = 'point', input_size: tuple = (35, 35)) -> None:
        super(Net, self).__init__()
        self.mode = mode
        self.forward_passes = forward_passes
        
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.5),
            nn.Conv2d(16, 32, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU()
        )
        
        # 计算卷积后的特征图尺寸
        h, w = input_size
        h = (h - 3 + 1) // 2  # 第一个卷积+池化
        w = (w - 3 + 1) // 2
        h = h - 3 + 1  # 第二个卷积
        w = w - 3 + 1
        
        fc_input_size = 32 * h * w
        
        self.fc_layers = nn.Sequential(
            nn.Linear(fc_input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 2),
            nn.Softmax(dim=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == 'point':
            x = self.conv_layers(x)
            x = x.reshape(x.size(0), -1)
            x = self.fc_layers(x)
        elif self.mode == 'embedding':
            # 返回倒数第二层作为特征（64 维）
            x = self.conv_layers(x)
            x = x.reshape(x.size(0), -1)
            # 复用已定义的 fc 子层，避免改权重结构
            x = self.fc_layers[0](x)  # Linear(fc_in -> 64)
            x = self.fc_layers[1](x)  # BN
            x = self.fc_layers[2](x)  # ReLU
            x = self.fc_layers[3](x)  # Dropout
        elif self.mode == 'total_entropy':
            x = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, 'total_entropy')
        elif self.mode == 'al_entropy':
            x = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, 'al_entropy')
        elif self.mode == 'ep_entropy':
            total_entropy = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, 'total_entropy')
            al_entropy = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, 'al_entropy')
            x = total_entropy - al_entropy
        else:
            x = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, self.mode)
        return x
    
    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """便捷方法：返回 embedding 向量"""
        prev = self.mode
        self.mode = 'embedding'
        self.eval()
        z = self.forward(x)
        self.mode = prev
        return z

    def enable_dropout(self) -> None:
        for m in self.modules():
            if m.__class__.__name__.startswith('Dropout'):
                m.train()

    def get_monte_carlo_predictions(self, x: torch.Tensor, batch: int, forward_passes: int, mode: str) -> torch.Tensor:
        dropout_predictions = []

        for i in range(forward_passes):
            self.enable_dropout()
            conv_out = self.conv_layers(x)
            reshape_out = conv_out.reshape(conv_out.size(0), -1)
            predictions = self.fc_layers(reshape_out)
            dropout_predictions.append(predictions.unsqueeze(0))
        
        dropout_predictions = torch.cat(dropout_predictions, dim=0)
        mean = dropout_predictions.mean(dim=0)
        entropy = -torch.sum(dropout_predictions * torch.log(dropout_predictions), dim=-1)
        entropy = entropy.mean(dim=0)

        if mode == 'al_entropy':
            return entropy[:, None]
        if mode == 'total_entropy':
            return self.total_entropy(mean)
        
        # 默认返回mean
        return mean

    def total_entropy(self, x: torch.Tensor) -> torch.Tensor:
        entropy = -torch.sum(x * torch.log(x), dim=-1)
        return entropy[:, None]
    
class MLPNet(nn.Module):
    def __init__(self, forward_passes: int = 20, mode: str = 'point', input_dim: int = 1024) -> None:
        super(MLPNet, self).__init__()
        self.mode = mode
        self.forward_passes = forward_passes
        
        self.feature_layers = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU()
        )
        
        self.fc_layers = nn.Sequential(
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 2),
            nn.Softmax(dim=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == 'point':
            x = self.feature_layers(x)
            x = self.fc_layers(x)
        elif self.mode == 'embedding':
            # 返回特征提取层输出（128 维）
            x = self.feature_layers(x)
        elif self.mode == 'total_entropy':
            x = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, 'total_entropy')
        elif self.mode == 'al_entropy':
            x = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, 'al_entropy')
        elif self.mode == 'ep_entropy':
            total_entropy = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, 'total_entropy')
            al_entropy = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, 'al_entropy')
            x = total_entropy - al_entropy
        else:
            x = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, self.mode)
        return x
    
    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """便捷方法：返回 embedding 向量"""
        prev = self.mode
        self.mode = 'embedding'
        self.eval()
        z = self.forward(x)
        self.mode = prev
        return z

    def enable_dropout(self) -> None:
        for m in self.modules():
            if m.__class__.__name__.startswith('Dropout'):
                m.train()

    def get_monte_carlo_predictions(self, x: torch.Tensor, batch: int, forward_passes: int, mode: str) -> torch.Tensor:
        dropout_predictions = []

        for i in range(forward_passes):
            self.enable_dropout()
            features = self.feature_layers(x)
            predictions = self.fc_layers(features)
            dropout_predictions.append(predictions.unsqueeze(0))
        
        dropout_predictions = torch.cat(dropout_predictions, dim=0)
        mean = dropout_predictions.mean(dim=0)
        entropy = -torch.sum(dropout_predictions * torch.log(dropout_predictions + 1e-10), dim=-1)
        entropy = entropy.mean(dim=0)

        if mode == 'al_entropy':
            return entropy[:, None]
        if mode == 'total_entropy':
            return self.total_entropy(mean)
        
        return mean

    def total_entropy(self, x: torch.Tensor) -> torch.Tensor:
        entropy = -torch.sum(x * torch.log(x + 1e-10), dim=-1)
        return entropy[:, None]

class MNISTNet(nn.Module):
    def __init__(self, forward_passes: int = 20, mode: str = 'point', 
                 feature_extractor: str = 'standard', num_classes: int = 2) -> None:
        super(MNISTNet, self).__init__()
        self.mode = mode
        self.forward_passes = forward_passes
        self.feature_extractor = feature_extractor
        self.num_classes = num_classes
        
        # 根据特征提取方法选择不同的卷积层
        if feature_extractor == 'standard':
            self.conv_layers = self._build_standard_conv()
            self.fc_input_size = 64 * 7 * 7
        elif feature_extractor == 'deep':
            self.conv_layers = self._build_deep_conv()
            self.fc_input_size = 128 * 7 * 7
        elif feature_extractor == 'wide':
            self.conv_layers = self._build_wide_conv()
            self.fc_input_size = 128 * 7 * 7
        elif feature_extractor == 'residual':
            self.conv_layers = self._build_residual_conv()
            self.fc_input_size = 128 * 7 * 7
        elif feature_extractor == 'attention':
            self.conv_layers = self._build_attention_conv()
            self.fc_input_size = 128 * 7 * 7
        elif feature_extractor == 'encoder':
            self.conv_layers = self._build_encoder_conv()
            self.fc_input_size = 128 * 7 * 7
        else:
            raise ValueError(f"不支持的特征提取器: {feature_extractor}")
        
        self.fc_layers = nn.Sequential(
            nn.Linear(self.fc_input_size, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes),
            nn.Softmax(dim=1)
        )

    def _build_standard_conv(self):
        """标准卷积特征提取器"""
        return nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25)
        )
    
    def _build_deep_conv(self):
        """深层卷积特征提取器"""
        return nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
    
    def _build_wide_conv(self):
        """宽卷积特征提取器（更多通道）"""
        return nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25),
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.25)
        )
    
    def _build_residual_conv(self):
        """残差连接特征提取器"""
        return ResidualFeatureExtractor()
    
    def _build_attention_conv(self):
        """注意力机制特征提取器"""
        return AttentionFeatureExtractor()

    def _build_encoder_conv(self):
        """编码器特征提取器"""
        return EncoderFeatureExtractor(bottleneck_dim=32)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode == 'point':
            x = self.conv_layers(x)
            x = x.reshape(x.size(0), -1)
            x = self.fc_layers(x)
        elif self.mode == 'total_entropy':
            x = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, 'total_entropy')
        elif self.mode == 'al_entropy':
            x = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, 'al_entropy')
        elif self.mode == 'ep_entropy':
            total_entropy = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, 'total_entropy')
            al_entropy = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, 'al_entropy')
            x = total_entropy - al_entropy
        else:
            x = self.get_monte_carlo_predictions(x, x.size()[0], self.forward_passes, self.mode)
        return x

    def enable_dropout(self) -> None:
        for m in self.modules():
            if m.__class__.__name__.startswith('Dropout'):
                m.train()

    def get_monte_carlo_predictions(self, x: torch.Tensor, batch: int, forward_passes: int, mode: str) -> torch.Tensor:
        dropout_predictions = []

        for i in range(forward_passes):
            self.enable_dropout()
            conv_out = self.conv_layers(x)
            reshape_out = conv_out.reshape(conv_out.size(0), -1)
            predictions = self.fc_layers(reshape_out)
            dropout_predictions.append(predictions.unsqueeze(0))
        
        dropout_predictions = torch.cat(dropout_predictions, dim=0)
        mean = dropout_predictions.mean(dim=0)
        entropy = -torch.sum(dropout_predictions * torch.log(dropout_predictions + 1e-10), dim=-1)
        entropy = entropy.mean(dim=0)

        if mode == 'al_entropy':
            return entropy[:, None]
        if mode == 'total_entropy':
            return self.total_entropy(mean)
        
        return mean

    def total_entropy(self, x: torch.Tensor) -> torch.Tensor:
        entropy = -torch.sum(x * torch.log(x + 1e-10), dim=-1)
        return entropy[:, None]

class ResidualFeatureExtractor(nn.Module):
    """残差块特征提取器"""
    def __init__(self):
        super(ResidualFeatureExtractor, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        
        self.res_block1 = ResidualBlock(64, 64)
        self.res_block2 = ResidualBlock(64, 128)
        
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.25)
        
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        x = self.res_block1(x)
        x = self.pool(x)
        x = self.res_block2(x)
        
        return x

class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        residual = self.shortcut(x)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = x + residual
        x = F.relu(x)
        return x

class AttentionFeatureExtractor(nn.Module):
    """注意力机制特征提取器"""
    def __init__(self):
        super(AttentionFeatureExtractor, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        
        self.attention1 = SpatialAttention(64)
        self.conv2 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout(0.25)
        
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = self.dropout(x)
        
        x = self.attention1(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        
        return x

class SpatialAttention(nn.Module):
    def __init__(self, channels):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(channels, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        attention = self.sigmoid(self.conv(x))
        return x * attention

# 在文件末尾添加编码器特征提取器类
class EncoderFeatureExtractor(nn.Module):
    """编码器-解码器风格特征提取器"""
    def __init__(self, bottleneck_dim=32):
        super(EncoderFeatureExtractor, self).__init__()
        self.bottleneck_dim = bottleneck_dim
        
        # 编码器部分 - 逐步压缩特征
        self.encoder = nn.Sequential(
            # 第一层编码 28x28 -> 14x14
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.2),
            
            # 第二层编码 14x14 -> 7x7
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Dropout(0.2),
            
            # 瓶颈层 - 压缩到最小维度
            nn.Conv2d(64, bottleneck_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(bottleneck_dim),
            nn.ReLU(),
            nn.Dropout(0.3)
        )
        
        # 解码器部分 - 恢复特征维度用于分类
        self.decoder = nn.Sequential(
            # 从瓶颈恢复
            nn.Conv2d(bottleneck_dim, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            # 进一步解码
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Dropout(0.25)
        )
        
        # 注意力机制增强编码特征
        self.attention = nn.Sequential(
            nn.Conv2d(bottleneck_dim, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # 编码阶段
        encoded = self.encoder(x)
        
        # 应用注意力机制
        attention_weights = self.attention(encoded)
        encoded_attended = encoded * attention_weights
        
        # 解码阶段
        decoded = self.decoder(encoded_attended)
        
        return decoded