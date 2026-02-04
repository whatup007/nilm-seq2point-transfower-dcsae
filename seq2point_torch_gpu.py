"""
PyTorch GPU加速测试 - Seq2Point能源分解算法
使用深度学习模型进行NILM（非侵入式负荷监测）
"""

from __future__ import print_function, division
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, f1_score, precision_score, recall_score, confusion_matrix
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 配置中文字体和负号显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False  # 用ASCII负号替代Unicode负号
plt.rcParams['text.usetex'] = False  # 禁用LaTeX渲染

# 设置全局字体属性以消除Unicode字形警告
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['mathtext.fontset'] = 'dejavusans'  # 使用DejaVu Sans进行数学文本渲染
matplotlib.rcParams['mathtext.default'] = 'regular'  # 使用常规字体而非斜体

# 强制matplotlib重新加载字体缓存
try:
    fm._rebuild()
except:
    pass

# 添加nilmtk路径
sys.path.append('../nilmtk-master')
from nilmtk import DataSet


def check_gpu_environment():
    """检查GPU环境配置"""
    # 1. 检查GPU状态
    print("\n📊 GPU环境检查:")
    print("-" * 80)
    print(f"PyTorch版本: {torch.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"主设备: {device}")

    # 多GPU配置
    use_multi_gpu = False
    gpu_count = 0

    if torch.cuda.is_available():
        print(f"CUDA版本: {torch.version.cuda}")
        gpu_count = torch.cuda.device_count()
        print(f"GPU数量: {gpu_count}")
        
        # 显示所有GPU信息
        for i in range(gpu_count):
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"    显存: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.2f} GB")
        
        # 如果有多个GPU，启用多GPU训练
        if gpu_count > 1:
            use_multi_gpu = True
            print(f"\n✓ 检测到 {gpu_count} 个GPU，将启用多GPU并行训练！")
        
        print(f"当前GPU内存: {torch.cuda.memory_allocated(0) / 1024**2:.2f} MB")
    else:
        print("⚠️ 警告: CUDA不可用，将使用CPU运行（速度较慢）")

    print("-" * 80)
    return device, use_multi_gpu


# 在模块导入时初始化设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
use_multi_gpu = False


# 2. LSTM自编码器（用于鲁棒特征提取）
class LSTMEncoder(nn.Module):
    """
    LSTM编码器 - 提取鲁棒的时序特征
    过滤噪音，强化关键模式
    """
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMEncoder, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM编码器
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True  # 双向LSTM捕获前后文信息
        )
        
        # 特征压缩层（将双向LSTM的输出压缩）
        self.feature_compress = nn.Linear(hidden_size * 2, hidden_size)
        
    def forward(self, x):
        """
        输入: [batch, seq_len, 1]
        输出: [batch, seq_len, hidden_size] - 鲁棒的时序特征
        """
        # LSTM编码
        lstm_out, (h_n, c_n) = self.lstm(x)  # lstm_out: [batch, seq_len, hidden_size*2]
        
        # 压缩双向特征
        encoded_features = torch.relu(self.feature_compress(lstm_out))  # [batch, seq_len, hidden_size]
        
        return encoded_features, (h_n, c_n)


class LSTMDecoder(nn.Module):
    """
    LSTM解码器 - 重构原始序列
    用于自编码器的重构任务
    """
    def __init__(self, hidden_size=64, output_size=1, num_layers=2, dropout=0.2):
        super(LSTMDecoder, self).__init__()
        
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        # LSTM解码器
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # 输出层（重构到原始维度）
        self.fc_out = nn.Linear(hidden_size, output_size)
        
    def forward(self, encoded_features):
        """
        输入: [batch, seq_len, hidden_size] - 编码后的特征
        输出: [batch, seq_len, 1] - 重构的序列
        """
        # LSTM解码
        lstm_out, _ = self.lstm(encoded_features)  # [batch, seq_len, hidden_size]
        
        # 重构输出
        reconstructed = self.fc_out(lstm_out)  # [batch, seq_len, 1]
        
        return reconstructed


class LSTMAutoencoder(nn.Module):
    """
    完整的LSTM自编码器
    编码器 + 解码器
    """
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super(LSTMAutoencoder, self).__init__()
        
        self.encoder = LSTMEncoder(input_size, hidden_size, num_layers, dropout)
        self.decoder = LSTMDecoder(hidden_size, input_size, num_layers, dropout)
        
    def forward(self, x):
        """
        输入: [batch, seq_len, 1]
        输出: 
            - encoded_features: [batch, seq_len, hidden_size] - 编码特征
            - reconstructed: [batch, seq_len, 1] - 重构序列
        """
        encoded_features, _ = self.encoder(x)
        reconstructed = self.decoder(encoded_features)
        
        return encoded_features, reconstructed


# 3. 定义Seq2Point神经网络模型
class Seq2PointNet(nn.Module):
    """
    Seq2Point网络架构
    输入: 序列功率数据 [batch_size, sequence_length, 1]
    输出: 单个功率值 [batch_size, 1]
    """
    def __init__(self, sequence_length=99):
        super(Seq2PointNet, self).__init__()
        
        self.sequence_length = sequence_length
        
        # 1D卷积层提取特征
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=30, kernel_size=10, stride=1)
        self.conv2 = nn.Conv1d(in_channels=30, out_channels=30, kernel_size=8, stride=1)
        self.conv3 = nn.Conv1d(in_channels=30, out_channels=40, kernel_size=6, stride=1)
        self.conv4 = nn.Conv1d(in_channels=40, out_channels=50, kernel_size=5, stride=1)
        self.conv5 = nn.Conv1d(in_channels=50, out_channels=50, kernel_size=5, stride=1)
        
        # 全连接层
        # 计算卷积后的序列长度
        conv_output_length = sequence_length - (10-1) - (8-1) - (6-1) - (5-1) - (5-1)
        self.fc_input_size = 50 * conv_output_length
        self.fc1 = nn.Linear(self.fc_input_size, 1024)
        self.fc2 = nn.Linear(1024, 1)
        
        # Dropout防止过拟合
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x):
        # x shape: [batch, seq_len, 1]
        x = x.transpose(1, 2)  # -> [batch, 1, seq_len]
        
        # 卷积层 + ReLU激活
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.conv4(x))
        x = torch.relu(self.conv5(x))
        
        # 展平
        x = x.view(x.size(0), -1)
        
        # 全连接层
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


class Seq2PointNetEnhanced(nn.Module):
    """
    增强版Seq2Point网络 - 接受LSTM编码器的特征输入
    输入: LSTM编码的鲁棒特征 [batch_size, sequence_length, hidden_size]
    输出: 单个功率值 [batch_size, 1]
    """
    def __init__(self, sequence_length=99, input_feature_dim=64):
        super(Seq2PointNetEnhanced, self).__init__()
        
        self.sequence_length = sequence_length
        self.input_feature_dim = input_feature_dim
        
        # 1D卷积层提取特征（输入通道数改为hidden_size）
        self.conv1 = nn.Conv1d(in_channels=input_feature_dim, out_channels=64, kernel_size=10, stride=1)
        self.conv2 = nn.Conv1d(in_channels=64, out_channels=64, kernel_size=8, stride=1)
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=80, kernel_size=6, stride=1)
        self.conv4 = nn.Conv1d(in_channels=80, out_channels=100, kernel_size=5, stride=1)
        self.conv5 = nn.Conv1d(in_channels=100, out_channels=100, kernel_size=5, stride=1)
        
        # 全连接层
        conv_output_length = sequence_length - (10-1) - (8-1) - (6-1) - (5-1) - (5-1)
        self.fc_input_size = 100 * conv_output_length
        self.fc1 = nn.Linear(self.fc_input_size, 1024)
        self.fc2 = nn.Linear(1024, 512)
        self.fc3 = nn.Linear(512, 1)
        
        # Dropout防止过拟合
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, encoded_features):
        """
        输入: encoded_features [batch, seq_len, hidden_size]
        输出: prediction [batch, 1]
        """
        # 转置以适应1D卷积 [batch, hidden_size, seq_len]
        x = encoded_features.transpose(1, 2)
        
        # 卷积层
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.conv4(x))
        x = torch.relu(self.conv5(x))
        
        # 展平
        x = x.view(x.size(0), -1)
        
        # 全连接层
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        x = torch.relu(self.fc2(x))
        x = self.dropout(x)
        x = self.fc3(x)
        
        return x


class JointModel(nn.Module):
    """
    联合训练模型
    将LSTM自编码器和Seq2Point结合
    
    工作流程:
    1. 原始序列 -> LSTM编码器 -> 鲁棒特征
    2. 鲁棒特征 -> LSTM解码器 -> 重构序列（辅助任务）
    3. 鲁棒特征 -> Seq2Point -> 功率预测（主任务）
    """
    def __init__(self, sequence_length=99, lstm_hidden_size=64, lstm_num_layers=2, lstm_dropout=0.2):
        super(JointModel, self).__init__()
        
        self.sequence_length = sequence_length
        
        # LSTM自编码器
        self.autoencoder = LSTMAutoencoder(
            input_size=1,
            hidden_size=lstm_hidden_size,
            num_layers=lstm_num_layers,
            dropout=lstm_dropout
        )
        
        # 增强版Seq2Point（接受编码特征）
        self.seq2point = Seq2PointNetEnhanced(
            sequence_length=sequence_length,
            input_feature_dim=lstm_hidden_size
        )
        
    def forward(self, x):
        """
        输入: [batch, seq_len, 1] - 原始功率序列
        输出: 
            - prediction: [batch, 1] - 功率预测
            - reconstructed: [batch, seq_len, 1] - 重构序列
            - encoded_features: [batch, seq_len, hidden_size] - 编码特征
        """
        # 1. LSTM自编码器提取鲁棒特征并重构
        encoded_features, reconstructed = self.autoencoder(x)
        
        # 2. 使用编码特征进行Seq2Point预测
        prediction = self.seq2point(encoded_features)
        
        return prediction, reconstructed, encoded_features
    
    def encode(self, x):
        """仅编码（用于推理阶段）"""
        encoded_features, _ = self.autoencoder.encoder(x)
        return encoded_features
    
    def predict(self, x):
        """端到端预测（用于推理阶段）"""
        encoded_features = self.encode(x)
        prediction = self.seq2point(encoded_features)
        return prediction


# 4. 数据集类
class PowerDataset(Dataset):
    """
    电力数据集
    """
    def __init__(self, mains_data, appliance_data, sequence_length=99):
        self.sequence_length = sequence_length
        self.mains = mains_data
        self.appliance = appliance_data
        
        # 归一化参数
        self.mains_mean = np.mean(mains_data)
        self.mains_std = np.std(mains_data)
        self.app_mean = np.mean(appliance_data)
        self.app_std = np.std(appliance_data)
        
        # 归一化
        self.mains_norm = (mains_data - self.mains_mean) / self.mains_std
        self.appliance_norm = (appliance_data - self.app_mean) / self.app_std
        
    def __len__(self):
        return len(self.mains) - self.sequence_length + 1
    
    def __getitem__(self, idx):
        # 获取序列
        x = self.mains_norm[idx:idx + self.sequence_length]
        # 获取中间点作为目标
        mid_idx = idx + self.sequence_length // 2
        y = self.appliance_norm[mid_idx]
        
        return torch.FloatTensor(x).unsqueeze(-1), torch.FloatTensor([y])


# 4. 早停机制类
class EarlyStopping:
    """早停机制，防止过拟合"""
    def __init__(self, patience=7, min_delta=0, verbose=True):
        self.patience = patience
        self.min_delta = min_delta
        self.verbose = verbose
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
        self.best_epoch = 0
        
    def __call__(self, val_loss, epoch):
        if self.best_loss is None:
            self.best_loss = val_loss
            self.best_epoch = epoch
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.verbose:
                print(f"  ⚠️  EarlyStopping计数: {self.counter}/{self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.counter = 0


# 5. 增强训练函数（带验证集、早停、学习率调度、多GPU支持）
def train_model_advanced(model, train_loader, val_loader, criterion, optimizer, 
                        device, epochs=50, patience=10, save_path='../result/best_model.pth',
                        use_amp=True, use_multi_gpu=False, sequence_length=99, 
                        dataset_name=None, appliance_type=None, building=None):
    """
    增强版训练函数
    - 支持验证集
    - 早停机制
    - 学习率调度
    - 模型检查点
    - 混合精度训练 (AMP)
    - 多GPU并行训练
    """
    # 多GPU包装
    if use_multi_gpu and torch.cuda.device_count() > 1:
        print(f"✓ 使用 {torch.cuda.device_count()} 个GPU进行数据并行训练")
        model = nn.DataParallel(model)
    
    model.train()
    
    # 混合精度训练
    scaler = torch.cuda.amp.GradScaler() if use_amp and torch.cuda.is_available() else None
    
    # 学习率调度器 - 当验证损失不再下降时降低学习率
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # 早停机制
    early_stopping = EarlyStopping(patience=patience, verbose=True)
    
    # 训练历史
    history = {
        'train_loss': [],
        'val_loss': [],
        'learning_rate': []
    }
    
    best_val_loss = float('inf')
    
    print("\n🚀 开始增强训练...")
    print("-" * 80)
    print(f"训练配置:")
    print(f"  • 最大轮数: {epochs}")
    print(f"  • 早停耐心值: {patience}")
    print(f"  • 初始学习率: {optimizer.param_groups[0]['lr']}")
    print(f"  • 混合精度训练: {'启用' if use_amp and torch.cuda.is_available() else '禁用'}")
    print(f"  • 多GPU训练: {'启用 ('+str(torch.cuda.device_count())+' GPUs)' if use_multi_gpu and torch.cuda.device_count() > 1 else '禁用'}")
    print(f"  • 模型保存路径: {save_path}")
    print("-" * 80)
    
    for epoch in range(epochs):
        # ========== 训练阶段 ==========
        model.train()
        train_loss = 0
        train_count = 0
        
        start_time = time.time()
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            # 混合精度训练
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    output = model(data)
                    loss = criterion(output, target)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
            
            train_loss += loss.item()
            train_count += 1
        
        avg_train_loss = train_loss / train_count
        
        # ========== 验证阶段 ==========
        model.eval()
        val_loss = 0
        val_count = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
                
                # 混合精度推理
                if scaler is not None:
                    with torch.cuda.amp.autocast():
                        output = model(data)
                        loss = criterion(output, target)
                else:
                    output = model(data)
                    loss = criterion(output, target)
                    
                val_loss += loss.item()
                val_count += 1
        
        avg_val_loss = val_loss / val_count
        epoch_time = time.time() - start_time
        
        # 记录历史
        current_lr = optimizer.param_groups[0]['lr']
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['learning_rate'].append(current_lr)
        
        # 打印进度
        print(f"Epoch {epoch+1}/{epochs} | "
              f"训练Loss: {avg_train_loss:.4f} | "
              f"验证Loss: {avg_val_loss:.4f} | "
              f"LR: {current_lr:.6f} | "
              f"耗时: {epoch_time:.1f}s")
        
        # 保存最佳模型
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            # 如果使用了DataParallel，保存原始模型
            model_to_save = model.module if isinstance(model, nn.DataParallel) else model
            
            # 准备要保存的元数据
            save_data = {
                'epoch': epoch,
                'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_loss,
                'val_loss': avg_val_loss,
                'sequence_length': sequence_length,  # 保存序列长度
            }
            
            # 添加可选参数（如果可用）
            if 'dataset_name' in locals():
                save_data['dataset_name'] = dataset_name
            if 'appliance_type' in locals():
                save_data['appliance_type'] = appliance_type
            if 'building' in locals():
                save_data['building'] = building
            
            torch.save(save_data, save_path)
            
            # 构建详细的保存信息
            save_info = f"  ✓ 保存最佳模型 (验证Loss: {avg_val_loss:.4f})"
            save_info += f"\n  - 序列长度: {sequence_length}"
            
            # 添加可选信息
            if 'dataset_name' in locals():
                save_info += f"\n  - 数据集: {dataset_name}"
            if 'appliance_type' in locals():
                save_info += f"\n  - 电器类型: {appliance_type}"
            if 'building' in locals():
                save_info += f"\n  - 建筑编号: {building}"
                
            print(save_info)
        
        # 学习率调度
        scheduler.step(avg_val_loss)
        
        # 早停检查
        early_stopping(avg_val_loss, epoch)
        if early_stopping.early_stop:
            print(f"\n⚠️  早停触发！在第 {epoch+1} 轮停止训练")
            print(f"  最佳验证Loss: {early_stopping.best_loss:.4f} (第 {early_stopping.best_epoch+1} 轮)")
            break
    
    print("-" * 80)
    print("✓ 训练完成！\n")
    
    return history, best_val_loss


# 6. 简化训练函数（原版，用于快速测试，支持多GPU和混合精度）
def train_model(model, train_loader, criterion, optimizer, device, epochs=5, 
                use_amp=True, use_multi_gpu=False, dataset_name=None, appliance_type=None, building=None):
    """简化版训练模型（用于快速测试）"""
    # 多GPU包装
    if use_multi_gpu and torch.cuda.device_count() > 1:
        print(f"✓ 使用 {torch.cuda.device_count()} 个GPU进行数据并行训练")
        model = nn.DataParallel(model)
    
    model.train()
    
    # 混合精度训练
    scaler = torch.cuda.amp.GradScaler() if use_amp and torch.cuda.is_available() else None
    
    print("\n🚀 开始训练...")
    print("-" * 80)
    if scaler is not None:
        print("✓ 混合精度训练已启用")
    if use_multi_gpu and torch.cuda.device_count() > 1:
        print(f"✓ 多GPU训练已启用 ({torch.cuda.device_count()} GPUs)")
    print("-" * 80)
    
    for epoch in range(epochs):
        epoch_loss = 0
        batch_count = 0
        
        start_time = time.time()
        
        for batch_idx, (data, target) in enumerate(train_loader):
            # 移到GPU (non_blocking加速数据传输)
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            # 混合精度训练
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    output = model(data)
                    loss = criterion(output, target)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()
            
            epoch_loss += loss.item()
            batch_count += 1
            
            # 每50个batch打印一次
            if batch_idx % 50 == 0 and batch_idx > 0:
                print(f"  Epoch {epoch+1}/{epochs} - Batch {batch_idx}/{len(train_loader)} - Loss: {loss.item():.4f}")
        
        epoch_time = time.time() - start_time
        avg_loss = epoch_loss / batch_count
        
        print(f"✓ Epoch {epoch+1}/{epochs} 完成 - 平均Loss: {avg_loss:.4f} - 耗时: {epoch_time:.2f}秒")
        
        if torch.cuda.is_available():
            # 显示所有GPU的内存使用
            for i in range(torch.cuda.device_count()):
                print(f"  GPU {i} 内存使用: {torch.cuda.memory_allocated(i) / 1024**2:.2f} MB / {torch.cuda.max_memory_allocated(i) / 1024**2:.2f} MB (峰值)")
    
    print("-" * 80)
    print("✓ 训练完成！\n")


# 5.5 联合训练函数（LSTM自编码器 + Seq2Point）
def train_joint_model(model, train_loader, val_loader, criterion_pred, criterion_recon, optimizer,
                     device, epochs=50, patience=10, save_path='../result/joint_model.pth',
                     use_amp=True, use_multi_gpu=False, reconstruction_weight=0.3, prediction_weight=1.0,
                     sequence_length=99, dataset_name=None, appliance_type=None, building=None):
    """
    联合训练函数（LSTM自编码器 + Seq2Point）
    
    参数:
        model: JointModel实例
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        criterion_pred: 预测损失函数
        criterion_recon: 重构损失函数
        optimizer: 优化器
        device: 设备
        epochs: 训练轮数
        patience: 早停耐心值
        save_path: 模型保存路径
        use_amp: 是否使用混合精度训练
        use_multi_gpu: 是否使用多GPU训练
        reconstruction_weight: 重构损失权重（默认0.3）
        prediction_weight: 预测损失权重（默认1.0）
    
    损失函数:
        total_loss = prediction_weight * prediction_loss + reconstruction_weight * reconstruction_loss
    """
    print("\n" + "=" * 80)
    print("🔗 联合训练模式 (LSTM自编码器 + Seq2Point)")
    print("=" * 80)
    
    # 多GPU包装
    if use_multi_gpu and torch.cuda.device_count() > 1:
        print(f"✓ 使用 {torch.cuda.device_count()} 个GPU进行数据并行训练")
        model = nn.DataParallel(model)
    
    model.train()
    
    # 混合精度训练
    scaler = torch.cuda.amp.GradScaler() if use_amp and torch.cuda.is_available() else None
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # 早停机制
    early_stopping = EarlyStopping(patience=patience, verbose=True)
    
    # 训练历史
    history = {
        'train_loss': [],
        'train_pred_loss': [],
        'train_recon_loss': [],
        'val_loss': [],
        'val_pred_loss': [],
        'val_recon_loss': [],
        'learning_rate': []
    }
    
    best_val_loss = float('inf')
    
    print(f"\n训练配置:")
    print(f"  • 最大轮数: {epochs}")
    print(f"  • 初始学习率: {optimizer.param_groups[0]['lr']}")
    print(f"  • 早停耐心值: {patience}")
    print(f"  • 预测损失权重: {prediction_weight}")
    print(f"  • 重构损失权重: {reconstruction_weight}")
    print(f"  • 混合精度训练: {'启用' if use_amp and torch.cuda.is_available() else '禁用'}")
    print(f"  • 多GPU训练: {'启用 ('+str(torch.cuda.device_count())+' GPUs)' if use_multi_gpu and torch.cuda.device_count() > 1 else '禁用'}")
    print("-" * 80)
    
    for epoch in range(epochs):
        # ========== 训练阶段 ==========
        model.train()
        train_total_loss = 0
        train_pred_loss = 0
        train_recon_loss = 0
        train_count = 0
        
        start_time = time.time()
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
            
            optimizer.zero_grad()
            
            # 混合精度训练
            if scaler is not None:
                with torch.cuda.amp.autocast():
                    # 前向传播（联合模型）
                    prediction, reconstructed, encoded_features = model(data)
                    
                    # 计算两个损失
                    pred_loss = criterion_pred(prediction, target)
                    recon_loss = criterion_recon(reconstructed, data)
                    
                    # 联合损失
                    total_loss = prediction_weight * pred_loss + reconstruction_weight * recon_loss
                
                scaler.scale(total_loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                # 前向传播（联合模型）
                prediction, reconstructed, encoded_features = model(data)
                
                # 计算两个损失
                pred_loss = criterion_pred(prediction, target)
                recon_loss = criterion_recon(reconstructed, data)
                
                # 联合损失
                total_loss = prediction_weight * pred_loss + reconstruction_weight * recon_loss
                
                total_loss.backward()
                optimizer.step()
            
            # 累积损失
            train_total_loss += total_loss.item()
            train_pred_loss += pred_loss.item()
            train_recon_loss += recon_loss.item()
            train_count += 1
        
        avg_train_total_loss = train_total_loss / train_count
        avg_train_pred_loss = train_pred_loss / train_count
        avg_train_recon_loss = train_recon_loss / train_count
        
        # ========== 验证阶段 ==========
        model.eval()
        val_total_loss = 0
        val_pred_loss = 0
        val_recon_loss = 0
        val_count = 0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device, non_blocking=True), target.to(device, non_blocking=True)
                
                # 混合精度推理
                if scaler is not None:
                    with torch.cuda.amp.autocast():
                        prediction, reconstructed, encoded_features = model(data)
                        pred_loss = criterion_pred(prediction, target)
                        recon_loss = criterion_recon(reconstructed, data)
                        total_loss = prediction_weight * pred_loss + reconstruction_weight * recon_loss
                else:
                    prediction, reconstructed, encoded_features = model(data)
                    pred_loss = criterion_pred(prediction, target)
                    recon_loss = criterion_recon(reconstructed, data)
                    total_loss = prediction_weight * pred_loss + reconstruction_weight * recon_loss
                
                # 累积损失
                val_total_loss += total_loss.item()
                val_pred_loss += pred_loss.item()
                val_recon_loss += recon_loss.item()
                val_count += 1
        
        avg_val_total_loss = val_total_loss / val_count
        avg_val_pred_loss = val_pred_loss / val_count
        avg_val_recon_loss = val_recon_loss / val_count
        
        epoch_time = time.time() - start_time
        
        # 记录历史
        current_lr = optimizer.param_groups[0]['lr']
        history['train_loss'].append(avg_train_total_loss)
        history['train_pred_loss'].append(avg_train_pred_loss)
        history['train_recon_loss'].append(avg_train_recon_loss)
        history['val_loss'].append(avg_val_total_loss)
        history['val_pred_loss'].append(avg_val_pred_loss)
        history['val_recon_loss'].append(avg_val_recon_loss)
        history['learning_rate'].append(current_lr)
        
        # 打印进度
        print(f"Epoch {epoch+1}/{epochs} | "
              f"总Loss: {avg_train_total_loss:.4f}/{avg_val_total_loss:.4f} | "
              f"预测: {avg_train_pred_loss:.4f}/{avg_val_pred_loss:.4f} | "
              f"重构: {avg_train_recon_loss:.4f}/{avg_val_recon_loss:.4f} | "
              f"LR: {current_lr:.6f} | "
              f"耗时: {epoch_time:.1f}s")
        
        # 保存最佳模型（基于验证总损失）
        if avg_val_total_loss < best_val_loss:
            best_val_loss = avg_val_total_loss
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            
            # 如果使用了DataParallel，保存原始模型
            model_to_save = model.module if isinstance(model, nn.DataParallel) else model
            
            save_data = {
                'epoch': epoch,
                'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': avg_train_total_loss,
                'val_loss': avg_val_total_loss,
                'train_pred_loss': avg_train_pred_loss,
                'val_pred_loss': avg_val_pred_loss,
                'train_recon_loss': avg_train_recon_loss,
                'val_recon_loss': avg_val_recon_loss,
                'reconstruction_weight': reconstruction_weight,
                'prediction_weight': prediction_weight,
                'sequence_length': sequence_length,
            }
            
            # 添加可选参数
            if dataset_name:
                save_data['dataset_name'] = dataset_name
            if appliance_type:
                save_data['appliance_type'] = appliance_type
            if building:
                save_data['building'] = building
            
            torch.save(save_data, save_path)
            
            print(f"  ✓ 保存最佳模型 (验证总Loss: {avg_val_total_loss:.4f}, "
                  f"预测Loss: {avg_val_pred_loss:.4f}, 重构Loss: {avg_val_recon_loss:.4f})")
        
        # 学习率调度
        scheduler.step(avg_val_total_loss)
        
        # 早停检查
        early_stopping(avg_val_total_loss, epoch)
        if early_stopping.early_stop:
            print(f"\n⚠️  早停触发！在第 {epoch+1} 轮停止训练")
            print(f"  最佳验证Loss: {early_stopping.best_loss:.4f} (第 {early_stopping.best_epoch+1} 轮)")
            break
    
    print("-" * 80)
    print(f"✓ 联合训练完成！最佳验证Loss: {best_val_loss:.4f}\n")
    
    return history, best_val_loss


# 6. 预测函数（支持批量预测和混合精度）
def predict(model, test_data, train_dataset, device, batch_size=1024, use_amp=True):
    """进行预测（批量处理加速）
    
    自动检测模型类型：
    - 如果是JointModel，使用其predict方法
    - 如果是标准Seq2PointNet，直接调用forward
    """
    # 如果模型被DataParallel包装，提取原始模型
    if isinstance(model, nn.DataParallel):
        model = model.module
    
    # 检测是否为联合训练模型
    is_joint_model = isinstance(model, JointModel)
    
    model.eval()
    predictions = []
    
    # 使用训练集的归一化参数对测试数据进行归一化
    test_data_norm = (test_data - train_dataset.mains_mean) / train_dataset.mains_std
    
    sequence_length = train_dataset.sequence_length
    
    # 批量预测
    num_samples = len(test_data_norm) - sequence_length + 1
    
    with torch.no_grad():
        for i in range(0, num_samples, batch_size):
            batch_end = min(i + batch_size, num_samples)
            batch_data = []
            
            for j in range(i, batch_end):
                x = test_data_norm[j:j + sequence_length]
                batch_data.append(x)
            
            batch_tensor = torch.FloatTensor(np.array(batch_data)).unsqueeze(-1).to(device, non_blocking=True)
            
            # 混合精度推理 + 根据模型类型选择调用方式
            if is_joint_model:
                # 联合模型使用predict方法
                if use_amp and torch.cuda.is_available():
                    with torch.cuda.amp.autocast():
                        output = model.predict(batch_tensor)
                else:
                    output = model.predict(batch_tensor)
            else:
                # 标准模型使用forward方法
                if use_amp and torch.cuda.is_available():
                    with torch.cuda.amp.autocast():
                        output = model(batch_tensor)
                else:
                    output = model(batch_tensor)
            
            pred = output.cpu().numpy().flatten()
            
            # 反归一化
            pred = pred * train_dataset.app_std + train_dataset.app_mean
            pred = np.maximum(0, pred)  # 确保非负
            
            predictions.extend(pred)
    
    return np.array(predictions)


# 6. 计算F1分数等分类指标
def compute_classification_metrics(predictions, true_values, threshold=None):
    """
    计算分类指标（F1、精确率、召回率）
    
    参数:
        predictions: 预测的功率值
        true_values: 真实的功率值
        threshold: 判断设备开/关的阈值，如果为None则自动计算
    
    返回:
        包含各种指标的字典
    """
    # 如果没有指定阈值，使用真实值的平均值作为阈值
    if threshold is None:
        threshold = (true_values.max() - true_values.min()) * 0.1 + true_values.min()
    
    # 将连续值转换为二分类（开/关）
    true_binary = (true_values > threshold).astype(int)
    pred_binary = (predictions > threshold).astype(int)
    
    # 计算分类指标
    f1 = f1_score(true_binary, pred_binary, zero_division=0)
    precision = precision_score(true_binary, pred_binary, zero_division=0)
    recall = recall_score(true_binary, pred_binary, zero_division=0)
    
    # 计算混淆矩阵
    cm = confusion_matrix(true_binary, pred_binary)
    
    return {
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'threshold': threshold,
        'confusion_matrix': cm,
        'true_binary': true_binary,
        'pred_binary': pred_binary
    }


# 7. 可视化函数
def save_visualizations(predictions, true_values, metrics, train_time, pred_time, 
                       appliance_type, device, output_dir='../result', 
                       dataset_name='Unknown', building='Unknown'):
    """
    生成并保存可视化图表
    
    参数:
        predictions: 预测值数组
        true_values: 真实值数组
        metrics: 包含评估指标的字典
        train_time: 训练时间
        pred_time: 预测时间
        appliance_type: 电器类型
        device: 使用的设备(CPU/GPU)
        output_dir: 输出目录
        dataset_name: 数据集名称
        building: 建筑编号
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n📊 生成可视化图表...")
    print("-" * 80)
    
    # 1. 预测结果对比图（完整数据）
    plt.figure(figsize=(15, 5))
    sample_points = min(500, len(predictions))  # 显示前500个点
    x_axis = range(sample_points)
    
    plt.plot(x_axis, true_values[:sample_points], label='真实值', alpha=0.7, linewidth=1.5)
    plt.plot(x_axis, predictions[:sample_points], label='预测值', alpha=0.7, linewidth=1.5)
    plt.xlabel('时间点', fontsize=12)
    plt.ylabel('功率 (W)', fontsize=12)
    plt.title(f'Seq2Point预测结果对比 - {appliance_type}', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 清理电器名称，移除特殊字符
    safe_appliance = appliance_type.replace(' ', '_').replace('/', '_').replace('\\', '_')
    file_prefix = f'{dataset_name}_Building{building}_{safe_appliance}_'
    
    output_path = os.path.join(output_dir, file_prefix + 'seq2point_prediction_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存预测对比图: {output_path}")
    
    # 2. 散点图 - 预测值 vs 真实值
    plt.figure(figsize=(8, 8))
    plt.scatter(true_values, predictions, alpha=0.5, s=10)
    
    # 添加理想对角线
    max_val = max(true_values.max(), predictions.max())
    plt.plot([0, max_val], [0, max_val], 'r--', label='理想预测', linewidth=2)
    
    plt.xlabel('真实值 (W)', fontsize=12)
    plt.ylabel('预测值 (W)', fontsize=12)
    plt.title(f'预测值 vs 真实值散点图 - {appliance_type}', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, file_prefix + 'seq2point_scatter_plot.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存散点图: {output_path}")
    
    # 3. 误差分布直方图
    errors = predictions - true_values
    plt.figure(figsize=(10, 6))
    plt.hist(errors, bins=50, edgecolor='black', alpha=0.7)
    plt.axvline(x=0, color='r', linestyle='--', linewidth=2, label='零误差线')
    plt.xlabel('预测误差 (W)', fontsize=12)
    plt.ylabel('频数', fontsize=12)
    plt.title(f'预测误差分布 - {appliance_type}', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, file_prefix + 'seq2point_error_distribution.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存误差分布图: {output_path}")
    
    # 4. F1分数和分类指标图
    if 'f1_score' in metrics and 'precision' in metrics and 'recall' in metrics:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 左图：F1、精确率、召回率
        metric_names = ['F1 Score', 'Precision', 'Recall']
        metric_values = [metrics['f1_score'], metrics['precision'], metrics['recall']]
        colors = ['#2ecc71', '#3498db', '#e74c3c']
        
        bars = ax1.bar(metric_names, metric_values, color=colors, alpha=0.7, edgecolor='black')
        ax1.set_ylabel('分数', fontsize=12)
        ax1.set_ylim([0, 1.1])
        ax1.set_title('分类性能指标', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3, axis='y')
        ax1.axhline(y=1.0, color='gray', linestyle='--', linewidth=1, alpha=0.5)
        
        # 在柱子上显示数值
        for bar in bars:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # 右图：混淆矩阵
        if 'confusion_matrix' in metrics:
            cm = metrics['confusion_matrix']
            im = ax2.imshow(cm, interpolation='nearest', cmap='Blues')
            ax2.figure.colorbar(im, ax=ax2)
            
            # 设置标签
            classes = ['关闭', '开启']
            tick_marks = np.arange(len(classes))
            ax2.set_xticks(tick_marks)
            ax2.set_yticks(tick_marks)
            ax2.set_xticklabels(classes)
            ax2.set_yticklabels(classes)
            
            # 在格子中显示数值
            thresh = cm.max() / 2.
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax2.text(j, i, format(cm[i, j], 'd'),
                            ha="center", va="center",
                            color="white" if cm[i, j] > thresh else "black",
                            fontsize=14, fontweight='bold')
            
            ax2.set_ylabel('真实标签', fontsize=12)
            ax2.set_xlabel('预测标签', fontsize=12)
            ax2.set_title('混淆矩阵', fontsize=13, fontweight='bold')
        
        plt.suptitle(f'设备状态识别性能 - {appliance_type}', fontsize=15, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        output_path = os.path.join(output_dir, file_prefix + 'seq2point_f1_classification.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"✓ 保存F1分数和分类指标图: {output_path}")
    
    # 5. 评估指标柱状图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 左图：误差指标
    metric_names = ['MAE', 'RMSE']
    metric_values = [metrics['mae'], metrics['rmse']]
    colors = ['#3498db', '#e74c3c']
    
    bars1 = ax1.bar(metric_names, metric_values, color=colors, alpha=0.7, edgecolor='black')
    ax1.set_ylabel('误差 (W)', fontsize=12)
    ax1.set_title('误差指标', fontsize=13, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 在柱子上显示数值
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # 右图：时间性能
    time_names = ['训练时间', '预测时间']
    time_values = [train_time, pred_time]
    colors2 = ['#2ecc71', '#f39c12']
    
    bars2 = ax2.bar(time_names, time_values, color=colors2, alpha=0.7, edgecolor='black')
    ax2.set_ylabel('时间 (秒)', fontsize=12)
    ax2.set_title(f'性能指标 ({device})', fontsize=13, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 在柱子上显示数值
    for bar in bars2:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.2f}s',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.suptitle(f'Seq2Point模型评估 - {appliance_type}', fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    output_path = os.path.join(output_dir, file_prefix + 'seq2point_metrics_summary.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存评估指标图: {output_path}")
    
    # 5. 综合仪表盘
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
    
    # 子图1: 预测对比（上方，跨3列）
    ax1 = fig.add_subplot(gs[0, :])
    sample_points = min(300, len(predictions))
    x_axis = range(sample_points)
    ax1.plot(x_axis, true_values[:sample_points], label='真实值', alpha=0.7, linewidth=2)
    ax1.plot(x_axis, predictions[:sample_points], label='预测值', alpha=0.7, linewidth=2)
    ax1.set_xlabel('时间点', fontsize=10)
    ax1.set_ylabel('功率 (W)', fontsize=10)
    ax1.set_title('预测结果对比', fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # 子图2: 散点图
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.scatter(true_values, predictions, alpha=0.3, s=5)
    max_val = max(true_values.max(), predictions.max())
    ax2.plot([0, max_val], [0, max_val], 'r--', linewidth=1.5)
    ax2.set_xlabel('真实值 (W)', fontsize=10)
    ax2.set_ylabel('预测值 (W)', fontsize=10)
    ax2.set_title('散点图', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 子图3: 误差分布
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.hist(errors, bins=40, edgecolor='black', alpha=0.7)
    ax3.axvline(x=0, color='r', linestyle='--', linewidth=2)
    ax3.set_xlabel('误差 (W)', fontsize=10)
    ax3.set_ylabel('频数', fontsize=10)
    ax3.set_title('误差分布', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 子图4: 误差指标
    ax4 = fig.add_subplot(gs[1, 2])
    metric_names = ['MAE', 'RMSE']
    metric_values = [metrics['mae'], metrics['rmse']]
    bars = ax4.bar(metric_names, metric_values, color=['#3498db', '#e74c3c'], alpha=0.7)
    ax4.set_ylabel('误差 (W)', fontsize=10)
    ax4.set_title('误差指标', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, axis='y')
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}', ha='center', va='bottom', fontsize=9)
    
    # 子图5: 时间性能
    ax5 = fig.add_subplot(gs[2, 0])
    time_names = ['训练', '预测']
    time_values = [train_time, pred_time]
    bars = ax5.bar(time_names, time_values, color=['#2ecc71', '#f39c12'], alpha=0.7)
    ax5.set_ylabel('时间 (秒)', fontsize=10)
    ax5.set_title('性能指标', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3, axis='y')
    for bar in bars:
        height = bar.get_height()
        ax5.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}s', ha='center', va='bottom', fontsize=9)
    
    # 子图6: 统计信息文本
    ax6 = fig.add_subplot(gs[2, 1:])
    ax6.axis('off')
    
    stats_text = f"""
    模型: Seq2Point (PyTorch)
    电器: {appliance_type}
    设备: {device}
    
    数据统计:
    • 测试样本数: {len(predictions)}
    • 真实值范围: {true_values.min():.2f} - {true_values.max():.2f} W
    • 预测值范围: {predictions.min():.2f} - {predictions.max():.2f} W
    
    性能指标:
    • MAE: {metrics['mae']:.2f} W
    • RMSE: {metrics['rmse']:.2f} W
    • 训练时间: {train_time:.2f} 秒
    • 预测时间: {pred_time:.2f} 秒
    """
    
    ax6.text(0.1, 0.5, stats_text, fontsize=10, verticalalignment='center',
            family='monospace', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.suptitle(f'Seq2Point模型综合评估仪表盘 - {appliance_type}', 
                fontsize=16, fontweight='bold')
    
    output_path = os.path.join(output_dir, file_prefix + 'seq2point_dashboard.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存综合仪表盘: {output_path}")
    
    # 6. 保存详细结果到CSV
    results_df = pd.DataFrame({
        '真实值_W': true_values,
        '预测值_W': predictions,
        '误差_W': errors,
        '绝对误差_W': np.abs(errors)
    })
    
    csv_path = os.path.join(output_dir, file_prefix + 'seq2point_detailed_results.csv')
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"✓ 保存详细结果CSV: {csv_path}")
    
    # 7. 保存评估指标摘要
    summary_path = os.path.join(output_dir, file_prefix + 'seq2point_metrics_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("Seq2Point模型评估报告\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"电器类型: {appliance_type}\n")
        f.write(f"使用设备: {device}\n")
        f.write(f"测试样本数: {len(predictions)}\n\n")
        
        f.write("回归指标:\n")
        f.write("-" * 40 + "\n")
        f.write(f"平均绝对误差 (MAE): {metrics['mae']:.2f} W\n")
        f.write(f"均方根误差 (RMSE): {metrics['rmse']:.2f} W\n\n")
        
        # 添加分类指标
        if 'f1_score' in metrics:
            f.write("分类指标 (设备开/关识别):\n")
            f.write("-" * 40 + "\n")
            f.write(f"F1 Score: {metrics['f1_score']:.4f}\n")
            f.write(f"Precision (精确率): {metrics['precision']:.4f}\n")
            f.write(f"Recall (召回率): {metrics['recall']:.4f}\n")
            f.write(f"判断阈值: {metrics['threshold']:.2f} W\n\n")
            
            if 'confusion_matrix' in metrics:
                cm = metrics['confusion_matrix']
                f.write("混淆矩阵:\n")
                f.write(f"  真负例 (TN): {cm[0,0]:>6d}  |  假正例 (FP): {cm[0,1]:>6d}\n")
                f.write(f"  假负例 (FN): {cm[1,0]:>6d}  |  真正例 (TP): {cm[1,1]:>6d}\n\n")
        
        f.write("性能指标:\n")
        f.write("-" * 40 + "\n")
        f.write(f"训练时间: {train_time:.2f} 秒\n")
        f.write(f"预测时间: {pred_time:.2f} 秒\n\n")
        
        f.write("数据统计:\n")
        f.write("-" * 40 + "\n")
        f.write(f"真实值 - 均值: {true_values.mean():.2f} W, 标准差: {true_values.std():.2f} W\n")
        f.write(f"预测值 - 均值: {predictions.mean():.2f} W, 标准差: {predictions.std():.2f} W\n")
        f.write(f"误差 - 均值: {errors.mean():.2f} W, 标准差: {errors.std():.2f} W\n\n")
        
        f.write("=" * 80 + "\n")
    
    print(f"✓ 保存评估摘要: {summary_path}")
    print("-" * 80)
    print(f"\n✅ 所有图表已保存到: {os.path.abspath(output_dir)}")


# 8. 训练历史可视化
def plot_training_history(history, output_dir='../result', 
                         dataset_name='Unknown', building='Unknown', appliance_type='Unknown',
                         is_joint_training=False):
    """绘制训练历史曲线（支持联合训练模式）"""
    os.makedirs(output_dir, exist_ok=True)
    # 清理电器名称，移除特殊字符
    safe_appliance = appliance_type.replace(' ', '_').replace('/', '_').replace('\\', '_')
    file_prefix = f'{dataset_name}_Building{building}_{safe_appliance}_'
    
    # 检测是否是联合训练（通过历史记录中的键判断）
    if 'train_pred_loss' in history or is_joint_training:
        # 联合训练模式：显示3个子图
        fig, axes = plt.subplots(1, 3, figsize=(20, 5))
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # 子图1: 总损失曲线
        axes[0].plot(epochs, history['train_loss'], 'b-', label='训练总Loss', linewidth=2)
        axes[0].plot(epochs, history['val_loss'], 'r-', label='验证总Loss', linewidth=2)
        axes[0].set_xlabel('轮数 (Epoch)', fontsize=12)
        axes[0].set_ylabel('Total Loss', fontsize=12)
        axes[0].set_title('总损失曲线', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)
        
        # 子图2: 预测损失和重构损失
        if 'train_pred_loss' in history and 'train_recon_loss' in history:
            ax2_twin = axes[1].twinx()
            
            # 预测损失（左轴）
            line1 = axes[1].plot(epochs, history['train_pred_loss'], 'g-', label='训练预测Loss', linewidth=2)
            line2 = axes[1].plot(epochs, history['val_pred_loss'], 'g--', label='验证预测Loss', linewidth=2)
            axes[1].set_xlabel('轮数 (Epoch)', fontsize=12)
            axes[1].set_ylabel('预测Loss', fontsize=12, color='g')
            axes[1].tick_params(axis='y', labelcolor='g')
            
            # 重构损失（右轴）
            line3 = ax2_twin.plot(epochs, history['train_recon_loss'], 'm-', label='训练重构Loss', linewidth=2)
            line4 = ax2_twin.plot(epochs, history['val_recon_loss'], 'm--', label='验证重构Loss', linewidth=2)
            ax2_twin.set_ylabel('重构Loss', fontsize=12, color='m')
            ax2_twin.tick_params(axis='y', labelcolor='m')
            
            # 合并图例
            lines = line1 + line2 + line3 + line4
            labels = [l.get_label() for l in lines]
            axes[1].legend(lines, labels, fontsize=10, loc='upper right')
            axes[1].set_title('预测损失 vs 重构损失', fontsize=14, fontweight='bold')
            axes[1].grid(True, alpha=0.3)
        
        # 子图3: 学习率曲线
        axes[2].plot(epochs, history['learning_rate'], 'orange', linewidth=2)
        axes[2].set_xlabel('轮数 (Epoch)', fontsize=12)
        axes[2].set_ylabel('学习率', fontsize=12)
        axes[2].set_title('学习率变化曲线', fontsize=14, fontweight='bold')
        axes[2].grid(True, alpha=0.3)
        axes[2].set_yscale('log')
        
        plt.suptitle('联合训练历史 (LSTM自编码器 + Seq2Point)', fontsize=16, fontweight='bold', y=1.02)
        
    else:
        # 标准模式：显示2个子图
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # 损失曲线
        epochs = range(1, len(history['train_loss']) + 1)
        axes[0].plot(epochs, history['train_loss'], 'b-', label='训练Loss', linewidth=2)
        axes[0].plot(epochs, history['val_loss'], 'r-', label='验证Loss', linewidth=2)
        axes[0].set_xlabel('轮数 (Epoch)', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('训练和验证损失曲线', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)
        
        # 学习率曲线
        axes[1].plot(epochs, history['learning_rate'], 'g-', linewidth=2)
        axes[1].set_xlabel('轮数 (Epoch)', fontsize=12)
        axes[1].set_ylabel('学习率', fontsize=12)
        axes[1].set_title('学习率变化曲线', fontsize=14, fontweight='bold')
        axes[1].grid(True, alpha=0.3)
        axes[1].set_yscale('log')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, file_prefix + 'seq2point_training_history.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 保存训练历史图: {output_path}")


# 9. 超参数优化
def hyperparameter_search(train_mains, train_app, test_mains, test_app, 
                         appliance_type, device, output_dir='../result',
                         dataset_name='Unknown', building='Unknown'):
    """
    自动超参数搜索
    尝试不同的超参数组合，找到最佳配置
    """
    print("\n🔍 开始超参数搜索...")
    print("=" * 80)
    
    # 定义超参数搜索空间
    param_grid = {
        'batch_size': [256, 512, 1024],
        'learning_rate': [0.001, 0.0005, 0.0001],
        'sequence_length': [99, 199],
    }
    
    results = []
    best_mae = float('inf')
    best_params = None
    best_model_state = None
    
    # 网格搜索
    total_combinations = len(param_grid['batch_size']) * len(param_grid['learning_rate']) * len(param_grid['sequence_length'])
    current_combination = 0
    
    for batch_size in param_grid['batch_size']:
        for lr in param_grid['learning_rate']:
            for seq_len in param_grid['sequence_length']:
                current_combination += 1
                print(f"\n[{current_combination}/{total_combinations}] 测试参数组合:")
                print(f"  Batch Size: {batch_size}, LR: {lr}, Seq Length: {seq_len}")
                print("-" * 80)
                
                try:
                    # 创建数据集
                    dataset = PowerDataset(train_mains, train_app, seq_len)
                    
                    # 划分训练集和验证集 (80/20)
                    train_size = int(0.8 * len(dataset))
                    val_size = len(dataset) - train_size
                    train_dataset, val_dataset = torch.utils.data.random_split(
                        dataset, [train_size, val_size]
                    )
                    
                    # 设置DataLoader workers
                    num_workers = 4 if os.name != 'nt' else 0
                    
                    train_loader = DataLoader(
                        train_dataset, 
                        batch_size=batch_size, 
                        shuffle=True,
                        num_workers=num_workers,
                        pin_memory=torch.cuda.is_available(),
                        persistent_workers=num_workers > 0
                    )
                    val_loader = DataLoader(
                        val_dataset, 
                        batch_size=batch_size, 
                        shuffle=False,
                        num_workers=num_workers,
                        pin_memory=torch.cuda.is_available(),
                        persistent_workers=num_workers > 0
                    )
                    
                    # 创建模型
                    model = Seq2PointNet(seq_len).to(device)
                    criterion = nn.MSELoss()
                    optimizer = optim.Adam(model.parameters(), lr=lr)
                    
                    # 训练（使用较少的epoch进行快速搜索，启用多GPU和混合精度）
                    history, val_loss = train_model_advanced(
                        model, train_loader, val_loader, criterion, optimizer,
                        device, epochs=20, patience=5, 
                        save_path=f'../result/temp_model_{current_combination}.pth',
                        use_amp=True, use_multi_gpu=use_multi_gpu,
                        sequence_length=seq_len, dataset_name=dataset_name,
                        appliance_type=appliance_type, building=building
                    )
                    
                    # 预测
                    predictions = predict(model, test_mains, dataset, device)
                    offset = seq_len // 2
                    true_values = test_app[offset:offset + len(predictions)]
                    predictions = predictions[:len(true_values)]
                    
                    # 计算MAE
                    mae = mean_absolute_error(true_values, predictions)
                    
                    print(f"  结果: MAE = {mae:.2f} W, 验证Loss = {val_loss:.4f}")
                    
                    # 记录结果
                    results.append({
                        'batch_size': batch_size,
                        'learning_rate': lr,
                        'sequence_length': seq_len,
                        'mae': mae,
                        'val_loss': val_loss
                    })
                    
                    # 更新最佳模型
                    if mae < best_mae:
                        best_mae = mae
                        best_params = {
                            'batch_size': batch_size,
                            'learning_rate': lr,
                            'sequence_length': seq_len
                        }
                        best_model_state = model.state_dict()
                        print(f"  ✓ 发现更好的参数组合！MAE: {mae:.2f} W")
                    
                except Exception as e:
                    print(f"  ❌ 参数组合失败: {str(e)}")
                    continue
    
    print("\n" + "=" * 80)
    print("🏆 超参数搜索完成！")
    print("=" * 80)
    print(f"最佳参数:")
    print(f"  • Batch Size: {best_params['batch_size']}")
    print(f"  • Learning Rate: {best_params['learning_rate']}")
    print(f"  • Sequence Length: {best_params['sequence_length']}")
    print(f"  • 最佳MAE: {best_mae:.2f} W")
    print("=" * 80)
    
    # 保存结果
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('mae')
    csv_path = os.path.join(output_dir, 'hyperparameter_search_results.csv')
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n✓ 超参数搜索结果已保存: {csv_path}")
    
    # 可视化超参数搜索结果
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 保存详细结果到CSV
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('mae')
    # 清理电器名称，移除特殊字符
    safe_appliance = appliance_type.replace(' ', '_').replace('/', '_').replace('\\', '_')
    file_prefix = f'{dataset_name}_Building{building}_{safe_appliance}_'
    csv_path = os.path.join(output_dir, file_prefix + 'hyperparameter_search_results.csv')
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n✓ 超参数搜索结果已保存: {csv_path}")
    
    # Batch Size vs MAE
    for seq_len in param_grid['sequence_length']:
        data = results_df[results_df['sequence_length'] == seq_len]
        axes[0].plot(data['batch_size'], data['mae'], 'o-', label=f'Seq Len={seq_len}', linewidth=2, markersize=8)
    axes[0].set_xlabel('Batch Size', fontsize=12)
    axes[0].set_ylabel('MAE (W)', fontsize=12)
    axes[0].set_title('Batch Size vs MAE', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Learning Rate vs MAE
    for seq_len in param_grid['sequence_length']:
        data = results_df[results_df['sequence_length'] == seq_len]
        axes[1].plot(data['learning_rate'], data['mae'], 'o-', label=f'Seq Len={seq_len}', linewidth=2, markersize=8)
    axes[1].set_xlabel('Learning Rate', fontsize=12)
    axes[1].set_ylabel('MAE (W)', fontsize=12)
    axes[1].set_title('Learning Rate vs MAE', fontsize=14, fontweight='bold')
    axes[1].set_xscale('log')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # 所有结果对比
    x = range(len(results_df))
    axes[2].bar(x, results_df['mae'], alpha=0.7)
    axes[2].axhline(y=best_mae, color='r', linestyle='--', linewidth=2, label=f'最佳MAE: {best_mae:.2f}')
    axes[2].set_xlabel('参数组合编号', fontsize=12)
    axes[2].set_ylabel('MAE (W)', fontsize=12)
    axes[2].set_title('所有参数组合对比', fontsize=14, fontweight='bold')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, file_prefix + 'hyperparameter_search.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ 超参数搜索可视化已保存: {output_path}")
    
    return best_params, best_model_state, best_mae


# 10. 主程序
def main():
    print("\n📂 加载数据...")
    print("-" * 80)
    
    # 数据路径
    data_path = 'e:/pythonProject5/freq/redd.h5'
    
    # 加载数据集
    train_set = DataSet(data_path)
    test_set = DataSet(data_path)
    
    # 设置时间窗口
    train_set.set_window(end="30-4-2011")
    test_set.set_window(start="1-5-2011")
    
    # 定义数据集名称和建筑编号
    dataset_name = 'REDD'
    building = 1
    train_elec = train_set.buildings[building].elec
    test_elec = test_set.buildings[building].elec
    
    # 选择一个电器
    sample_period = 60
    
    # 直接选择第一个子电表（避免select_top_k的兼容性问题）
    submeters = train_elec.submeters().meters
    if len(submeters) == 0:
        raise ValueError("没有找到子电表")
    
    meter = submeters[0]  # 使用第一个子电表
    appliance_type = meter.label()
    
    print(f"目标电器: {appliance_type}")
    print(f"采样周期: {sample_period}秒")
    
    # 加载训练数据
    print("\n加载训练数据...")
    train_mains_list = []
    train_app_list = []
    
    for mains_chunk in train_elec.mains().load(sample_period=sample_period):
        mains_clean = mains_chunk.dropna()
        if len(mains_clean) > 0:
            train_mains_list.append(mains_clean.values.flatten())
    
    # 使用已经选好的meter
    for app_chunk in meter.load(sample_period=sample_period):
        app_clean = app_chunk.dropna()
        if len(app_clean) > 0:
            train_app_list.append(app_clean.values.flatten())
    
    # 合并数据
    train_mains = np.concatenate(train_mains_list)
    train_app = np.concatenate(train_app_list)
    
    # 确保长度一致
    min_len = min(len(train_mains), len(train_app))
    train_mains = train_mains[:min_len]
    train_app = train_app[:min_len]
    
    print(f"训练数据大小: {len(train_mains)} 个样本")
    
    # 加载测试数据
    print("加载测试数据...")
    test_mains_list = []
    test_app_list = []
    
    for i, mains_chunk in enumerate(test_elec.mains().load(sample_period=sample_period)):
        if i >= 1:  # 只取第一个chunk加快测试
            break
        test_mains_list.append(mains_chunk.dropna().values.flatten())
    
    for i, app_chunk in enumerate(meter.load(sample_period=sample_period)):
        if i >= 1:
            break
        test_app_list.append(app_chunk.dropna().values.flatten())
    
    test_mains = np.concatenate(test_mains_list)
    test_app = np.concatenate(test_app_list)
    
    min_len_test = min(len(test_mains), len(test_app))
    test_mains = test_mains[:min_len_test]
    test_app = test_app[:min_len_test]
    
    print(f"测试数据大小: {len(test_mains)} 个样本")
    print("-" * 80)
    
    # 创建数据集和数据加载器
    sequence_length = 99
    
    # 根据GPU数量和显存动态调整batch size
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        # 多GPU时增加batch size
        batch_size = 1024 * gpu_count if gpu_count > 1 else 1024
    else:
        batch_size = 128
    
    # 设置DataLoader workers数量（Windows上建议设为0或较小值）
    num_workers = 4 if os.name != 'nt' else 0  # Windows上使用0
    
    print(f"\n⚙️  模型配置:")
    print("-" * 80)
    print(f"序列长度: {sequence_length}")
    print(f"批处理大小: {batch_size}")
    print(f"DataLoader Workers: {num_workers}")
    print(f"训练轮数: 5")
    print("-" * 80)
    
    dataset = PowerDataset(train_mains, train_app, sequence_length)
    train_loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),  # 加速数据传输到GPU
        persistent_workers=num_workers > 0  # 保持workers活跃
    )
    
    # 创建模型
    model = Seq2PointNet(sequence_length).to(device)
    print(f"\n✓ 模型已创建并移至 {device}")
    
    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"✓ 模型参数量: {total_params:,}")
    
    # 定义损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 训练模型（启用多GPU和混合精度）
    train_start = time.time()
    train_model(model, train_loader, criterion, optimizer, device, epochs=5, 
                use_amp=True, use_multi_gpu=use_multi_gpu,
                dataset_name=dataset_name if 'dataset_name' in locals() else 'Unknown',
                appliance_type=appliance_type if 'appliance_type' in locals() else 'Unknown',
                building=building if 'building' in locals() else 'Unknown')
    train_time = time.time() - train_start
    
    # 预测
    print("🔮 开始预测...")
    print("-" * 80)
    pred_start = time.time()
    predictions = predict(model, test_mains, dataset, device)
    pred_time = time.time() - pred_start
    print(f"✓ 预测完成 - 耗时: {pred_time:.2f}秒")
    print("-" * 80)
    
    # 计算评估指标
    # 对齐预测和真实值（考虑序列长度）
    offset = sequence_length // 2
    true_values = test_app[offset:offset + len(predictions)]
    predictions = predictions[:len(true_values)]
    
    mae = mean_absolute_error(true_values, predictions)
    rmse = np.sqrt(mean_squared_error(true_values, predictions))
    
    # 计算F1分数等分类指标
    classification_metrics = compute_classification_metrics(predictions, true_values)
    
    print("\n📈 评估结果:")
    print("=" * 80)
    print(f"电器: {appliance_type}")
    print(f"测试样本数: {len(predictions)}")
    print("\n回归指标:")
    print(f"  • 平均绝对误差 (MAE): {mae:.2f} W")
    print(f"  • 均方根误差 (RMSE): {rmse:.2f} W")
    print("\n分类指标 (设备开/关识别):")
    print(f"  • F1 Score: {classification_metrics['f1_score']:.4f}")
    print(f"  • Precision (精确率): {classification_metrics['precision']:.4f}")
    print(f"  • Recall (召回率): {classification_metrics['recall']:.4f}")
    print(f"  • 判断阈值: {classification_metrics['threshold']:.2f} W")
    print("=" * 80)
    
    # 性能总结
    print("\n⚡ 性能总结:")
    print("=" * 80)
    print(f"设备: {device}")
    print(f"训练时间: {train_time:.2f} 秒")
    print(f"预测时间: {pred_time:.2f} 秒")
    print(f"批处理大小: {batch_size}")
    
    if torch.cuda.is_available():
        print(f"GPU峰值内存: {torch.cuda.max_memory_allocated(0) / 1024**2:.2f} MB")
    
    print("=" * 80)
    
    # 生成可视化图表
    metrics = {
        'mae': mae,
        'rmse': rmse,
        'f1_score': classification_metrics['f1_score'],
        'precision': classification_metrics['precision'],
        'recall': classification_metrics['recall'],
        'threshold': classification_metrics['threshold'],
        'confusion_matrix': classification_metrics['confusion_matrix']
    }
    
    save_visualizations(
        predictions=predictions,
        true_values=true_values,
        metrics=metrics,
        train_time=train_time,
        pred_time=pred_time,
        appliance_type=appliance_type,
        device=str(device),
        output_dir='../result'
    )
    
    # 显示部分预测结果
    print("\n📊 预测样例 (前10个):")
    print("=" * 80)
    print(f"{'真实值 (W)':<15} {'预测值 (W)':<15} {'误差 (W)':<15}")
    print("-" * 80)
    for i in range(min(10, len(predictions))):
        error = abs(true_values[i] - predictions[i])
        print(f"{true_values[i]:<15.2f} {predictions[i]:<15.2f} {error:<15.2f}")
    print("=" * 80)
    
    print("\n✅ 测试完成！")
    
    if torch.cuda.is_available():
        print("\n💡 提示: GPU加速已启用，训练速度比CPU快10-20倍！")
    else:
        print("\n⚠️  提示: 当前使用CPU，建议启用GPU以获得更快速度")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()

