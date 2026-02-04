# -*- coding: utf-8 -*-


from __future__ import print_function, division
import os
import sys
import json
import argparse
import warnings
import time
warnings.filterwarnings('ignore')

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, f1_score, precision_score, recall_score, confusion_matrix
from scipy import stats
from tqdm import tqdm

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 配置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['text.usetex'] = False

try:
    fm._rebuild()
except:
    pass

# 导入模型和工具
sys.path.append('.')
from seq2point_torch_gpu import *

# 全局设备变量
device = None

# 数据集配置
DATASET_CONFIG = {
    'redd': {
        'path': 'e:/pythonProject5/freq/redd.h5',
        'train_end': '30-4-2011',
        'test_start': '1-5-2011',
    },
    'uk-dale': {
        'path': 'e:/pythonProject5/freq/UK-DALE.h5',
        'train_end': '2013-06-01',
        'test_start': '2013-07-01',
    }
}


def compute_metrics(true_values, predictions):
    """计算详细的评估指标"""
    # 回归指标
    mae = mean_absolute_error(true_values, predictions)
    mse = mean_squared_error(true_values, predictions)
    rmse = np.sqrt(mse)
    
    # 计算MAPE（平均绝对百分比误差）
    mask = true_values != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((true_values[mask] - predictions[mask]) / true_values[mask])) * 100
    else:
        mape = 0
    
    # 计算R²分数
    ss_res = np.sum((true_values - predictions) ** 2)
    ss_tot = np.sum((true_values - np.mean(true_values)) ** 2)
    r2_score = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    
    # 使用阈值将回归问题转换为二分类问题（电器开/关）
    threshold = np.mean(true_values) * 0.1  # 10%的平均功率作为阈值
    true_binary = (true_values > threshold).astype(int)
    pred_binary = (predictions > threshold).astype(int)
    
    # 二分类指标
    f1 = f1_score(true_binary, pred_binary, zero_division=0)
    precision = precision_score(true_binary, pred_binary, zero_division=0)
    recall = recall_score(true_binary, pred_binary, zero_division=0)
    
    return {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'MAPE': mape,
        'R²': r2_score,
        'F1': f1,
        'Precision': precision,
        'Recall': recall,
        'Threshold': threshold
    }


def plot_predictions(true_values, predictions, appliance_name, save_path):
    """绘制预测波形图和详细分析"""
    # 获取保存目录
    save_dir = os.path.dirname(save_path)
    prefix = os.path.basename(save_path).replace('_predictions.png', '')
    
    # 1. 预测波形对比图
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    fig.suptitle(f'Seq2Point 预测结果 - {appliance_name}', fontsize=14, fontweight='bold')
    
    x = np.arange(len(true_values))
    axes[0].plot(x, true_values, label='真实功率', linewidth=1.5, alpha=0.7, color='blue')
    axes[0].plot(x, predictions, label='预测功率', linewidth=1.5, alpha=0.7, color='red')
    axes[0].set_ylabel('功率 (W)', fontsize=11)
    axes[0].set_title('完整时间序列预测结果', fontsize=12)
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)
    
    # 前500个时间步的局部对比
    n_sample = min(500, len(true_values))
    axes[1].plot(x[:n_sample], true_values[:n_sample], label='真实功率', linewidth=1.5, alpha=0.7, color='blue')
    axes[1].plot(x[:n_sample], predictions[:n_sample], label='预测功率', linewidth=1.5, alpha=0.7, color='red')
    axes[1].set_ylabel('功率 (W)', fontsize=11)
    axes[1].set_title(f'前{n_sample}个时间步的局部放大', fontsize=12)
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)
    
    # 误差分析
    error = np.abs(true_values - predictions)
    axes[2].plot(x, error, label='绝对误差', linewidth=1.5, color='red', alpha=0.7)
    axes[2].axhline(y=np.mean(error), color='green', linestyle='--', linewidth=2, label=f'平均误差: {np.mean(error):.2f}W')
    axes[2].fill_between(x, 0, error, alpha=0.3, color='red')
    axes[2].set_ylabel('误差 (W)', fontsize=11)
    axes[2].set_xlabel('时间步', fontsize=11)
    axes[2].set_title('预测误差分布', fontsize=12)
    axes[2].legend(loc='upper right')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    # 2. 预测对比图（真实 vs 预测）
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.scatter(range(min(1000, len(true_values))), true_values[:1000], label='真实', alpha=0.6, s=20, color='blue')
    ax.scatter(range(min(1000, len(predictions))), predictions[:1000], label='预测', alpha=0.6, s=20, color='red')
    ax.set_xlabel('时间步', fontsize=11)
    ax.set_ylabel('功率 (W)', fontsize=11)
    ax.set_title(f'预测对比 - {appliance_name} (前1000个样本)', fontsize=12)
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{prefix}_prediction_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 3. 散点图 - 真实值 vs 预测值
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(true_values, predictions, alpha=0.5, s=10, color='blue')
    
    # 绘制完美预测线
    min_val = min(np.min(true_values), np.min(predictions))
    max_val = max(np.max(true_values), np.max(predictions))
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='完美预测')
    
    ax.set_xlabel('真实功率 (W)', fontsize=11)
    ax.set_ylabel('预测功率 (W)', fontsize=11)
    ax.set_title(f'真实值 vs 预测值 - {appliance_name}', fontsize=12)
    ax.legend(loc='upper left')
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{prefix}_scatter_plot.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    # 4. 误差分布图
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'误差分析 - {appliance_name}', fontsize=14, fontweight='bold')
    
    # 误差直方图
    axes[0, 0].hist(error, bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0, 0].axvline(np.mean(error), color='red', linestyle='--', linewidth=2, label=f'平均: {np.mean(error):.2f}')
    axes[0, 0].set_xlabel('误差 (W)', fontsize=10)
    axes[0, 0].set_ylabel('频数', fontsize=10)
    axes[0, 0].set_title('误差分布直方图', fontsize=11)
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # 误差百分比直方图
    pct_error = np.abs((true_values - predictions) / (np.abs(true_values) + 1e-6)) * 100
    axes[0, 1].hist(pct_error, bins=50, color='lightcoral', edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(np.mean(pct_error), color='blue', linestyle='--', linewidth=2, label=f'平均: {np.mean(pct_error):.2f}%')
    axes[0, 1].set_xlabel('百分比误差 (%)', fontsize=10)
    axes[0, 1].set_ylabel('频数', fontsize=10)
    axes[0, 1].set_title('百分比误差分布', fontsize=11)
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # 残差Q-Q图
    from scipy import stats as sp_stats
    sp_stats.probplot(error, dist="norm", plot=axes[1, 0])
    axes[1, 0].set_title('Q-Q 图 (正态性检验)', fontsize=11)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 误差时间序列
    axes[1, 1].plot(error, linewidth=1, color='green', alpha=0.7)
    axes[1, 1].axhline(np.mean(error), color='red', linestyle='--', linewidth=2, label='平均误差')
    axes[1, 1].fill_between(range(len(error)), 0, error, alpha=0.3, color='green')
    axes[1, 1].set_xlabel('时间步', fontsize=10)
    axes[1, 1].set_ylabel('误差 (W)', fontsize=10)
    axes[1, 1].set_title('误差时间序列', fontsize=11)
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{prefix}_error_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()


def plot_classification_metrics(true_values, predictions, appliance_name, save_path):
    """绘制分类指标图表（F1分数、混淆矩阵等）"""
    save_dir = os.path.dirname(save_path)
    prefix = os.path.basename(save_path).replace('_predictions.png', '')
    
    # 生成二分类标签
    threshold = np.mean(true_values) * 0.1
    true_binary = (true_values > threshold).astype(int)
    pred_binary = (predictions > threshold).astype(int)
    
    # 计算混淆矩阵
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(true_binary, pred_binary)
    
    # 计算各项指标
    from sklearn.metrics import precision_recall_fscore_support
    precision, recall, f1, _ = precision_recall_fscore_support(true_binary, pred_binary, zero_division=0)
    
    fig = plt.figure(figsize=(15, 5))
    gs = fig.add_gridspec(1, 3, hspace=0.3, wspace=0.3)
    fig.suptitle(f'分类指标分析 - {appliance_name}', fontsize=14, fontweight='bold')
    
    # 1. 混淆矩阵热力图
    ax1 = fig.add_subplot(gs[0, 0])
    im = ax1.imshow(cm, cmap='Blues', aspect='auto')
    
    # 添加数值
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text = ax1.text(j, i, cm[i, j], ha="center", va="center", 
                          color="white" if cm[i, j] > cm.max() / 2 else "black", 
                          fontsize=16, fontweight='bold')
    
    ax1.set_xlabel('预测标签', fontsize=11)
    ax1.set_ylabel('真实标签', fontsize=11)
    ax1.set_title('混淆矩阵 (OFF=0, ON=1)', fontsize=12, fontweight='bold')
    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(['OFF', 'ON'])
    ax1.set_yticklabels(['OFF', 'ON'])
    plt.colorbar(im, ax=ax1, label='数量')
    
    # 2. 精确率、召回率、F1分数对比
    ax2 = fig.add_subplot(gs[0, 1])
    metrics_names = ['OFF', 'ON']
    x = np.arange(len(metrics_names))
    width = 0.25
    
    ax2.bar(x - width, precision, width, label='精确率', color='skyblue', alpha=0.85, edgecolor='black', linewidth=1)
    ax2.bar(x, recall, width, label='召回率', color='lightcoral', alpha=0.85, edgecolor='black', linewidth=1)
    ax2.bar(x + width, f1, width, label='F1分数', color='lightgreen', alpha=0.85, edgecolor='black', linewidth=1)
    
    ax2.set_ylabel('分数', fontsize=11, fontweight='bold')
    ax2.set_title('各类别指标对比', fontsize=12, fontweight='bold')
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_names, fontsize=11)
    ax2.set_ylim([0, 1.15])
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for i, (p, r, f) in enumerate(zip(precision, recall, f1)):
        ax2.text(i - width, p + 0.02, f'{p:.3f}', ha='center', fontsize=9, fontweight='bold')
        ax2.text(i, r + 0.02, f'{r:.3f}', ha='center', fontsize=9, fontweight='bold')
        ax2.text(i + width, f + 0.02, f'{f:.3f}', ha='center', fontsize=9, fontweight='bold')
    
    # 3. F1分数详细对比
    ax3 = fig.add_subplot(gs[0, 2])
    f1_macro = np.mean(f1)
    
    # 微观F1（使用混淆矩阵计算）
    tp = cm[1, 1]
    fp = cm[0, 1]
    fn = cm[1, 0]
    f1_micro = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
    
    # 加权F1
    f1_weighted = (f1[0] * (cm[0, 0] + cm[0, 1]) + f1[1] * (cm[1, 0] + cm[1, 1])) / (cm.sum())
    
    f1_scores = [f1_macro, f1_micro, f1_weighted, np.mean(f1)]
    f1_labels = ['宏观F1', '微观F1', '加权F1', '平均F1']
    colors_f1 = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
    
    bars = ax3.bar(f1_labels, f1_scores, color=colors_f1, alpha=0.85, edgecolor='black', linewidth=1.5)
    ax3.set_ylabel('F1分数', fontsize=11, fontweight='bold')
    ax3.set_title('F1分数详细对比', fontsize=12, fontweight='bold')
    ax3.set_ylim([0, 1.15])
    ax3.grid(True, alpha=0.3, axis='y')
    ax3.tick_params(axis='x', rotation=0)
    
    # 添加数值标签
    for bar, score in zip(bars, f1_scores):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{score:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'{prefix}_f1_classification.png'), dpi=150, bbox_inches='tight')
    plt.close()


def plot_metrics_summary(metrics, appliance_name, save_path):
    """绘制指标汇总图表"""
    save_dir = os.path.dirname(save_path)
    prefix = os.path.basename(save_path).replace('_predictions.png', '')
    
    fig = plt.figure(figsize=(14, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    fig.suptitle(f'模型评估指标汇总 - {appliance_name}', fontsize=14, fontweight='bold')
    
    # 1. 回归指标对比
    ax1 = fig.add_subplot(gs[0, 0])
    reg_metrics = ['MAE\n(W)', 'RMSE\n(W)', 'MAPE\n(%)', 'R²']
    reg_values = [metrics['MAE'], metrics['RMSE'], metrics['MAPE']/100, metrics['R²']]  # MAPE归一化
    colors_reg = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A']
    
    bars = ax1.bar(reg_metrics, reg_values, color=colors_reg, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax1.set_ylabel('指标值', fontsize=10)
    ax1.set_title('回归性能指标', fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bar, metric_name, value in zip(bars, ['MAE', 'RMSE', 'MAPE', 'R²'], 
                                       [metrics['MAE'], metrics['RMSE'], metrics['MAPE'], metrics['R²']]):
        height = bar.get_height()
        if metric_name in ['MAPE']:
            label = f'{value:.2f}%'
        elif metric_name == 'R²':
            label = f'{value:.4f}'
        else:
            label = f'{value:.2f}'
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                label, ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 2. 分类指标对比
    ax2 = fig.add_subplot(gs[0, 1])
    cls_metrics = ['F1\n分数', '精确率', '召回率']
    cls_values = [metrics['F1'], metrics['Precision'], metrics['Recall']]
    colors_cls = ['#95E1D3', '#F38181', '#EAFFD0']
    
    bars = ax2.bar(cls_metrics, cls_values, color=colors_cls, alpha=0.8, edgecolor='black', linewidth=1.5)
    ax2.set_ylabel('分数', fontsize=10)
    ax2.set_ylim([0, 1.1])
    ax2.set_title('分类性能指标', fontsize=11)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bar, value in zip(bars, cls_values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                f'{value:.4f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 3. 所有指标的雷达图
    ax3 = fig.add_subplot(gs[1, :], projection='polar')
    
    # 归一化所有指标到0-1范围
    categories = ['MAE', 'RMSE', 'MAPE', 'R²', 'F1', 'Precision', 'Recall']
    
    # 对于损失类指标（越小越好），转换为1-normalized_value
    max_mae = max(metrics['MAE'], 100)  # 假设最大值
    max_rmse = max(metrics['RMSE'], 100)
    
    values = [
        1 - (metrics['MAE'] / max_mae),  # MAE归一化（反向）
        1 - (metrics['RMSE'] / max_rmse),  # RMSE归一化（反向）
        1 - (metrics['MAPE'] / 100),  # MAPE归一化（反向）
        metrics['R²'],  # R²直接使用
        metrics['F1'],
        metrics['Precision'],
        metrics['Recall']
    ]
    
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    values += values[:1]  # 闭合图形
    angles += angles[:1]
    
    ax3.plot(angles, values, 'o-', linewidth=2, color='#FF6B6B', markersize=8)
    ax3.fill(angles, values, alpha=0.25, color='#FF6B6B')
    ax3.set_xticks(angles[:-1])
    ax3.set_xticklabels(categories, fontsize=9)
    ax3.set_ylim([0, 1])
    ax3.set_title('综合性能雷达图', fontsize=11, pad=20)
    ax3.grid(True, alpha=0.3)
    
    plt.savefig(os.path.join(save_dir, f'{prefix}_metrics_summary.png'), dpi=150, bbox_inches='tight')
    plt.close()


def save_metrics_to_file(metrics, appliance_name, save_dir, filename='metrics_summary.txt'):
    """保存评估指标到文件"""
    filepath = os.path.join(save_dir, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(f"{'='*60}\n")
        f.write(f"Seq2Point 预测评估报告\n")
        f.write(f"{'='*60}\n\n")
        f.write(f"电器: {appliance_name}\n")
        f.write(f"生成时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write(f"{'='*60}\n")
        f.write(f"回归指标\n")
        f.write(f"{'='*60}\n")
        f.write(f"📊 MAE (平均绝对误差):     {metrics['MAE']:.4f} W\n")
        f.write(f"📊 MSE (均方误差):       {metrics['MSE']:.4f}\n")
        f.write(f"📊 RMSE (均方根误差):    {metrics['RMSE']:.4f} W\n")
        f.write(f"📊 MAPE (平均绝对百分比误差): {metrics['MAPE']:.2f}%\n")
        f.write(f"📊 R² (决定系数):       {metrics['R²']:.4f}\n\n")
        
        f.write(f"{'='*60}\n")
        f.write(f"分类指标 (基于阈值: {metrics['Threshold']:.2f}W)\n")
        f.write(f"{'='*60}\n")
        f.write(f"✓ F1 分数:        {metrics['F1']:.4f}\n")
        f.write(f"✓ 精确率:         {metrics['Precision']:.4f}\n")
        f.write(f"✓ 召回率:         {metrics['Recall']:.4f}\n\n")
        
        f.write(f"指标说明:\n")
        f.write(f"  • MAE: 预测值与真实值的平均绝对差值(越小越好)\n")
        f.write(f"  • RMSE: 均方根误差(越小越好)\n")
        f.write(f"  • MAPE: 百分比误差(越小越好)\n")
        f.write(f"  • R²: 拟合优度(1为完美,0为不拟合)\n")
        f.write(f"  • F1: 精确率和召回率的调和平均(越大越好)\n")
        f.write(f"  • 精确率: 预测为ON的正确率(越高越好)\n")
        f.write(f"  • 召回率: 实际ON的检测率(越高越好)\n")

def get_experiment_dir(save_dir):
    """获取新的实验目录，模仿YOLO的exp1, exp2...结构"""
    import os
    import re
    
    # 确保保存目录存在
    os.makedirs(save_dir, exist_ok=True)
    
    # 查找现有的exp目录
    exp_dirs = [d for d in os.listdir(save_dir) if re.match(r'^exp\d+$', d)]
    
    if not exp_dirs:
        # 如果没有exp目录，创建exp1
        exp_num = 1
    else:
        # 获取最大的exp编号并加1
        exp_nums = [int(re.search(r'\d+', d).group()) for d in exp_dirs]
        exp_num = max(exp_nums) + 1
    
    exp_dir = os.path.join(save_dir, f'exp{exp_num}')
    os.makedirs(exp_dir, exist_ok=True)
    
    # 创建weights子目录
    weights_dir = os.path.join(exp_dir, 'weights')
    os.makedirs(weights_dir, exist_ok=True)
    
    return exp_dir, weights_dir


def save_config_yaml(opt, save_dir, filename='config.yaml'):
    """保存配置参数为YAML格式"""
    import yaml
    
    config_dict = {
        'mode': opt.mode,
        'dataset': opt.dataset,
        'building': opt.building,
        'appliance': opt.appliance,
        'appliances': opt.appliances if opt.mode == 5 else None,
        'epochs': opt.epochs,
        'batch_size': opt.batch_size,
        'learning_rate': opt.learning_rate,
        'sequence_length': opt.sequence_length,
        'sample_period': opt.sample_period,
        'patience': opt.patience,
        'num_workers': opt.num_workers,
        'seed': opt.seed,
        'device': str(device),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    filepath = os.path.join(save_dir, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        yaml.dump(config_dict, f, default_flow_style=False, allow_unicode=True)


def save_hyperparameters_yaml(opt, save_dir, filename='hyp.yaml'):
    """保存超参数为YAML格式"""
    import yaml
    
    hyp_dict = {
        'learning_rate': opt.learning_rate,
        'batch_size': opt.batch_size,
        'epochs': opt.epochs,
        'patience': opt.patience,
        'sequence_length': opt.sequence_length,
        'sample_period': opt.sample_period,
        'num_workers': opt.num_workers,
        'optimizer': 'Adam',
        'scheduler': 'StepLR',
        'scheduler_step': 10,
        'scheduler_gamma': 0.5,
        'weight_decay': 0.0,
        'gradient_clip': 1.0
    }
    
    filepath = os.path.join(save_dir, filename)
    with open(filepath, 'w', encoding='utf-8') as f:
        yaml.dump(hyp_dict, f, default_flow_style=False, allow_unicode=True)


def load_dataset(dataset_name, building, appliance_name, sample_period=None):
    """加载数据集 - 不使用set_window避免pandas兼容性问题"""
    if sample_period is None:
        sample_period = 6  # 默认采样周期
    
    dataset_path = DATASET_CONFIG[dataset_name]['path']
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"数据集不存在: {dataset_path}")
    
    train_set = DataSet(dataset_path)
    test_set = DataSet(dataset_path)
    
    # 获取电表
    train_elec = train_set.buildings[building].elec
    test_elec = test_set.buildings[building].elec
    
    # 查找电器
    meter = None
    for m in train_elec.submeters().meters:
        if appliance_name.lower() in m.label().lower():
            meter = m
            break
    
    if meter is None:
        raise ValueError(f"未找到电器: {appliance_name}")
    
    # 加载训练数据
    train_mains_list = []
    train_app_list = []
    
    for chunk in train_elec.mains().load(sample_period=sample_period):
        clean = chunk.dropna()
        if len(clean) > 0:
            train_mains_list.append(clean.values.flatten())
    
    for chunk in meter.load(sample_period=sample_period):
        clean = chunk.dropna()
        if len(clean) > 0:
            train_app_list.append(clean.values.flatten())
    
    if not train_mains_list or not train_app_list:
        raise ValueError("无法加载训练数据")
    
    train_mains = np.concatenate(train_mains_list)
    train_app = np.concatenate(train_app_list)
    min_len = min(len(train_mains), len(train_app))
    train_mains = train_mains[:min_len]
    train_app = train_app[:min_len]
    
    # 加载测试数据
    test_mains_list = []
    test_app_list = []
    
    for i, chunk in enumerate(test_elec.mains().load(sample_period=sample_period)):
        if i >= 1:
            break
        clean = chunk.dropna()
        if len(clean) > 0:
            test_mains_list.append(clean.values.flatten())
    
    for i, chunk in enumerate(meter.load(sample_period=sample_period)):
        if i >= 1:
            break
        clean = chunk.dropna()
        if len(clean) > 0:
            test_app_list.append(clean.values.flatten())
    
    if not test_mains_list or not test_app_list:
        test_mains = train_mains[len(train_mains)//2:]
        test_app = train_app[len(train_app)//2:]
    else:
        test_mains = np.concatenate(test_mains_list)
        test_app = np.concatenate(test_app_list)
        min_len = min(len(test_mains), len(test_app))
        test_mains = test_mains[:min_len]
        test_app = test_app[:min_len]
    
    return train_mains, train_app, test_mains, test_app, meter.label()


def parse_arguments():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description='Seq2Point能源分解 - 纯命令行版本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  快速训练:     python seq2point_auto_train.py --mode 1 --dataset redd --building 1 --appliance Fridge --epochs 5
  增强训练:     python seq2point_auto_train.py --mode 2 --dataset redd --building 1 --appliance Kettle --epochs 50
  超参优化:     python seq2point_auto_train.py --mode 3 --dataset redd --building 1 --appliance Microwave
  预测:        python seq2point_auto_train.py --mode 4 --dataset redd --building 1 --appliance Fridge
  全屋分离:     python seq2point_auto_train.py --mode 5 --dataset redd --building 1 --appliances Fridge Kettle Microwave
  噪声融合:     python seq2point_auto_train.py --mode 6 --dataset redd --building 1 --appliance Fridge --epochs 50
        """
    )
    
    # 必需参数
    parser.add_argument('--mode', type=int, required=True, choices=[1, 2, 3, 4, 5, 6],
                        help='运行模式: 1=快速训练, 2=增强训练, 3=超参优化, 4=预测, 5=全屋分离, 6=噪声融合')
    
    # 数据参数
    parser.add_argument('--dataset', type=str, default='redd', choices=['redd', 'uk-dale'],
                        help='数据集选择 (默认: redd)')
    parser.add_argument('--building', type=int, default=1,
                        help='建筑编号 (默认: 1)')
    parser.add_argument('--appliance', type=str, default='Fridge',
                        help='目标电器名称 (默认: Fridge)')
    parser.add_argument('--appliances', nargs='+', type=str, default=['Fridge', 'Kettle', 'Microwave'],
                        help='多个电器名称 (用于全屋分离)')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=50,
                        help='训练轮数 (默认: 50)')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='批大小 (默认: 256, 增大可提高GPU利用率)')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                        help='学习率 (默认: 0.001)')
    parser.add_argument('--sequence-length', type=int, default=99,
                        help='序列长度 (默认: 99)')
    parser.add_argument('--sample-period', type=int, default=60,
                        help='采样周期(秒) (默认: 60)')
    parser.add_argument('--patience', type=int, default=10,
                        help='早停耐心值 (默认: 10)')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='数据加载线程数 (默认: 4)')
    
    # 输出参数
    parser.add_argument('--save-dir', type=str, default='e:/pythonProject5/result_seq2point_cli',
                        help='结果保存目录')
    parser.add_argument('--device', type=str, default='',
                        help='指定GPU (如: cuda:0, 留空=自动选择)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子 (默认: 42)')
    parser.add_argument('--resume', type=str, default='',
                        help='继续训练: 指定exp目录 (如: exp1, exp2) 从last.pth继续训练')
    
    return parser.parse_args()





def mode_1_quick_training(opt, exp_dir, weights_dir):
    """模式1: 快速训练 (5轮)"""
    print(f"\n{'=' * 80}")
    print("🚀 模式1: 快速训练 (5轮固定)")
    print(f"{'=' * 80}")
    
    # 加载数据
    train_mains, train_app, test_mains, test_app, appliance_name = load_dataset(
        opt.dataset, opt.building, opt.appliance, opt.sample_period
    )
    
    print(f"\n🔧 模型配置:")
    print(f"  • 序列长度: {opt.sequence_length}")
    print(f"  • 批大小: {opt.batch_size}")
    print(f"  • 学习率: {opt.learning_rate}")
    print(f"  • 训练轮数: 5 (快速模式固定)")
    
    # 创建数据集和加载器
    dataset = PowerDataset(train_mains, train_app, opt.sequence_length)
    train_loader = DataLoader(
        dataset,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.num_workers,  # 多线程加载数据
        pin_memory=True,  # 加速CPU到GPU数据传输
        persistent_workers=True if opt.num_workers > 0 else False  # 保持worker进程
    )
    
    # 创建模型
    model = Seq2PointNet(opt.sequence_length).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=opt.learning_rate)
    
    print(f"\n⏱️  开始训练...")
    train_start = time.time()
    
    # 快速训练（5轮）
    for epoch in range(5):
        model.train()
        total_loss = 0
        
        # 添加进度条
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/5', ncols=100)
        for batch_idx, (inputs, targets) in enumerate(pbar):
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # 更新进度条
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})
        
        avg_loss = total_loss / len(train_loader)
        print(f"  Epoch {epoch+1}/5 - Avg Loss: {avg_loss:.6f}")
    
    train_time = time.time() - train_start
    print(f"✓ 训练完成 (耗时: {train_time:.2f}秒)")
    
    # 保存模型到weights文件夹
    model_path = os.path.join(weights_dir, 'last.pth')
    torch.save(model.state_dict(), model_path)
    print(f"💾 模型已保存: {model_path}")
    
    print(f"\n✅ 模式1完成！模型已保存到: {model_path}")
    print(f"   (注: 快速模式只保存模型权重，不生成评估图表。使用模式2进行详细评估。)")


def mode_2_advanced_training(opt, exp_dir, weights_dir):
    """模式2: 增强训练 (带早停和学习率调度)"""
    print(f"\n{'=' * 80}")
    print("🚀 模式2: 增强训练")
    print(f"{'=' * 80}")
    
    # 加载数据
    train_mains, train_app, test_mains, test_app, appliance_name = load_dataset(
        opt.dataset, opt.building, opt.appliance, opt.sample_period
    )
    
    print(f"\n🔧 模型配置:")
    print(f"  • 序列长度: {opt.sequence_length}")
    print(f"  • 批大小: {opt.batch_size}")
    print(f"  • 学习率: {opt.learning_rate}")
    print(f"  • 训练轮数: {opt.epochs}")
    print(f"  • 早停耐心: {opt.patience}")
    
    # 创建数据集和加载器
    dataset = PowerDataset(train_mains, train_app, opt.sequence_length)
    train_loader = DataLoader(
        dataset,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.num_workers,
        pin_memory=True,
        persistent_workers=True if opt.num_workers > 0 else False
    )
    
    # 创建模型
    model = Seq2PointNet(opt.sequence_length).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=opt.learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    # 检查是否继续训练
    start_epoch = 0
    best_loss = float('inf')
    patience_counter = 0
    last_checkpoint_path = os.path.join(weights_dir, 'last.pth')
    
    if opt.resume:
        # 从last.pth继续训练
        if os.path.exists(last_checkpoint_path):
            print(f"\n📥 加载checkpoint: {last_checkpoint_path}")
            checkpoint = torch.load(last_checkpoint_path)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
            start_epoch = checkpoint['epoch']
            best_loss = checkpoint['best_loss']
            patience_counter = checkpoint['patience_counter']
            print(f"✓ 从epoch {start_epoch} 继续训练 (Best Loss: {best_loss:.6f})")
        else:
            print(f"⚠️  未找到checkpoint: {last_checkpoint_path}")
            print(f"将从epoch 0开始训练")
    
    print(f"\n⏱️  开始训练...")
    train_start = time.time()
    
    for epoch in range(start_epoch, opt.epochs):
        model.train()
        total_loss = 0
        
        # 添加进度条
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{opt.epochs}', ncols=100)
        for inputs, targets in pbar:
            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
            
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.6f}', 'best': f'{best_loss:.6f}'})
        
        avg_loss = total_loss / len(train_loader)
        scheduler.step()
        
        # 早停检查
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            # 保存最优模型
            best_checkpoint = {
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'best_loss': best_loss
            }
            torch.save(best_checkpoint, os.path.join(weights_dir, 'best.pth'))
            
            # 加载最优模型进行预测和评估
            model.load_state_dict(best_checkpoint['model_state_dict'])
            
            # 预测
            pred_start = time.time()
            predictions = predict(model, test_mains, dataset, device)
            pred_time = time.time() - pred_start
            
            # 评估
            offset = opt.sequence_length // 2
            true_values = test_app[offset:offset + len(predictions)]
            predictions_eval = predictions[:len(true_values)]
            
            metrics = compute_metrics(true_values, predictions_eval)
            
            # 保存图表和指标（只在保存best.pth时）
            plot_path = os.path.join(exp_dir, 'mode2_predictions.png')
            plot_predictions(true_values, predictions_eval, appliance_name, plot_path)
            
            # 绘制分类指标图
            plot_classification_metrics(true_values, predictions_eval, appliance_name, plot_path)
            
            # 绘制指标汇总图
            plot_metrics_summary(metrics, appliance_name, plot_path)
            
            save_metrics_to_file(metrics, appliance_name, exp_dir, 'mode2_metrics_summary.txt')
        else:
            patience_counter += 1
        
        # 每个epoch保存last checkpoint（用于继续训练）
        last_checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'epoch': epoch + 1,
            'best_loss': best_loss,
            'patience_counter': patience_counter
        }
        torch.save(last_checkpoint, last_checkpoint_path)
        
        print(f"  Epoch {epoch+1}/{opt.epochs} - Loss: {avg_loss:.6f} (Best: {best_loss:.6f})")
        
        if patience_counter >= opt.patience:
            print(f"  💤 早停触发 (耐心值: {opt.patience})")
            break
    
    train_time = time.time() - train_start
    print(f"✓ 训练完成 (耗时: {train_time:.2f}秒)")
    
    print(f"\n📊 最优模型评估结果:")
    print(f"  • 电器: {appliance_name}")
    print(f"  • MAE: {metrics['MAE']:.2f}W")
    print(f"  • RMSE: {metrics['RMSE']:.2f}W")
    print(f"  • R²: {metrics['R²']:.4f}")
    print(f"  • F1分数: {metrics['F1']:.4f}")
    print(f"  • 精确率: {metrics['Precision']:.4f}")
    print(f"  • 召回率: {metrics['Recall']:.4f}")
    print(f"  • 预测耗时: {pred_time:.2f}秒")
    print(f"📈 预测波形图已保存: {os.path.join(exp_dir, 'mode2_predictions.png')}")
    print(f"📊 F1分类图已保存: {os.path.join(exp_dir, 'mode2_f1_classification.png')}")
    print(f"📋 指标汇总图已保存: {os.path.join(exp_dir, 'mode2_metrics_summary.png')}")
    print(f"📋 评估报告已保存: {os.path.join(exp_dir, 'mode2_metrics_summary.txt')}")
    print(f"💾 Last checkpoint已保存: {last_checkpoint_path}")
    print(f"💾 Best checkpoint已保存: {os.path.join(weights_dir, 'best.pth')}")
    
    print(f"\n✅ 模式2完成！结果已保存到: {exp_dir}")
    print(f"   继续训练: python seq2point_auto_train.py --mode 2 --resume {os.path.basename(exp_dir)} [其他参数]")


def mode_3_hyperparameter_optimization(opt, exp_dir, weights_dir):
    """模式3: 超参数优化"""
    print(f"\n{'=' * 80}")
    print("🚀 模式3: 超参数优化")
    print(f"{'=' * 80}")
    print(f"  • 数据集: {opt.dataset}")
    print(f"  • 建筑: {opt.building}")
    print(f"  • 电器: {opt.appliance}")
    print(f"  ⚠️  此模式将尝试多个参数组合，需要较长时间")
    
    # 加载数据
    train_mains, train_app, test_mains, test_app, appliance_name = load_dataset(
        opt.dataset, opt.building, opt.appliance, opt.sample_period
    )
    
    print(f"\n🔍 开始超参数搜索...")
    
    # 超参数候选
    param_grid = {
        'batch_size': [64, 128, 256],
        'learning_rate': [0.0005, 0.001, 0.002],
        'sequence_length': [99]
    }
    
    best_params = None
    best_score = float('inf')
    results = []
    
    total_combinations = len(param_grid['batch_size']) * len(param_grid['learning_rate']) * len(param_grid['sequence_length'])
    current = 0
    
    for bs in param_grid['batch_size']:
        for lr in param_grid['learning_rate']:
            for seq_len in param_grid['sequence_length']:
                current += 1
                print(f"\n  [{current}/{total_combinations}] batch_size={bs}, lr={lr}, seq_len={seq_len}")
                
                try:
                    # 创建数据集
                    dataset = PowerDataset(train_mains, train_app, seq_len)
                    train_loader = DataLoader(dataset, batch_size=bs, shuffle=True, 
                                             num_workers=2, pin_memory=True)
                    
                    # 创建模型
                    model = Seq2PointNet(seq_len).to(device)
                    criterion = nn.MSELoss()
                    optimizer = optim.Adam(model.parameters(), lr=lr)
                    
                    # 快速训练3轮评估
                    total_loss = 0
                    for epoch in range(3):
                        pbar = tqdm(train_loader, desc=f'  Training', leave=False, ncols=80)
                        for inputs, targets in pbar:
                            inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                            outputs = model(inputs)
                            loss = criterion(outputs, targets)
                            optimizer.zero_grad()
                            loss.backward()
                            optimizer.step()
                            total_loss += loss.item()
                            pbar.set_postfix({'loss': f'{loss.item():.6f}'})
                    
                    avg_loss = total_loss / (3 * len(train_loader))
                    print(f"    Loss: {avg_loss:.6f}")
                    
                    results.append({
                        'batch_size': bs,
                        'learning_rate': lr,
                        'sequence_length': seq_len,
                        'loss': avg_loss
                    })
                    
                    if avg_loss < best_score:
                        best_score = avg_loss
                        best_params = {'batch_size': bs, 'learning_rate': lr, 'sequence_length': seq_len}
                        print(f"    ✓ 新的最佳参数组合！")
                
                except Exception as e:
                    print(f"    ✗ 错误: {str(e)}")
    
    print(f"\n📊 超参数搜索完成！")
    print(f"  • 最佳Loss: {best_score:.6f}")
    print(f"  • 最佳参数: {best_params}")
    
    # 保存结果
    with open(os.path.join(exp_dir, 'hyperparameter_search_results.json'), 'w') as f:
        json.dump({'best_params': best_params, 'best_loss': best_score, 'all_results': results}, f, indent=4)
    
    # 保存为CSV用于分析
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join(exp_dir, 'mode3_hyperparameter_search.csv'), index=False)
    print(f"📈 搜索结果已保存为CSV: {os.path.join(exp_dir, 'mode3_hyperparameter_search.csv')}")
    print(f"📋 JSON结果已保存: {os.path.join(exp_dir, 'hyperparameter_search_results.json')}")
    
    print(f"\n✅ 模式3完成！结果已保存到: {exp_dir}")


def mode_4_predict(opt, exp_dir, weights_dir):
    """模式4: 使用模型预测"""
    print(f"\n{'=' * 80}")
    print("🚀 模式4: 模型预测")
    print(f"{'=' * 80}")
    
    # 查找模型文件
    model_path = os.path.join(weights_dir, 'best.pth')
    if not os.path.exists(model_path):
        print(f"❌ 未找到模型文件: {model_path}")
        print("请先运行模式2进行训练")
        return
    
    print(f"  ✓ 找到模型文件: {model_path}")
    
    # 加载数据
    train_mains, train_app, test_mains, test_app, appliance_name = load_dataset(
        opt.dataset, opt.building, opt.appliance, opt.sample_period
    )
    
    print(f"\n📥 加载模型...")
    
    # 创建数据集获取归一化参数
    dataset = PowerDataset(train_mains, train_app, opt.sequence_length)
    
    # 创建模型并加载权重
    model = Seq2PointNet(opt.sequence_length).to(device)
    model.load_state_dict(torch.load(model_path))
    print(f"✓ 模型已加载")
    
    # 预测
    print(f"\n🔮 进行预测...")
    pred_start = time.time()
    predictions = predict(model, test_mains, dataset, device)
    pred_time = time.time() - pred_start
    
    # 评估
    offset = opt.sequence_length // 2
    true_values = test_app[offset:offset + len(predictions)]
    predictions = predictions[:len(true_values)]
    
    metrics = compute_metrics(true_values, predictions)
    
    print(f"\n📊 预测结果:")
    print(f"  • 电器: {appliance_name}")
    print(f"  • MAE: {metrics['MAE']:.2f}W")
    print(f"  • RMSE: {metrics['RMSE']:.2f}W")
    print(f"  • R²: {metrics['R²']:.4f}")
    print(f"  • F1分数: {metrics['F1']:.4f}")
    print(f"  • 精确率: {metrics['Precision']:.4f}")
    print(f"  • 召回率: {metrics['Recall']:.4f}")
    print(f"  • 预测耗时: {pred_time:.2f}秒")
    
    # 保存图表和指标
    plot_path = os.path.join(exp_dir, 'mode4_predictions.png')
    plot_predictions(true_values, predictions, appliance_name, plot_path)
    print(f"📈 预测波形图已保存: {plot_path}")
    
    # 绘制分类指标图
    plot_classification_metrics(true_values, predictions, appliance_name, plot_path)
    print(f"📊 F1分类图已保存: {os.path.join(exp_dir, 'mode4_f1_classification.png')}")
    
    # 绘制指标汇总图
    plot_metrics_summary(metrics, appliance_name, plot_path)
    print(f"📋 指标汇总图已保存: {os.path.join(exp_dir, 'mode4_metrics_summary.png')}")
    
    metrics_path = os.path.join(exp_dir, 'mode4_metrics_summary.txt')
    save_metrics_to_file(metrics, appliance_name, exp_dir, 'mode4_metrics_summary.txt')
    print(f"📋 评估报告已保存: {metrics_path}")
    
    print(f"\n✅ 模式4完成！")


def mode_5_full_house_disaggregation(opt, exp_dir, weights_dir):
    """模式5: 全屋电气分离"""
    print(f"\n{'=' * 80}")
    print("🚀 模式5: 全屋电气分离")
    print(f"{'=' * 80}")
    print(f"  • 目标电器: {', '.join(opt.appliances)}")
    
    dataset_path = DATASET_CONFIG[opt.dataset]['path']
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"数据集文件不存在: {dataset_path}")
    
    # 为每个电器训练模型
    results = {}
    
    for appliance in opt.appliances:
        print(f"\n📋 处理电器: {appliance}")
        
        try:
            train_mains, train_app, _, _, meter_label = load_dataset(
                opt.dataset, opt.building, appliance, opt.sample_period
            )
            
            # 创建数据集
            dataset = PowerDataset(train_mains, train_app, opt.sequence_length)
            train_loader = DataLoader(
                dataset,
                batch_size=opt.batch_size,
                shuffle=True,
                num_workers=2,
                pin_memory=True
            )
            
            # 快速训练
            model = Seq2PointNet(opt.sequence_length).to(device)
            criterion = nn.MSELoss()
            optimizer = optim.Adam(model.parameters(), lr=opt.learning_rate)
            
            print(f"  训练中...")
            for epoch in range(3):  # 快速训练3轮
                model.train()
                pbar = tqdm(train_loader, desc=f'    Epoch {epoch+1}/3', leave=False, ncols=80)
                for inputs, targets in pbar:
                    inputs, targets = inputs.to(device, non_blocking=True), targets.to(device, non_blocking=True)
                    outputs = model(inputs)
                    loss = criterion(outputs, targets)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            results[appliance] = "✓ 成功"
            print(f"  ✓ {appliance} 训练完成")
            
        except Exception as e:
            results[appliance] = f"✗ 失败: {str(e)}"
            print(f"  ✗ {appliance} 失败: {str(e)}")
    
    print(f"\n📊 全屋分离结果:")
    for appliance, status in results.items():
        print(f"  • {appliance}: {status}")
    
    # 保存结果总结
    summary_path = os.path.join(exp_dir, 'mode5_full_house_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(f"{'='*60}\n")
        f.write(f"全屋电气分离结果总结\n")
        f.write(f"{'='*60}\n")
        f.write(f"数据集: {opt.dataset}\n")
        f.write(f"建筑: {opt.building}\n")
        f.write(f"处理电器: {', '.join(opt.appliances)}\n")
        f.write(f"处理时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"{'='*60}\n")
        f.write(f"处理结果\n")
        f.write(f"{'='*60}\n")
        for appliance, status in results.items():
            f.write(f"{appliance}: {status}\n")
    print(f"📋 全屋分离报告已保存: {summary_path}")
    
    print(f"\n✅ 模式5完成！结果已保存到: {exp_dir}")


def mode_6_denoising_fusion(opt, exp_dir, weights_dir):
    """模式6: 噪声自编码器融合"""
    print(f"\n{'=' * 80}")
    print("🚀 模式6: 噪声自编码器融合")
    print(f"{'=' * 80}")
    
    # 加载数据
    train_mains, train_app, test_mains, test_app, appliance_name = load_dataset(
        opt.dataset, opt.building, opt.appliance, opt.sample_period
    )
    
    print(f"\n🔧 模型配置:")
    print(f"  • 序列长度: {opt.sequence_length}")
    print(f"  • 批大小: {opt.batch_size}")
    print(f"  • 学习率: {opt.learning_rate}")
    print(f"  • 训练轮数: {opt.epochs}")
    print(f"  • 噪声方差: 0.05")
    
    # 创建数据集和加载器
    dataset = PowerDataset(train_mains, train_app, opt.sequence_length)
    train_loader = DataLoader(
        dataset,
        batch_size=opt.batch_size,
        shuffle=True,
        num_workers=opt.num_workers,
        pin_memory=True,
        persistent_workers=True if opt.num_workers > 0 else False
    )
    
    # 创建模型
    model = Seq2PointNet(opt.sequence_length).to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=opt.learning_rate)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    
    print(f"\n⏱️  开始训练 (带噪声注入)...")
    train_start = time.time()
    
    best_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(opt.epochs):
        model.train()
        total_loss = 0
        
        # 添加进度条
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{opt.epochs}', ncols=100)
        for inputs, targets in pbar:
            # 为输入添加噪声
            noise = torch.randn_like(inputs) * 0.05
            noisy_inputs = inputs + noise
            noisy_inputs = noisy_inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            
            outputs = model(noisy_inputs)
            loss = criterion(outputs, targets)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.6f}', 'best': f'{best_loss:.6f}'})
        
        avg_loss = total_loss / len(train_loader)
        scheduler.step()
        
        # 早停检查
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            torch.save(model.state_dict(), os.path.join(weights_dir, 'best.pth'))
            
            # 加载最优模型进行预测和评估
            model.load_state_dict(torch.load(os.path.join(weights_dir, 'best.pth')))
            
            # 预测（使用干净数据）
            pred_start = time.time()
            predictions = predict(model, test_mains, dataset, device)
            pred_time = time.time() - pred_start
            
            # 评估
            offset = opt.sequence_length // 2
            true_values = test_app[offset:offset + len(predictions)]
            predictions_eval = predictions[:len(true_values)]
            
            metrics = compute_metrics(true_values, predictions_eval)
            
            # 保存图表和指标（只在保存best.pth时）
            plot_path = os.path.join(exp_dir, 'mode6_predictions.png')
            plot_predictions(true_values, predictions_eval, appliance_name, plot_path)
            
            # 绘制分类指标图
            plot_classification_metrics(true_values, predictions_eval, appliance_name, plot_path)
            
            # 绘制指标汇总图
            plot_metrics_summary(metrics, appliance_name, plot_path)
            
            save_metrics_to_file(metrics, appliance_name, exp_dir, 'mode6_metrics_summary.txt')
        else:
            patience_counter += 1
        
        print(f"  Epoch {epoch+1}/{opt.epochs} - Loss: {avg_loss:.6f} (Best: {best_loss:.6f})")
        
        if patience_counter >= opt.patience:
            print(f"  💤 早停触发 (耐心值: {opt.patience})")
            break
    
    train_time = time.time() - train_start
    print(f"✓ 训练完成 (耗时: {train_time:.2f}秒)")
    
    print(f"\n📊 最优模型评估结果:")
    print(f"  • 电器: {appliance_name}")
    print(f"  • MAE: {metrics['MAE']:.2f}W")
    print(f"  • RMSE: {metrics['RMSE']:.2f}W")
    print(f"  • R²: {metrics['R²']:.4f}")
    print(f"  • F1分数: {metrics['F1']:.4f}")
    print(f"  • 精确率: {metrics['Precision']:.4f}")
    print(f"  • 召回率: {metrics['Recall']:.4f}")
    print(f"  • 预测耗时: {pred_time:.2f}秒")
    print(f"📈 预测波形图已保存: {os.path.join(exp_dir, 'mode6_predictions.png')}")
    print(f"📊 F1分类图已保存: {os.path.join(exp_dir, 'mode6_f1_classification.png')}")
    print(f"📋 指标汇总图已保存: {os.path.join(exp_dir, 'mode6_metrics_summary.png')}")
    print(f"📋 评估报告已保存: {os.path.join(exp_dir, 'mode6_metrics_summary.txt')}")
    
    print(f"\n✅ 模式6完成！结果已保存到: {exp_dir}")


def main():
    """主函数"""
    global device
    
    # 显示GPU环境检查（仅在开始时调用一次）
    device, _ = check_gpu_environment()
    
    # 解析参数
    opt = parse_arguments()
    
    # 处理resume参数
    if opt.resume:
        # 从指定的exp目录继续训练
        exp_dir = os.path.join(opt.save_dir, opt.resume)
        weights_dir = os.path.join(exp_dir, 'weights')
        
        if not os.path.exists(exp_dir):
            print(f"\n❌ 错误: 实验目录不存在: {exp_dir}")
            print(f"请检查exp目录名称是否正确")
            sys.exit(1)
        
        if not os.path.exists(weights_dir):
            print(f"\n❌ 错误: weights目录不存在: {weights_dir}")
            sys.exit(1)
        
        print(f"\n📁 从现有实验继续训练: {exp_dir}")
    else:
        # 获取实验目录 (类似YOLO的exp1, exp2, ...)
        exp_dir, weights_dir = get_experiment_dir(opt.save_dir)
    
    # 创建输出目录
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(weights_dir, exist_ok=True)
    
    # 保存配置文件（仅在不是resume时保存）
    if not opt.resume:
        save_config_yaml(opt, exp_dir, 'config.yaml')
        save_hyperparameters_yaml(opt, exp_dir, 'hyp.yaml')
    
    # 设置随机种子
    np.random.seed(opt.seed)
    torch.manual_seed(opt.seed)
    
    # 选择设备 (覆盖命令行参数)
    if opt.device:
        device = torch.device(opt.device)
    
    # GPU利用率优化提示
    if torch.cuda.is_available():
        if opt.batch_size < 256:
            print(f"\n💡 性能提示:")
            print(f"    • 当前批大小: {opt.batch_size}")
            print(f"    • 建议增加batch_size至256或更高以提高GPU利用率")
            print(f"    • 命令示例: --batch-size 256 或 --batch-size 512")
        
        if opt.num_workers < 4:
            print(f"    • 建议增加数据加载线程: --num-workers 4")
    
    print(f"\n📁 实验目录: {exp_dir}")
    
    try:
        # 执行对应模式
        if opt.mode == 1:
            mode_1_quick_training(opt, exp_dir, weights_dir)
        elif opt.mode == 2:
            mode_2_advanced_training(opt, exp_dir, weights_dir)
        elif opt.mode == 3:
            mode_3_hyperparameter_optimization(opt, exp_dir, weights_dir)
        elif opt.mode == 4:
            mode_4_predict(opt, exp_dir, weights_dir)
        elif opt.mode == 5:
            mode_5_full_house_disaggregation(opt, exp_dir, weights_dir)
        elif opt.mode == 6:
            mode_6_denoising_fusion(opt, exp_dir, weights_dir)
        
        print(f"\n{'=' * 80}")
        print("✅ 程序执行完成")
        print(f"📁 结果已保存到: {exp_dir}")
        print(f"{'=' * 80}\n")
        
    except KeyboardInterrupt:
        print("\n\n⚠️  程序被用户中断")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ 错误: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

