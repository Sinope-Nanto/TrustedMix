import torch
import torch.nn as nn
import torch.optim as optim
import copy
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.transforms import v2
from joblib import Parallel, delayed
import os
import sys
import pandas as pd
import datetime
import time

PATH = '/mnt/workspace-mhz/Trusted-Mixup-IJCNN/Trusted-Mixup/experiment'
sys.path.append(PATH)
from model import ResNet50_CIFAR10, ResNet50_TinyImageNet, VGG16_CIFAR10
from dataset.FLDataSet import get_clients, load_tiny_imagenet, load_tiny_imagenet_test

def evaluate_global_model(model, test_loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            outputs = model(imgs)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    return 100. * correct / total

def draw_and_save_acc(history, config, timestamp):
    plt.figure(figsize=(10, 5))
    plt.plot(history['round'], history['acc'], 'b-o', markersize=3, label='Test Accuracy')
    
    # 在标题中保留所有原始参数信息
    title_str = (f"FL {config['dataset']} | Alpha={config['alpha']} | "
                 f"B={config['B']}, E={config['E']}, R={config['R']}")
    plt.title(title_str)
    plt.xlabel('Communication Rounds')
    plt.ylabel('Accuracy (%)')
    plt.grid(True, alpha=0.3)
    plt.legend()

    os.makedirs('result', exist_ok=True)
    filename = f"Acc_{config['dataset']}_a{config['alpha']}_E{config['E']}_{timestamp}.png"
    plt.savefig(os.path.join('result', filename), dpi=300)
    plt.close()

def get_gpu_transforms(dataset_name):
    if dataset_name == 'CIFAR10':
        # CIFAR10 标准增强：4像素填充后裁剪 + 随机翻转
        transform = v2.Compose([
            v2.RandomCrop(32, padding=4),
            v2.RandomHorizontalFlip(p=0.5),
        ])
    else:
        # Tiny ImageNet 标准增强：8像素填充后裁剪 + 随机翻转
        transform = v2.Compose([
            v2.RandomCrop(64, padding=8),
            v2.RandomHorizontalFlip(p=0.5),
        ])
    return transform

def aggregate_parameters(local_weights):
    """FedAvg 聚合函数"""
    avg_weights = copy.deepcopy(local_weights[0])
    for key in avg_weights.keys():
        for i in range(1, len(local_weights)):
            avg_weights[key] += local_weights[i][key]
        avg_weights[key] = torch.div(avg_weights[key], len(local_weights))
    return avg_weights

def local_train_task(client_ds, global_weights, model_fn, B, E, lr, device):
    """
    单个客户端在子线程中运行的任务
    """
    # 实例化新模型并载入全局权重
    model = model_fn().to(device)
    model.load_state_dict(global_weights)
    model.train()
    
    optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    criterion = nn.CrossEntropyLoss()
    
    # 因为数据已在 GPU 上，DataLoader 实际上只负责索引的随机打乱和 Batch 分发
    # 设置 pin_memory=False，因为已经在显存里了
    loader = DataLoader(client_ds, batch_size=B, shuffle=True)
    if len(loader) == 0:
        print("CRITICAL: DataLoader is empty!")
    for epoch in range(E):
        running_loss = 0.0
        for imgs, labels in loader:
            # imgs, labels 已经在 GPU 上，无需 .to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            # if round_idx == 0:
            #     grad_norm = model.conv1.weight.grad.norm()
            #     print(f"DEBUG - 梯度模长: {grad_norm:.6f}")
            optimizer.step()
            running_loss += loss.item()

        # 仅让第一个线程打印，避免屏幕混乱
        if torch.cuda.current_device() == 0:
            print(f"Epoch: {epoch} -> Local Loss: {running_loss/len(loader):.4f}")    
    # 返回 CPU 端的权重，减少显存常驻开销
    return {k: v.cpu() for k, v in model.state_dict().items()}

def run_federated_training(dataset_name='CIFAR10', B=128, E=5, R=50, n_clients=10, alpha=0.5):
    device = torch.device("cuda")
    
    # 1. 初始化模型函数和数据
    if dataset_name == 'CIFAR10':
        pre_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        from model import ResNet50_CIFAR10 as model_fn
        
        # 此处假设 train_data 已经提前载入
        train_data = datasets.CIFAR10(root='/mnt/workspace-mhz/Trusted-Mixup-IJCNN/Trusted-Mixup/experiment/data', train=True, download=True, transform=pre_transform)
        num_classes = 10
    else:
        from model import ResNet50_TinyImageNet as model_fn
        train_data = load_tiny_imagenet('/mnt/workspace-mhz/Trusted-Mixup-IJCNN/Trusted-Mixup/experiment/data/tiny-imagenet-200')
        num_classes = 200

    # model_fn = VGG16_CIFAR10
    gpu_aug = get_gpu_transforms(dataset_name)

    # 加载测试集 (确保测试集也进行了同样的 Normalize)
    if dataset_name == 'CIFAR10':
        test_data = datasets.CIFAR10(root='/mnt/workspace-mhz/Trusted-Mixup-IJCNN/Trusted-Mixup/experiment/data', 
                                    train=False, download=True, transform=pre_transform)
    else:
        # 你需要定义 load_tiny_imagenet_test 或类似的逻辑
        test_data = load_tiny_imagenet_test('/mnt/workspace-mhz/Trusted-Mixup-IJCNN/Trusted-Mixup/experiment/data/tiny-imagenet-200')
    
    test_loader = DataLoader(test_data, batch_size=256, shuffle=False)

    # 2. 准备客户端数据 (已缓存至 GPU)
    # 这里的 transform 应该使用我们之前讨论的 v2 Tensor 增强
    clients = get_clients(train_data, n_clients, alpha, transform=gpu_aug)
    
    # 3. 初始化全局模型
    global_model = model_fn().to(device)
    global_weights = {k: v.cpu() for k, v in global_model.state_dict().items()}
    
    # 初始化历史记录
    history = {'round': [], 'acc': [], 'lr': []}
    
    # 自动生成具有辨识度的数据文件名
    timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
    csv_filename = f"log_{dataset_name}_a{alpha}_E{E}_B{B}_{timestamp}.csv"
    csv_path = os.path.join('result', csv_filename)
    os.makedirs('result', exist_ok=True)

    # 记录学习率用于绘图
    lr_history = []
    current_lr = 0.01 # 初始学习率

    print(f"开始联邦训练: 数据集={dataset_name}, 客户端={n_clients}, Non-IID alpha={alpha}")

    save_dir = 'checkpoints'
    os.makedirs(save_dir, exist_ok=True)

    for round_idx in range(R):
        # 学习率衰减策略 (每轮通信后根据余弦退火或步进衰减)
        # 这里使用简单的步进衰减或保持不变，配合 FL 场景
        lr_history.append(current_lr)
        
        # 4. 并行训练
        # n_jobs=10 对应你的 A6000 性能，backend="threading" 实现显存共享
        local_results = Parallel(n_jobs=5, backend="threading")(
            delayed(local_train_task)(
                clients[i], global_weights, model_fn, B, E, current_lr, device
            ) for i in range(n_clients)
        )
        
        # 5. 聚合权重并更新全局模型
        global_weights = aggregate_parameters(local_results)
        global_model.load_state_dict(global_weights)

        test_batch_imgs, test_batch_labels = next(iter(test_loader))
        with torch.no_grad():
            output_sample = global_model(test_batch_imgs.to(device))
            print(f"DEBUG - 原始输出样例 (前5个样本): \n{output_sample[:5]}")
            print(f"DEBUG - 预测类别: {output_sample[:5].argmax(dim=1)}")
            print(f"DEBUG - 真实类别: {test_batch_labels[:5]}")
        
        # 学习率调度：模拟常见的联邦学习衰减
        if (round_idx + 1) % (R // 3) == 0:
            current_lr *= 0.1

        print(f"Round {round_idx+1}/{R} 完成。")

        acc = evaluate_global_model(global_model, test_loader, device)

        # 更新数据字典
        history['round'].append(round_idx + 1)
        history['acc'].append(acc)
        history['lr'].append(current_lr)
        
        print(f"Round [{round_idx+1}/{R}] | Test Acc: {acc:.2f}% | LR: {current_lr:.4f}")

        # ---------------------------------------------------------
        # 核心修改：每轮实时保存/追加原始数据
        # 这样做的好处是即便程序中途崩溃，之前的数据也已经安全落盘
        # ---------------------------------------------------------
        df = pd.DataFrame({
            'round': [round_idx + 1],
            'accuracy': [acc],
            'learning_rate': [current_lr]
        })

        # 第一次写入带表头，后续追加不带表头
        df.to_csv(csv_path, mode='a', index=False, header=not os.path.exists(csv_path))

        # 7. 定期画图（作为预览）
        if (round_idx + 1) % 5 == 0 or (round_idx + 1) == R:
            config = {'dataset': dataset_name, 'B': B, 'E': E, 'R': R, 'alpha': alpha, 'n_clients': n_clients}
            draw_and_save_acc(history, config, timestamp)
        
        if (round_idx + 1) % 10 == 0:
            torch.save(global_model.state_dict(), os.path.join(save_dir, f"latest_checkpoint.pth"))

    # 6. 绘制学习率曲线
    print(f"✅ 实验结束！原始数据已保存至: {csv_path}")
    
    # 创建模型保存目录
    

    # 构造文件名：包含数据集、Acc和时间戳
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    # 这里的 final_acc 可以从你的训练循环变量中获取
    final_acc = history['acc'][-1] if history['acc'] else 0
    model_name = f"vgg16_{dataset_name}_acc{final_acc:.2f}_a{alpha}_{timestamp}.pth"
    save_path = os.path.join(save_dir, model_name)

    torch.save(global_model.state_dict(), save_path)

    print(f"✅ 模型参数已保存至: {save_path}")

    return global_model

def plot_lr_curve(lr_history, R):
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, R + 1), lr_history, marker='o', color='tab:red', label='Learning Rate')
    plt.xlabel('Communication Rounds (R)')
    plt.ylabel('Learning Rate')
    plt.title('Learning Rate Schedule per Round')
    plt.grid(True)
    plt.legend()
    
    # 保存结果
    if not os.path.exists('result'): os.makedirs('result')
    plt.savefig('/mnt/workspace-mhz/Trusted-Mixup-IJCNN/Trusted-Mixup/experiment/result/lr_schedule.png')

if __name__ == "__main__":
    # 执行 CIFAR10 实验
    trained_model = run_federated_training(
        dataset_name='tiny-imagenet',
        B=128, 
        E=10, 
        R=100, 
        alpha=0.2
    )