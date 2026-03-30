import os
import torch
import time
import random
import numpy as np
from torch.utils.data import Dataset
from torchvision import datasets, transforms
import numpy as np
from collections import defaultdict

class GPUCachedClientDataSet(Dataset):
    """
    所有客户端共享同一个存储在显存中的 gpu_data 和 gpu_targets。
    每个客户端只维护自己的索引 indices。
    """
    def __init__(self, gpu_data, gpu_targets, indices, transform=None):
        self.data = gpu_data        # 已经在 GPU 上的全量数据 [N, C, H, W]
        self.targets = gpu_targets  # 已经在 GPU 上的全量标签 [N]
        self.indices = indices
        self.transform = transform

    def __getitem__(self, index):
        real_idx = self.indices[index]
        img = self.data[real_idx]
        label = self.targets[real_idx]
        
        # 注意：如果 img 在 GPU 上，transform 必须支持 Tensor 操作
        # 建议使用 torchvision.transforms.v2
        if self.transform is not None:
            img = self.transform(img)
            
        return img, label

    def __len__(self):
        return len(self.indices)

def preprocess_to_gpu(dataset, device='cuda'):
    """
    遍历原始 dataset, 将其一次性搬运到 GPU。
    """
    print(f"正在预缓存数据到 GPU ({device})... 请稍候")
    # 临时使用 DataLoader 快速收集数据
    loader = torch.utils.data.DataLoader(dataset, batch_size=512, shuffle=False, num_workers=4)
    
    all_imgs = []
    all_labels = []
    
    for imgs, labels in loader:
        all_imgs.append(imgs)
        all_labels.append(labels)
    
    # 在显存中拼接
    gpu_data = torch.cat(all_imgs, dim=0).to(device)
    gpu_targets = torch.cat(all_labels, dim=0).to(device)
    
    print(f"数据缓存完成！显存占用: {gpu_data.element_size() * gpu_data.nelement() / 1024**2:.2f} MB")
    return gpu_data, gpu_targets


def mixture_distribution_split_noniid(dataset, n_classes, n_clients, alpha, seed, n_clusters=-1):
    if n_clusters == -1:
        n_clusters = n_classes
        
    rng_seed = (seed if (seed is not None and seed >= 0) else int(time.time()))
    rng = random.Random(rng_seed)
    np.random.seed(rng_seed) # 确保 numpy 随机性可控

    all_labels = list(range(n_classes))
    np.random.shuffle(all_labels)

    def avg_divide(l, g):
        num_elems = len(l)
        group_size = int(len(l) / g)
        num_big_groups = num_elems - g * group_size
        num_small_groups = g - num_big_groups
        glist = []
        for i in range(num_small_groups):
            glist.append(l[group_size * i: group_size * (i + 1)])
        bi = group_size * num_small_groups
        group_size += 1
        for i in range(num_big_groups):
            glist.append(l[bi + group_size * i : bi + group_size * (i + 1)])
        return glist
    
    clusters_labels = avg_divide(all_labels, n_clusters)
    label2cluster = dict()  
    for group_idx, labels in enumerate(clusters_labels):
        for label in labels:
            label2cluster[label] = group_idx

    # 直接从 dataset 获取 targets 避免触发读取
    train_labels = np.array(dataset.targets)
    clusters = {k: [] for k in range(n_clusters)}

    for idx, label in enumerate(train_labels):
        group_id = label2cluster[int(label)]
        clusters[group_id].append(idx)
    
    clusters_sizes = np.array([len(clusters[k]) for k in range(n_clusters)])
    for _, cluster in clusters.items():
        rng.shuffle(cluster)
    
    clients_counts = np.zeros((n_clusters, n_clients), dtype=np.int64) 
    for cluster_id in range(n_clusters):
        weights = np.random.dirichlet(alpha=alpha * np.ones(n_clients))
        counts = np.random.multinomial(clusters_sizes[cluster_id], weights)
        clients_counts[cluster_id] = counts
    
    clients_idcs = [[] for _ in range(n_clients)]
    for cluster_id in range(n_clusters):
        current_cluster_idcs = clusters[cluster_id]
        pos = 0
        for client_id in range(n_clients):
            cnt = clients_counts[cluster_id][client_id]
            clients_idcs[client_id].extend(current_cluster_idcs[pos : pos + cnt])
            pos += cnt

    return clients_idcs

def dirichlet_split_noniid(train_data, alpha, n_clients, seed):
    train_labels = np.array(train_data.targets)
    n_classes = int(train_labels.max() + 1)
    client_idcs = mixture_distribution_split_noniid(train_data, n_classes, n_clients, alpha, seed)
    return client_idcs

def split_iid(train_data, n_clients):
    all_idcs = np.arange(len(train_data))
    np.random.shuffle(all_idcs)
    return [c.tolist() for c in np.array_split(all_idcs, n_clients)]

# --- 工厂函数：生成 GPU 缓存的 Clients ---
def get_clients(all_train_data, n_clients, alpha, transform=None, seed=0, device='cuda'):
    """
    统一的获取客户端接口
    alpha=0 表示 IID，alpha>0 表示 Non-IID
    """
    # 1. 先把整个数据集搬到 GPU
    gpu_data, gpu_targets = preprocess_to_gpu(all_train_data, device=device)
    
    # 2. 计算索引切分
    if alpha == 0:
        client_idcs = split_iid(all_train_data, n_clients)
    else:
        client_idcs = dirichlet_split_noniid(all_train_data, alpha, n_clients, seed)
        
    # 3. 封装成 GPUCachedClientDataSet
    clients = []
    for idcs in client_idcs:
        # 在分配前再次打乱每个客户端内部的顺序
        np.random.shuffle(idcs)
        clients.append(GPUCachedClientDataSet(gpu_data, gpu_targets, idcs, transform))
    
    return clients

def load_tiny_imagenet(data_dir):
    """
    加载 Tiny ImageNet 并使其兼容联邦学习分割逻辑
    """
    # 1. 定义基础变换 (预缓存到 GPU 前的变换)
    # 注意：这里只做缩放和转 Tensor，随机增强在 ClientDataSet 中做
    base_transform = transforms.Compose([
        transforms.Resize(64),
        transforms.ToTensor(),
        transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262))
    ])

    # 2. 使用 ImageFolder 加载训练集
    train_path = os.path.join(data_dir, 'train')
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"找不到训练目录: {train_path}")
        
    train_dataset = datasets.ImageFolder(root=train_path, transform=base_transform)

    # 3. 核心适配点：ImageFolder 的标签在 .targets 属性中
    # 我们的分割函数依赖这个属性
    print(f"成功加载 Tiny ImageNet，样本数: {len(train_dataset)}, 类别数: {len(train_dataset.classes)}")
    
    return train_dataset

def load_tiny_imagenet_test(data_dir):
    """
    加载 Tiny ImageNet 验证集作为测试集。
    由于 Tiny ImageNet 验证集目录结构特殊，需要手动映射标签。
    """
    # 1. 定义基础变换 (必须与训练集完全一致)
    base_transform = transforms.Compose([
        transforms.Resize(64),
        transforms.ToTensor(),
        transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262))
    ])

    # 2. 路径处理
    val_dir = os.path.join(data_dir, 'val')
    val_img_dir = os.path.join(val_dir, 'images')
    anno_file = os.path.join(val_dir, 'val_annotations.txt')

    if not os.path.exists(val_img_dir):
        raise FileNotFoundError(f"找不到验证集图片目录: {val_img_dir}")

    # 3. 获取类别映射 (必须与训练集的 class_to_idx 完全一致)
    # 假设训练集目录就在旁边，我们通过训练集获取标准的 wnid 顺序
    train_dir = os.path.join(data_dir, 'train')
    train_dataset = datasets.ImageFolder(root=train_dir)
    class_to_idx = train_dataset.class_to_idx

    # 4. 读取验证集注释文件
    with open(anno_file, 'r') as f:
        lines = f.readlines()

    # 5. 构建测试数据集
    # 我们使用一个简单的列表来存储 (路径, 标签)
    test_samples = []
    test_targets = []
    
    for line in lines:
        parts = line.split('\t')
        img_name = parts[0]
        cat_id = parts[1] # 这是 wnid，如 'n02124075'
        
        if cat_id in class_to_idx:
            img_path = os.path.join(val_img_dir, img_name)
            target = class_to_idx[cat_id]
            test_samples.append(img_path)
            test_targets.append(target)

    # 6. 封装成兼容的 Dataset 对象
    # 这里我们借用一个自定义类或直接通过修改 ImageFolder 属性来实现兼容性
    test_dataset = datasets.ImageFolder(root=train_dir, transform=base_transform) 
    # 关键黑魔法：覆盖 ImageFolder 的数据，使其指向验证集
    from PIL import Image
    
    class TinyTestDataset(torch.utils.data.Dataset):
        def __init__(self, samples, targets, transform):
            self.samples = samples
            self.targets = targets
            self.transform = transform
        
        def __getitem__(self, index):
            path = self.samples[index]
            target = self.targets[index]
            with open(path, 'rb') as f:
                img = Image.open(f).convert('RGB')
            if self.transform is not None:
                img = self.transform(img)
            return img, target
        
        def __len__(self):
            return len(self.samples)

    final_test_dataset = TinyTestDataset(test_samples, test_targets, base_transform)
    
    print(f"成功加载 Tiny ImageNet 测试集，样本数: {len(final_test_dataset)}")
    return final_test_dataset

class ClientDataSet(torch.utils.data.Dataset):
    def __init__(self, full_imgs, full_labels, indices):
        """
        参数:
        - full_imgs: 显存中的全量图像 [N, C, H, W]
        - full_labels: 显存中的全量标签 [N]
        - indices: 属于该客户端的索引列表 [n_samples]
        """
        self.data = full_imgs
        self.targets = full_labels
        self.indices = indices

    def __getitem__(self, index):
        # 通过两级索引找到原始数据
        real_idx = self.indices[index]
        return self.data[real_idx], self.targets[real_idx]

    def __len__(self):
        return len(self.indices)

