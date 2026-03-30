import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

def mixup_cache_dataset_to_gpu(dataset, batch_size=512, device='cuda'):
    """
    将整个数据集加载并缓存到 GPU 显存中。
    返回: 
        - all_imgs: [N, C, H, W] 形状的 GPU Tensor
        - all_labels: [N] 形状的 GPU Tensor (Long)
    """
    print(f"🚀 开始预缓存数据到 GPU ({device})...")
    
    # 1. 使用 DataLoader 快速批量读取数据
    # 这里 num_workers 可以设高一点，利用多核 CPU 加速读取
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    all_imgs = []
    all_labels = []
    
    # 使用 tqdm 显示进度条
    with torch.no_grad():
        for imgs, labels in tqdm(loader, desc="Caching"):
            # 将 Batch 移动到 GPU
            imgs = imgs.to(device)
            labels = labels.to(device)
            
            all_imgs.append(imgs)
            all_labels.append(labels)
    
    # 2. 将所有 Batch 拼接成一个连续的整块 Tensor
    # 使用 torch.cat 保证显存地址连续，后续切片更快
    all_imgs = torch.cat(all_imgs, dim=0)
    all_labels = torch.cat(all_labels, dim=0)
    
    # 3. 计算显存占用
    mem_size = (all_imgs.element_size() * all_imgs.nelement() + 
                all_labels.element_size() * all_labels.nelement()) / 1024**2
    
    print(f"✅ 数据缓存完成！总样本数: {len(all_imgs)}")
    print(f"📊 显存占用: {mem_size:.2f} MB")
    
    return all_imgs, all_labels

class ClientDataSet(torch.utils.data.Dataset):
    def __init__(self, full_imgs, full_labels, indices, num_classes=200, ):
        """
        参数:
        - full_imgs: 显存中的全量图像 [N, C, H, W]
        - full_labels: 显存中的全量标签 [N]
        - indices: 属于该客户端的索引列表 [n_samples]
        """
        self.data = full_imgs
        self.targets = full_labels
        self.indices = indices
        self.num_classes = num_classes
        
        # 为了兼容 create_proportional_dataset，我们需要提供 cpu 版本的 targets 列表
        self.targets = self.targets_raw[indices].cpu().numpy().tolist()

    def __getitem__(self, index):
        # 通过两级索引找到原始数据
        real_idx = self.indices[index]
        img = self.data[real_idx]
        label_idx = self.targets_raw[real_idx]
        one_hot_label = torch.zeros(self.num_classes, device=self.data.device)
        one_hot_label[label_idx] = 1.0
        return img, one_hot_label

    def __len__(self):
        return len(self.indices)
    
    def get_label_counts(self):
        """
        统计客户端本地每个类别的样本数量。
        返回: 
            - counts: 长度为 num_classes 的列表，counts[i] 表示类别 i 的样本数。
        """
        # 初始化一个全 0 数组
        counts = [0] * self.num_classes
        
        # 统计分布
        for label in self.targets:
            counts[int(label)] += 1
            
        return counts

def mixup_get_noniid_clients(full_imgs, full_labels, n_clients, alpha, num_classes=200):
    """
    基于 Dirichlet 分布生成 Non-IID 客户端数据集
    返回: List[ClientDataSet]
    """
    # 1. 建立标签到索引的映射
    label_to_indices = defaultdict(list)
    # 确保 labels 是在 CPU 上处理，方便转为 list 操作
    labels_cpu = full_labels.cpu().numpy()
    for idx, label in enumerate(labels_cpu):
        label_to_indices[label].append(idx)

    # 2. 为每个客户端分配各类别的比例
    # multinomial 概率矩阵: [num_classes, n_clients]
    # 每行代表该类在各个客户端的分布比例，和为 1
    proportions = np.random.dirichlet([alpha] * n_clients, num_classes)
    
    # 3. 记录每个客户端最终分到的索引
    client_indices = [[] for _ in range(n_clients)]
    
    # 4. 按照比例分配索引
    for c in range(num_classes):
        idx_list = label_to_indices[c]
        np.random.shuffle(idx_list)
        
        # 将该类别的所有索引按比例切分给 n 个客户端
        proportions_c = proportions[c]
        # 计算切分点
        split_points = (np.cumsum(proportions_c) * len(idx_list)).astype(int)[:-1]
        indices_split = np.split(idx_list, split_points)
        
        for client_idx, sub_indices in enumerate(indices_split):
            client_indices[client_idx].extend(sub_indices.tolist())

    # 5. 封装成 ClientDataSet 对象

    clients = []
    for i in range(n_clients):
        # 使用升级后的 ClientDataSet
        np.random.shuffle(client_indices[i])
        new_client = ClientDataSet(
            full_imgs, 
            full_labels, 
            client_indices[i], 
            num_classes=num_classes
        )
        clients.append(new_client)
        
    return clients

class MixupDataSet(Dataset):
    def __init__(self, source_dataset, mix_size, target_proportions, total_size):
        """
        参数:
        - source_dataset: 初始的 ClientDataSet (包含 .data, .targets_raw, .indices)
        - mix_size: 混合块的大小 (n)
        - total_size: 生成的混合数据总量。若为 None，则默认等于 source_dataset 的长度。
        """
        self.source = source_dataset
        self.num_classes = source_dataset.num_classes
        self.mix_size = mix_size
        
        # 确定混合数据集的大小
        self.len = total_size
        
        # 预先分配存储空间 (存储在 CPU，计算时再映射)
        # mix_map: 存储混合来源在 source_dataset 中的索引 [len, mix_size]
        # 注意：为了处理尾块维度不一，我们使用 list 存储索引和权重
        self.mix_map = []
        self.mix_weights = []

        self.sampled_indices = self._get_proportional_indices(target_proportions)

        self._build_blocks()

    def _get_proportional_indices(self, proportions):
        """仅负责生成一个符合比例且随机打乱的索引列表"""
        label_to_local_idx = defaultdict(list)
        for local_idx, label in enumerate(self.source.targets):
            label_to_local_idx[int(label)].append(local_idx)

        all_sampled = []
        for c in range(self.num_classes):
            count = int(round(self.len * proportions[c]))
            if count > 0 and len(label_to_local_idx[c]) > 0:
                # 按照要求的比例抽样
                chosen = np.random.choice(label_to_local_idx[c], count, replace=True)
                all_sampled.extend(chosen.tolist())
        
        # 随机打乱，这样分块时，每个 block 内部就会包含不同类别的样本
        np.random.shuffle(all_sampled)
        
        # 确保长度严格等于 total_size
        if len(all_sampled) < self.len:
            extra = np.random.choice(all_sampled, self.len - len(all_sampled))
            all_sampled.extend(extra.tolist())
        return torch.tensor(all_sampled[:self.len])

    def _build_blocks(self):
        """核心逻辑：按块构建索引映射和权重"""
        print(f"正在构建分块混合矩阵 (Source Len: {self.len}, Mix Size: {self.mix_size})...")
        
        for start_idx in range(0, self.len, self.mix_size):
            # 1. 确定当前 Block 的实际大小 (处理最后一个 Block 不足的情况)
            current_block_size = min(self.mix_size, self.len - start_idx)
            
            # 2. 生成该 Block 专用的双向归一化矩阵 [current_block_size, current_block_size]
            m = self.get_mixup_matrix(current_block_size)
            weights_block = torch.from_numpy(m).float().to(self.source.data.device)
            
            # 3. 确定该 Block 混合的来源索引
            # 这里我们直接取该 Block 内部的索引：[start_idx, start_idx + current_block_size)
            # 这样确保了“分块混合”，每个样本只与同 Block 内的邻居混合
            block_indices = torch.arange(start_idx, start_idx + current_block_size)
            
            # 4. 存储权重和索引
            # 我们将矩阵的每一行对应一个样本的混合配方
            for i in range(current_block_size):
                self.mix_weights.append(weights_block[i]) # 存储该样本的权重向量
                self.mix_map.append(block_indices)        # 存储该样本对应的来源索引组

    def get_mixup_matrix(self, n):
        """保留你的原始逻辑"""
        m = np.random.rand(n, n)
        vec_sum = m.sum(axis=0)
        for i in range(n):
            for j in range(n):
                m[j][i] /= vec_sum[i]
        
        change_list = [0 for _ in range(n)]
        row_sum = m.sum(axis=1)
        for i in range(n - 1):
            for j in range(n):
                change_list[j] += (m[i][j] - m[i][j] / row_sum[i])
                m[i][j] = m[i][j] / row_sum[i]
        for i in range(n):
            m[n - 1][i] += change_list[i]
        return m

    def __getitem__(self, index):
        # 1. 提取当前样本的配方
        weights = self.mix_weights[index]  # [current_block_size]
        local_indices = self.mix_map[index] # [current_block_size]
        
        # 2. 0拷贝：通过 source 的索引映射到全量显存数据
        # source.indices 存储的是全局 Tensor 索引
        real_indices = self.source.indices[local_indices]
        
        imgs = self.source.data[real_indices]
        labels = self.source.targets_raw[real_indices]

        # 3. 实时线性混合 (利用矩阵-向量乘法加速)
        # imgs: [current_block_size, C, H, W]
        # weights: [current_block_size]
        mixed_img = (imgs * weights.view(-1, 1, 1, 1)).sum(dim=0)
        
        # 标签混合
        one_hot = torch.nn.functional.one_hot(labels, num_classes=self.num_classes).float()
        mixed_label = (one_hot * weights.view(-1, 1)).sum(dim=0)

        return mixed_img, mixed_label

    def __len__(self):
        return self.len

    def reset(self, target_proportions=None):
        """
        每轮调用此函数：
        1. 重新执行抽样 (Sample Reset)
        2. 重新生成混合矩阵 (Mix Matrix Reset)
        """
        # 更新比例（如果服务器有下发新比例）
        if target_proportions is not None:
            self.target_proportions = target_proportions
        
        # 清理旧引用，辅助显存回收
        self.mix_map = []
        self.mix_weights = []
        
        # 第一步：重置抽样 (获取全新的索引组合)
        new_sampled_indices = self._get_proportional_indices(self.target_proportions)
        
        # 第二步：重置矩阵 (根据新索引构建新权重)
        self._build_blocks(new_sampled_indices)
        
        # print(f"--- MixupDataSet 重置完成：抽样序列与混合矩阵已更新 ---")

class ClientTrainDataSet(Dataset):
    def __init__(self, client_ds, mixup_ds, lamda):
        """
        参数:
        - client_ds: 本地的 ClientDataSet (原始数据)
        - mixup_ds: 实时计算的 MixupDataSet (混合数据)
        - lamda: 混合数据的增强倍率 (float/int)
        """
        self.client_ds = client_ds
        self.mixup_ds = mixup_ds
        self.num_classes = client_ds.num_classes
        
        self.client_len = len(client_ds)
        # 根据 lamda 扩充 Mixup 部分的逻辑长度
        self.mixup_len = int(len(mixup_ds) * lamda)
        self.total_len = self.client_len + self.mixup_len
        
        # 为了实现“打乱”效果同时保持 0 拷贝
        # 我们生成一个全局的随机索引映射表
        self.shuffled_indices = torch.randperm(self.total_len)

    def __getitem__(self, index):
        # 1. 首先通过打乱后的映射表找到逻辑位置
        logic_idx = self.shuffled_indices[index]
        
        # 2. 判断该位置属于原始数据还是混合数据
        if logic_idx < self.client_len:
            # 原始数据部分
            return self.client_ds[logic_idx]
        else:
            # 混合数据部分
            # 使用取模运算 (%) 实现 lamda 倍扩充：
            # 即使扩充了倍数，物理上还是映射回 mixup_ds 原有的 [0, len-1] 范围
            # 但由于 MixupDataSet 是实时计算且 mix_map 是随机的，这种扩充依然有意义
            mix_idx = (logic_idx - self.client_len) % len(self.mixup_ds)
            return self.mixup_ds[mix_idx]

    def __len__(self):
        return self.total_len