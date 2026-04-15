import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset


class MultiViewDataset(Dataset):
    def __init__(self, data_name, data_X, data_Y):
        super(MultiViewDataset, self).__init__()
        self.data_name = data_name

        self.X = dict()
        self.num_views = data_X.shape[0]
        for v in range(self.num_views):
            self.X[v] = self.normalize(data_X[v])

        self.Y = data_Y
        self.Y = np.squeeze(self.Y)
        if np.min(self.Y) == 1:
            self.Y = self.Y - 1
        self.Y = self.Y.astype(dtype=np.int64)
        self.num_classes = len(np.unique(self.Y))
        self.dims = self.get_dims()

    def __getitem__(self, index):
        data = dict()
        for v_num in range(len(self.X)):
            data[v_num] = (self.X[v_num][index]).astype(np.float32)
        target = self.Y[index]
        return data, target, index

    def __len__(self):
        return len(self.X[0])

    def get_dims(self):
        dims = []
        for view in range(self.num_views):
            dims.append([self.X[view].shape[1]])
        return np.array(dims)

    @staticmethod
    def normalize(x, min=0):
        if min == 0:
            scaler = MinMaxScaler((0, 1))
        else:  # min=-1
            scaler = MinMaxScaler((-1, 1))
        norm_x = scaler.fit_transform(x)
        return norm_x

    def postprocessing(self, index, model=None, device='cpu',
                       addNoise=False, sigma=0, ratio_noise=0.5, num_views_noise=None,
                       addFGSM=False, epsilon_fgsm=0.1, num_views_fgsm=None,
                       addTGSM=False, epsilon_tgsm=0.1, alpha_tgsm=0.01, num_iter_tgsm=10, num_views_tgsm=None):
        """
        对数据进行后处理，包括添加噪声和对抗攻击
        
        Args:
            index: 要处理的样本索引
            model: 模型（对抗攻击需要）
            device: 计算设备
            addNoise: 是否添加高斯噪声
            sigma: 噪声标准差
            ratio_noise: 添加噪声的样本比例
            num_views_noise: 每个样本添加噪声的视图数量（None表示随机，int表示固定数量）
            addFGSM: 是否添加FGSM攻击
            epsilon_fgsm: FGSM扰动强度
            num_views_fgsm: 每个样本攻击的视图数量（None表示所有视图，int表示固定数量）
            addTGSM: 是否添加TGSM攻击
            epsilon_tgsm: TGSM扰动强度
            alpha_tgsm: TGSM每次迭代步长
            num_iter_tgsm: TGSM迭代次数
            num_views_tgsm: 每个样本攻击的视图数量（None表示所有视图，int表示固定数量）
        """
        if addNoise:
            self.addNoise(index, ratio_noise, sigma=sigma, num_views_noise=num_views_noise)
        if addFGSM:
            if model is None:
                raise ValueError("FGSM攻击需要提供模型参数")
            self.addFGSM(model, index, epsilon=epsilon_fgsm, device=device, num_views_attack=num_views_fgsm)
        if addTGSM:
            if model is None:
                raise ValueError("TGSM攻击需要提供模型参数")
            self.addTGSM(model, index, epsilon=epsilon_tgsm, alpha=alpha_tgsm, 
                        num_iter=num_iter_tgsm, device=device, num_views_attack=num_views_tgsm)
        pass

    def addNoise(self, index, ratio, sigma, num_views_noise=None):
        """
        添加高斯噪声
        
        Args:
            index: 样本索引
            ratio: 添加噪声的样本比例
            sigma: 噪声标准差
            num_views_noise: 每个样本添加噪声的视图数量（None表示随机1到num_views-1个视图）
        """
        selects = np.random.choice(index, size=int(ratio * len(index)), replace=False)
        for i in selects:
            if num_views_noise is None:
                # 随机选择1到num_views-1个视图
                num_views_to_noise = np.random.randint(1, self.num_views + 1)
            else:
                # 使用指定的视图数量
                num_views_to_noise = min(num_views_noise, self.num_views)
            
            views = np.random.choice(self.num_views, size=num_views_to_noise, replace=False)
            for v in views:
                self.X[v][i] = np.random.normal(self.X[v][i], sigma)
                # 裁剪到 [0, 1] 范围
                self.X[v][i] = np.clip(self.X[v][i], 0, 1)
        pass

    def addConflict(self, index, ratio):
        records = dict()
        for c in range(self.num_classes):
            i = np.where(self.Y == c)[0][0]
            temp = dict()
            for v in range(self.num_views):
                temp[v] = self.X[v][i]
            records[c] = temp
        selects = np.random.choice(index, size=int(ratio * len(index)), replace=False)
        for i in selects:
            v = np.random.randint(self.num_views)
            self.X[v][i] = records[(self.Y[i] + 1) % self.num_classes][v]
        pass

    def addFGSM(self, model, index, epsilon=0.1, device='cpu', num_views_attack=None):
        """
        添加 FGSM (Fast Gradient Sign Method) 对抗攻击 - 无目标攻击
        使用EDL损失函数
        目标：最大化损失，使模型预测错误
        
        Args:
            model: 训练好的模型
            index: 要攻击的样本索引
            epsilon: 扰动强度
            device: 计算设备
            num_views_attack: 每个样本攻击的视图数量（None表示攻击所有视图，int表示固定数量）
        """
        model.eval()
        for i in index:
            # 确定要攻击的视图
            if num_views_attack is None:
                views_to_attack = list(range(self.num_views))
            else:
                num_views_to_attack = min(num_views_attack, self.num_views)
                views_to_attack = np.random.choice(self.num_views, size=num_views_to_attack, replace=False).tolist()
            
            data = dict()
            for v in range(self.num_views):
                if v in views_to_attack:
                    data[v] = torch.tensor(self.X[v][i:i+1], dtype=torch.float32, device=device, requires_grad=True)
                else:
                    data[v] = torch.tensor(self.X[v][i:i+1], dtype=torch.float32, device=device, requires_grad=False)
            
            target = torch.tensor([self.Y[i]], dtype=torch.long, device=device)
            
            # 前向传播
            evidences, evidence_a, diss = model(data, target, 1)
            
            # 使用EDL损失函数（与训练时一致）
            target_onehot = F.one_hot(target, self.num_classes).float()
            alpha_a = evidence_a + 1
            S = torch.sum(alpha_a, dim=1, keepdim=True)
            
            # EDL的主要损失项：Σ y_k * (ψ(S) - ψ(α_k))
            # 我们要最大化这个损失（让模型预测错误）
            loss = torch.sum(target_onehot * (torch.digamma(S) - torch.digamma(alpha_a)))
            
            # 反向传播获取梯度
            loss.backward()
            
            # 只对选定的视图添加对抗扰动
            for v in views_to_attack:
                if data[v].grad is not None:
                    # FGSM: x_adv = x + epsilon * sign(grad_x(Loss))
                    # 沿着梯度方向（增大损失的方向）添加扰动
                    perturbation = epsilon * data[v].grad.sign()
                    adv_data = data[v] + perturbation
                    # 裁剪到 [0, 1] 范围
                    adv_data = torch.clamp(adv_data, 0, 1)
                    self.X[v][i] = adv_data.detach().cpu().numpy().squeeze()
        
        model.train()
        pass

    def addTGSM(self, model, index, epsilon=0.1, alpha=0.01, num_iter=10, device='cpu', num_views_attack=None):
        """
        添加 TGSM (Iterative FGSM) 对抗攻击 - 无目标攻击
        使用EDL损失函数
        目标：通过多次迭代最大化损失，使模型预测错误
        
        Args:
            model: 训练好的模型
            index: 要攻击的样本索引
            epsilon: 总扰动强度（L∞范数约束）
            alpha: 每次迭代的步长
            num_iter: 迭代次数
            device: 计算设备
            num_views_attack: 每个样本攻击的视图数量（None表示攻击所有视图，int表示固定数量）
        """
        model.eval()
        for i in index:
            # 确定要攻击的视图
            if num_views_attack is None:
                views_to_attack = list(range(self.num_views))
            else:
                num_views_to_attack = min(num_views_attack, self.num_views)
                views_to_attack = np.random.choice(self.num_views, size=num_views_to_attack, replace=False).tolist()
            
            # 保存原始数据
            original_data = dict()
            for v in range(self.num_views):
                original_data[v] = torch.tensor(self.X[v][i:i+1], dtype=torch.float32, device=device)
            
            # 初始化对抗样本
            adv_data = dict()
            for v in range(self.num_views):
                if v in views_to_attack:
                    adv_data[v] = original_data[v].clone().detach().requires_grad_(True)
                else:
                    adv_data[v] = original_data[v].clone().detach().requires_grad_(False)
            
            target = torch.tensor([self.Y[i]], dtype=torch.long, device=device)
            
            # 迭代攻击
            for _ in range(num_iter):
                for v in views_to_attack:
                    if adv_data[v].grad is not None:
                        adv_data[v].grad.zero_()
                
                # 前向传播
                evidences, evidence_a, diss = model(adv_data, target, 1)
                
                # 使用EDL损失函数
                target_onehot = F.one_hot(target, self.num_classes).float()
                alpha_a = evidence_a + 1
                S = torch.sum(alpha_a, dim=1, keepdim=True)
                
                # EDL的主要损失项
                loss = torch.sum(target_onehot * (torch.digamma(S) - torch.digamma(alpha_a)))
                
                # 反向传播
                loss.backward()
                
                # 更新对抗样本（只更新选定的视图）
                for v in views_to_attack:
                    if adv_data[v].grad is not None:
                        # 沿着梯度方向（增大损失的方向）添加扰动
                        perturbation = alpha * adv_data[v].grad.sign()
                        adv_data[v] = adv_data[v].detach() + perturbation
                        
                        # 投影到 epsilon 球内（L∞约束）
                        delta = adv_data[v] - original_data[v]
                        delta = torch.clamp(delta, -epsilon, epsilon)
                        adv_data[v] = original_data[v] + delta
                        
                        # 裁剪到 [0, 1] 范围
                        adv_data[v] = torch.clamp(adv_data[v], 0, 1)
                        adv_data[v].requires_grad_(True)
            
            # 保存对抗样本
            for v in views_to_attack:
                self.X[v][i] = adv_data[v].detach().cpu().numpy().squeeze()
        
        model.train()
        pass


def HandWritten():
    # dims of views: 240 76 216 47 64 6
    data_path = "data/handwritten.mat"
    data = sio.loadmat(data_path)
    data_X = data['X'][0]
    data_Y = data['Y']
    return MultiViewDataset("HandWritten", data_X, data_Y)


def Scene():
    # dims of views: 20 59 40
    data_path = "data/scene15_mtv.mat"
    data = sio.loadmat(data_path)
    data_X = data['X'][0]
    data_Y = data['gt']
    for v in range(len(data_X)):
        data_X[v] = data_X[v].T
    return MultiViewDataset("Scene", data_X, data_Y)


def PIE():
    # dims of views: 484 256 279
    data_path = "data/PIE_face_10.mat"
    data = sio.loadmat(data_path)
    data_X = data['X'][0]
    data_Y = data['gt']
    for v in range(len(data_X)):
        data_X[v] = data_X[v].T
    return MultiViewDataset("PIE", data_X, data_Y)

def CUB():
    # dims of views: 1024 512
    data_path = "data/CUB.mat"
    data = sio.loadmat(data_path)
    data_X = data['X'][0]
    data_Y = data['Y']
    for v in range(len(data_X)):
        data_X[v] = data_X[v].T
    return MultiViewDataset("CUB", data_X, data_Y)

def Caltech101():
    # dims of views: 484 256 279
    data_path = "data/Caltech101_Raw_Uncompressed.mat"
    data = sio.loadmat(data_path)
    data_X1 = data['X1']
    data_X2 = data['X2']
    data_X = [data_X1, data_X2]
    data_X = [x.T for x in data_X]
    data_X = np.array(data_X, dtype=object)
    data_Y = data['Y']
    return MultiViewDataset("C101", data_X, data_Y)

def Fashion():
    # dims of views: 64 10 324 168
    data_path = "data/fashion.mat"
    data = sio.loadmat(data_path)
    data_X = data['X'][0]
    data_Y = data['Y']
    return MultiViewDataset("MNIST", data_X, data_Y)
