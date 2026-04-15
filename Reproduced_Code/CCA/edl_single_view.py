import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from data import Fashion
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子
def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

# ==================== EDL模型 ====================
class EDLNet(nn.Module):
    def __init__(self, input_dim, hidden_dims, num_classes):
        super(EDLNet, self).__init__()
        layers = []
        prev_dim = input_dim
        
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            prev_dim = h_dim
        
        # 输出层：输出evidence
        layers.append(nn.Linear(prev_dim, num_classes))
        
        self.network = nn.Sequential(*layers)
        self.num_classes = num_classes
    
    def forward(self, x):
        # 输出evidence（非负）
        evidence = F.relu(self.network(x))
        # alpha = evidence + 1
        alpha = evidence + 1
        return evidence, alpha


def kl_divergence(alpha, num_classes, device):
    """
    计算KL散度：KL(Dir(alpha) || Dir(1))
    """
    beta = torch.ones([1, num_classes], dtype=torch.float32, device=device)
    S_alpha = torch.sum(alpha, dim=1, keepdim=True)
    S_beta = torch.sum(beta, dim=1, keepdim=True)
    
    lnB = torch.lgamma(S_alpha) - torch.sum(torch.lgamma(alpha), dim=1, keepdim=True)
    lnB_uni = torch.sum(torch.lgamma(beta), dim=1, keepdim=True) - torch.lgamma(S_beta)
    
    dg0 = torch.digamma(S_alpha)
    dg1 = torch.digamma(alpha)
    
    kl = torch.sum((alpha - beta) * (dg1 - dg0), dim=1, keepdim=True) + lnB + lnB_uni
    return kl


def edl_loss(output, target, epoch, num_classes, annealing_step, device):
    """
    EDL损失函数
    """
    evidence, alpha = output
    S = torch.sum(alpha, dim=1, keepdim=True)
    
    # 转换为one-hot
    target_onehot = F.one_hot(target, num_classes).float()
    
    # 主要损失：交叉熵损失（基于Dirichlet分布的期望）
    # L_CE = Σ y_k * (ψ(S) - ψ(α_k))
    A = torch.sum(target_onehot * (torch.digamma(S) - torch.digamma(alpha)), dim=1, keepdim=True)
    
    # KL散度（正则化项）
    annealing_coef = torch.min(
        torch.tensor(1.0, dtype=torch.float32),
        torch.tensor(epoch / annealing_step, dtype=torch.float32)
    )
    
    kl_alpha = (alpha - 1) * (1 - target_onehot) + 1
    kl_div = annealing_coef * kl_divergence(kl_alpha, num_classes, device)
    
    return torch.mean(A + kl_div)


class EDLClassifier:
    def __init__(self, input_dim, num_classes, hidden_dims=[256, 128], 
                 epochs=100, batch_size=64, lr=0.001, device='cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model = EDLNet(input_dim, hidden_dims, num_classes).to(self.device)
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.num_classes = num_classes
        self.annealing_step = 10
        
    def fit(self, X_train, y_train, verbose=False):
        """训练EDL模型"""
        # 转换为tensor
        X_tensor = torch.FloatTensor(X_train)
        y_tensor = torch.LongTensor(y_train)
        
        train_dataset = TensorDataset(X_tensor, y_tensor)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-5)
        
        self.model.train()
        for epoch in range(self.epochs):
            total_loss = 0
            for batch_x, batch_y in train_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                output = self.model(batch_x)
                loss = edl_loss(output, batch_y, epoch, self.num_classes, 
                              self.annealing_step, self.device)
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
            
            if verbose and (epoch + 1) % 20 == 0:
                avg_loss = total_loss / len(train_loader)
                print(f'    Epoch [{epoch+1}/{self.epochs}], Loss: {avg_loss:.4f}')
        
        return self
    
    def predict(self, X_test):
        """预测"""
        X_tensor = torch.FloatTensor(X_test).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            evidence, alpha = self.model(X_tensor)
            # 预测：选择alpha最大的类别
            predictions = torch.argmax(alpha, dim=1)
        
        return predictions.cpu().numpy()
    
    def predict_with_uncertainty(self, X_test):
        """预测并返回不确定性"""
        X_tensor = torch.FloatTensor(X_test).to(self.device)
        
        self.model.eval()
        with torch.no_grad():
            evidence, alpha = self.model(X_tensor)
            S = torch.sum(alpha, dim=1, keepdim=True)
            
            # 预测概率
            prob = alpha / S
            
            # 不确定性：u = K / S (K是类别数)
            uncertainty = self.num_classes / S
            
            predictions = torch.argmax(alpha, dim=1)
        
        return predictions.cpu().numpy(), prob.cpu().numpy(), uncertainty.cpu().numpy()


# ==================== 主函数 ====================
def run_single_experiment(X_view, y, view_idx, random_state, num_classes, verbose=False):
    """运行单次实验"""
    # 划分训练集和测试集（8:2）
    X_train, X_test, y_train, y_test = train_test_split(
        X_view, y, test_size=0.2, random_state=random_state, stratify=y
    )
    
    input_dim = X_view.shape[1]
    
    # 训练EDL模型
    edl_model = EDLClassifier(
        input_dim=input_dim,
        num_classes=num_classes,
        hidden_dims=[256, 128],
        epochs=100,
        batch_size=64,
        lr=0.001
    )
    
    edl_model.fit(X_train, y_train, verbose=verbose)
    
    # 预测
    y_pred = edl_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    return accuracy


def main():
    print("=" * 70)
    print("EDL单视图分类实验 - Fashion数据集")
    print("=" * 70)
    
    # 加载Fashion数据集
    print("\n加载Fashion数据集...")
    dataset = Fashion()
    
    # 准备数据
    X_views = []
    for v in range(dataset.num_views):
        X_views.append(dataset.X[v])
    y = dataset.Y
    num_classes = dataset.num_classes
    
    print(f"数据集信息:")
    print(f"  样本数: {len(y)}")
    print(f"  类别数: {num_classes}")
    print(f"  视图数: {dataset.num_views}")
    for i, x in enumerate(X_views):
        print(f"  视图{i+1}维度: {x.shape[1]}")
    
    # 进行5次实验
    n_experiments = 5
    all_results = {f'View{i+1}': [] for i in range(dataset.num_views)}
    
    print(f"\n开始进行 {n_experiments} 次实验...")
    print("=" * 70)
    
    for exp_idx in range(n_experiments):
        print(f"\n实验 {exp_idx+1}/{n_experiments}:")
        random_state = 42 + exp_idx
        set_seed(random_state)
        
        for view_idx in range(dataset.num_views):
            print(f"  训练视图{view_idx+1}...")
            accuracy = run_single_experiment(
                X_views[view_idx], y, view_idx, random_state, num_classes,
                verbose=(exp_idx == 0)  # 只在第一次实验时显示详细信息
            )
            all_results[f'View{view_idx+1}'].append(accuracy)
            print(f"    视图{view_idx+1} 准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # 计算均值和标准差
    print("\n" + "=" * 70)
    print("实验结果统计（5次实验）")
    print("=" * 70)
    print(f"{'视图':<10} {'维度':<10} {'均值':<20} {'标准差':<20}")
    print("-" * 70)
    
    for view_idx in range(dataset.num_views):
        view_name = f'View{view_idx+1}'
        view_dim = X_views[view_idx].shape[1]
        mean_acc = np.mean(all_results[view_name])
        std_acc = np.std(all_results[view_name])
        print(f"{view_name:<10} {view_dim:<10} {mean_acc:.4f} ({mean_acc*100:.2f}%)   {std_acc:.4f} ({std_acc*100:.2f}%)")
    
    print("=" * 70)
    
    # 详细结果
    print("\n详细结果:")
    for view_idx in range(dataset.num_views):
        view_name = f'View{view_idx+1}'
        print(f"\n{view_name} (维度: {X_views[view_idx].shape[1]}):")
        for i, acc in enumerate(all_results[view_name], 1):
            print(f"  实验{i}: {acc:.4f} ({acc*100:.2f}%)")
        print(f"  均值: {np.mean(all_results[view_name]):.4f}")
        print(f"  标准差: {np.std(all_results[view_name]):.4f}")
    
    # 找出最佳视图
    print("\n" + "=" * 70)
    mean_accuracies = {view: np.mean(all_results[view]) for view in all_results}
    best_view = max(mean_accuracies, key=mean_accuracies.get)
    best_acc = mean_accuracies[best_view]
    print(f"最佳视图: {best_view} (均值准确率: {best_acc:.4f} / {best_acc*100:.2f}%)")
    print("=" * 70)


if __name__ == "__main__":
    main()
