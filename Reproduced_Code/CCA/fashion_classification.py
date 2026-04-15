import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.cross_decomposition import CCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from data import Fashion
import warnings
warnings.filterwarnings('ignore')

# 设置随机种子
np.random.seed(42)
torch.manual_seed(42)

# ==================== CCA (Canonical Correlation Analysis) ====================
class CCAClassifier:
    def __init__(self, n_components=10):
        self.n_components = n_components
        self.cca_models = []
        self.classifier = None
        
    def fit(self, X_views, y):
        """
        训练CCA模型
        X_views: list of arrays, 每个视图的数据
        y: 标签
        """
        # 对每对视图进行CCA
        n_views = len(X_views)
        cca_features = []
        
        # 使用第一个视图作为参考，与其他视图做CCA
        for i in range(1, n_views):
            cca = CCA(n_components=min(self.n_components, 
                                      X_views[0].shape[1], 
                                      X_views[i].shape[1]))
            X_c, Y_c = cca.fit_transform(X_views[0], X_views[i])
            self.cca_models.append(cca)
            cca_features.append(X_c)
            cca_features.append(Y_c)
        
        # 拼接所有CCA特征
        X_combined = np.hstack(cca_features)
        
        # 训练分类器
        self.classifier = SVC(kernel='rbf', C=1.0, gamma='scale')
        self.classifier.fit(X_combined, y)
        
        return self
    
    def predict(self, X_views):
        """预测"""
        cca_features = []
        for i, cca in enumerate(self.cca_models):
            X_c, Y_c = cca.transform(X_views[0], X_views[i+1])
            cca_features.append(X_c)
            cca_features.append(Y_c)
        
        X_combined = np.hstack(cca_features)
        return self.classifier.predict(X_combined)


# ==================== DCCAE (Deep Canonical Correlation Autoencoder) ====================
class View_Encoder(nn.Module):
    def __init__(self, input_dim, hidden_dims, latent_dim):
        super(View_Encoder, self).__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(h_dim))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.encoder(x)

class View_Decoder(nn.Module):
    def __init__(self, latent_dim, hidden_dims, output_dim):
        super(View_Decoder, self).__init__()
        layers = []
        prev_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            layers.append(nn.Linear(prev_dim, h_dim))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(h_dim))
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, output_dim))
        layers.append(nn.Sigmoid())
        self.decoder = nn.Sequential(*layers)
    
    def forward(self, z):
        return self.decoder(z)

class DCCAE(nn.Module):
    def __init__(self, input_dims, hidden_dims, latent_dim):
        super(DCCAE, self).__init__()
        self.n_views = len(input_dims)
        self.encoders = nn.ModuleList([
            View_Encoder(input_dims[i], hidden_dims, latent_dim) 
            for i in range(self.n_views)
        ])
        self.decoders = nn.ModuleList([
            View_Decoder(latent_dim, hidden_dims, input_dims[i]) 
            for i in range(self.n_views)
        ])
    
    def forward(self, x_views):
        # 编码
        z_views = [self.encoders[i](x_views[i]) for i in range(self.n_views)]
        # 解码
        x_recon = [self.decoders[i](z_views[i]) for i in range(self.n_views)]
        return z_views, x_recon

class DCCAEClassifier:
    def __init__(self, input_dims, hidden_dims=[128, 64], latent_dim=32, 
                 epochs=50, lr=0.001, device='cuda'):
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.model = DCCAE(input_dims, hidden_dims, latent_dim).to(self.device)
        self.epochs = epochs
        self.lr = lr
        self.classifier = None
        
    def cca_loss(self, z1, z2):
        """计算CCA损失"""
        # 中心化
        z1_mean = z1.mean(dim=0, keepdim=True)
        z2_mean = z2.mean(dim=0, keepdim=True)
        z1_centered = z1 - z1_mean
        z2_centered = z2 - z2_mean
        
        # 计算协方差矩阵
        n = z1.shape[0]
        cov_z1z2 = (z1_centered.T @ z2_centered) / (n - 1)
        cov_z1z1 = (z1_centered.T @ z1_centered) / (n - 1) + 1e-4 * torch.eye(z1.shape[1]).to(self.device)
        cov_z2z2 = (z2_centered.T @ z2_centered) / (n - 1) + 1e-4 * torch.eye(z2.shape[1]).to(self.device)
        
        # CCA目标：最大化相关性
        loss = -torch.trace(torch.linalg.solve(cov_z1z1, cov_z1z2) @ 
                           torch.linalg.solve(cov_z2z2, cov_z1z2.T))
        return loss
    
    def fit(self, X_views, y):
        """训练DCCAE"""
        # 转换为tensor
        X_tensors = [torch.FloatTensor(X_views[i]).to(self.device) 
                     for i in range(len(X_views))]
        
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        criterion_recon = nn.MSELoss()
        
        self.model.train()
        for epoch in range(self.epochs):
            optimizer.zero_grad()
            
            z_views, x_recon = self.model(X_tensors)
            
            # 重构损失
            recon_loss = sum([criterion_recon(x_recon[i], X_tensors[i]) 
                            for i in range(len(X_tensors))])
            
            # CCA损失（对所有视图对）
            cca_loss_total = 0
            count = 0
            for i in range(len(z_views)):
                for j in range(i+1, len(z_views)):
                    cca_loss_total += self.cca_loss(z_views[i], z_views[j])
                    count += 1
            cca_loss_total = cca_loss_total / count if count > 0 else 0
            
            # 总损失
            loss = recon_loss + 0.1 * cca_loss_total
            
            loss.backward()
            optimizer.step()
            
            if (epoch + 1) % 10 == 0:
                print(f'Epoch [{epoch+1}/{self.epochs}], Loss: {loss.item():.4f}')
        
        # 提取特征并训练分类器
        self.model.eval()
        with torch.no_grad():
            z_views, _ = self.model(X_tensors)
            # 拼接所有视图的潜在表示
            z_combined = torch.cat(z_views, dim=1).cpu().numpy()
        
        self.classifier = SVC(kernel='rbf', C=1.0, gamma='scale')
        self.classifier.fit(z_combined, y)
        
        return self
    
    def predict(self, X_views):
        """预测"""
        X_tensors = [torch.FloatTensor(X_views[i]).to(self.device) 
                     for i in range(len(X_views))]
        
        self.model.eval()
        with torch.no_grad():
            z_views, _ = self.model(X_tensors)
            z_combined = torch.cat(z_views, dim=1).cpu().numpy()
        
        return self.classifier.predict(z_combined)


# ==================== BCCA (Bayesian CCA) ====================
class BCCAClassifier:
    def __init__(self, n_components=10, max_iter=100):
        self.n_components = n_components
        self.max_iter = max_iter
        self.W_views = []  # 每个视图的投影矩阵
        self.classifier = None
        
    def fit(self, X_views, y):
        """
        训练BCCA模型（简化版贝叶斯CCA）
        使用EM算法估计参数
        """
        n_views = len(X_views)
        n_samples = X_views[0].shape[0]
        
        # 初始化投影矩阵
        self.W_views = []
        for i in range(n_views):
            d_i = X_views[i].shape[1]
            W_i = np.random.randn(d_i, self.n_components) * 0.01
            self.W_views.append(W_i)
        
        # EM迭代
        for iteration in range(self.max_iter):
            # E步：估计潜在变量
            Z_list = []
            for i in range(n_views):
                Z_i = X_views[i] @ self.W_views[i]
                Z_list.append(Z_i)
            
            # 平均所有视图的潜在表示
            Z_mean = np.mean(Z_list, axis=0)
            
            # M步：更新投影矩阵
            for i in range(n_views):
                # 使用最小二乘法更新W_i
                # X_i ≈ Z_mean @ W_i.T
                # W_i.T = (Z_mean.T @ Z_mean)^{-1} @ Z_mean.T @ X_i
                ZtZ = Z_mean.T @ Z_mean + 1e-4 * np.eye(self.n_components)
                self.W_views[i] = np.linalg.solve(ZtZ, Z_mean.T @ X_views[i]).T
            
            if (iteration + 1) % 20 == 0:
                # 计算重构误差
                recon_error = 0
                for i in range(n_views):
                    X_recon = Z_mean @ self.W_views[i].T
                    recon_error += np.mean((X_views[i] - X_recon) ** 2)
                print(f'BCCA Iteration [{iteration+1}/{self.max_iter}], Recon Error: {recon_error:.4f}')
        
        # 提取最终特征
        Z_list = []
        for i in range(n_views):
            Z_i = X_views[i] @ self.W_views[i]
            Z_list.append(Z_i)
        Z_combined = np.hstack(Z_list)
        
        # 训练分类器
        self.classifier = SVC(kernel='rbf', C=1.0, gamma='scale')
        self.classifier.fit(Z_combined, y)
        
        return self
    
    def predict(self, X_views):
        """预测"""
        Z_list = []
        for i in range(len(X_views)):
            Z_i = X_views[i] @ self.W_views[i]
            Z_list.append(Z_i)
        Z_combined = np.hstack(Z_list)
        
        return self.classifier.predict(Z_combined)


# ==================== 主函数 ====================
def run_single_experiment(X_views, y, random_state, input_dims):
    """运行单次实验"""
    # 划分训练集和测试集（8:2）
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=random_state, stratify=y)
    
    X_train = [x[train_idx] for x in X_views]
    X_test = [x[test_idx] for x in X_views]
    y_train = y[train_idx]
    y_test = y[test_idx]
    
    results = {}
    
    # CCA
    print(f"  运行 CCA...")
    cca_model = CCAClassifier(n_components=10)
    cca_model.fit(X_train, y_train)
    y_pred_cca = cca_model.predict(X_test)
    results['CCA'] = accuracy_score(y_test, y_pred_cca)
    
    # DCCAE
    print(f"  运行 DCCAE...")
    dccae_model = DCCAEClassifier(
        input_dims=input_dims,
        hidden_dims=[128, 64],
        latent_dim=32,
        epochs=50,
        lr=0.001
    )
    dccae_model.fit(X_train, y_train)
    y_pred_dccae = dccae_model.predict(X_test)
    results['DCCAE'] = accuracy_score(y_test, y_pred_dccae)
    
    # BCCA
    print(f"  运行 BCCA...")
    bcca_model = BCCAClassifier(n_components=10, max_iter=100)
    bcca_model.fit(X_train, y_train)
    y_pred_bcca = bcca_model.predict(X_test)
    results['BCCA'] = accuracy_score(y_test, y_pred_bcca)
    
    return results


def main():
    print("=" * 60)
    print("Fashion数据集多视图分类实验（5次重复实验）")
    print("=" * 60)
    
    # 加载Fashion数据集
    print("\n加载Fashion数据集...")
    dataset = Fashion()
    
    # 准备数据
    X_views = []
    for v in range(dataset.num_views):
        X_views.append(dataset.X[v])
    y = dataset.Y
    
    print(f"数据集信息:")
    print(f"  样本数: {len(y)}")
    print(f"  类别数: {dataset.num_classes}")
    print(f"  视图数: {dataset.num_views}")
    for i, x in enumerate(X_views):
        print(f"  视图{i+1}维度: {x.shape[1]}")
    
    input_dims = [x.shape[1] for x in X_views]
    
    # 进行5次实验
    n_experiments = 5
    all_results = {
        'CCA': [],
        'DCCAE': [],
        'BCCA': []
    }
    
    print(f"\n开始进行 {n_experiments} 次实验...")
    print("=" * 60)
    
    for i in range(n_experiments):
        print(f"\n实验 {i+1}/{n_experiments}:")
        random_state = 42 + i  # 使用不同的随机种子
        results = run_single_experiment(X_views, y, random_state, input_dims)
        
        for method, acc in results.items():
            all_results[method].append(acc)
            print(f"  {method}: {acc:.4f} ({acc*100:.2f}%)")
    
    # 计算均值和标准差
    print("\n" + "=" * 60)
    print("实验结果统计（5次实验）")
    print("=" * 60)
    print(f"{'方法':<10} {'均值':<15} {'标准差':<15}")
    print("-" * 60)
    
    for method in ['CCA', 'DCCAE', 'BCCA']:
        mean_acc = np.mean(all_results[method])
        std_acc = np.std(all_results[method])
        print(f"{method:<10} {mean_acc:.4f} ({mean_acc*100:.2f}%)  {std_acc:.4f} ({std_acc*100:.2f}%)")
    
    print("=" * 60)
    
    # 详细结果
    print("\n详细结果:")
    for method in ['CCA', 'DCCAE', 'BCCA']:
        print(f"\n{method}:")
        for i, acc in enumerate(all_results[method], 1):
            print(f"  实验{i}: {acc:.4f} ({acc*100:.2f}%)")
        print(f"  均值: {np.mean(all_results[method]):.4f}")
        print(f"  标准差: {np.std(all_results[method]):.4f}")


if __name__ == "__main__":
    main()
