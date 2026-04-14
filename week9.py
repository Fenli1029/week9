import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import cv2
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# ========================  1. 只改这里！填入你要测试的图片名 ========================
YOUR_TEST_IMAGE_NAME =r"C:\Users\lenovo\Desktop\DIV2K_train_HR\DIV2K_train_HR\0001.png"# 👈 例如：0001.png, 0012.png...
# =====================================================================================

# ========================  2. 填你的 DIV2K 路径（训练集） ========================
YOUR_DIV2K_PATH = r"C:\Users\lenovo\Desktop\DIV2K_train_HR\DIV2K_train_HR"
# =====================================================================================

# ======================== 1. DIV2K 数据集（训练用） ========================
class DIV2KDataset(Dataset):
    def __init__(self, root_dir, sigma=25):
        self.root_dir = root_dir
        self.file_list = [f for f in os.listdir(root_dir) if f.endswith(('png', 'jpg', 'jpeg'))]
        self.sigma = sigma / 255.0

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.file_list[idx])
        img = Image.open(img_path).convert('RGB').resize((128, 128))
        clean = np.array(img).astype(np.float32) / 255.0
        clean = torch.from_numpy(clean).permute(2, 0, 1)
        noisy = clean + torch.randn_like(clean) * self.sigma
        noisy = torch.clamp(noisy, 0, 1)
        return noisy, clean

# ======================== 2. N2N 邻居掩码 ========================
def generate_mask_pair(img):
    B, C, H, W = img.shape
    mask1 = torch.zeros_like(img)
    mask2 = torch.zeros_like(img)
    mask1[:, :, ::2, ::2] = 1
    mask1[:, :, 1::2, 1::2] = 1
    mask2[:, :, ::2, 1::2] = 1
    mask2[:, :, 1::2, ::2] = 1
    return mask1, mask2

# ======================== 3. UNet 网络 ========================
class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.dec1 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.dec2 = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(x1)
        x = self.dec1(x2)
        x = self.dec2(x + x1)
        return x

# ======================== 4. N2N 损失 ========================
def n2n_loss(net, noisy):
    mask1, mask2 = generate_mask_pair(noisy)
    noisy1 = noisy * mask1
    noisy2 = noisy * mask2
    pred1 = net(noisy1) * mask2
    pred2 = net(noisy2) * mask1
    loss_rec = torch.mean((pred1 - noisy2)**2 + (pred2 - noisy1)**2)
    pred_full = net(noisy)
    loss_reg = torch.mean((pred_full - pred1 - pred2)**2)
    return loss_rec + 0.1 * loss_reg

# ======================== 5. 加载指定测试图片 ========================
def load_specific_test_image(root_dir, sigma, target_name):
    img_path = os.path.join(root_dir, target_name)
    img = Image.open(img_path).convert('RGB').resize((128, 128))
    clean = np.array(img).astype(np.float32) / 255.0
    clean = torch.from_numpy(clean).permute(2, 0, 1).unsqueeze(0)
    sigma_val = sigma / 255.0
    noisy = clean + torch.randn_like(clean) * sigma_val
    noisy = torch.clamp(noisy, 0, 1)
    return clean, noisy

# ======================== 6. 保存对比图 ========================
def save_comparison(clean, noisy, denoised, sigma, save_dir="results_n2n"):
    os.makedirs(save_dir, exist_ok=True)
    clean = clean.squeeze().cpu().permute(1, 2, 0).numpy()
    noisy = noisy.squeeze().cpu().permute(1, 2, 0).numpy()
    denoised = denoised.squeeze().cpu().permute(1, 2, 0).numpy()
    combined = np.hstack((clean, noisy, denoised))
    save_path = f"{save_dir}/sigma_{sigma}_fixed.png"
    cv2.imwrite(save_path, np.uint8(combined * 255))
    print(f"✅ 已生成固定图片对比图：{save_path}")

# ======================== 7. 训练函数 ========================
def train_one_sigma(sigma):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n===== 训练噪声强度 Sigma = {sigma} =====")

    dataset = DIV2KDataset(YOUR_DIV2K_PATH, sigma=sigma)
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    net = UNet().to(device)
    opt = optim.Adam(net.parameters(), lr=1e-4)

    for epoch in range(10):
        net.train()
        total_loss = 0
        for noisy, clean in dataloader:
            noisy, clean = noisy.to(device), clean.to(device)
            opt.zero_grad()
            loss = n2n_loss(net, noisy)
            loss.backward()
            opt.step()
            total_loss += loss.item()

        net.eval()
        with torch.no_grad():
            test_clean, test_noisy = load_specific_test_image(YOUR_DIV2K_PATH, sigma, YOUR_TEST_IMAGE_NAME)
            test_clean = test_clean.to(device)
            test_noisy = test_noisy.to(device)
            denoised = net(test_noisy).clamp(0, 1)

            clean_np = test_clean.squeeze().cpu().permute(1,2,0).numpy()
            denoised_np = denoised.squeeze().cpu().permute(1,2,0).numpy()

            p = psnr(clean_np, denoised_np, data_range=1)
            s = ssim(clean_np, denoised_np, data_range=1, channel_axis=-1, win_size=3)

        print(f"Sigma {sigma:2d} | Epoch {epoch:2d} | Loss {total_loss:.4f} | PSNR {p:.2f} | SSIM {s:.4f}")

    save_comparison(test_clean, test_noisy, denoised, sigma)

# ======================== 主程序 ========================
if __name__ == "__main__":
    sigma_list = [10, 25, 50, 75]
    for sigma in sigma_list:
        train_one_sigma(sigma)
    print("\n🎉 全部训练完成！")