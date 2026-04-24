import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
import math
import time
import matplotlib.pyplot as plt
import seaborn as sns

class MultiScaleFeatureExtractor(nn.Module):
    def __init__(self, in_channels=8, embed_dim=128):
        super().__init__()
        self.conv16 = nn.Conv1d(in_channels, 16, kernel_size=16, padding=8)
        self.conv32 = nn.Conv1d(in_channels, 16, kernel_size=32, padding=16)
        self.conv64 = nn.Conv1d(in_channels, 16, kernel_size=64, padding=32)
        self.bn = nn.BatchNorm1d(48)
        self.pool = nn.MaxPool1d(kernel_size=4, stride=4)
        self.depthwise = nn.Conv1d(48, 48, kernel_size=3, groups=48, padding=1)
        self.pointwise = nn.Conv1d(48, embed_dim, kernel_size=1)
        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x):
        x16 = self.conv16(x)[:, :, :-1]
        x32 = self.conv32(x)[:, :, :-1]
        x64 = self.conv64(x)[:, :, :-1]
        out = torch.cat([x16, x32, x64], dim=1)
        out = self.pool(F.relu(self.bn(out)))
        out = F.relu(self.depthwise(out))
        out = F.relu(self.pointwise(out))
        return self.global_pool(out).squeeze(-1)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=20):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class YogaNetV2_Transformer(nn.Module):
    def __init__(self, seq_len=5, eeg_channels=8, ppg_dim=3, embed_dim=128, num_classes=4):
        super().__init__()
        self.embed_dim = embed_dim
        self.epoch_encoder = MultiScaleFeatureExtractor(in_channels=eeg_channels, embed_dim=embed_dim)
        self.ppg_proj = nn.Linear(ppg_dim, embed_dim)
        self.pos_encoder = PositionalEncoding(d_model=embed_dim * 2)
        self.mha = nn.MultiheadAttention(embed_dim=embed_dim * 2, num_heads=4, batch_first=True)
        self.norm1 = nn.LayerNorm(embed_dim * 2)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim * 2, 512),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(512, embed_dim * 2)
        )
        self.norm2 = nn.LayerNorm(embed_dim * 2)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim * 2, 64),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes)
        )

    def forward(self, eeg_seq, ppg_seq, return_attn=False):
        B, S, C, T = eeg_seq.shape
        eeg_flat = eeg_seq.view(B * S, C, T)
        eeg_embeds = self.epoch_encoder(eeg_flat).view(B, S, self.embed_dim)
        ppg_embeds = F.gelu(self.ppg_proj(ppg_seq))
        fused_embeds = torch.cat([eeg_embeds, ppg_embeds], dim=-1)
        seq_embeds = self.pos_encoder(fused_embeds)
        attn_out, attn_weights = self.mha(seq_embeds, seq_embeds, seq_embeds, need_weights=True)
        seq_embeds = self.norm1(seq_embeds + attn_out)
        ffn_out = self.ffn(seq_embeds)
        memory = self.norm2(seq_embeds + ffn_out)
        logits = self.classifier(memory[:, -1, :])
        
        if return_attn:
            return logits, attn_weights
        return logits

def generate_physiologic_data(num_samples=2000):
    time_points = np.linspace(0, 4, 2048)
    eeg_data = np.zeros((num_samples, 8, 2048), dtype=np.float32)
    ppg_data = np.zeros((num_samples, 3), dtype=np.float32)
    labels = np.zeros(num_samples, dtype=np.int64)
    
    for i in range(num_samples):
        if i > 0 and np.random.rand() > 0.2:
            state = labels[i-1]
        else:
            state = np.random.randint(0, 4)
        labels[i] = state
        noise = np.random.normal(0, 0.5, (8, 2048))
        if state == 0:
            wave = np.sin(2 * np.pi * 20 * time_points)
        elif state == 1:
            wave = np.sin(2 * np.pi * 6 * time_points)
        elif state == 2:
            wave = 3.0 * np.sin(2 * np.pi * 2 * time_points)
        elif state == 3:
            wave = np.sin(2 * np.pi * 45 * time_points)
            
        for ch in range(8):
            eeg_data[i, ch, :] = wave + noise[ch]
            
        if state == 2:
            ppg_data[i] = [55.0 + np.random.randn(), 1.1, 0.8]
        else:
            ppg_data[i] = [75.0 + np.random.randn(), 0.8, 1.0]

    return eeg_data, ppg_data, labels

class YogaNetDataset(Dataset):
    def __init__(self, eeg_data, ppg_data, labels, seq_len=5):
        self.eeg_data = torch.FloatTensor(eeg_data)
        self.ppg_data = torch.FloatTensor(ppg_data)
        self.labels = torch.LongTensor(labels)
        self.seq_len = seq_len

    def __len__(self):
        return len(self.labels) - self.seq_len + 1

    def __getitem__(self, idx):
        eeg_seq = self.eeg_data[idx : idx + self.seq_len]
        ppg_seq = self.ppg_data[idx : idx + self.seq_len]
        target = self.labels[idx + self.seq_len - 1]
        return eeg_seq, ppg_seq, target

def train_one_epoch(model, dataloader, criterion, optimizer, scaler, device):
    model.train()
    running_loss = 0.0
    for eeg, ppg, targets in dataloader:
        eeg, ppg, targets = eeg.to(device), ppg.to(device), targets.to(device)
        optimizer.zero_grad()
        with autocast(device_type=device.type):
            logits = model(eeg, ppg)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        scaler.step(optimizer)
        scaler.update()
        running_loss += loss.item()
    return running_loss / len(dataloader)

def evaluate_model(model, dataloader, criterion, device, return_preds=False):
    model.eval()
    val_loss = 0.0
    all_preds, all_targets = [], []
    with torch.no_grad():
        for eeg, ppg, targets in dataloader:
            eeg, ppg, targets = eeg.to(device), ppg.to(device), targets.to(device)
            with autocast(device_type=device.type):
                logits = model(eeg, ppg)
                loss = criterion(logits, targets)
            val_loss += loss.item()
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
    acc = accuracy_score(all_targets, all_preds)
    f1 = f1_score(all_targets, all_preds, average='macro')
    kappa = cohen_kappa_score(all_targets, all_preds)
    
    if return_preds:
        return val_loss / len(dataloader), acc, f1, kappa, all_targets, all_preds
    return val_loss / len(dataloader), acc, f1, kappa

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware Initialized. Running on: {device}")
    print("-" * 50)
    
    seq_length = 5
    num_total_samples = 3000
    
    raw_eeg, raw_ppg, raw_labels = generate_physiologic_data(num_samples=num_total_samples)
    split_idx = int(num_total_samples * 0.8)
    
    train_dataset = YogaNetDataset(raw_eeg[:split_idx], raw_ppg[:split_idx], raw_labels[:split_idx], seq_len=seq_length)
    val_dataset = YogaNetDataset(raw_eeg[split_idx:], raw_ppg[split_idx:], raw_labels[split_idx:], seq_len=seq_length)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2, pin_memory=True)
    
    model = YogaNetV2_Transformer(seq_len=seq_length).to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"YogaNet-V2 Transformer Initialized. Total Parameters: {total_params:,}")
    print("-" * 50)
    
    class_weights = torch.FloatTensor([1.0, 1.2, 1.2, 3.0]).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = GradScaler(device.type)
    
    epochs = 10
    train_losses, val_losses = [], []
    
    print("\nStarting Training Convergence Test...")
    
    for epoch in range(epochs):
        start_time = time.time()
        
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device)
        val_loss, val_acc, val_f1, val_kappa = evaluate_model(model, val_loader, criterion, device)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        epoch_time = time.time() - start_time
        
        print(f"Epoch [{epoch+1:02d}/{epochs}] | Time: {epoch_time:.1f}s | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc:.4f} | Val Kappa: {val_kappa:.4f}")
        
    print("-" * 50)
    print("Pipeline Execution Complete. Generating visualizations...")
    
    _, _, _, _, final_targets, final_preds = evaluate_model(model, val_loader, criterion, device, return_preds=True)
    
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(18, 5))
    
    ax1 = fig.add_subplot(1, 3, 1)
    ax1.plot(range(1, epochs+1), train_losses, label='Train Loss', color='cyan', marker='o')
    ax1.plot(range(1, epochs+1), val_losses, label='Val Loss', color='magenta', marker='o')
    ax1.set_title('YogaNet-V2 Convergence Curve')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True, alpha=0.2)

    ax2 = fig.add_subplot(1, 3, 2)
    cm = confusion_matrix(final_targets, final_preds)
    classes = ['Jagrat', 'Swapna', 'Sushupti', 'Turiya']
    sns.heatmap(cm, annot=True, fmt='d', cmap='magma', xticklabels=classes, yticklabels=classes, ax=ax2)
    ax2.set_title('Validation Confusion Matrix')
    ax2.set_xlabel('Predicted State')
    ax2.set_ylabel('Actual State')

    ax3 = fig.add_subplot(1, 3, 3)
    model.eval()
    with torch.no_grad():
        sample_eeg, sample_ppg, _ = next(iter(val_loader))
        sample_eeg, sample_ppg = sample_eeg.to(device), sample_ppg.to(device)
        with autocast(device_type=device.type):
            _, attn_weights = model(sample_eeg, sample_ppg, return_attn=True)
        mean_attn = attn_weights[0].cpu().numpy()
        
    sns.heatmap(mean_attn, annot=True, cmap='viridis', 
                xticklabels=[f'Epoch {i}' for i in range(1, 6)], 
                yticklabels=[f'Epoch {i}' for i in range(1, 6)], ax=ax3)
    ax3.set_title('Self-Attention Weights (Sequence Window)')
    ax3.set_xlabel('Key Epochs')
    ax3.set_ylabel('Query Epochs')

    plt.tight_layout()
    plt.show()
