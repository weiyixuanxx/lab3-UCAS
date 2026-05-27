"""
自动写诗 - 基于多层LSTM + 残差连接 + LayerNorm 的唐诗生成模型
Architecture: Embedding + LayerNorm + 3-layer LSTM with residual + Dropout + Linear
支持多卡 DDP 分布式训练 (torchrun --nproc_per_node=8)

与实验指导书区别:
  1. 3层LSTM (指导书用1层)
  2. 加入 LayerNorm 稳定训练
  3. 残差连接 (embedding dim == hidden dim 时直接加, 否则通过投影)
  4. Dropout 正则化
  5. 可学习的初始隐状态 (指导书用全零)
  6. 生成时支持 temperature + top-k 采样 (指导书用 greedy argmax)
  7. 余弦退火学习率 + 梯度裁剪 + AMP混合精度加速
  8. 8卡 DDP 分布式训练
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.amp import autocast, GradScaler
import time
import argparse


# ==================== 配置 ====================
class Config:
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "实验3：数据集tang.npz")
    model_save_path = "poetry_model.pth"

    # 模型超参数
    embedding_dim = 256
    hidden_dim = 256       # 与 embedding_dim 相同, 方便残差连接
    num_layers = 3         # 3层LSTM
    dropout = 0.3

    # 训练超参数
    batch_size = 128       # 每张卡的 batch size, 全局 = 128 * 8 = 1024
    epochs = 50
    lr = 2e-3
    weight_decay = 1e-4
    grad_clip = 5.0
    use_amp = True         # 混合精度

    # 生成超参数
    max_gen_len = 200
    temperature = 0.85
    top_k = 8
    num_lines = 8          # 生成句数 (以句号。为一句结束标志, 8=八句, 10=十句)


# ==================== DDP 工具 ====================
def setup_distributed():
    """初始化分布式环境, 由 torchrun 自动设置环境变量"""
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    else:
        # 单卡 fallback
        return 0, 0, 1


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank):
    return rank == 0


# ==================== 模型定义 ====================
class PoetryGenerator(nn.Module):
    """
    多层LSTM诗歌生成模型, 带残差连接和LayerNorm
    与指导书模型的核心区别:
      - 多层LSTM + 层间dropout
      - 残差连接: output = lstm_out + projected_input
      - LayerNorm 在 embedding 后和输出前
      - 可学习初始隐状态
    """

    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers, dropout=0.3):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Embedding + Norm
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=None)
        self.embed_norm = nn.LayerNorm(embed_dim)
        self.embed_drop = nn.Dropout(dropout)

        # 如果 embed_dim != hidden_dim, 需要投影层做残差
        if embed_dim != hidden_dim:
            self.input_proj = nn.Linear(embed_dim, hidden_dim, bias=False)
        else:
            self.input_proj = nn.Identity()

        # 多层LSTM
        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # 输出层: LayerNorm + Dropout + Linear
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.out_drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

        # 可学习初始隐状态
        self.h0 = nn.Parameter(torch.randn(num_layers, 1, hidden_dim) * 0.01)
        self.c0 = nn.Parameter(torch.randn(num_layers, 1, hidden_dim) * 0.01)

        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def _get_init_hidden(self, batch_size):
        """返回可学习的初始隐状态, 广播到 batch 维度"""
        h = self.h0.expand(-1, batch_size, -1).contiguous()
        c = self.c0.expand(-1, batch_size, -1).contiguous()
        return (h, c)

    def forward(self, x, hidden=None):
        """
        x: (batch, seq_len) LongTensor
        hidden: tuple of (h, c) or None
        Returns: logits (batch * seq_len, vocab_size), hidden
        """
        batch_size, seq_len = x.size()

        # Embedding + Norm + Dropout
        emb = self.embedding(x)                   # (batch, seq, embed_dim)
        emb = self.embed_norm(emb)
        emb = self.embed_drop(emb)

        # 初始隐状态
        if hidden is None:
            hidden = self._get_init_hidden(batch_size)

        # LSTM
        lstm_out, hidden = self.lstm(emb, hidden)  # (batch, seq, hidden_dim)

        # 残差连接: lstm_output + input_projection
        residual = self.input_proj(emb)            # (batch, seq, hidden_dim)
        out = lstm_out + residual

        # 输出层
        out = self.out_norm(out)
        out = self.out_drop(out)
        logits = self.fc(out)                      # (batch, seq, vocab_size)

        logits = logits.reshape(batch_size * seq_len, -1)
        return logits, hidden


# ==================== 数据加载 ====================
def load_data(config, rank, world_size):
    """加载唐诗数据集, 支持分布式 sampler"""
    datas = np.load(config.data_path, allow_pickle=True)
    data = datas['data']
    ix2word = datas['ix2word'].item()
    word2ix = datas['word2ix'].item()

    data_tensor = torch.from_numpy(data).long()
    dataset = TensorDataset(data_tensor)

    # 分布式采样器
    if world_size > 1:
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    else:
        sampler = None

    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    return dataloader, sampler, ix2word, word2ix


# ==================== 训练 ====================
def train(config):
    """模型训练主函数 (支持多卡DDP)"""
    rank, local_rank, world_size = setup_distributed()
    device = torch.device(f"cuda:{local_rank}")

    if is_main_process(rank):
        print(f"[INFO] World size: {world_size} GPUs")
        print(f"[INFO] Per-GPU batch size: {config.batch_size}, "
              f"Global batch size: {config.batch_size * world_size}")
        print(f"[INFO] Loading data from {config.data_path}")

    dataloader, sampler, ix2word, word2ix = load_data(config, rank, world_size)
    vocab_size = len(word2ix)

    if is_main_process(rank):
        print(f"[INFO] Vocab size: {vocab_size}, Batches per epoch per GPU: {len(dataloader)}")

    # 构建模型
    model = PoetryGenerator(
        vocab_size=vocab_size,
        embed_dim=config.embedding_dim,
        hidden_dim=config.hidden_dim,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)

    if is_main_process(rank):
        param_count = sum(p.numel() for p in model.parameters())
        print(f"[INFO] Model params: {param_count / 1e6:.2f}M")

    # 包装 DDP
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])

    # 优化器 + 调度器 (lr 按 world_size 线性缩放)
    scaled_lr = config.lr * (world_size ** 0.5)  # sqrt scaling for stability
    optimizer = optim.AdamW(model.parameters(), lr=scaled_lr, weight_decay=config.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler("cuda", enabled=config.use_amp)

    # 训练循环
    best_loss = float('inf')
    for epoch in range(1, config.epochs + 1):
        model.train()
        if sampler is not None:
            sampler.set_epoch(epoch)

        total_loss = 0.0
        n_batches = 0
        t0 = time.time()

        for batch_data in dataloader:
            x = batch_data[0].to(device)  # (batch, 125)
            inputs = x[:, :-1]    # (batch, 124)
            targets = x[:, 1:]    # (batch, 124)

            optimizer.zero_grad(set_to_none=True)

            with autocast("cuda", enabled=config.use_amp):
                logits, _ = model(inputs)  # (batch*124, vocab_size)
                loss = criterion(logits, targets.reshape(-1))

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            n_batches += 1

        scheduler.step()
        avg_loss = total_loss / n_batches
        elapsed = time.time() - t0

        if is_main_process(rank):
            lr_now = scheduler.get_last_lr()[0]
            print(f"  Epoch {epoch:3d}/{config.epochs} | Loss: {avg_loss:.4f} | "
                  f"LR: {lr_now:.6f} | Time: {elapsed:.1f}s")

            # 保存最佳模型 (只在主进程保存)
            if avg_loss < best_loss:
                best_loss = avg_loss
                raw_model = model.module if world_size > 1 else model
                torch.save({
                    'model_state': raw_model.state_dict(),
                    'word2ix': word2ix,
                    'ix2word': ix2word,
                    'config': {
                        'vocab_size': vocab_size,
                        'embedding_dim': config.embedding_dim,
                        'hidden_dim': config.hidden_dim,
                        'num_layers': config.num_layers,
                        'dropout': config.dropout,
                    },
                }, config.model_save_path)

            # 每10个epoch生成示例
            if epoch % 10 == 0:
                raw_model = model.module if world_size > 1 else model
                sample = generate(raw_model, "湖光秋月两相和", ix2word, word2ix, config, device)
                print(f"  [Sample] {''.join(sample)}")

    if is_main_process(rank):
        print(f"\n[INFO] Training done. Best loss: {best_loss:.4f}")
        print(f"[INFO] Model saved to {config.model_save_path}")

    cleanup_distributed()

    if is_main_process(rank):
        # 加载最优模型用于生成示例
        raw_model = PoetryGenerator(
            vocab_size=vocab_size,
            embed_dim=config.embedding_dim,
            hidden_dim=config.hidden_dim,
            num_layers=config.num_layers,
            dropout=config.dropout,
        ).to(device)
        ckpt = torch.load(config.model_save_path, map_location=device)
        raw_model.load_state_dict(ckpt['model_state'])
        return raw_model, ix2word, word2ix, device
    return None, ix2word, word2ix, device


# ==================== 生成 ====================
def top_k_sampling(logits, k, temperature):
    """Temperature + Top-K 采样, 比纯 greedy 多样性更好"""
    logits = logits / temperature
    top_vals, top_idxs = torch.topk(logits, k)
    probs = torch.softmax(top_vals, dim=-1)
    sampled = torch.multinomial(probs, num_samples=1)
    return top_idxs[sampled].item()


def generate(model, start_words, ix2word, word2ix, config, device=None):
    """
    根据给定首句生成完整诗歌
    """
    model.eval()
    if device is None:
        device = next(model.parameters()).device

    with torch.no_grad():
        num_lines = getattr(config, 'num_lines', 0)  # 0 表示不限制

        if not getattr(config, '_acrostic', False):
            # ===== 续写模式 =====
            results = list(start_words)
            start_len = len(start_words)
            inp = torch.tensor([[word2ix['<START>']]]).long().to(device)
            hidden = None
            line_count = 0  # 已生成完整句数 (遇到。计一句)

            for i in range(config.max_gen_len):
                logits, hidden = model(inp, hidden)

                if i < start_len:
                    w = results[i]
                    idx = word2ix.get(w, word2ix.get('</s>'))
                    if w == '。':
                        line_count += 1
                else:
                    idx = top_k_sampling(logits[0], config.top_k, config.temperature)
                    w = ix2word[idx]
                    if w == '<EOP>':
                        break
                    results.append(w)
                    if w == '。':
                        line_count += 1
                        if num_lines > 0 and line_count >= num_lines:
                            break

                inp = torch.tensor([[idx]]).long().to(device)
            return results
        else:
            # ===== 藏头诗模式 =====
            results = []
            hidden = None
            inp = torch.tensor([[word2ix['<START>']]]).long().to(device)
            acrostic_idx = 0
            line_count = 0

            for i in range(config.max_gen_len):
                logits, hidden = model(inp, hidden)

                if acrostic_idx < len(start_words) and (
                    i == 0 or (len(results) > 0 and results[-1] in ('。', '！'))
                ):
                    w = start_words[acrostic_idx]
                    acrostic_idx += 1
                    idx = word2ix.get(w, word2ix.get('</s>'))
                    results.append(w)
                    inp = torch.tensor([[idx]]).long().to(device)
                    continue

                idx = top_k_sampling(logits[0], config.top_k, config.temperature)
                w = ix2word[idx]
                if w == '<EOP>':
                    break
                results.append(w)
                if w == '。':
                    line_count += 1
                    if num_lines > 0 and line_count >= num_lines:
                        break
                inp = torch.tensor([[idx]]).long().to(device)

            return results


# ==================== 主程序 ====================
def main():
    parser = argparse.ArgumentParser(description="唐诗生成 - 多层LSTM+残差连接模型 (多卡DDP)")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "generate"],
                        help="运行模式: train 或 generate")
    parser.add_argument("--start", type=str, default="湖光秋月两相和",
                        help="生成诗歌的起始文字")
    parser.add_argument("--acrostic", action="store_true",
                        help="藏头诗模式")
    parser.add_argument("--num_lines", type=int, default=None,
                        help="生成句数 (如 8=八句, 10=十句, 以'。'为句末)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="训练轮数")
    parser.add_argument("--model_path", type=str, default=None,
                        help="模型路径")
    args = parser.parse_args()

    config = Config()
    if args.epochs:
        config.epochs = args.epochs
    if args.model_path:
        config.model_save_path = args.model_path
    if args.num_lines:
        config.num_lines = args.num_lines

    if args.mode == "train":
        model, ix2word, word2ix, device = train(config)
        # 主进程生成示例
        if model is not None:
            print("\n" + "=" * 50)
            print("训练完成, 生成示例:")
            print("=" * 50)
            test_starts = ["湖光秋月两相和", "大漠孤烟直", "床前明月光", "白日依山尽"]
            for s in test_starts:
                poem = generate(model, s, ix2word, word2ix, config, device)
                print(f"  [{s}] → {''.join(poem)}")

    elif args.mode == "generate":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if not os.path.exists(config.model_save_path):
            print(f"[ERROR] Model not found: {config.model_save_path}")
            print("  请先运行训练: torchrun --nproc_per_node=8 poetry_lstm.py --mode train")
            return

        ckpt = torch.load(config.model_save_path, map_location=device)
        ix2word = ckpt['ix2word']
        word2ix = ckpt['word2ix']
        model_cfg = ckpt['config']

        model = PoetryGenerator(
            vocab_size=model_cfg['vocab_size'],
            embed_dim=model_cfg['embedding_dim'],
            hidden_dim=model_cfg['hidden_dim'],
            num_layers=model_cfg['num_layers'],
            dropout=model_cfg['dropout'],
        ).to(device)
        model.load_state_dict(ckpt['model_state'])

        config._acrostic = args.acrostic
        poem = generate(model, args.start, ix2word, word2ix, config, device)
        mode_str = "藏头诗" if args.acrostic else "续写"
        print(f"\n[{mode_str}] 起始: {args.start}")
        print(f"  结果: {''.join(poem)}")


if __name__ == "__main__":
    main()