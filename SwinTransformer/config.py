from model import build_model_from_cfg, get_loss_from_cfg, Cfg
import torch

# 自定义参数
cfg = Cfg(
    img_size=256,           # 仅作patch_embed参考；可输入任意H×W，模型会自动pad到安全倍数
    patch_size=4,
    in_chans=3,
    num_classes=5,
    embed_dim=128,
    depths=(2, 2, 18, 2),
    num_heads=(4, 8, 16, 32),
    window_size=8,          # 改窗口，自动调整所需整除倍数
    drop_path_rate=0.2,
    pool_mode="gap",        # 或 "valid_gap"（占位接口，默认与gap一致）
    return_intermediates=False,
    loss_type="ce",
    label_smoothing=0.1,
)

model = build_model_from_cfg(cfg)
criterion = get_loss_from_cfg(cfg)

x = torch.randn(2, 3, 300, 500)   # 任意尺寸
logits = model(x)
loss = criterion(logits, torch.tensor([1, 3]))  # 例：标准CE
