from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
from collections import OrderedDict
from datetime import datetime
from typing import Dict, Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from dataset_utils import make_dataloaders, set_seed, evaluate
from models import build_model
from multi_scale_feature import (
    MultiScaleFeatureAdapter,
)
from util import (
    atomic_torch_save,
    get_model_summary,
    load_teacher_checkpoint,
    print_section,
)


try:
    import torch_dct
    _HAS_TORCH_DCT = True
except ImportError:
    _HAS_TORCH_DCT = False
    logging.warning("⚠️ torch_dct，: pip install torch-dct")
    raise ImportError("torch_dct is required for FCANet")


def dct_2d(x: torch.Tensor) -> torch.Tensor:
    """
    2D (DCT-II) - torch_dct
    
    Args:
        x:  [B, C, H, W]
    
    Returns:
        DCT [B, C, H, W]
    """
    original_dtype = x.dtype
    needs_conversion = original_dtype == torch.float16
    
    if needs_conversion:
        x = x.float()
    
    B, C, H, W = x.shape
    x_reshaped = x.view(B * C, H, W).unsqueeze(1)  # [B*C, 1, H, W]
    x_dct = torch_dct.dct_2d(x_reshaped, norm='ortho')  # [B*C, 1, H, W]
    x_dct = x_dct.view(B, C, H, W)
    
    if needs_conversion:
        x_dct = x_dct.to(original_dtype)
    
    return x_dct


def get_freq_indices(method='top16'):
    assert method in ['top1','top2','top4','top8','top16','top32',
                      'bot1','bot2','bot4','bot8','bot16','bot32',
                      'low1','low2','low4','low8','low16','low32']
    num_freq = int(method[3:])
    if 'top' in method:
        all_top_indices_x = [0,0,6,0,0,1,1,4,5,1,3,0,0,0,3,2,4,6,3,5,5,2,6,5,5,3,3,4,2,2,6,1]
        all_top_indices_y = [0,1,0,5,2,0,2,0,0,6,0,4,6,3,5,2,6,3,3,3,5,1,1,2,4,2,1,1,3,0,5,3]
        mapper_x = all_top_indices_x[:num_freq]
        mapper_y = all_top_indices_y[:num_freq]
    elif 'low' in method:
        all_low_indices_x = [0,0,1,1,0,2,2,1,2,0,3,4,0,1,3,0,1,2,3,4,5,0,1,2,3,4,5,6,1,2,3,4]
        all_low_indices_y = [0,1,0,1,2,0,1,2,2,3,0,0,4,3,1,5,4,3,2,1,0,6,5,4,3,2,1,0,6,5,4,3]
        mapper_x = all_low_indices_x[:num_freq]
        mapper_y = all_low_indices_y[:num_freq]
    elif 'bot' in method:
        all_bot_indices_x = [6,1,3,3,2,4,1,2,4,4,5,1,4,6,2,5,6,1,6,2,2,4,3,3,5,5,6,2,5,5,3,6]
        all_bot_indices_y = [6,4,4,6,6,3,1,4,4,5,6,5,2,2,5,1,4,3,5,0,3,1,1,2,4,2,1,1,5,3,3,3]
        mapper_x = all_bot_indices_x[:num_freq]
        mapper_y = all_bot_indices_y[:num_freq]
    else:
        raise NotImplementedError
    return mapper_x, mapper_y


class MultiSpectralDCTLayer(nn.Module):
    def __init__(self, height, width, mapper_x, mapper_y, channel):
        super().__init__()
        
        assert len(mapper_x) == len(mapper_y)
        assert channel % len(mapper_x) == 0

        self.num_freq = len(mapper_x)
        
        self.register_buffer('weight', self.get_dct_filter(height, width, mapper_x, mapper_y, channel))

    def forward(self, x):
        assert len(x.shape) == 4, 'x must be 4 dimensions, but got ' + str(len(x.shape))
        
        x = x * self.weight
        
        result = torch.sum(x, dim=[2,3])  # [B, C]
        return result

    def build_filter(self, pos, freq, POS):
        result = torch.cos(torch.tensor(torch.pi * freq * (pos + 0.5) / POS)) / torch.sqrt(torch.tensor(POS, dtype=torch.float32))
        if freq == 0:
            return result
        else:
            return result * torch.sqrt(torch.tensor(2.0))
    
    def get_dct_filter(self, tile_size_x, tile_size_y, mapper_x, mapper_y, channel):
        dct_filter = torch.zeros(channel, tile_size_x, tile_size_y)

        c_part = channel // len(mapper_x)

        for i, (u_x, v_y) in enumerate(zip(mapper_x, mapper_y)):
            for t_x in range(tile_size_x):
                for t_y in range(tile_size_y):
                    dct_filter[i * c_part: (i+1)*c_part, t_x, t_y] = \
                        self.build_filter(t_x, u_x, tile_size_x) * self.build_filter(t_y, v_y, tile_size_y)
                        
        return dct_filter


class FCANetAttention(nn.Module):
    """
    FCANet: Frequency Channel Attention Networks ()
    
    : Qin et al., "FcaNet: Frequency Channel Attention Networks" (ICCV 2021)
    GitHub: https://github.com/cfzd/FcaNet
    
    :
        1. DCT
        2. 
        3. 
    """
    
    def __init__(self, channels: int, h: int, w: int, reduction: int = 16, freq_sel_method: str = 'top16'):
        """
        Args:
            channels: 
            h: 
            w: 
            reduction: SE
            freq_sel_method: （'top16'16）
        """
        super().__init__()
        self.reduction = reduction
        self.dct_h = h
        self.dct_w = w

        mapper_x, mapper_y = get_freq_indices(freq_sel_method)
        self.num_split = len(mapper_x)
        
        mapper_x = [temp_x * (h // 7) for temp_x in mapper_x] 
        mapper_y = [temp_y * (w // 7) for temp_y in mapper_y]

        self.dct_layer = MultiSpectralDCTLayer(h, w, mapper_x, mapper_y, channels)
        
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:  [B, C, H, W]
        
        Returns:
             [B, C, H, W]
        """
        n, c, h, w = x.shape
        x_pooled = x
        
        if h != self.dct_h or w != self.dct_w:
            x_pooled = F.adaptive_avg_pool2d(x, (self.dct_h, self.dct_w))
        
        y = self.dct_layer(x_pooled)  # [B, C]

        y = self.fc(y).view(n, c, 1, 1)  # [B, C, 1, 1]
        
        return x * y.expand_as(x)


class FeatureExtractor(nn.Module):

    def __init__(self, model: nn.Module, feature_layers: Iterable[str]):
        super().__init__()
        self.model = model
        self.feature_layers = list(OrderedDict.fromkeys(feature_layers))
        self.features: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.hooks = []
        self._register_hooks()

    def _register_hooks(self):
        if not self.feature_layers:
            return

        def save_activation(name):
            def hook(_module, _input, output):
                if isinstance(output, tuple):
                    for item in output:
                        if torch.is_tensor(item):
                            self.features[name] = item
                            break
                else:
                    self.features[name] = output
            return hook

        available = dict(self.model.named_modules())
        for layer in self.feature_layers:
            module = available.get(layer, None)
            if module is None:
                available_layers = [name for name, _ in self.model.named_modules() if name]
                logging.error(f"❌  '{layer}'")
                logging.error(f": {', '.join(sorted(available_layers)[:20])}...")
                raise ValueError(f" '{layer}' ！")
            self.hooks.append(module.register_forward_hook(save_activation(layer)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        self.features.clear()
        logits = self.model(x)
        return logits, OrderedDict((k, self.features.get(k, None)) for k in self.feature_layers)

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()




class KDLoss(nn.Module):

    def __init__(self, alpha: float = 0.7, temperature: float = 4.0):
        super().__init__()
        self.alpha = float(alpha)
        self.temperature = float(temperature)
        self.kl_div = nn.KLDivLoss(reduction="batchmean")

    def forward(self, student_logits, teacher_logits, targets):
        hard_loss = F.cross_entropy(student_logits, targets)
        T = self.temperature
        soft_student = F.log_softmax(student_logits / T, dim=1)
        soft_teacher = F.softmax(teacher_logits / T, dim=1)
        soft_loss = self.kl_div(soft_student, soft_teacher) * (T * T)
        loss = (1.0 - self.alpha) * hard_loss + self.alpha * soft_loss
        return loss, hard_loss.item(), soft_loss.item()


class DualBranchDistillationLoss(nn.Module):
    """
    
    
    ：，
    
    1 - （FCANet）：
         →  → FCANet → 
         → ，
        
    2 - （MGD）：
         →  →  →  → 
         → ，
    
    ：
        L = α_freq * L_freq + α_spatial * (α_mgd * L_mgd)
        
    ：
        - α_mgd (，0.00007): MGD，
        - α_spatial (): 
    
    ：
        - FCANet: Qin et al., "FcaNet: Frequency Channel Attention Networks" (ICCV 2021)
        - MGD：MGD-master/cls/mmcls/distillation/losses/mgd.py
    """

    def __init__(
        self,
        ms_channels: int = 256,
        fca_reduction: int = 16,
        lambda_mask: float = 0.15,
        freq_h: int = 7,
        freq_w: int = 7,
    ):
        """
        Args:
            ms_channels: 
            fca_reduction: FCANet（16）
            lambda_mask: MGD
            freq_h: FCANetDCT（7）
            freq_w: FCANetDCT（7）
        """
        super().__init__()
        
        self.ms_channels = ms_channels
        
        self.student_adapter = MultiScaleFeatureAdapter(ms_channels, trainable=True)
        
        self.teacher_align_conv = None
        
        self.fcanet_student = FCANetAttention(
            channels=ms_channels,
            h=freq_h,
            w=freq_w,
            reduction=fca_reduction,
            freq_sel_method='top16'
        )
        
        self.lambda_mask = lambda_mask
        self.generation = nn.Sequential(
            nn.Conv2d(ms_channels, ms_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(ms_channels, ms_channels, kernel_size=3, padding=1)
        )

    @staticmethod
    def _sample_seed(sample_id: str, mask_seed: int) -> int:
        payload = f"{sample_id}:{mask_seed}".encode("utf-8")
        return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little") % (2**63 - 1)

    def _build_mask(
        self,
        feature: torch.Tensor,
        sample_ids=None,
        fixed_mask_seed=None,
    ) -> torch.Tensor:
        """
        。

         MGD  [B,C,1,1] ，
         H×W ， [B,1,H,W]。
         mask 。
        """
        n, _, h, w = feature.shape

        if fixed_mask_seed is None:
            random_map = torch.rand(
                (n, 1, h, w),
                device=feature.device,
                dtype=torch.float32,
            )
            return (random_map >= self.lambda_mask).to(feature.dtype)

        if sample_ids is None or len(sample_ids) != n:
            raise ValueError(" Mask  batch  sample_ids")

        masks = []
        for sample_id in sample_ids:
            generator = torch.Generator(device=feature.device)
            generator.manual_seed(
                self._sample_seed(str(sample_id), int(fixed_mask_seed))
            )
            random_map = torch.rand(
                (1, h, w),
                generator=generator,
                device=feature.device,
                dtype=torch.float32,
            )
            masks.append((random_map >= self.lambda_mask).to(feature.dtype))
        return torch.stack(masks, dim=0)

    def forward(
        self,
        student_feature: torch.Tensor,
        teacher_feature: torch.Tensor,
        return_analysis_features: bool = False,
        fixed_mask_seed=None,
        sample_ids=None,
    ):
        """
        
        
        ：，
        
        Args:
            student_feature:  [B, C_s, H_s, W_s]
            teacher_feature:  [B, C_t, H_t, W_t]（）
        
        Returns:
            freq_loss: 
            spatial_loss: 
        """
        if student_feature is None or teacher_feature is None:
            device = student_feature.device if student_feature is not None else (
                teacher_feature.device if teacher_feature is not None else torch.device("cpu")
            )
            logging.warning("⚠️ None，0")
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)

        with torch.no_grad():
            teacher_feature = teacher_feature.detach()

        if student_feature.shape[2:] != teacher_feature.shape[2:]:
            student_feature = F.interpolate(
                student_feature,
                size=teacher_feature.shape[2:],
                mode="bilinear",
                align_corners=False,
            )

        student_feat_ms = self.student_adapter(student_feature, key="student")  # [B, ms_channels, H, W]
        
        if self.teacher_align_conv is None:
            teacher_channels = teacher_feature.shape[1]
            if teacher_channels != self.ms_channels:
                self.teacher_align_conv = nn.Conv2d(
                    teacher_channels, self.ms_channels, kernel_size=1, bias=False
                ).to(teacher_feature.device)
                nn.init.kaiming_normal_(self.teacher_align_conv.weight, mode='fan_out')
            else:
                self.teacher_align_conv = nn.Identity()
        
        with torch.no_grad():
            teacher_feat_aligned = self.teacher_align_conv(teacher_feature)  # [B, ms_channels, H, W]

        student_feat_fca = self.fcanet_student(student_feat_ms)  # [B, C, H, W]
        
        freq_loss = F.mse_loss(student_feat_fca, teacher_feat_aligned, reduction='mean')
        
        N, C, H, W = student_feat_ms.shape

        spatial_mask = self._build_mask(student_feat_ms)

        masked_fea = student_feat_ms * spatial_mask  # [N, C, H, W]

        new_fea = self.generation(masked_fea)  # [N, C, H, W]
        
        spatial_loss = F.mse_loss(new_fea, teacher_feat_aligned, reduction='mean')
        
        return freq_loss, spatial_loss


def get_default_feature_layers(net_name: str) -> str:
    net_name = net_name.lower()
    
    if net_name.startswith("resnet"):
        if any(net_name == f"resnet{n}" for n in [8, 14, 20, 32, 44, 56, 110]) or "x4" in net_name:
            return "layer3"
        else:
            return "layer4"
    
    if net_name.startswith("wrn"):
        return "block3"
    
    if net_name.startswith("vgg") and net_name not in {"vgg8", "vgg8_bn"}:
        if "vgg11" in net_name:
            return "features.19"
        elif "vgg13" in net_name:
            return "features.22"
        elif "vgg16" in net_name:
            return "features.29"
        elif "vgg19" in net_name:
            return "features.35"
        else:
            return "features.29"
    
    if net_name in {"vgg8", "vgg8_bn"}:
        if "bn" in net_name:
            return "features.16"  # Conv2d
        else:
            return "features.10"  # Conv2d
    
    if net_name.startswith("mobilenet"):
        if "v3" in net_name:
            return "features.12"
        else:
            return "features.18"
    
    if net_name == "alexnet":
        return "features.11"
    
    if net_name.startswith("shufflev1") or net_name.startswith("shufflev2"):
        return "layer3"
    
    if net_name.startswith("efficientnet"):
        return "features.8"
    
    if net_name.startswith("densenet"):
        return "features.norm5"
    
    return ""


def main():
    parser = argparse.ArgumentParser(description="（ + ）")

    parser.add_argument("--teacher_name", type=str, required=True, help="")
    parser.add_argument("--student_name", type=str, required=True, help="")
    parser.add_argument("--teacher_checkpoint", type=str, required=True, help="")
    parser.add_argument("--no_pretrain", action="store_true", help="")

    parser.add_argument("--data_root", type=str, required=True, help="")
    parser.add_argument("--img_size", type=int, default=224, help="")
    parser.add_argument("--batch_size", type=int, default=64, help="")
    parser.add_argument("--num_workers", type=int, default=4, help="")

    parser.add_argument("--alpha_kd", type=float, default=0.7, help="KD")
    parser.add_argument("--alpha_freq", type=float, default=1.0, help="")
    parser.add_argument("--alpha_spatial", type=float, default=0.5, help="")
    parser.add_argument("--temperature", type=float, default=4.0, help="")
    
    parser.add_argument("--fca_reduction", type=int, default=16, help="FCANet")
    parser.add_argument("--frequency_channels", type=int, default=256, help="")
    
    parser.add_argument("--lambda_mask", type=float, default=0.15, help="MGD")
    
    parser.add_argument("--teacher_layer", type=str, default=None, help="")
    parser.add_argument("--student_layer", type=str, default=None, help="")

    parser.add_argument("--epochs", type=int, default=200, help="")
    parser.add_argument("--lr", type=float, default=1e-3, help="")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="")
    parser.add_argument("--seed", type=int, default=42, help="")
    parser.add_argument("--output", type=str, default=None, help="")
    parser.add_argument("--amp", action="store_true", help="")

    args = parser.parse_args()

    if args.output is None:
        args.output = f"outputs/{args.student_name}_dual_from_{args.teacher_name}"

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    param_str = f"bs{args.batch_size}_lr{args.lr}_kd{args.alpha_kd}_freq{args.alpha_freq}_sp{args.alpha_spatial}_T{args.temperature}"
    run_dir = os.path.join(args.output, f"{timestamp}_{param_str}")
    os.makedirs(run_dir, exist_ok=True)

    log_file = os.path.join(run_dir, "training.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
    )
    logger = logging.getLogger(__name__)

    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)

    command = "python " + " ".join(sys.argv)
    with open(os.path.join(run_dir, "command.txt"), "w") as f:
        f.write(command)

    print_section("", logger=logger)
    train_loader, val_loader, test_loader, class_to_idx = make_dataloaders(
        args.data_root, args.img_size, args.batch_size, args.num_workers
    )
    num_classes = len(class_to_idx)
    logger.info(f": {num_classes}")

    print_section(f": {args.teacher_name}", logger=logger)
    teacher = build_model(
        args.teacher_name, num_classes,
        pretrained=(args.teacher_checkpoint is None),
        input_size=args.img_size,
    ).to(device)
    teacher = load_teacher_checkpoint(args.teacher_checkpoint, teacher, device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False
    logger.info(get_model_summary(teacher))

    print_section(f": {args.student_name}", logger=logger)
    student = build_model(
        args.student_name, num_classes,
        pretrained=not args.no_pretrain,
        input_size=args.img_size,
    ).to(device)
    logger.info(get_model_summary(student))

    teacher_layer = (
        args.teacher_layer.strip() if args.teacher_layer
        else get_default_feature_layers(args.teacher_name)
    )
    student_layer = (
        args.student_layer.strip() if args.student_layer
        else get_default_feature_layers(args.student_name)
    )
    logger.info(f": teacher={teacher_layer}, student={student_layer}")

    teacher_extractor = FeatureExtractor(teacher, [teacher_layer])
    student_extractor = FeatureExtractor(student, [student_layer])

    dual_loss = DualBranchDistillationLoss(
        ms_channels=args.frequency_channels,
        fca_reduction=args.fca_reduction,
        lambda_mask=args.lambda_mask,
        freq_h=7,
        freq_w=7,
    ).to(device)
    
    kd_loss_fn = KDLoss(alpha=args.alpha_kd, temperature=args.temperature)
    ce_criterion = nn.CrossEntropyLoss()

    optimizer_params = (
        list(student.parameters()) +
        list(dual_loss.student_adapter.parameters()) +
        list(dual_loss.fcanet_student.parameters()) +
        list(dual_loss.generation.parameters())
    )
    
    optimizer = optim.AdamW(
        optimizer_params,
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    try:
        scaler = torch.amp.GradScaler("cuda", enabled=args.amp)
    except (TypeError, ValueError):
        scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    best_val_acc = 0.0
    best_epoch = 0
    best_path = os.path.join(run_dir, f"best_{args.student_name}_dual.pt")

    print_section("", logger=logger)
    logger.info(f"（，）:")
    logger.info(f"  1（-FCANet）:  → FCANet(DCT++SE) → ")
    logger.info(f"  2（-MGD）:  → (λ={args.lambda_mask}) →  → ")
    logger.info(f": L = L_KD(α={args.alpha_kd}) + α_freq*L_freq + α_spatial*L_spatial")
    logger.info(f"  : α_freq={args.alpha_freq}, α_spatial={args.alpha_spatial}")
    
    for epoch in range(1, args.epochs + 1):
        student.train()
        teacher.eval()

        train_total_loss = 0.0
        train_kd_loss = 0.0
        train_ce_loss = 0.0
        train_kl_loss = 0.0
        train_freq_loss = 0.0
        train_spatial_loss = 0.0
        train_correct = 0
        train_total = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)

            autocast_ctx = torch.amp.autocast if hasattr(torch, "amp") else torch.cuda.amp.autocast

            with autocast_ctx(device_type="cuda" if torch.cuda.is_available() else "cpu", enabled=args.amp):
                with torch.no_grad():
                    teacher_logits, teacher_feats = teacher_extractor(inputs)

                student_logits, student_feats = student_extractor(inputs)

                kd_total, ce_value, kl_value = kd_loss_fn(student_logits, teacher_logits, targets)
                
                freq_value, spatial_value = dual_loss(
                    student_feats[student_layer],
                    teacher_feats[teacher_layer],
                )
                
                total_loss = kd_total + args.alpha_freq * freq_value + args.alpha_spatial * spatial_value

            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            batch_size = inputs.size(0)
            train_total_loss += total_loss.item() * batch_size
            train_kd_loss += kd_total.item() * batch_size
            train_ce_loss += ce_value * batch_size
            train_kl_loss += kl_value * batch_size
            train_freq_loss += freq_value.item() * batch_size
            train_spatial_loss += spatial_value.item() * batch_size
            
            preds = student_logits.argmax(dim=1)
            train_correct += preds.eq(targets).sum().item()
            train_total += batch_size

        scheduler.step()

        train_total_loss /= max(train_total, 1)
        train_kd_loss /= max(train_total, 1)
        train_ce_loss /= max(train_total, 1)
        train_kl_loss /= max(train_total, 1)
        train_freq_loss /= max(train_total, 1)
        train_spatial_loss /= max(train_total, 1)
        train_acc = train_correct / max(train_total, 1)

        val_loss, val_acc = evaluate(student, val_loader, ce_criterion, device)

        log_msg = (
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train_loss: {train_total_loss:.4f} "
            f"(KD:{train_kd_loss:.4f}[CE:{train_ce_loss:.4f}+KL:{train_kl_loss:.4f}] "
            f"Freq:{train_freq_loss:.4f} Spatial:{train_spatial_loss:.4f}) | "
            f"train_acc: {train_acc:.4f} | val_loss: {val_loss:.4f} | val_acc: {val_acc:.4f}"
        )
        logger.info(log_msg)

        checkpoint = {
            "epoch": epoch,
            "student_model": student.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "val_acc": val_acc,
            "class_to_idx": class_to_idx,
            "args": vars(args),
        }

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            atomic_torch_save(checkpoint, best_path)
            logger.info(f"✓ : val_acc={val_acc:.4f}")

    if test_loader is not None:
        print_section("", logger=logger)
        checkpoint = torch.load(best_path, map_location=device, weights_only=False)
        student.load_state_dict(checkpoint["student_model"])
        test_loss, test_acc = evaluate(student, test_loader, ce_criterion, device)
        logger.info(f" - loss: {test_loss:.4f} acc: {test_acc:.4f}")
        
        with open(os.path.join(run_dir, "test_results.json"), "w", encoding="utf-8") as f:
            json.dump({
                "test_loss": test_loss,
                "test_accuracy": test_acc,
                "best_val_accuracy": best_val_acc,
                "best_epoch": best_epoch,
            }, f, indent=2, ensure_ascii=False)

    print_section("", logger=logger)
    logger.info(f": {best_val_acc:.4f} (epoch {best_epoch})")
    logger.info(f": {best_path}")


if __name__ == "__main__":
    main()
