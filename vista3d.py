import sys
import time
from pathlib import Path

import torch
from torch import nn
from monai.bundle import download
from monai.data import decollate_batch
from monai.inferers import sliding_window_inference
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.networks.nets import vista3d132
from monai.transforms import Activations, AsDiscrete, Compose
from dataset import train_loader, val_loader, PATCH_SIZE

ROOT = Path(__file__).resolve().parent
BUNDLE_DIR = ROOT / "bundles"
PRETRAINED_PATH = BUNDLE_DIR / "vista3d" / "models" / "model.pt"
BEST_MODEL_PATH = ROOT / "models" / "vista3d_best.pth"

# VISTA3D global class index 23 = "lung tumor", the closest pretrained class to a nodule
NODULE_CLASS = 23

# dataset.py scales HU [-1000, 400] to [0, 1]; VISTA3D was pretrained on this HU window instead
OUR_HU_MIN, OUR_HU_MAX = -1000.0, 400.0
VISTA_HU_MIN, VISTA_HU_MAX = -963.8247715525971, 1053.678477684517

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"


def download_pretrained():
    if not PRETRAINED_PATH.exists():
        download(name="vista3d", bundle_dir=str(BUNDLE_DIR))


class VistaAuto(nn.Module):
    """Automatic-branch VISTA3D with a fixed nodule class prompt. Behaves like a plain
    one-logit segmentation model, so it works with sliding_window_inference and evaluation.py."""

    def __init__(self, net, class_id=NODULE_CLASS):
        super().__init__()
        self.net = net
        self.register_buffer("class_vector", torch.tensor([[class_id]]))

    def forward(self, x):
        hu = x * (OUR_HU_MAX - OUR_HU_MIN) + OUR_HU_MIN
        x = ((hu - VISTA_HU_MIN) / (VISTA_HU_MAX - VISTA_HU_MIN)).clamp(0, 1)
        return self.net(x, class_vector=self.class_vector, transpose=True)


def build_model(weights_path):
    net = vista3d132(in_channels=1)
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    net.load_state_dict(state.get("model", state))
    return VistaAuto(net).to(device)


post_pred = Compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])


def validate(model, loader):
    dice_metric = DiceMetric(include_background=True, reduction="mean")
    model.eval()
    with torch.no_grad():
        for data in loader:
            inputs = data["image"].to(device)
            labels = data["label"].to(device)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = sliding_window_inference(inputs, PATCH_SIZE, 4, model, overlap=0.25)

            outputs = [post_pred(i) for i in decollate_batch(outputs)]
            dice_metric(y_pred=outputs, y=decollate_batch(labels))

    mean_dice = dice_metric.aggregate().item()
    dice_metric.reset()
    return mean_dice


def run_zero_shot():
    download_pretrained()
    model = build_model(PRETRAINED_PATH)
    print(f"Zero-shot VISTA3D (class {NODULE_CLASS}) validation Dice: {validate(model, val_loader):.4f}")


def run_finetune():
    download_pretrained()
    model = build_model(PRETRAINED_PATH)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"VISTA3D parameters: {total_params / 1e6:.2f}M")

    # Same loss / optimizer / metric settings as vnet.py and swinunetr.py
    loss_function = DiceCELoss(sigmoid=True, squared_pred=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    max_epochs = 50
    val_interval = 2
    best_metric = -1.0

    if len(train_loader) == 0 or len(val_loader) == 0:
        raise RuntimeError(
            "train_loader or val_loader is empty. Generate masks for subsets 0-8 before training."
        )

    train_start = time.perf_counter()

    for epoch in range(max_epochs):
        model.train()
        epoch_loss = 0.0
        step = 0
        epoch_start = time.perf_counter()

        for batch_data in train_loader:
            step += 1
            inputs = batch_data["image"].to(device)
            labels = batch_data["label"].to(device)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(inputs)
                if step == 1 and epoch == 0:
                    print(f"input {tuple(inputs.shape)} -> logits {tuple(outputs.shape)}")
                loss = loss_function(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            epoch_loss += loss.item()

        print(
            f"Epoch [{epoch+1}/{max_epochs}], Loss: {epoch_loss / step:.4f}, "
            f"Time: {time.perf_counter() - epoch_start:.1f}s"
        )

        if (epoch + 1) % val_interval == 0:
            mean_dice = validate(model, val_loader)
            print(f"Validation Dice: {mean_dice:.4f}")

            if mean_dice > best_metric:
                best_metric = mean_dice
                BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.net.state_dict(), BEST_MODEL_PATH)
                print(f"New best model saved to {BEST_MODEL_PATH} with Dice: {best_metric:.4f}")

    print(f"Total training time: {(time.perf_counter() - train_start) / 3600:.2f} h | Best Dice: {best_metric:.4f}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "zeroshot":
        run_zero_shot()
    elif mode == "finetune":
        run_finetune()
    else:
        raise SystemExit("Usage: python vista3d.py [zeroshot|finetune]")