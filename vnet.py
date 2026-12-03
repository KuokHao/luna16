from pathlib import Path

import torch
import torch.nn as nn
from monai.networks.nets import VNet
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.transforms import Activations, AsDiscrete, Compose
from monai.data import decollate_batch
from dataset import train_loader, val_loader, PATCH_SIZE

BEST_MODEL_PATH = Path(__file__).resolve().parent / "models" / "vnet_best.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"

def replace_bn_with_in(module: nn.Module) -> None:
    """Swap BatchNorm3d -> InstanceNorm3d to prevent patch vs full scan distribution shift"""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm3):
            setattr(module, name, nn.InstanceNorm3d(child.num_features, affine = True))
        else:
            replace_bn_with_in(child)

model = VNet(
    spatial_dims = 3,
    in_channels = 1,
    out_channels = 1,
    act = ("elu", {"inplace": True}),
    dropout_prob_down = 0.1,
    dropout_prob_up = (0.1, 0.1),
)
replace_bn_with_in(model)
model = model.to(device)

# combine dice and binary cross entropy loss (sigmoid is true because our VNET outputs raw logits)
loss_function = DiceFocalLoss()

# optimizer & mixed precision scaler
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay = 1e-5)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

# Nodule Dice, not background Dice. Background would dominate and pick the wrong checkpoint.
dice_metric = DiceMetric(include_background=False, reduction="mean")
post_pred = Compose([Activations(sigmoid = True), AsDiscrete(threshold = 0.5)])

max_epochs = 50
val_interval = 2
best_metric = -1.0

if len(train_loader) == 0 or len(val_loader) == 0:
    raise RuntimeError(
        "train_loader or val_loader is empty. Generate masks for subsets 0-8 before training."
    )

for epoch in range(max_epochs):
    model.train()
    epoch_loss = 0.0
    step = 0

    for batch_data in train_loader:
        step += 1
        inputs = batch_data["image"].to(device)
        labels = batch_data["label"].to(device)

        # forward pass, compute loss, and backpropagation with mixed precision
        optimizer.zero_grad()

        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(inputs)
            loss = loss_function(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / step
    print(f"Epoch [{epoch+1}/{max_epochs}], Loss: {avg_loss:.4f}")

    # validation part

    if (epoch + 1) % val_interval == 0:
        model.eval()
        with torch.no_grad():
            for val_data in val_loader:
                val_inputs = val_data["image"].to(device)
                val_labels = val_data["label"].to(device)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    val_outputs = sliding_window_inference(val_inputs, PATCH_SIZE, 4, model, overlap=0.25) #reduce stitching seams

                    val_outputs = [post_pred(i) for i in decollate_batch(val_outputs)]

                    val_labels = decollate_batch(val_labels)

                    dice_metric(y_pred=val_outputs, y=val_labels)

            mean_dice = dice_metric.aggregate().item()
            dice_metric.reset()

            print(f"Validation Dice: {mean_dice:.4f}")

            if mean_dice > best_metric:
                best_metric = mean_dice
                BEST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), BEST_MODEL_PATH)
                print(f"New best model saved to {BEST_MODEL_PATH} with Dice: {best_metric:.4f}")
