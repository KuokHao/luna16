import time
from pathlib import Path
import torch
from monai.networks.nets import swin_unetr
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference
from monai.transforms import Activations, AsDiscrete, compose
from monai.data import decollate_batch
from dataset import train_loader, val_loader, PATCH_SIZE

BEST_MODEL_PATH = Path(__file__).resolve().parent / "models" / "swinunetr_best.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"

model = swin_unetr(
    in_channels = 1,
    out_channels = 1,
    feature_size = 48,
    drop_rate = 0.0,
    attn_drop_rate = 0.0,
    dropout_patth_rate = 0.1,
    use_checkpoint = True,
).to(device)

total_params = sum(p.numel() for p in model.parameters())
print(f"SwinUNETR parameters: {total_params/ 1e6:.2f} million")

# Use same loss / optimizer / metric as vnet.py so comparison is fair
loss_function = DiceCELoss(sigmoid=True, squared_pred=True)
optimizer = torch.optim.AdamW(model.parameters(), lr = 1e-4, weight_decay=1e-5)
scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

dice_metric = DiceMetric(include_background=False, reduction="mean")

post_pred = compose([Activations(sigmoid=True), AsDiscrete(threshold=0.5)])

max_epochs = 50
val_interval = 2
best_metric = -1.0

if len(train_loader) == 0 or len(val_loader) == 0:
    raise RuntimeError(
        "train_loader or val_loader is empty. Generate masks for subsets 0-8 before training the model"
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
            loss = loss_function(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        epoch_loss += loss.item()

    avg_loss = epoch_loss / step
    print(f"Epoch [{epoch +1}/{max_epochs}], Loss: {avg_loss:.4f}")
    print(f"Time: {time.perf_counter() - epoch_start:.1f}s")

    if (epoch + 1) % val_interval == 0:
        model.eval()
        with torch.no_grad():
            for val_data in val_loader:
                val_inputs = val_data["image"].to(device)
                val_labels = val_data["label"].to(device)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    val_outputs = sliding_window_inference(
                        val_inputs, PATCH_SIZE, 4, model, overlap= 0.25
                    )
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

print(f"Total training time: {(time.perf_counter() - train_start) / 3600:.2f} h | Best Dice: {best_metric:.4f}")