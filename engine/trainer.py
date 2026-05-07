"""
Training and evaluation engine for YOLO distillation.
Follows EdgeCrafter's ec_engine.py / ec_solver.py patterns.
"""

import math
import sys
import time

import torch
from torch.cuda.amp import GradScaler, autocast

from .utils import MetricLogger, is_main_process


def extract_yolo_preds(model_output):
    """Extract cls and box predictions from YOLOv8 model output.

    YOLOv8 Detect head stores intermediate tensors during training.
    The head output is a tuple: (combined_pred, ) where combined_pred
    is [B, (4*reg_max + nc), num_anchors].
    We split it into box (distribution) and cls logits.
    """
    if isinstance(model_output, (list, tuple)):
        pred = model_output[0] if isinstance(model_output[0], torch.Tensor) else model_output
    else:
        pred = model_output

    if not isinstance(pred, torch.Tensor):
        return None

    pred = pred.permute(0, 2, 1)  # [B, A, C]

    nc = pred.shape[-1] - 64  # 4 * reg_max(16) = 64
    if nc <= 0:
        nc = pred.shape[-1] - 4
        box_dim = 4
    else:
        box_dim = 64

    boxes = pred[..., :box_dim]
    cls = pred[..., box_dim:]
    return {"cls": cls, "box": boxes}


class FeatureHook:
    """Forward hook to capture intermediate feature maps."""

    def __init__(self):
        self.features = []
        self._handles = []

    def register(self, model, layer_indices):
        self.clear()
        for idx in layer_indices:
            handle = model.model[idx].register_forward_hook(self._hook_fn)
            self._handles.append(handle)

    def _hook_fn(self, module, input, output):
        if isinstance(output, torch.Tensor):
            self.features.append(output)
        elif isinstance(output, (list, tuple)):
            self.features.append(output[0] if isinstance(output[0], torch.Tensor) else output)

    def get_and_clear(self):
        feats = self.features
        self.features = []
        return feats

    def clear(self):
        self.features = []

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []


def train_one_epoch(
    student, teacher, criterion, adaptors,
    dataloader, optimizer, lr_scheduler,
    device, epoch, cfg, scaler=None, ema=None, visualizer=None,
    student_hook=None, teacher_hook=None,
):
    student.train()
    teacher.eval()
    if adaptors is not None:
        adaptors.train()

    metric_logger = MetricLogger()
    print_freq = cfg.get("print_freq", 50)
    vis_freq = cfg.get("vis_freq", 100)
    histogram_freq = cfg.get("histogram_freq", 5)
    clip_max_norm = cfg.get("clip_max_norm", 10.0)
    task_weight = cfg.get("distillation", {}).get("task_weight", 1.0)
    cur_iter_base = epoch * len(dataloader)

    for i, batch in enumerate(dataloader):
        imgs = batch["img"].to(device, non_blocking=True).float() / 255.0
        global_step = cur_iter_base + i

        # --- LR schedule ---
        if lr_scheduler is not None:
            optimizer = lr_scheduler.step(global_step, optimizer)

        # --- Teacher forward (no grad) ---
        with torch.no_grad():
            if student_hook:
                student_hook.clear()
            if teacher_hook:
                teacher_hook.clear()

            t_output = teacher.model(imgs)
            teacher_feats = teacher_hook.get_and_clear() if teacher_hook else []
            teacher_preds = extract_yolo_preds(t_output)

        # --- Student forward ---
        if scaler is not None:
            with autocast():
                s_output = student.model(imgs)
                student_feats = student_hook.get_and_clear() if student_hook else []
                student_preds = extract_yolo_preds(s_output)

                # Adapt student features to teacher channel dims
                if adaptors is not None and student_feats:
                    student_feats = adaptors(student_feats)

                # Compute task loss from student's built-in loss
                task_loss = _compute_task_loss(student, batch, device)

            with autocast(enabled=False):
                loss_dict = criterion(
                    task_loss, student_feats, teacher_feats,
                    student_preds, teacher_preds,
                )

            total_loss = loss_dict["total_loss"]
            scaler.scale(total_loss).backward()

            if clip_max_norm > 0:
                scaler.unscale_(optimizer)
                params = list(student.model.parameters())
                if adaptors is not None:
                    params += list(adaptors.parameters())
                torch.nn.utils.clip_grad_norm_(params, clip_max_norm)

            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad()
        else:
            s_output = student.model(imgs)
            student_feats = student_hook.get_and_clear() if student_hook else []
            student_preds = extract_yolo_preds(s_output)

            if adaptors is not None and student_feats:
                student_feats = adaptors(student_feats)

            task_loss = _compute_task_loss(student, batch, device)

            loss_dict = criterion(
                task_loss, student_feats, teacher_feats,
                student_preds, teacher_preds,
            )

            total_loss = loss_dict["total_loss"]
            optimizer.zero_grad()
            total_loss.backward()

            if clip_max_norm > 0:
                params = list(student.model.parameters())
                if adaptors is not None:
                    params += list(adaptors.parameters())
                torch.nn.utils.clip_grad_norm_(params, clip_max_norm)

            optimizer.step()

        # --- EMA ---
        if ema is not None:
            ema.update(student.model)

        # --- Logging ---
        loss_values = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in loss_dict.items()}
        metric_logger.update(**loss_values)
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if i % print_freq == 0 and is_main_process():
            print(f"Epoch [{epoch}] [{i}/{len(dataloader)}]  {metric_logger}")

        if visualizer and is_main_process() and global_step % 10 == 0:
            visualizer.log_scalars(loss_values, global_step, prefix="Loss")
            visualizer.log_scalars({"lr": optimizer.param_groups[0]["lr"]}, global_step, prefix="Lr")

        if visualizer and is_main_process() and global_step % vis_freq == 0:
            if student_feats:
                visualizer.log_feature_maps("Features/student", student_feats, global_step)
            if teacher_feats:
                visualizer.log_feature_maps("Features/teacher", teacher_feats, global_step)
            if student_feats and teacher_feats:
                visualizer.log_distill_comparison(student_feats, teacher_feats, global_step)
            visualizer.log_predictions("Train/predictions", imgs, None, global_step)

    if visualizer and is_main_process() and (epoch + 1) % histogram_freq == 0:
        model_for_hist = student.model.module if hasattr(student.model, "module") else student.model
        visualizer.log_histograms(model_for_hist, epoch)

    return {k: v.global_avg for k, v in metric_logger.meters.items()}


def _compute_task_loss(student, batch, device):
    """Compute the standard YOLO detection loss via ultralytics internals."""
    model = student.model
    if hasattr(model, "module"):
        model = model.module

    loss_fn = model.loss if hasattr(model, "loss") else None

    if loss_fn is not None:
        batch_data = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch_data[k] = v.to(device, non_blocking=True)
            else:
                batch_data[k] = v
        try:
            preds = model(batch_data["img"].float() / 255.0)
            loss, loss_items = loss_fn(preds, batch_data)
            return loss
        except Exception:
            pass

    return torch.tensor(0.0, device=device, requires_grad=True)


@torch.no_grad()
def evaluate(student, data_cfg, device, half=False):
    """Evaluate using ultralytics val() for COCO mAP."""
    from ultralytics import YOLO

    model_to_eval = student
    if not isinstance(model_to_eval, YOLO):
        tmp = YOLO(student)
        results = tmp.val(data=data_cfg, device=device, half=half, verbose=is_main_process())
    else:
        results = model_to_eval.val(data=data_cfg, device=device, half=half, verbose=is_main_process())

    metrics = {
        "mAP50": results.box.map50 if hasattr(results.box, "map50") else 0,
        "mAP50-95": results.box.map if hasattr(results.box, "map") else 0,
    }
    return metrics
