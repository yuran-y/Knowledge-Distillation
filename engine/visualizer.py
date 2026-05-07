"""
TensorBoard visualization utilities for YOLO distillation training.
Provides feature map visualization, prediction drawing, histograms, and more.
"""

import torch
import torch.nn.functional as F
import torchvision
from torch.utils.tensorboard import SummaryWriter


class TBVisualizer:
    """Rich TensorBoard logger for distillation training."""

    def __init__(self, log_dir, enabled=True):
        self.enabled = enabled
        self.writer = SummaryWriter(str(log_dir)) if enabled else None

    # ---- Scalars ----

    def log_scalars(self, tag_value_dict, step, prefix=""):
        if not self.enabled:
            return
        for tag, value in tag_value_dict.items():
            v = value.item() if isinstance(value, torch.Tensor) else value
            full_tag = f"{prefix}/{tag}" if prefix else tag
            self.writer.add_scalar(full_tag, v, step)

    def log_eval_metrics(self, metrics, epoch):
        if not self.enabled:
            return
        for k, v in metrics.items():
            self.writer.add_scalar(f"Eval/{k}", v, epoch)

    # ---- Feature maps ----

    def log_feature_maps(self, tag, features, step, max_channels=8):
        """Visualize feature map channels as image grids.

        Args:
            features: list of [B, C, H, W] tensors or a single tensor.
        """
        if not self.enabled:
            return
        if isinstance(features, torch.Tensor):
            features = [features]

        for i, feat in enumerate(features):
            feat = feat.detach().float()
            fm = feat[0]  # first sample in batch: [C, H, W]
            n_ch = min(fm.shape[0], max_channels)
            # normalize each channel to [0, 1]
            slices = []
            for c in range(n_ch):
                ch = fm[c].unsqueeze(0)  # [1, H, W]
                ch_min, ch_max = ch.min(), ch.max()
                if ch_max - ch_min > 1e-6:
                    ch = (ch - ch_min) / (ch_max - ch_min)
                else:
                    ch = ch * 0
                slices.append(ch)
            grid = torchvision.utils.make_grid(
                [s.unsqueeze(0).expand(3, -1, -1) for s in slices],
                nrow=4, normalize=False, padding=2,
            )
            self.writer.add_image(f"{tag}/layer_{i}", grid, step)

    # ---- Prediction images ----

    def log_predictions(self, tag, images, detections, step,
                        max_images=4, class_names=None):
        """Draw bounding boxes on images and log to TensorBoard.

        Args:
            images: [B, 3, H, W] float tensor in [0, 1].
            detections: list of [N, 6] tensors (x1, y1, x2, y2, conf, cls)
                        per image, or None.
        """
        if not self.enabled or detections is None:
            return
        n = min(images.shape[0], max_images)
        vis_imgs = []
        for idx in range(n):
            img = (images[idx].detach().cpu().clamp(0, 1) * 255).to(torch.uint8)
            dets = detections[idx] if idx < len(detections) else None
            if dets is not None and len(dets) > 0:
                dets = dets.detach().cpu()
                boxes = dets[:, :4]
                labels = []
                for d in dets:
                    conf = d[4].item()
                    cls_id = int(d[5].item())
                    name = class_names[cls_id] if class_names and cls_id < len(class_names) else str(cls_id)
                    labels.append(f"{name} {conf:.2f}")
                img = torchvision.utils.draw_bounding_boxes(
                    img, boxes, labels=labels, width=2,
                )
            vis_imgs.append(img.float() / 255.0)

        grid = torchvision.utils.make_grid(vis_imgs, nrow=2, padding=4)
        self.writer.add_image(tag, grid, step)

    # ---- Histograms ----

    def log_histograms(self, model, step, prefix="Student"):
        """Log weight and gradient histograms."""
        if not self.enabled:
            return
        for name, param in model.named_parameters():
            if param.numel() == 0:
                continue
            self.writer.add_histogram(
                f"{prefix}_weights/{name}", param.detach().cpu(), step,
            )
            if param.grad is not None:
                self.writer.add_histogram(
                    f"{prefix}_grads/{name}", param.grad.detach().cpu(), step,
                )

    # ---- Model graph ----

    def log_graph(self, model, input_shape=(1, 3, 640, 640)):
        """Log model architecture graph (called once)."""
        if not self.enabled:
            return
        device = next(model.parameters()).device
        dummy = torch.zeros(*input_shape, device=device)
        try:
            self.writer.add_graph(model, dummy)
        except Exception:
            pass

    # ---- PR curve ----

    def log_pr_curve(self, tag, labels, predictions, step):
        """Log precision-recall curve.

        Args:
            labels: 1-D tensor of ground truth (0 or 1).
            predictions: 1-D tensor of predicted scores.
        """
        if not self.enabled:
            return
        self.writer.add_pr_curve(
            tag, labels.cpu(), predictions.cpu(), step,
        )

    # ---- Distillation comparison ----

    def log_distill_comparison(self, student_feats, teacher_feats, step):
        """Side-by-side mean activation comparison between teacher and student."""
        if not self.enabled:
            return
        for i, (s_feat, t_feat) in enumerate(zip(student_feats, teacher_feats)):
            s_mean = s_feat.detach().mean(dim=1, keepdim=True)[0]  # [1, H, W]
            t_mean = t_feat.detach().mean(dim=1, keepdim=True)[0]

            s_norm = _normalize_tensor(s_mean)
            t_norm = _normalize_tensor(t_mean)

            # resize to same spatial size
            h = max(s_norm.shape[1], t_norm.shape[1])
            w = max(s_norm.shape[2], t_norm.shape[2])
            s_norm = F.interpolate(s_norm.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False)[0]
            t_norm = F.interpolate(t_norm.unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False)[0]

            pair = torchvision.utils.make_grid(
                [s_norm.expand(3, -1, -1), t_norm.expand(3, -1, -1)],
                nrow=2, padding=2,
            )
            self.writer.add_image(f"Distill_Compare/layer_{i}", pair, step)

    # ---- Lifecycle ----

    def flush(self):
        if self.writer:
            self.writer.flush()

    def close(self):
        if self.writer:
            self.writer.close()


def _normalize_tensor(t):
    t_min, t_max = t.min(), t.max()
    if t_max - t_min > 1e-6:
        return (t - t_min) / (t_max - t_min)
    return t * 0
