"""
YOLO Knowledge Distillation Losses.

Inspired by EdgeCrafter's DDF (Decoupled Distillation Focal) and FGL losses.
Three distillation losses + standard YOLO task loss:
  1. FeatureDistillLoss:  L2 on intermediate feature maps
  2. LogitDistillLoss:    KL divergence on softened classification logits
  3. BoxDistillLoss:      L1 on box regression outputs
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureAdaptors(nn.Module):
    """1x1 conv adaptors to align student feature channels to teacher channels."""

    def __init__(self, student_channels, teacher_channels):
        super().__init__()
        assert len(student_channels) == len(teacher_channels)
        self.adaptors = nn.ModuleList()
        for s_ch, t_ch in zip(student_channels, teacher_channels):
            if s_ch != t_ch:
                self.adaptors.append(
                    nn.Sequential(
                        nn.Conv2d(s_ch, t_ch, 1, bias=False),
                        nn.BatchNorm2d(t_ch),
                    )
                )
            else:
                self.adaptors.append(nn.Identity())

    def forward(self, student_feats):
        return [adapt(feat) for adapt, feat in zip(self.adaptors, student_feats)]


class FeatureDistillLoss(nn.Module):
    """L2 loss between teacher and student feature maps."""

    def forward(self, student_feats, teacher_feats):
        loss = 0
        for s_feat, t_feat in zip(student_feats, teacher_feats):
            t_feat = t_feat.detach()
            if s_feat.shape != t_feat.shape:
                s_feat = F.interpolate(s_feat, size=t_feat.shape[2:], mode="bilinear", align_corners=False)
            loss = loss + F.mse_loss(s_feat, t_feat)
        return loss / len(student_feats)


class LogitDistillLoss(nn.Module):
    """KL divergence on softened classification logits.
    Follows EdgeCrafter's DDF loss: T^2 * KL(student_soft || teacher_soft).
    """

    def __init__(self, temperature=5.0):
        super().__init__()
        self.T = temperature

    def forward(self, student_logits, teacher_logits):
        teacher_logits = teacher_logits.detach()
        s_log_prob = F.log_softmax(student_logits / self.T, dim=-1)
        t_prob = F.softmax(teacher_logits / self.T, dim=-1)
        loss = F.kl_div(s_log_prob, t_prob, reduction="none").sum(dim=-1).mean() * (self.T ** 2)
        return loss


class BoxDistillLoss(nn.Module):
    """L1 loss between teacher and student box regression outputs."""

    def forward(self, student_boxes, teacher_boxes):
        teacher_boxes = teacher_boxes.detach()
        return F.l1_loss(student_boxes, teacher_boxes)


class DistillationCriterion(nn.Module):
    """Combined distillation loss with configurable weights.

    total_loss = task_weight * task_loss
              + feat_weight * feature_distill_loss
              + logit_weight * logit_distill_loss
              + box_weight * box_distill_loss
    """

    def __init__(self, feat_weight=0.01, logit_weight=1.5, box_weight=0.5,
                 task_weight=1.0, temperature=5.0):
        super().__init__()
        self.feat_weight = feat_weight
        self.logit_weight = logit_weight
        self.box_weight = box_weight
        self.task_weight = task_weight

        self.feat_loss = FeatureDistillLoss()
        self.logit_loss = LogitDistillLoss(temperature)
        self.box_loss = BoxDistillLoss()

    def forward(self, task_loss, student_feats, teacher_feats,
                student_preds, teacher_preds):
        """
        Args:
            task_loss: scalar, standard YOLO detection loss from student
            student_feats: list of [B, C, H, W] feature maps from student backbone
            teacher_feats: list of [B, C, H, W] feature maps from teacher backbone
            student_preds: dict with 'cls' [B, A, nc] and 'box' [B, A, 4*reg_max]
            teacher_preds: dict with 'cls' [B, A, nc] and 'box' [B, A, 4*reg_max]
        """
        losses = {"task_loss": task_loss * self.task_weight}

        if self.feat_weight > 0 and student_feats and teacher_feats:
            losses["feat_loss"] = self.feat_loss(student_feats, teacher_feats) * self.feat_weight

        if self.logit_weight > 0 and student_preds and teacher_preds:
            losses["logit_loss"] = self.logit_loss(
                student_preds["cls"], teacher_preds["cls"]
            ) * self.logit_weight

        if self.box_weight > 0 and student_preds and teacher_preds:
            losses["box_loss"] = self.box_loss(
                student_preds["box"], teacher_preds["box"]
            ) * self.box_weight

        losses["total_loss"] = sum(losses.values())
        return losses
