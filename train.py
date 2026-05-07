"""
YOLO Knowledge Distillation Training Script.

Usage:
    # Single GPU
    python train.py --config configs/distill_yolo.yaml

    # Multi-GPU (DDP)
    torchrun --nproc_per_node=4 train.py --config configs/distill_yolo.yaml

    # Resume
    python train.py --config configs/distill_yolo.yaml --resume outputs/distill/last.pt

    # Evaluate only
    python train.py --config configs/distill_yolo.yaml --test-only --resume outputs/distill/best.pt
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.cuda.amp import GradScaler
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader, build_yolo_dataset
from ultralytics.data.utils import check_det_dataset

from engine.distill_loss import DistillationCriterion, FeatureAdaptors
from engine.trainer import FeatureHook, evaluate, train_one_epoch
from engine.utils import (FlatCosineLRScheduler, ModelEMA, cleanup,
                           is_main_process, save_on_master,
                           setup_distributed)
from engine.visualizer import TBVisualizer


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def rebuild_detect_head(model, nc):
    """Rebuild the Detect head's classification branch (cv3) for a new number of classes."""
    head = model.model[-1]
    if head.nc == nc:
        return
    old_nc = head.nc
    head.nc = nc
    head.no = nc + head.reg_max * 4
    for i in range(head.nl):
        cv3_seq = head.cv3[i]
        old_last = cv3_seq[-1]
        in_ch = old_last.in_channels
        cv3_seq[-1] = nn.Conv2d(in_ch, nc, kernel_size=1)
    print(f"  Rebuilt Detect head: nc {old_nc} -> {nc}")


def get_feature_channels(model, layer_indices, img_size=640, device="cpu"):
    """Run a dummy forward pass to determine feature channel dimensions."""
    hook = FeatureHook()
    hook.register(model.model, layer_indices)
    dummy = torch.zeros(1, 3, img_size, img_size, device=device)
    with torch.no_grad():
        model.model(dummy)
    feats = hook.get_and_clear()
    channels = [f.shape[1] for f in feats]
    hook.remove()
    return channels


def build_optimizer(cfg, student_model, adaptors=None):
    params = list(student_model.parameters())
    if adaptors is not None:
        params += list(adaptors.parameters())

    opt_name = cfg.get("optimizer", "AdamW")
    lr = cfg.get("lr", 0.001)
    wd = cfg.get("weight_decay", 0.0001)

    if opt_name == "AdamW":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    elif opt_name == "SGD":
        return torch.optim.SGD(params, lr=lr, momentum=cfg.get("momentum", 0.937),
                               weight_decay=wd, nesterov=True)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")


def main(args):
    cfg = load_config(args.config)

    # --- Distributed setup ---
    rank, world_size, local_rank = setup_distributed(seed=args.seed)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # --- Output dir ---
    output_dir = Path(cfg.get("output_dir", "outputs/distill"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- Build models ---
    print("Loading teacher model...")
    teacher = YOLO(cfg["teacher_model"])
    teacher.model.to(device)
    teacher.model.eval()
    for p in teacher.model.parameters():
        p.requires_grad_(False)

    print("Loading student model...")
    student = YOLO(cfg["student_model"])
    student.model.to(device)
    student.model.train()
    if isinstance(student.model.args, dict):
        student.model.args = get_cfg(overrides=student.model.args)

    # --- Update model class names from dataset ---
    data_cfg = cfg.get("data", "data.yaml")
    data_dict = check_det_dataset(data_cfg)
    nc = data_dict["nc"]

    # Rebuild student head to match dataset nc
    rebuild_detect_head(student.model, nc)
    student.model.names = data_dict["names"]
    student.model.to(device)

    # Determine distillation mode based on teacher_finetuned flag
    distill_cfg = cfg.get("distillation", {})
    teacher_finetuned = distill_cfg.get("teacher_finetuned", False)

    if teacher_finetuned:
        rebuild_detect_head(teacher.model, nc)
        teacher.model.names = data_dict["names"]
        teacher.model.to(device)
        for p in teacher.model.model[-1].parameters():
            p.requires_grad_(False)
        print("  Teacher finetuned: full distillation (feat + logit + box)")
    else:
        teacher.model.names = data_dict["names"]
        distill_cfg["logit_weight"] = 0
        distill_cfg["box_weight"] = 0
        print("  Teacher NOT finetuned: feature-only distillation (logit_weight=0, box_weight=0)")
    t_layers = distill_cfg.get("teacher_feat_layers", [4, 6, 9])
    s_layers = distill_cfg.get("student_feat_layers", [4, 6, 9])

    teacher_hook = FeatureHook()
    student_hook = FeatureHook()
    teacher_hook.register(teacher.model, t_layers)
    student_hook.register(student.model, s_layers)

    # --- Feature adaptors (align channel dims) ---
    img_size = cfg.get("img_size", 640)
    t_channels = get_feature_channels(teacher, t_layers, img_size, device)
    s_channels = get_feature_channels(student, s_layers, img_size, device)
    print(f"Teacher feature channels: {t_channels}")
    print(f"Student feature channels: {s_channels}")

    adaptors = FeatureAdaptors(s_channels, t_channels).to(device)

    # --- Distillation criterion ---
    criterion = DistillationCriterion(
        feat_weight=distill_cfg.get("feat_weight", 0.01),
        logit_weight=distill_cfg.get("logit_weight", 1.5),
        box_weight=distill_cfg.get("box_weight", 0.5),
        task_weight=distill_cfg.get("task_weight", 1.0),
        temperature=distill_cfg.get("temperature", 5.0),
    ).to(device)

    # --- DDP ---
    if world_size > 1:
        student.model = torch.nn.parallel.DistributedDataParallel(
            student.model, device_ids=[local_rank], find_unused_parameters=True
        )

    # --- Optimizer ---
    optimizer = build_optimizer(cfg, student.model, adaptors)

    # --- Dataset & Dataloader ---
    batch_size = cfg.get("batch_size", 16)
    num_workers = cfg.get("num_workers", 4)

    gs = max(int(student.model.stride.max() if hasattr(student.model, "stride") else 32), 32)
    overrides = student.overrides if hasattr(student, "overrides") else {}
    overrides.setdefault("imgsz", img_size)
    dataset_cfg = get_cfg(overrides=overrides)
    train_dataset = build_yolo_dataset(
        cfg=dataset_cfg,
        img_path=data_dict["train"],
        batch=batch_size,
        data=data_dict,
        mode="train",
        stride=gs,
    )
    train_loader = build_dataloader(
        train_dataset,
        batch=batch_size,
        workers=num_workers,
        shuffle=True,
        rank=rank if world_size > 1 else -1,
    )

    # --- LR Scheduler ---
    epochs = cfg.get("epochs", 100)
    flat_epochs = cfg.get("flat_epochs", 40)
    warmup_iter = cfg.get("warmup_iter", 1000)
    lr_gamma = cfg.get("lr_gamma", 0.01)

    lr_scheduler = FlatCosineLRScheduler(
        optimizer, lr_gamma,
        iter_per_epoch=len(train_loader),
        total_epochs=epochs,
        warmup_iter=warmup_iter,
        flat_epochs=flat_epochs,
    )

    # --- AMP ---
    scaler = GradScaler(enabled=cfg.get("use_amp", True)) if cfg.get("use_amp", True) else None

    # --- EMA ---
    ema = None
    if cfg.get("use_ema", True):
        ema = ModelEMA(
            student.model,
            decay=cfg.get("ema_decay", 0.9999),
            warmups=cfg.get("ema_warmups", 1000),
        )

    # --- TensorBoard Visualizer ---
    visualizer = TBVisualizer(output_dir / "tb_logs", enabled=is_main_process())

    # Log model graph once
    visualizer.log_graph(
        student.model.module if hasattr(student.model, "module") else student.model,
        input_shape=(1, 3, img_size, img_size),
    )

    # --- Resume ---
    start_epoch = 0
    best_map = 0.0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        if "model" in ckpt:
            student.model.load_state_dict(ckpt["model"], strict=False)
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "adaptors" in ckpt and adaptors is not None:
            adaptors.load_state_dict(ckpt["adaptors"])
        if "ema" in ckpt and ema is not None:
            ema.load_state_dict(ckpt["ema"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_map = ckpt.get("best_map", 0.0)
        print(f"Resumed from epoch {start_epoch}, best mAP={best_map:.4f}")

    # --- Test only ---
    if args.test_only:
        model_to_eval = ema.module if ema else student.model
        # Save temp weights for ultralytics val()
        tmp_path = output_dir / "_tmp_eval.pt"
        torch.save({"model": model_to_eval.state_dict()}, tmp_path)
        test_student = YOLO(cfg["student_model"])
        rebuild_detect_head(test_student.model, nc)
        test_student.model.load_state_dict(model_to_eval.state_dict(), strict=False)
        test_student.model.names = data_dict["names"]
        metrics = evaluate(test_student, data_cfg, device)
        print(f"Evaluation: {metrics}")
        return

    # --- Training loop ---
    print(f"\n{'='*60}")
    print(f"Starting distillation training")
    print(f"  Teacher: {cfg['teacher_model']}")
    print(f"  Student: {cfg['student_model']}")
    print(f"  Epochs: {epochs}, Batch size: {batch_size}")
    print(f"  Distill weights: feat={distill_cfg.get('feat_weight', 0.01)}, "
          f"logit={distill_cfg.get('logit_weight', 1.5)}, "
          f"box={distill_cfg.get('box_weight', 0.5)}")
    print(f"{'='*60}\n")

    t0 = time.time()
    for epoch in range(start_epoch, epochs):

        if world_size > 1 and hasattr(train_loader, "sampler"):
            train_loader.sampler.set_epoch(epoch)

        train_stats = train_one_epoch(
            student=student,
            teacher=teacher,
            criterion=criterion,
            adaptors=adaptors,
            dataloader=train_loader,
            optimizer=optimizer,
            lr_scheduler=lr_scheduler,
            device=device,
            epoch=epoch,
            cfg=cfg,
            scaler=scaler,
            ema=ema,
            visualizer=visualizer,
            student_hook=student_hook,
            teacher_hook=teacher_hook,
        )

        # --- Checkpoint ---
        model_to_save = student.model.module if hasattr(student.model, "module") else student.model
        state = {
            "epoch": epoch,
            "model": model_to_save.state_dict(),
            "optimizer": optimizer.state_dict(),
            "best_map": best_map,
        }
        if adaptors is not None:
            state["adaptors"] = adaptors.state_dict()
        if ema is not None:
            state["ema"] = ema.state_dict()

        save_on_master(state, output_dir / "last.pt")

        checkpoint_freq = cfg.get("checkpoint_freq", 10)
        if (epoch + 1) % checkpoint_freq == 0:
            save_on_master(state, output_dir / f"epoch_{epoch:04d}.pt")

        # --- Evaluate ---
        eval_freq = cfg.get("eval_freq", 10)
        if (epoch + 1) % eval_freq == 0 or epoch == epochs - 1:
            model_to_eval = ema.module if ema else model_to_save
            eval_student = YOLO(cfg["student_model"])
            rebuild_detect_head(eval_student.model, nc)
            eval_student.model.load_state_dict(model_to_eval.state_dict(), strict=False)
            eval_student.model.names = data_dict["names"]
            metrics = evaluate(eval_student, data_cfg, device)

            current_map = metrics.get("mAP50-95", 0)
            if current_map > best_map:
                best_map = current_map
                state["best_map"] = best_map
                save_on_master(state, output_dir / "best.pt")

            if is_main_process():
                print(f"\nEpoch {epoch}: mAP50={metrics.get('mAP50', 0):.4f}, "
                      f"mAP50-95={current_map:.4f}, best={best_map:.4f}")

                if visualizer:
                    visualizer.log_eval_metrics(metrics, epoch)

                log_stats = {**{f"train_{k}": v for k, v in train_stats.items()},
                             **{f"eval_{k}": v for k, v in metrics.items()},
                             "epoch": epoch}
                with open(output_dir / "log.txt", "a") as f:
                    f.write(json.dumps(log_stats) + "\n")
        else:
            if is_main_process():
                log_stats = {**{f"train_{k}": v for k, v in train_stats.items()},
                             "epoch": epoch}
                with open(output_dir / "log.txt", "a") as f:
                    f.write(json.dumps(log_stats) + "\n")

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    total_time = time.time() - t0
    print(f"\nTraining complete in {total_time / 3600:.1f} hours")
    print(f"Best mAP50-95: {best_map:.4f}")

    # --- Cleanup ---
    visualizer.close()
    teacher_hook.remove()
    student_hook.remove()
    cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="YOLO Knowledge Distillation")
    parser.add_argument("--config", "-c", required=True, help="Path to config YAML")
    parser.add_argument("--resume", "-r", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--test-only", action="store_true", help="Evaluate only")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    main(args)
