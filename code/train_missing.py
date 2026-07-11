from __future__ import annotations

"""V1 训练入口：显式缺失表示（missing token + present-only scaler）。

复用 train.py 中与缺失无关的逻辑（loss、class weights、label 编码、train/val 切分、
apply_scalers、selection score），只重写需要传 presence 的数据流与训练/评估循环。
不修改 train.py 本身。
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from e2e_config import (
    INTENT_NAMES,
    SCENE_ID_TO_NAME,
    TEST_USERS,
    TRAIN_USERS,
    build_config,
)
from e2e_dataset import E2EMultimodalDataset, dataset_to_arrays, describe_samples
from e2e_missing_common import compute_presence, fit_scalers_present_only, make_loader_missing
from e2e_models_missing import build_model_missing, model_config_dict_missing
from e2e_utils import ensure_dir, get_run_id, save_json, save_pickle, set_seed, write_csv_row, make_jsonable
from train import (
    apply_scalers,
    build_class_weights,
    compute_loss,
    compute_selection_score,
    encode_joint_labels,
    fit_scalers,
    split_train_val,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end multimodal AR training with explicit missing representation (V1)")
    parser.add_argument("--model", default="baseline", choices=["baseline", "improved"])
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--features-dir", default=None)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--no-early-stop", action="store_true")
    # V2 开关：默认关闭，V1 不启用。
    parser.add_argument("--audio-in-anchor", action="store_true", help="(V2) move audio from support into anchor")
    # A1 纯 mask：缺失的 anchor 模态用 key_padding_mask 屏蔽，不进 Perceiver 注意力（避免稀释）。
    parser.add_argument("--mask-missing-anchor", action="store_true",
                        help="(A1) mask missing anchor modalities in Perceiver attention instead of feeding missing tokens")
    # V2-full：给 audio 一条类比 gesture 的专属强化通路（readout + intent 头 + logit blend + aux loss）。
    parser.add_argument("--audio-refine", action="store_true",
                        help="(V2-full) add audio-specific refinement head (analogous to gesture), with symmetric aux loss")
    parser.add_argument("--audio-logit-blend", type=float, default=0.30,
                        help="structural blend strength for audio auxiliary intent logits into final intent logits")
    parser.add_argument("--audio-intent-aux-weight", type=float, default=0.25,
                        help="aux loss weight for audio_intent_head (mirrors gesture_intent_aux_weight=0.25)")
    # 消融：关闭显式缺失表示（缺失退回零填充、support 门控不做 presence 归零），用于 leave-one-out。
    parser.add_argument("--no-missing-token", dest="use_missing_token", action="store_false",
                        help="(ablation) disable explicit missing representation (missing token + presence gating)")
    parser.set_defaults(use_missing_token=True)
    # scaler 选择：all=在全部样本上 fit（V0 原版，已验证聚合最优，设为默认）；
    # present_only=只在在场样本上 fit（放大在场模态影响，simple 场景退化、text 场景小幅增益）。
    parser.add_argument("--scaler", choices=["present_only", "all"], default="all",
                        help="all: fit StandardScaler on all samples like V0 baseline (default, best aggregate); "
                             "present_only: fit on present samples only (ablation)")
    return parser.parse_args()


def compute_loss_missing(outputs, joint_y, intent_y, scene_y, criteria, config, audio_intent_aux_weight: float = 0.0):
    """在 train.compute_loss 基础上叠加 audio 强化头的对称 aux loss（V2-full）。

    保持返回的 loss_parts keys 与 compute_loss 一致，使训练/评估循环的 loss_meter 与
    CSV 字段无需改动。audio_intent_aux_weight=0 或 audio_intent_logits 缺失时退化为原 loss。
    """
    total_loss, loss_parts = compute_loss(outputs, joint_y, intent_y, scene_y, criteria, config)
    audio_logits = outputs.get("audio_intent_logits")
    if audio_intent_aux_weight > 0.0 and audio_logits is not None:
        audio_intent_loss = criteria["intent"](audio_logits, intent_y)
        total_loss = total_loss + audio_intent_aux_weight * audio_intent_loss
    return total_loss, loss_parts


def train_one_epoch_missing(model, loader, criteria: dict, optimizer, device: torch.device, config, audio_intent_aux_weight: float = 0.0) -> dict:
    model.train()
    total_loss = 0.0
    total_samples = 0
    correct = {"joint": 0, "intent": 0, "scene": 0}
    loss_meter = {"joint_loss": 0.0, "intent_loss": 0.0, "base_intent_loss": 0.0, "scene_loss": 0.0, "gesture_intent_loss": 0.0}
    for batch in loader:
        b_imu, b_gesture, b_audio, b_text, b_scene, b_joint_y, b_intent_y, b_scene_y, b_presence = batch
        b_imu = b_imu.to(device)
        b_gesture = b_gesture.to(device)
        b_audio = b_audio.to(device)
        b_text = b_text.to(device)
        b_scene = b_scene.to(device)
        b_joint_y = b_joint_y.to(device)
        b_intent_y = b_intent_y.to(device)
        b_scene_y = b_scene_y.to(device)
        b_presence = b_presence.to(device)

        optimizer.zero_grad()
        outputs = model(b_imu, b_gesture, b_audio, b_text, b_scene, b_presence)
        loss, loss_parts = compute_loss_missing(outputs, b_joint_y, b_intent_y, b_scene_y, criteria, config, audio_intent_aux_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
        optimizer.step()

        batch_size = int(b_joint_y.size(0))
        total_loss += float(loss.item()) * batch_size
        correct["joint"] += int((outputs["joint_logits"].argmax(dim=1) == b_joint_y).sum().item())
        correct["intent"] += int((outputs["intent_logits"].argmax(dim=1) == b_intent_y).sum().item())
        correct["scene"] += int((outputs["scene_logits"].argmax(dim=1) == b_scene_y).sum().item())
        total_samples += batch_size
        for key in loss_meter:
            loss_meter[key] += loss_parts[key] * batch_size
    denom = max(total_samples, 1)
    return {
        "loss": total_loss / denom,
        "joint_acc": correct["joint"] / denom,
        "intent_acc": correct["intent"] / denom,
        "scene_acc": correct["scene"] / denom,
        **{key: value / denom for key, value in loss_meter.items()},
    }


@torch.no_grad()
def evaluate_missing(model, loader, criteria: dict, device: torch.device, config, audio_intent_aux_weight: float = 0.0) -> dict:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    loss_meter = {"joint_loss": 0.0, "intent_loss": 0.0, "base_intent_loss": 0.0, "scene_loss": 0.0, "gesture_intent_loss": 0.0}
    y_true = {"joint": [], "intent": [], "scene": []}
    y_pred = {"joint": [], "intent": [], "scene": []}
    all_gates = []
    for batch in loader:
        b_imu, b_gesture, b_audio, b_text, b_scene, b_joint_y, b_intent_y, b_scene_y, b_presence = batch
        b_imu = b_imu.to(device)
        b_gesture = b_gesture.to(device)
        b_audio = b_audio.to(device)
        b_text = b_text.to(device)
        b_scene = b_scene.to(device)
        b_joint_y = b_joint_y.to(device)
        b_intent_y = b_intent_y.to(device)
        b_scene_y = b_scene_y.to(device)
        b_presence = b_presence.to(device)
        outputs = model(b_imu, b_gesture, b_audio, b_text, b_scene, b_presence)
        loss, loss_parts = compute_loss_missing(outputs, b_joint_y, b_intent_y, b_scene_y, criteria, config, audio_intent_aux_weight)
        batch_size = int(b_joint_y.size(0))
        total_loss += float(loss.item()) * batch_size
        total_samples += batch_size
        for key in loss_meter:
            loss_meter[key] += loss_parts[key] * batch_size
        y_true["joint"].append(b_joint_y.cpu().numpy())
        y_true["intent"].append(b_intent_y.cpu().numpy())
        y_true["scene"].append(b_scene_y.cpu().numpy())
        y_pred["joint"].append(outputs["joint_logits"].argmax(dim=1).cpu().numpy())
        y_pred["intent"].append(outputs["intent_logits"].argmax(dim=1).cpu().numpy())
        y_pred["scene"].append(outputs["scene_logits"].argmax(dim=1).cpu().numpy())
        if "modality_gates" in outputs:
            all_gates.append(outputs["modality_gates"].cpu().numpy())
    denom = max(total_samples, 1)
    arrays_true = {key: np.concatenate(value) if value else np.array([], dtype=np.int64) for key, value in y_true.items()}
    arrays_pred = {key: np.concatenate(value) if value else np.array([], dtype=np.int64) for key, value in y_pred.items()}
    return {
        "loss": total_loss / denom,
        "joint_acc": float(np.mean(arrays_true["joint"] == arrays_pred["joint"])) if len(arrays_true["joint"]) else 0.0,
        "intent_acc": float(np.mean(arrays_true["intent"] == arrays_pred["intent"])) if len(arrays_true["intent"]) else 0.0,
        "scene_acc": float(np.mean(arrays_true["scene"] == arrays_pred["scene"])) if len(arrays_true["scene"]) else 0.0,
        "joint_true": arrays_true["joint"],
        "joint_pred": arrays_pred["joint"],
        "intent_true": arrays_true["intent"],
        "intent_pred": arrays_pred["intent"],
        "scene_true": arrays_true["scene"],
        "scene_pred": arrays_pred["scene"],
        "avg_modality_gates": np.concatenate(all_gates, axis=0).mean(axis=0).tolist() if all_gates else [0.0] * 5,
        **{key: value / denom for key, value in loss_meter.items()},
    }


def train_missing(config, audio_in_anchor: bool = False, scaler_mode: str = "present_only", mask_missing_anchor: bool = False,
                  audio_refine: bool = False, audio_logit_blend: float = 0.30,
                  audio_intent_aux_weight: float = 0.25, use_missing_token: bool = True) -> Path:
    set_seed(config.seed)
    run_dir = ensure_dir(config.output_dir / get_run_id())
    # audio_refine=False 时强制 aux 权重为 0（V2-full 关闭时不引入任何 audio aux 监督）。
    effective_audio_aux = audio_intent_aux_weight if audio_refine else 0.0
    save_json(
        make_jsonable({
            **config.__dict__,
            "audio_in_anchor": audio_in_anchor,
            "scaler_mode": scaler_mode,
            "mask_missing_anchor": mask_missing_anchor,
            "audio_refine": audio_refine,
            "audio_logit_blend": audio_logit_blend,
            "audio_intent_aux_weight": effective_audio_aux,
            "use_missing_token": use_missing_token,
        }),
        run_dir / "run_config.json",
    )

    print("[step] build train dataset from raw data paths")
    full_dataset = E2EMultimodalDataset(config, "train")
    features, intent_labels, scene_labels, joint_labels = dataset_to_arrays(full_dataset)
    print("train users: A, B")
    print(f"[split] train videos -> {describe_samples(full_dataset.samples)}")

    (
        train_features_raw,
        val_features_raw,
        y_train_joint_raw,
        y_val_joint_raw,
        y_train_intent,
        y_val_intent,
        y_train_scene,
        y_val_scene,
    ) = split_train_val(config, features, joint_labels, intent_labels, scene_labels)

    # presence 必须在 scaler 之前、在原始特征上计算（切分后分别算）。
    train_presence = compute_presence(train_features_raw)
    val_presence = compute_presence(val_features_raw)
    print(f"[presence] train present-rate per modality: {train_presence.mean(axis=0).round(3).tolist()}")
    print(f"[presence] val present-rate per modality:   {val_presence.mean(axis=0).round(3).tolist()}")

    # scaler 拟合：present_only（V1 默认，只在在场样本上 fit）或 all（V0 原版，全样本 fit）。
    if scaler_mode == "all":
        scalers = fit_scalers(train_features_raw)
        print("[scaler] mode=all (fit on all samples, including zero-filled missing) — V0 baseline behavior")
    else:
        scalers = fit_scalers_present_only(train_features_raw, train_presence)
        print("[scaler] mode=present_only (fit on present samples only) — V1 default")
    train_features = apply_scalers(train_features_raw, scalers)
    val_features = apply_scalers(val_features_raw, scalers)
    y_train, label_encoder = encode_joint_labels(y_train_joint_raw)
    y_val = label_encoder.transform(y_val_joint_raw)
    intent_names = [INTENT_NAMES[index] for index in sorted(INTENT_NAMES)]
    scene_names = [SCENE_ID_TO_NAME[index] for index in sorted(SCENE_ID_TO_NAME)]
    joint_class_names = label_encoder.classes_.tolist()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader = make_loader_missing(train_features, y_train, y_train_intent, y_train_scene, train_presence, config.batch_size, True)
    val_loader = make_loader_missing(val_features, y_val, y_val_intent, y_val_scene, val_presence, config.batch_size, False)
    model = build_model_missing(
        config,
        len(label_encoder.classes_),
        num_intent_classes=len(intent_names),
        num_scene_classes=len(scene_names),
        joint_class_names=joint_class_names,
        audio_in_anchor=audio_in_anchor,
        mask_missing_anchor=mask_missing_anchor,
        audio_refine=audio_refine,
        audio_logit_blend=audio_logit_blend,
        use_missing_token=use_missing_token,
    ).to(device)
    criteria = {
        "joint": nn.CrossEntropyLoss(
            weight=build_class_weights(y_train, len(label_encoder.classes_), device),
            label_smoothing=config.label_smoothing,
        ),
        "intent": nn.CrossEntropyLoss(
            weight=build_class_weights(y_train_intent, len(intent_names), device),
            label_smoothing=config.label_smoothing,
        ),
        "scene": nn.CrossEntropyLoss(
            weight=build_class_weights(y_train_scene, len(scene_names), device),
            label_smoothing=config.label_smoothing,
        ),
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    best_val_joint_acc = -1.0
    best_val_intent_acc = -1.0
    best_val_scene_acc = -1.0
    best_val_loss = float("inf")
    best_selection_score = -1.0
    best_epoch = 0
    patience_counter = 0
    train_log_path = run_dir / "train_log.csv"
    train_log_fields = [
        "epoch",
        "train_loss",
        "train_joint_acc",
        "train_intent_acc",
        "train_scene_acc",
        "val_loss",
        "val_joint_acc",
        "val_intent_acc",
        "val_scene_acc",
        "val_selection_score",
        "lr",
        "train_joint_loss",
        "train_intent_loss",
        "train_scene_loss",
        "train_base_intent_loss",
        "train_gesture_intent_loss",
        "val_joint_loss",
        "val_intent_loss",
        "val_scene_loss",
        "val_base_intent_loss",
        "val_gesture_intent_loss",
    ]
    for epoch in range(1, config.epochs + 1):
        train_metrics = train_one_epoch_missing(model, train_loader, criteria, optimizer, device, config, effective_audio_aux)
        val_metrics = evaluate_missing(model, val_loader, criteria, device, config, effective_audio_aux)
        selection_score = compute_selection_score(val_metrics, config)
        lr = optimizer.param_groups[0]["lr"]
        write_csv_row(
            train_log_path,
            {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_joint_acc": train_metrics["joint_acc"],
                "train_intent_acc": train_metrics["intent_acc"],
                "train_scene_acc": train_metrics["scene_acc"],
                "val_loss": val_metrics["loss"],
                "val_joint_acc": val_metrics["joint_acc"],
                "val_intent_acc": val_metrics["intent_acc"],
                "val_scene_acc": val_metrics["scene_acc"],
                "val_selection_score": selection_score,
                "lr": lr,
                "train_joint_loss": train_metrics["joint_loss"],
                "train_intent_loss": train_metrics["intent_loss"],
                "train_scene_loss": train_metrics["scene_loss"],
                "train_base_intent_loss": train_metrics["base_intent_loss"],
                "train_gesture_intent_loss": train_metrics["gesture_intent_loss"],
                "val_joint_loss": val_metrics["joint_loss"],
                "val_intent_loss": val_metrics["intent_loss"],
                "val_scene_loss": val_metrics["scene_loss"],
                "val_base_intent_loss": val_metrics["base_intent_loss"],
                "val_gesture_intent_loss": val_metrics["gesture_intent_loss"],
            },
            train_log_fields,
        )
        print(
            f"epoch {epoch:03d}/{config.epochs:03d} "
            f"train_loss={train_metrics['loss']:.4f} train_joint={train_metrics['joint_acc']:.4f} "
            f"train_intent={train_metrics['intent_acc']:.4f} train_scene={train_metrics['scene_acc']:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} val_joint={val_metrics['joint_acc']:.4f} "
            f"val_intent={val_metrics['intent_acc']:.4f} val_scene={val_metrics['scene_acc']:.4f} "
            f"select={selection_score:.4f}"
        )
        improved = (selection_score > best_selection_score) or (
            np.isclose(selection_score, best_selection_score) and float(val_metrics["loss"]) < best_val_loss
        )
        if improved:
            best_selection_score = float(selection_score)
            best_val_joint_acc = float(val_metrics["joint_acc"])
            best_val_intent_acc = float(val_metrics["intent_acc"])
            best_val_scene_acc = float(val_metrics["scene_acc"])
            best_val_loss = float(val_metrics["loss"])
            best_epoch = epoch
            patience_counter = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": model_config_dict_missing(
                        config,
                        len(label_encoder.classes_),
                        audio_in_anchor,
                        mask_missing_anchor,
                        audio_refine,
                        audio_logit_blend,
                        use_missing_token,
                    ),
                    "best_epoch": best_epoch,
                    "best_val_acc": best_val_joint_acc,
                    "best_val_joint_acc": best_val_joint_acc,
                    "best_val_intent_acc": best_val_intent_acc,
                    "best_val_scene_acc": best_val_scene_acc,
                    "best_val_loss": best_val_loss,
                    "best_selection_score": best_selection_score,
                    "best_val_selection_score": best_selection_score,
                },
                run_dir / "best_model.pt",
            )
        else:
            patience_counter += 1
            if not config.no_early_stop and patience_counter >= config.patience:
                print(f"[early_stop] no validation selection_score improvement for {config.patience} epochs")
                break

    save_pickle(scalers, run_dir / "scalers.pkl")
    save_pickle(label_encoder, run_dir / "label_encoder.pkl")
    save_pickle(
        {
            "joint_class_names": joint_class_names,
            "intent_names": intent_names,
            "scene_names": scene_names,
        },
        run_dir / "label_mappings.pkl",
    )
    metrics = {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_joint_acc,
        "best_val_joint_acc": best_val_joint_acc,
        "best_val_intent_acc": best_val_intent_acc,
        "best_val_scene_acc": best_val_scene_acc,
        "best_val_loss": best_val_loss,
        "best_selection_score": best_selection_score,
        "best_val_selection_score": best_selection_score,
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "class_names": joint_class_names,
        "intent_names": intent_names,
        "scene_names": scene_names,
        "model_config": model_config_dict_missing(
            config,
            len(label_encoder.classes_),
            audio_in_anchor,
            mask_missing_anchor,
            audio_refine,
            audio_logit_blend,
            use_missing_token,
        ),
        "audio_in_anchor": bool(audio_in_anchor),
        "scaler_mode": scaler_mode,
        "mask_missing_anchor": bool(mask_missing_anchor),
        "audio_refine": bool(audio_refine),
        "audio_logit_blend": float(audio_logit_blend),
        "use_missing_token": bool(use_missing_token),
        "audio_intent_aux_weight": float(effective_audio_aux),
        "selection_rule": (
            "val_joint_acc "
            f"+ {config.selection_intent_weight} * val_intent_acc "
            f"+ {config.selection_scene_weight} * val_scene_acc"
        ),
        "train_users": list(TRAIN_USERS),
        "test_users": list(TEST_USERS),
    }
    save_json(make_jsonable(metrics), run_dir / "metrics.json")
    print(f"[saved] {run_dir}")
    return run_dir


def main() -> None:
    args = parse_args()
    config = build_config(
        model=args.model,
        data_root=args.data_root,
        output_dir=args.output_dir,
        cache_dir=args.cache_dir,
        features_dir=args.features_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        patience=args.patience,
        no_early_stop=args.no_early_stop,
    )
    train_missing(config, audio_in_anchor=args.audio_in_anchor, scaler_mode=args.scaler, mask_missing_anchor=args.mask_missing_anchor,
                  audio_refine=args.audio_refine, audio_logit_blend=args.audio_logit_blend,
                  audio_intent_aux_weight=args.audio_intent_aux_weight,
                  use_missing_token=args.use_missing_token)


if __name__ == "__main__":
    main()
