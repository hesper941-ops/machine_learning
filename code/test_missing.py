from __future__ import annotations

"""V1 测试入口：显式缺失表示（missing token + present-only scaler）。

复用 test.py 中与模型无关的报表/预测保存逻辑（save_predictions、split_joint_names），
以及 train_missing.py 的 evaluate_missing / make_loader_missing。不修改 test.py 本身。
"""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from e2e_config import INTENT_NAMES, SCENE_ID_TO_NAME, build_config
from e2e_dataset import E2EMultimodalDataset, dataset_to_arrays, describe_samples
from e2e_missing_common import compute_presence, make_loader_missing
from e2e_models_missing import build_model_missing
from e2e_utils import compute_accuracy, ensure_dir, load_pickle, save_json, make_jsonable
from train import apply_scalers
from train_missing import evaluate_missing
from test import save_predictions, split_joint_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end multimodal AR testing with explicit missing representation (V1)")
    parser.add_argument("--model", default="baseline", choices=["baseline", "improved"])
    parser.add_argument("--data-root", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--features-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audio-logit-blend", type=float, default=0.30,
                        help="fallback structural blend strength for audio auxiliary intent logits when checkpoint has no model_config")
    return parser.parse_args()


def apply_checkpoint_model_config_missing(config, checkpoint: dict, audio_logit_blend: float = 0.30) -> tuple:
    """从 checkpoint 恢复 E2EConfig 已有字段，并单独返回 audio_in_anchor（不属于 frozen config）。"""
    model_config = checkpoint.get("model_config")
    if not model_config:
        print("[warn] checkpoint has no model_config; falling back to command-line/default model parameters")
        return config, False, False, False, float(audio_logit_blend), True
    new_config = replace(
        config,
        model=model_config.get("model", config.model),
        model_dim=int(model_config.get("model_dim", config.model_dim)),
        num_latents=int(model_config.get("num_latents", config.num_latents)),
        depth=int(model_config.get("depth", config.depth)),
        num_heads=int(model_config.get("num_heads", config.num_heads)),
        dropout=float(model_config.get("dropout", config.dropout)),
        learning_rate=float(model_config.get("learning_rate", config.learning_rate)),
        weight_decay=float(model_config.get("weight_decay", config.weight_decay)),
        label_smoothing=float(model_config.get("label_smoothing", config.label_smoothing)),
        grad_clip_norm=float(model_config.get("grad_clip_norm", config.grad_clip_norm)),
        intent_aux_weight=float(model_config.get("intent_aux_weight", config.intent_aux_weight)),
        scene_aux_weight=float(model_config.get("scene_aux_weight", config.scene_aux_weight)),
        gesture_intent_aux_weight=float(model_config.get("gesture_intent_aux_weight", config.gesture_intent_aux_weight)),
        base_intent_aux_weight=float(model_config.get("base_intent_aux_weight", config.base_intent_aux_weight)),
        selection_intent_weight=float(model_config.get("selection_intent_weight", config.selection_intent_weight)),
        selection_scene_weight=float(model_config.get("selection_scene_weight", config.selection_scene_weight)),
        min_gate=float(model_config.get("min_gate", config.min_gate)),
        imu_max_scale=float(model_config.get("imu_max_scale", config.imu_max_scale)),
        audio_max_scale=float(model_config.get("audio_max_scale", config.audio_max_scale)),
        intent_refine_scale=float(model_config.get("intent_refine_scale", config.intent_refine_scale)),
        gesture_logit_blend=float(model_config.get("gesture_logit_blend", config.gesture_logit_blend)),
    )
    audio_in_anchor = bool(model_config.get("audio_in_anchor", False))
    mask_missing_anchor = bool(model_config.get("mask_missing_anchor", False))
    audio_refine = bool(model_config.get("audio_refine", False))
    audio_logit_blend = float(model_config.get("audio_logit_blend", audio_logit_blend))
    use_missing_token = bool(model_config.get("use_missing_token", True))
    return new_config, audio_in_anchor, mask_missing_anchor, audio_refine, audio_logit_blend, use_missing_token


def test_missing(config, checkpoint_path: Path, audio_logit_blend: float = 0.30) -> Path:
    run_dir = checkpoint_path.parent
    output_dir = ensure_dir(run_dir / "test")
    scalers = load_pickle(run_dir / "scalers.pkl")
    label_encoder = load_pickle(run_dir / "label_encoder.pkl")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    config, audio_in_anchor, mask_missing_anchor, audio_refine, audio_logit_blend, use_missing_token = apply_checkpoint_model_config_missing(
        config,
        checkpoint,
        audio_logit_blend,
    )

    print("[step] build test dataset from raw data paths")
    test_dataset = E2EMultimodalDataset(config, "test")
    features_raw, intent_labels, scene_labels, joint_labels_raw = dataset_to_arrays(test_dataset)
    print("test users: C")
    print(f"[split] test videos -> {describe_samples(test_dataset.samples)}")

    # presence 必须在 scaler 之前、在原始特征上计算。
    presence = compute_presence(features_raw)
    print(f"[presence] test present-rate per modality: {presence.mean(axis=0).round(3).tolist()}")
    features = apply_scalers(features_raw, scalers)
    y_test = label_encoder.transform(joint_labels_raw)

    intent_names = [INTENT_NAMES[index] for index in sorted(INTENT_NAMES)]
    scene_names = [SCENE_ID_TO_NAME[index] for index in sorted(SCENE_ID_TO_NAME)]
    joint_names = label_encoder.classes_.tolist()
    model = build_model_missing(
        config,
        len(label_encoder.classes_),
        num_intent_classes=len(intent_names),
        num_scene_classes=len(scene_names),
        joint_class_names=joint_names,
        audio_in_anchor=audio_in_anchor,
        mask_missing_anchor=mask_missing_anchor,
        audio_refine=audio_refine,
        audio_logit_blend=audio_logit_blend,
        use_missing_token=use_missing_token,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    loader = make_loader_missing(features, y_test, intent_labels, scene_labels, presence, config.batch_size, False)
    criteria = {
        "joint": nn.CrossEntropyLoss(),
        "intent": nn.CrossEntropyLoss(),
        "scene": nn.CrossEntropyLoss(),
    }
    test_metrics = evaluate_missing(model, loader, criteria, device, config)
    test_loss = test_metrics["loss"]
    joint_acc = test_metrics["joint_acc"]
    y_true = test_metrics["joint_true"]
    y_pred = test_metrics["joint_pred"]

    true_joint = label_encoder.inverse_transform(y_true)
    pred_joint = label_encoder.inverse_transform(y_pred)
    true_scene, true_intent = split_joint_names(true_joint)
    pred_scene, pred_intent = split_joint_names(pred_joint)
    pred_intent_head = np.array([intent_names[index] for index in test_metrics["intent_pred"]], dtype=object)
    pred_scene_head = np.array([scene_names[index] for index in test_metrics["scene_pred"]], dtype=object)

    joint_report = classification_report(true_joint, pred_joint, labels=joint_names, target_names=joint_names, zero_division=0, digits=4)
    intent_report = classification_report(true_intent, pred_intent, labels=intent_names, target_names=intent_names, zero_division=0, digits=4)
    scene_report = classification_report(true_scene, pred_scene, labels=scene_names, target_names=scene_names, zero_division=0, digits=4)
    intent_head_report = classification_report(true_intent, pred_intent_head, labels=intent_names, target_names=intent_names, zero_division=0, digits=4)
    scene_head_report = classification_report(true_scene, pred_scene_head, labels=scene_names, target_names=scene_names, zero_division=0, digits=4)

    print("[joint]")
    print(joint_report)
    print("[intent]")
    print(intent_report)
    print("[scene]")
    print(scene_report)
    print("[intent_head]")
    print(intent_head_report)
    print("[scene_head]")
    print(scene_head_report)

    joint_cm = confusion_matrix(true_joint, pred_joint, labels=joint_names)
    intent_cm = confusion_matrix(true_intent, pred_intent, labels=intent_names)
    scene_cm = confusion_matrix(true_scene, pred_scene, labels=scene_names)
    intent_head_cm = confusion_matrix(true_intent, pred_intent_head, labels=intent_names)
    scene_head_cm = confusion_matrix(true_scene, pred_scene_head, labels=scene_names)
    metrics = {
        "test_loss": float(test_loss),
        "joint_accuracy": float(joint_acc),
        "intent_accuracy": compute_accuracy(true_intent, pred_intent),
        "scene_accuracy": compute_accuracy(true_scene, pred_scene),
        "intent_accuracy_from_head": compute_accuracy(true_intent, pred_intent_head),
        "scene_accuracy_from_head": compute_accuracy(true_scene, pred_scene_head),
        "avg_modality_gates": test_metrics["avg_modality_gates"],
        "audio_in_anchor": bool(audio_in_anchor),
        "mask_missing_anchor": bool(mask_missing_anchor),
        "audio_refine": bool(audio_refine),
        "audio_logit_blend": float(audio_logit_blend),
        "use_missing_token": bool(use_missing_token),
        "classification_report": joint_report,
        "intent_classification_report": intent_report,
        "scene_classification_report": scene_report,
        "intent_head_classification_report": intent_head_report,
        "scene_head_classification_report": scene_head_report,
        "joint_confusion_matrix": joint_cm.tolist(),
        "intent_confusion_matrix": intent_cm.tolist(),
        "scene_confusion_matrix": scene_cm.tolist(),
        "intent_head_confusion_matrix": intent_head_cm.tolist(),
        "scene_head_confusion_matrix": scene_head_cm.tolist(),
        "joint_class_names": joint_names,
        "intent_class_names": intent_names,
        "scene_class_names": scene_names,
    }
    save_json(make_jsonable(metrics), output_dir / "test_metrics.json")
    save_predictions(output_dir / "test_predictions.csv", test_dataset, true_joint, pred_joint, pred_intent_head, pred_scene_head)
    print(f"[saved] {output_dir}")
    return output_dir


def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")
    config = build_config(
        model=args.model,
        data_root=args.data_root,
        output_dir=str(checkpoint_path.parent),
        cache_dir=args.cache_dir,
        features_dir=args.features_dir,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    test_missing(config, checkpoint_path, audio_logit_blend=args.audio_logit_blend)


if __name__ == "__main__":
    main()
