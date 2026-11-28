#!/usr/bin/env python3
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import lime
import lime.lime_image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm

if __package__:
    from scripts._paths import portable_path
else:
    from _paths import portable_path

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
EXPERIMENTS = ("A", "B", "C1", "C2")
SEED = 42


class ManifestDataset(Dataset):
    def __init__(self, rows, class_to_idx, transform):
        self.rows = rows
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["path"]) as image:
            image = image.convert("RGB")
        return self.transform(image), self.class_to_idx[row["class"]], row["path"]


def load_model(experiment, classes, device):
    model = resnet18(weights=ResNet18_Weights.DEFAULT if experiment == "B" or experiment == "C2" else None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    checkpoint = torch.load(f"experiments/checkpoints/experiment_{experiment}_seed_42.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to(device)
    return model


def eval_transform():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])


def raw_rgb(path):
    with Image.open(path) as image:
        image = image.convert("RGB")
        image = image.resize((224, 224), Image.Resampling.BILINEAR)
        return np.asarray(image)


def grad_cam(model, path, target_index, device):
    tensor = eval_transform()(Image.open(path).convert("RGB")).unsqueeze(0).to(device)
    activations = []
    gradients = []

    def forward_hook(module, inputs, output):
        activations.append(output)

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])

    handle1 = model.layer4.register_forward_hook(forward_hook)
    handle2 = model.layer4.register_full_backward_hook(backward_hook)
    model.zero_grad(set_to_none=True)
    logits = model(tensor)
    logits[0, target_index].backward()
    handle1.remove()
    handle2.remove()

    act = activations[0].detach()
    grad = gradients[0].detach()
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = (weights * act).sum(dim=1, keepdim=True).relu()
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam = torch.nn.functional.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)
    heatmap = cam[0, 0].detach().cpu().numpy()
    confidence = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
    return heatmap, confidence


def linear_cka(x, y):
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    gram_x = x @ x.T
    gram_y = y @ y.T
    hsic = np.trace(gram_x @ gram_y)
    norm = np.sqrt(np.trace(gram_x @ gram_x) * np.trace(gram_y @ gram_y) + 1e-12)
    return float(hsic / norm)


def stage_features(model, tensor, stages, device):
    tensor = tensor.to(device)
    output = model.conv1(tensor)
    if "conv1" in stages:
        stages["conv1"] = output
    output = model.bn1(output)
    output = model.relu(output)
    output = model.maxpool(output)
    for name, block in (("layer1", model.layer1), ("layer2", model.layer2), ("layer3", model.layer3), ("layer4", model.layer4)):
        output = block(output)
        stages[name] = output
    return stages


def flatten_feature_maps(stage_output):
    if len(stage_output.shape) == 4:
        x = stage_output.mean(dim=(2, 3))
    else:
        x = stage_output
    return x.detach().cpu().numpy()


def pairwise_heatmap_metrics(maps):
    rows = []
    keys = list(maps)
    for i, left in enumerate(keys):
        a = maps[left].ravel()
        for right in keys[i + 1:]:
            b = maps[right].ravel()
            pearson = float(np.corrcoef(a, b)[0, 1]) if np.std(a) and np.std(b) else 0.0
            threshold = np.partition(a, -max(1, int(a.size * 0.10)))[-max(1, int(a.size * 0.10))]
            top_a = set(np.flatnonzero(a >= threshold).tolist())
            threshold = np.partition(b, -max(1, int(b.size * 0.10)))[-max(1, int(b.size * 0.10))]
            top_b = set(np.flatnonzero(b >= threshold).tolist())
            iou = len(top_a & top_b) / max(1, len(top_a | top_b))
            rows.append({"pair": f"{left}-{right}", "pearson": pearson, "top10_iou": iou})
    return rows


def shap_attribution(model, paths, background_paths, class_to_idx, device):
    model = model.cpu()
    transform = eval_transform()
    background = torch.stack([transform(Image.open(p).convert("RGB")) for p in background_paths])
    inputs = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths])
    explainer = shap.GradientExplainer(model, background)
    values = explainer.shap_values(inputs)
    if isinstance(values, list):
        values = np.stack([np.asarray(v) for v in values], axis=-1)
    else:
        values = np.asarray(values)

    rows = []
    maps = {}
    with torch.no_grad():
        logits = model(inputs)
        predictions = logits.argmax(dim=1).cpu().tolist()
    for i, path in enumerate(paths):
        target = predictions[i]
        arr = values[i]
        if arr.ndim == 4:
            score = arr[..., target]
        elif arr.ndim == 5:
            score = arr[..., target, 0]
        else:
            score = arr
        if score.shape[:2] != (224, 224):
            score = np.transpose(score, (1, 2, 0))
        if score.ndim == 3:
            score = np.abs(score).mean(axis=-1)
        score = (score - score.min()) / (np.ptp(score) + 1e-8)
        maps[str(path)] = score
        rows.append({"path": str(path), "predicted_index": target, "attribution_l1": float(np.abs(score).sum())})
    return rows, maps


def lime_attributions(model, paths, class_to_idx, device):
    model = model.cpu().eval()
    transform = eval_transform()
    explainer = lime.lime_image.LimeImageExplainer(random_seed=SEED)

    def predict(images):
        tensors = torch.stack([transform(Image.fromarray(image.astype(np.uint8))) for image in images])
        with torch.no_grad():
            logits = model(tensors)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs

    rows = []
    maps = {}
    for path in tqdm(paths, desc="LIME"):
        image = raw_rgb(path)
        with torch.no_grad():
            logits = model(transform(Image.fromarray(image)).unsqueeze(0))
            predicted = int(logits.argmax(dim=1).item())
        explanation = explainer.explain_instance(image, predict, labels=[predicted], top_labels=1, hide_color=0, num_samples=100, num_features=50)
        _, mask = explanation.get_image_and_mask(predicted, positive_only=False, num_features=50, hide_rest=False)
        lime_map = np.abs(mask).astype(np.float32)
        lime_map = (lime_map - lime_map.min()) / (np.ptp(lime_map) + 1e-8)
        maps[str(path)] = lime_map
        rows.append({"path": str(path), "predicted_index": predicted, "attribution_l1": float(np.abs(lime_map).sum())})
    return rows, maps


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--representative-count", type=int, default=24)
    parser.add_argument("--lime-shap-count", type=int, default=8)
    parser.add_argument("--cka-count", type=int, default=128)
    parser.add_argument("--skip-heavy", action="store_true")
    args = parser.parse_args()

    root = Path.cwd()
    report_dir = root / "reports/interpretability"
    grad_dir = report_dir / "gradcam"
    shap_dir = report_dir / "shap"
    lime_dir = report_dir / "lime"
    for directory in (report_dir, grad_dir, shap_dir, lime_dir):
        directory.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader((root / "data/processed/plantvillage_manifest.csv").open()))
    test_rows = sorted((row for row in rows if row["split"] == "test"), key=lambda row: row["path"])
    classes = sorted({row["class"] for row in rows})
    class_to_idx = {name: i for i, name in enumerate(classes)}
    transform = eval_transform()
    loader = DataLoader(ManifestDataset(test_rows, class_to_idx, transform), batch_size=64, shuffle=False, num_workers=2)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    models = {exp: load_model(exp, classes, device) for exp in EXPERIMENTS}

    predictions = {exp: [] for exp in EXPERIMENTS}
    confidences = {exp: [] for exp in EXPERIMENTS}
    print("[1/5] Evaluating fixed test set for representative-case selection", flush=True)
    with torch.no_grad():
        for images, labels, paths in tqdm(loader, desc="test"):
            for exp, model in models.items():
                logits = model(images.to(device))
                probs = torch.softmax(logits, dim=1)
                predictions[exp].extend(logits.argmax(dim=1).cpu().tolist())
                confidences[exp].extend(probs.max(dim=1).values.cpu().tolist())

    truth = [class_to_idx[row["class"]] for row in test_rows]
    test_paths = [row["path"] for row in test_rows]
    all_correct = []
    all_incorrect = []
    disagreement = []
    for i, path in enumerate(test_paths):
        preds = [predictions[exp][i] for exp in EXPERIMENTS]
        if all(pred == truth[i] for pred in preds):
            all_correct.append(i)
        elif all(pred != truth[i] for pred in preds):
            all_incorrect.append(i)
        if len(set(preds)) > 1:
            disagreement.append(i)

    def first(n, indices):
        return indices[:n]

    representative = []
    for indices in (all_correct, disagreement, all_incorrect):
        representative.extend(first(max(1, args.representative_count // 3), indices))
    representative = list(dict.fromkeys(representative))[:args.representative_count]
    lime_shap_indices = representative[:args.lime_shap_count]

    print("[2/5] Generating Grad-CAM", flush=True)
    gradcam_rows = []
    gradcam_pair_rows = []
    for exp, model in models.items():
        model.to(device)
        for i in tqdm(representative, desc=f"Grad-CAM {exp}"):
            path = test_paths[i]
            target = predictions[exp][i]
            heatmap, confidence = grad_cam(model, path, target, device)
            rgb = raw_rgb(path)
            heatmap_uint8 = np.uint8(255 * heatmap)
            heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
            overlay = np.uint8(0.55 * rgb + 0.45 * cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB))
            filename = f"{i:05d}_{exp}_gradcam.png"
            plt.imsave(grad_dir / filename, overlay)

            yy, xx = np.indices(heatmap.shape)
            weight = heatmap / (heatmap.sum() + 1e-8)
            center_x = float((xx * weight).sum()) / 224
            center_y = float((yy * weight).sum()) / 224
            top10_mean = float(np.mean(np.sort(heatmap.ravel())[-int(heatmap.size * 0.10):]))
            gradcam_rows.append({
                "index": i,
                "path": portable_path(path, root),
                "truth": classes[truth[i]],
                "experiment": exp,
                "predicted": classes[target],
                "correct": target == truth[i],
                "confidence": float(confidence[target]),
                "center_x": center_x,
                "center_y": center_y,
                "top10_mean": top10_mean,
            })

    for i in tqdm(representative, desc="Grad-CAM pairs"):
        path = test_paths[i]
        maps = {}
        for exp, model in models.items():
            target = predictions[exp][i]
            heatmap, _ = grad_cam(model, path, target, device)
            maps[exp] = heatmap
        for pair in pairwise_heatmap_metrics(maps):
            pair.update({"index": i, "path": portable_path(path, root)})
            gradcam_pair_rows.append(pair)

    with (report_dir / "gradcam_heatmaps.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(gradcam_rows[0]))
        writer.writeheader(); writer.writerows(gradcam_rows)
    with (report_dir / "gradcam_pairwise.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["index", "path", "pair", "pearson", "top10_iou"])
        writer.writeheader(); writer.writerows(gradcam_pair_rows)

    transfer_rows = []
    for exp, steel in (("C1", "experiment_C1_steel_seed_42.pt"), ("C2", "experiment_C2_steel_seed_42.pt")):
        target = models[exp].state_dict()
        source = torch.load(f"experiments/checkpoints/{steel}", map_location="cpu", weights_only=False)["model_state_dict"]
        cosines = []
        compared = 0
        for name, target_tensor in target.items():
            if name in source and target_tensor.shape == source[name].shape and target_tensor.numel() > 1:
                a = target_tensor.detach().cpu().float().flatten()
                b = source[name].detach().cpu().float().flatten()
                cosines.append(float(torch.nn.functional.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()))
                compared += 1
        transfer_rows.append({"target": exp, "source": exp + "_STEEL", "mean_parameter_cosine": float(np.mean(cosines)), "parameter_tensors_compared": compared})
    with (report_dir / "weight_transfer.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["target", "source", "mean_parameter_cosine", "parameter_tensors_compared"])
        writer.writeheader(); writer.writerows(transfer_rows)

    print("[3/5] Measuring linear CKA", flush=True)
    cka_rows = []
    cka_paths = test_paths[:args.cka_count]
    cka_loader = DataLoader(ManifestDataset([row for row in test_rows[:args.cka_count]], class_to_idx, transform), batch_size=32, shuffle=False, num_workers=2)
    stage_names = ("conv1", "layer1", "layer2", "layer3", "layer4")
    stage_outputs = {exp: {stage: [] for stage in stage_names} for exp in EXPERIMENTS}
    for exp, model in models.items():
        model.to("cpu")
        with torch.no_grad():
            for images, labels, paths in tqdm(cka_loader, desc=f"CKA {exp}"):
                stages = stage_features(model, images, {stage: None for stage in stage_names}, torch.device("cpu"))
                for stage in stage_names:
                    stage_outputs[exp][stage].append(flatten_feature_maps(stages[stage]))
    for stage in stage_names:
        stage_arrays = {exp: np.concatenate(stage_outputs[exp][stage], axis=0) for exp in EXPERIMENTS}
        for i, left in enumerate(EXPERIMENTS):
            for right in EXPERIMENTS[i + 1:]:
                cka_rows.append({"stage": stage, "pair": f"{left}-{right}", "cka": linear_cka(stage_arrays[left], stage_arrays[right])})
    with (report_dir / "cka.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["stage", "pair", "cka"])
        writer.writeheader(); writer.writerows(cka_rows)

    shap_rows = []
    lime_rows = []
    shap_maps_by_exp = {}
    lime_maps_by_exp = {}
    if not args.skip_heavy:
        print("[4/5] Generating SHAP", flush=True)
        heavy_paths = [test_paths[i] for i in lime_shap_indices]
        background_paths = test_paths[:min(32, len(test_paths))]
        for exp, model in models.items():
            rows_shap, maps = shap_attribution(model, heavy_paths, background_paths, class_to_idx, torch.device("cpu"))
            for row in rows_shap:
                row["experiment"] = exp
                row["path"] = portable_path(row["path"], root)
            shap_rows.extend(rows_shap)
            shap_maps_by_exp[exp] = maps
            for j, path in enumerate(heavy_paths):
                rgb = raw_rgb(path)
                score = maps[str(path)]
                overlay = np.uint8(0.65 * rgb + 0.35 * cv2.applyColorMap(np.uint8(255 * score), cv2.COLORMAP_TURBO)[..., ::-1])
                plt.imsave(shap_dir / f"{lime_shap_indices[j]:05d}_{exp}_shap.png", overlay)

        print("[5/5] Generating LIME", flush=True)
        for exp, model in models.items():
            rows_lime, maps = lime_attributions(model, heavy_paths, class_to_idx, torch.device("cpu"))
            for row in rows_lime:
                row["experiment"] = exp
                row["path"] = portable_path(row["path"], root)
            lime_rows.extend(rows_lime)
            lime_maps_by_exp[exp] = maps
            for j, path in enumerate(heavy_paths):
                rgb = raw_rgb(path)
                lime_map = maps[str(path)]
                overlay = np.uint8(0.65 * rgb + 0.35 * cv2.applyColorMap(np.uint8(255 * lime_map), cv2.COLORMAP_TURBO)[..., ::-1])
                plt.imsave(lime_dir / f"{lime_shap_indices[j]:05d}_{exp}_lime.png", overlay)

    if args.skip_heavy:
        with (report_dir / "shap_attributions.csv").open(newline="") as handle:
            shap_rows = list(csv.DictReader(handle))
        with (report_dir / "lime_attributions.csv").open(newline="") as handle:
            lime_rows = list(csv.DictReader(handle))
    else:
        with (report_dir / "shap_attributions.csv").open("w", newline="") as handle:
            fieldnames = ["experiment", "path", "predicted_index", "attribution_l1"]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader(); writer.writerows(shap_rows)
        with (report_dir / "lime_attributions.csv").open("w", newline="") as handle:
            fieldnames = ["experiment", "path", "predicted_index", "attribution_l1"]
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader(); writer.writerows(lime_rows)

    summary = {
        "seed": SEED,
        "test_images_considered": len(test_rows),
        "representative_images": len(representative),
        "shap_lime_images": len(lime_shap_indices),
        "experiments": list(EXPERIMENTS),
        "classes": len(classes),
        "methods": ["Grad-CAM layer4", "SHAP GradientExplainer", "LIME 50-superpixel 100-sample local explanation", "linear CKA", "parameter cosine similarity"],
        "caveat": "Heatmaps and attributions explain model behavior for trained checkpoints; CKA and parameter similarity provide complementary evidence of representation transfer but do not prove source-domain feature provenance.",
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    report = [
        "# Interpretability and Feature-Transfer Analysis",
        "",
        "## Scope",
        f"- Full-data checkpoints A, B, C1 and C2, seed {SEED}",
        f"- Fixed test set: {len(test_rows)} PlantVillage images",
        f"- Grad-CAM representative cases: {len(representative)}",
        f"- SHAP/LIME local cases: {len(lime_shap_indices) if not args.skip_heavy else 0}",
        "- Feature-transfer evidence: linear CKA and parameter cosine similarity",
        "",
        "## Methods",
        "- Grad-CAM: final ResNet18 layer4 spatial attribution for each pathway's predicted class.",
        "- SHAP: GradientExplainer with 32 fixed test-set backgrounds.",
        "- LIME: 50 superpixels and 100 perturbed samples per local explanation.",
        "- CKA: activation similarity across conv1, layer1, layer2, layer3 and layer4.",
        "- Parameter cosine: shared tensor alignment for C1/C1-Steel and C2/C2-Steel.",
        "",
        "## Interpretation",
        "CKA and parameter similarity describe representation and weight alignment. They do not prove that individual steel features remain visually identical after target fine-tuning.",
        "Grad-CAM, SHAP and LIME describe target-model behavior for selected cases; they are not causal evidence of training-data origin.",
        "",
        "## Reproducibility",
        "- Seed: 42",
        "- Device preference: MPS for Grad-CAM/CKA; CPU for SHAP and LIME",
        "- Original PlantVillage manifest and split caveat apply",
        "",
    ]
    (report_dir / "analysis_report.md").write_text("\n".join(report) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
