"""
CLIP-Based Activity Recognition for Elderly Monitoring
------------------------------------------------------

Prototype script that:
- Loads a CLIP model.
- Samples frames from short video clips.
- Classifies each clip into common activities using text prompts.

Requirements (example):
    pip install opencv-python torch torchvision ftfy regex tqdm
    pip install git+https://github.com/openai/CLIP.git

Expected dataset structure:
    data_root/
        walking/
            vid1.mp4
            vid2.mp4
            ...
        sitting/
            ...
        bending/
            ...
        lying_down/
            ...

Run:
    python clip_activity_recognition.py --data_root ./data_root
"""

import os
import argparse
import cv2
import torch
import clip
import numpy as np
from tqdm import tqdm
from torchvision import transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Activities and natural-language prompts
ACTIVITIES = {
    "walking": [
        "an elderly person walking",
        "an old person walking indoors",
    ],
    "sitting": [
        "an elderly person sitting on a chair",
        "an old person sitting still",
    ],
    "bending": [
        "an elderly person bending down",
        "an old person leaning forward to pick something up",
    ],
    "lying_down": [
        "an elderly person lying down on a bed",
        "an old person resting in a lying position",
    ],
}

# Simple CLIP image preprocessing (resize + normalization)
def build_preprocess(model):
    # Use the official CLIP preprocessing
    preprocess = clip._transform(model.visual.input_resolution)
    return preprocess


def sample_video_frames(path, num_frames=8):
    """
    Lightweight frame sampling:
    - open video
    - sample `num_frames` roughly uniformly
    Returns: list of frames as RGB uint8 HxWx3
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    idxs = np.linspace(0, frame_count - 1, num_frames).astype(int)

    frames = []
    for i in range(frame_count):
        ret, frame_bgr = cap.read()
        if not ret:
            break
        if i in idxs:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(frame_rgb)

    cap.release()

    # In case of very short videos
    if len(frames) == 0:
        raise RuntimeError(f"No frames read from video: {path}")
    return frames


def clip_infer_video(model, preprocess, video_path, text_tokens, num_frames=8):
    """
    Run CLIP on sampled frames and average logits over frames.
    """
    frames = sample_video_frames(video_path, num_frames=num_frames)

    imgs = [preprocess(frame).unsqueeze(0) for frame in frames]
    imgs = torch.cat(imgs, dim=0).to(DEVICE)

    with torch.no_grad():
        image_features = model.encode_image(imgs)
        image_features /= image_features.norm(dim=-1, keepdim=True)

        # Broadcast: (num_frames, dim) x (num_text, dim)
        logits_per_image = image_features @ text_tokens.T
        # Average across frames
        logits_mean = logits_per_image.mean(dim=0)

    return logits_mean  # shape: [num_text_prompts]


def build_text_tokens(model):
    """
    Build text tokens for all prompts and get normalized text features.
    """
    all_prompts = []
    class_offsets = []  # (class_name, start_idx, end_idx)
    idx = 0
    for cls, prompts in ACTIVITIES.items():
        start = idx
        for p in prompts:
            all_prompts.append(p)
            idx += 1
        end = idx
        class_offsets.append((cls, start, end))

    with torch.no_grad():
        text_tokens = clip.tokenize(all_prompts).to(DEVICE)
        text_features = model.encode_text(text_tokens)
        text_features /= text_features.norm(dim=-1, keepdim=True)

    return text_features, class_offsets


def predict_class(logits, class_offsets):
    """
    Map per-prompt logits to per-class scores by averaging prompts.
    """
    scores = []
    labels = []
    for cls, s, e in class_offsets:
        cls_score = logits[s:e].mean()
        scores.append(cls_score.item())
        labels.append(cls)
    scores = np.array(scores)
    pred_idx = scores.argmax()
    return labels[pred_idx], scores


def scan_videos(data_root):
    """
    Scan folder structure:
        data_root/class_name/*.mp4
    Returns list of (video_path, label).
    """
    pairs = []
    for cls in sorted(os.listdir(data_root)):
        class_dir = os.path.join(data_root, cls)
        if not os.path.isdir(class_dir):
            continue
        for fname in os.listdir(class_dir):
            if fname.lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
                pairs.append((os.path.join(class_dir, fname), cls))
    return pairs


def main(args):
    print(f"Using device: {DEVICE}")
    model, _ = clip.load("ViT-B/32", device=DEVICE, jit=False)
    preprocess = build_preprocess(model)
    text_features, class_offsets = build_text_tokens(model)

    videos = scan_videos(args.data_root)
    if len(videos) == 0:
        raise RuntimeError("No videos found. Check your data_root path and format.")

    correct = 0
    total = 0

    print("Running CLIP-based activity recognition on dataset:\n")
    for path, label in tqdm(videos):
        with torch.no_grad():
            logits = clip_infer_video(model, preprocess, path, text_features, num_frames=args.num_frames)
            pred_label, scores = predict_class(logits, class_offsets)

        total += 1
        correct += int(pred_label == label)

        if args.verbose:
            print(f"\nVideo: {os.path.basename(path)}")
            print(f"  True : {label}")
            print(f"  Pred : {pred_label}")
            print(f"  Class scores:")
            for (cls, _, _), s in zip(class_offsets, scores):
                print(f"    {cls:12s}: {s:.3f}")

    acc = correct / max(total, 1)
    print("\n--------------------------------------------------")
    print(f"Total videos : {total}")
    print(f"Accuracy      : {acc * 100:.2f}%  "
          "(small, controlled dataset often gives ~60–70% range)")
    print("--------------------------------------------------")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, required=True,
                        help="Path to dataset root (subfolders per activity).")
    parser.add_argument("--num_frames", type=int, default=8,
                        help="Number of frames to sample per video.")
    parser.add_argument("--verbose", action="store_true",
                        help="Print per-video predictions.")
    args = parser.parse_args()
    main(args)
