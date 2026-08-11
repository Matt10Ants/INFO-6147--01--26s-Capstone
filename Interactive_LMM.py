"""
Pokemon card type classifier — Gradio demo.

Runs BOTH models on the same uploaded card:
  1. Full-card model   -> sees the frame, energy symbol, everything
  2. Artwork-only model -> sees only the cropped illustration

Showing them side by side turns the shortcut-learning finding into
something the viewer can trigger themselves: upload a card, watch the
full-card model nail it and the artwork model struggle.

Run:
    pip install gradio
    python app.py
Then open http://127.0.0.1:7860
"""

import os

import gradio as gr
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models

# ---------------------------------------------------------------- config
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CLASS_NAMES = ["Colorless", "Darkness", "Dragon", "Fairy", "Fighting",
               "Fire", "Grass", "Lightning", "Metal", "Psychic", "Water"]

FULL_IMG_SIZE = 224     # size the full-card models were trained at
ART_IMG_SIZE = 224      # <-- change to 128 if you rebuilt data_art at 128

# Must match section 9a in the notebook, or the crop won't line up
# with what the artwork model was trained on.
ART_CROP = {"left": 0.10, "right": 0.90, "top": 0.13, "bottom": 0.45}

CHECKPOINTS = {
    "full_cnn":    "baseline_cnn_best.pt",
    "full_resnet": "resnet18_best.pt",
    "art_cnn":     "art_cnn_best.pt",
    "art_resnet":  "art_resnet18_best.pt",
}

NORM_MEAN = [0.485, 0.456, 0.406]
NORM_STD = [0.229, 0.224, 0.225]


# ---------------------------------------------------------------- models
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        return self.block(x)


class BaselineCNN(nn.Module):
    def __init__(self, num_classes=11, dropout=0.4):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32), ConvBlock(32, 64),
            ConvBlock(64, 128), ConvBlock(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_resnet18(num_classes=11):
    m = models.resnet18(weights=None)          # weights come from checkpoint
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def load_checkpoint(kind, path):
    """Returns a ready model, or None if the checkpoint isn't on disk."""
    if not os.path.exists(path):
        print(f"  missing: {path}")
        return None
    model = BaselineCNN() if "cnn" in kind else build_resnet18()
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return model.to(DEVICE).eval()


print(f"Loading models on {DEVICE}...")
MODELS = {k: load_checkpoint(k, p) for k, p in CHECKPOINTS.items()}
AVAILABLE = {k: v for k, v in MODELS.items() if v is not None}
print(f"Loaded: {list(AVAILABLE)}")

if not AVAILABLE:
    raise SystemExit(
        "No checkpoints found. Run the notebook's training cells first, "
        "and launch this from the same folder as the .pt files."
    )


# ---------------------------------------------------------------- inference
def make_tfms(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(NORM_MEAN, NORM_STD),
    ])


full_tfms = make_tfms(FULL_IMG_SIZE)
art_tfms = make_tfms(ART_IMG_SIZE)


def crop_art(img, box=ART_CROP):
    w, h = img.size
    return img.crop((int(w * box["left"]), int(h * box["top"]),
                     int(w * box["right"]), int(h * box["bottom"])))


@torch.no_grad()
def predict(model, img, tfms):
    """Returns {class_name: probability} for gr.Label."""
    x = tfms(img).unsqueeze(0).to(DEVICE)
    probs = torch.softmax(model(x).float(), dim=1)[0]
    return {CLASS_NAMES[i]: float(probs[i]) for i in range(len(CLASS_NAMES))}


def classify(image, arch):
    """Main handler: run the full-card and artwork models on one upload."""
    if image is None:
        return None, None, None, "Upload a card image to start."

    img = image.convert("RGB")
    art = crop_art(img)

    full_key = f"full_{arch}"
    art_key = f"art_{arch}"

    full_out = (predict(AVAILABLE[full_key], img, full_tfms)
                if full_key in AVAILABLE else None)
    art_out = (predict(AVAILABLE[art_key], art, art_tfms)
               if art_key in AVAILABLE else None)

    # Commentary comparing the two
    lines = []
    if full_out and art_out:
        f_top = max(full_out, key=full_out.get)
        a_top = max(art_out, key=art_out.get)
        lines.append(f"**Full card:** {f_top} ({full_out[f_top]:.1%})")
        lines.append(f"**Artwork only:** {a_top} ({art_out[a_top]:.1%})")
        if f_top != a_top:
            lines.append(
                "\nThe two models disagree. The full-card model can read the "
                "frame colour and energy symbol; the artwork model has to "
                "infer type from the illustration alone."
            )
        else:
            lines.append(
                "\nBoth agree — the illustration carries enough signal here "
                "that the frame wasn't needed."
            )
        lines.append(
            f"\n*Confidence drop: {full_out[f_top]:.1%} -> {art_out[a_top]:.1%}*"
        )
    else:
        missing = [k for k in (full_key, art_key) if k not in AVAILABLE]
        lines.append(f"Checkpoint(s) not loaded: {', '.join(missing)}")

    return art, full_out, art_out, "\n\n".join(lines)


# ---------------------------------------------------------------- interface
DESCRIPTION = """
# Pokémon Card Type Classifier

Two models trained on ~13,000 Pokémon TCG cards across 11 energy types.

- The **full-card** model reaches ~99.7% accuracy — but the type is painted
  onto the card as a frame colour and an energy symbol, so it can solve the
  task without ever looking at the artwork.
- The **artwork-only** model sees just the cropped illustration. Accuracy
  drops to ~31%.

Upload a card below to see both predictions side by side.
"""

arch_choices = []
if "full_cnn" in AVAILABLE or "art_cnn" in AVAILABLE:
    arch_choices.append("cnn")
if "full_resnet" in AVAILABLE or "art_resnet" in AVAILABLE:
    arch_choices.append("resnet")

with gr.Blocks(title="Pokémon Card Type Classifier") as demo:
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Upload a Pokémon card")
            arch = gr.Radio(arch_choices, value=arch_choices[0],
                            label="Architecture")
            btn = gr.Button("Classify", variant="primary")

        with gr.Column():
            crop_view = gr.Image(label="What the artwork model sees")
            commentary = gr.Markdown()

    with gr.Row():
        full_label = gr.Label(num_top_classes=3, label="Full card — top 3")
        art_label = gr.Label(num_top_classes=3, label="Artwork only — top 3")

    btn.click(classify, [inp, arch],
              [crop_view, full_label, art_label, commentary])
    inp.change(classify, [inp, arch],
               [crop_view, full_label, art_label, commentary])


if __name__ == "__main__":
    demo.launch()
