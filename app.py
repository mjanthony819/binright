"""BinRight - snap a photo of waste, learn its likely material and how to dispose of it.
Model: MobileNetV3-Small (frozen backbone) + trained head on TrashNet (MIT license).
Metrics in metrics.json were computed only on an untouched test split.
"""
import io, json, os
import torch
import torch.nn as nn
from PIL import Image
from flask import Flask, render_template, request, jsonify
from torchvision import transforms, models

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

CKPT = torch.load("model.pt", map_location="cpu", weights_only=False)
CLASSES = CKPT["classes"]
METRICS = json.load(open("metrics.json"))

backbone = models.mobilenet_v3_small(weights=None)
feat_dim = backbone.classifier[0].in_features
backbone.classifier = nn.Identity()
backbone.load_state_dict(CKPT["backbone_state"])
backbone.eval()

head = nn.Sequential(nn.Linear(feat_dim, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, len(CLASSES)))
head.load_state_dict(CKPT["head"])
head.eval()

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

GUIDANCE = {
    "cardboard": "Usually recyclable. Flatten it and keep it dry and clean. Greasy parts (pizza boxes) go to general waste or compost where accepted.",
    "paper": "Recyclable if clean and dry. Wet, waxed or food-soiled paper usually goes to general waste.",
    "glass": "Widely recyclable. Rinse containers. Broken glass, mirrors and Pyrex often need special handling.",
    "metal": "Recyclable. Rinse cans and tins. Larger scrap metal goes to a recycling center, not the curbside bin.",
    "plastic": "Check the resin code (the number in the triangle). Many areas accept only #1 and #2. Film and bags usually need store drop-off.",
    "trash": "General waste. Mixed-material or dirty items are usually not recyclable.",
}
ABSTAIN_THRESHOLD = 0.6

def predict(img_bytes):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    x = tf(img).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(head(backbone(x)), 1)[0]
    top = probs.topk(3)
    return [(CLASSES[i], float(p)) for p, i in zip(top.values, top.indices)]

@app.route("/")
def index():
    return render_template("index.html", metrics=METRICS, threshold=ABSTAIN_THRESHOLD)

@app.route("/predict", methods=["POST"])
def predict_route():
    f = request.files.get("photo")
    if not f:
        return jsonify({"error": "no photo uploaded"}), 400
    try:
        top = predict(f.read())
    except Exception:
        return jsonify({"error": "could not read that image - try a JPG or PNG"}), 400
    label, conf = top[0]
    result = {
        "top": [{"class": c, "prob": round(p, 3)} for c, p in top],
        "abstained": conf < ABSTAIN_THRESHOLD,
        "label": label,
        "confidence": round(conf, 3),
        "guidance": GUIDANCE[label],
    }
    return jsonify(result)

@app.route("/healthz")
def healthz():
    return "ok"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
