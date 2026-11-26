"""BinRight training: transfer learning on TrashNet (MIT, citation: garythung/trashnet).

Frozen MobileNetV3-Small backbone -> features; trained linear head.
Stratified 80/10/10 split; metrics reported ONLY on the untouched test split.
"""
import json, os, random
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from torchvision import transforms, models

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)

DATA = "dataset-resized"
CLASSES = sorted(os.listdir(DATA))
print("classes:", CLASSES)

paths, labels = [], []
for ci, c in enumerate(CLASSES):
    for f in os.listdir(os.path.join(DATA, c)):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            paths.append(os.path.join(DATA, c, f)); labels.append(ci)
paths, labels = np.array(paths), np.array(labels)

p_tr, p_tmp, y_tr, y_tmp = train_test_split(paths, labels, test_size=0.2, stratify=labels, random_state=SEED)
p_va, p_te, y_va, y_te = train_test_split(p_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)
print(f"train {len(p_tr)} val {len(p_va)} test {len(p_te)}")

tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

backbone = models.mobilenet_v3_small(weights="DEFAULT")
feat_dim = backbone.classifier[0].in_features
backbone.classifier = nn.Identity()
backbone.eval()

def extract(ps):
    feats = []
    with torch.no_grad():
        for i in range(0, len(ps), 32):
            batch = []
            for p in ps[i:i+32]:
                img = Image.open(p).convert("RGB")
                batch.append(tf(img))
            x = torch.stack(batch)
            feats.append(backbone(x).numpy())
    return np.concatenate(feats)

print("extracting features...")
X_tr, X_va, X_te = extract(p_tr), extract(p_va), extract(p_te)
print("feature dim:", X_tr.shape)

# Trained head: 2-layer MLP
head = nn.Sequential(nn.Linear(feat_dim, 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, len(CLASSES)))
opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
lossf = nn.CrossEntropyLoss()
Xt = torch.tensor(X_tr, dtype=torch.float32); yt = torch.tensor(y_tr, dtype=torch.long)
Xv = torch.tensor(X_va, dtype=torch.float32); yv = torch.tensor(y_va, dtype=torch.long)

best_acc, best_state, patience, wait = 0.0, None, 25, 0
for epoch in range(300):
    head.train()
    idx = torch.randperm(len(Xt))
    for i in range(0, len(Xt), 64):
        b = idx[i:i+64]
        opt.zero_grad()
        loss = lossf(head(Xt[b]), yt[b])
        loss.backward(); opt.step()
    head.eval()
    with torch.no_grad():
        va = accuracy_score(yv.numpy(), head(Xv).argmax(1).numpy())
    if va > best_acc:
        best_acc, best_state, wait = va, {k: v.clone() for k, v in head.state_dict().items()}, 0
    else:
        wait += 1
        if wait >= patience:
            break
print(f"best val acc {best_acc:.4f} (stopped epoch {epoch})")
head.load_state_dict(best_state)

# TEST (untouched until now)
head.eval()
with torch.no_grad():
    logits = head(torch.tensor(X_te, dtype=torch.float32))
    probs = torch.softmax(logits, 1).numpy()
y_pred = probs.argmax(1)
conf = probs.max(1)
test_acc = accuracy_score(y_te, y_pred)
report = classification_report(y_te, y_pred, target_names=CLASSES, output_dict=True)
cm = confusion_matrix(y_te, y_pred).tolist()
print(f"TEST acc {test_acc:.4f}")
print(classification_report(y_te, y_pred, target_names=CLASSES))

# abstention analysis: accuracy when max prob >= threshold
abst = {}
for t in [0.5, 0.6, 0.7, 0.8]:
    keep = conf >= t
    abst[str(t)] = {"coverage": float(keep.mean()), "acc": float(accuracy_score(y_te[keep], y_pred[keep])) if keep.any() else None}
print("abstention:", json.dumps(abst, indent=1))

torch.save({"backbone": "mobilenet_v3_small", "head": best_state, "classes": CLASSES}, "model.pt")
json.dump({
    "dataset": "TrashNet (github.com/garythung/trashnet), MIT license, resized 512x384 -> 224x224",
    "split": {"train": len(p_tr), "val": len(p_va), "test": len(p_te), "seed": SEED, "stratified": True},
    "val_acc": best_acc, "test_acc": test_acc,
    "report": report, "confusion_matrix": cm, "abstention": abst,
    "note": "Metrics computed only on the untouched test split. Backbone frozen (ImageNet pretrained); only the head was trained.",
}, open("metrics.json", "w"), indent=1)
print("saved model.pt + metrics.json")
