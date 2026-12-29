import io, json, os
from pathlib import Path
import torch, torch.nn as nn
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import transforms as T

BASE = Path(__file__).parent
MODELS = BASE / "models"
torch.set_num_threads(max(1, os.cpu_count() or 2))
app = FastAPI(title="Butterfly & Brain MRI Classification API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

MEAN, STD = [0.485,0.456,0.406], [0.229,0.224,0.225]
butterfly_tf = T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(MEAN, STD)])
mri_tf = T.Compose([T.Resize((224,224)), T.ToTensor()])  # as trained: no normalization

_models = {}
def load(name):
    if name in _models: return _models[name]
    if name == "butterfly":
        import timm
        ckpt = torch.load(MODELS/"butterfly_head.pt", map_location="cpu", weights_only=True)
        classes = ckpt["classes"]
        backbone = timm.create_model("swin_tiny_patch4_window7_224", pretrained=True, num_classes=0)
        head = nn.Sequential(nn.Linear(768,512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, len(classes)))
        head.load_state_dict(ckpt["head"])
        backbone.eval(); head.eval()
        fn = lambda img: head(backbone(butterfly_tf(img).unsqueeze(0)))
    else:
        from transformers import ViTForImageClassification
        ckpt = torch.load(MODELS/"mri_vit.pt", map_location="cpu", weights_only=True)
        classes = ckpt["classes"]
        model = ViTForImageClassification.from_pretrained(
            "google/vit-base-patch16-224", num_labels=len(classes), ignore_mismatched_sizes=True)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        fn = lambda img: model(pixel_values=mri_tf(img).unsqueeze(0)).logits
    _models[name] = (fn, classes)
    return _models[name]

@app.get("/health")
def health():
    return {"status": "ok",
            "models": {"butterfly": (MODELS/"butterfly_head.pt").exists(),
                       "mri": (MODELS/"mri_vit.pt").exists()},
            "loaded": sorted(_models.keys())}

@app.get("/models")
def models_info():
    p = MODELS/"metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}

async def predict(name, file):
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(400, "Please upload an image file")
    data = await file.read()
    if len(data) > 10*1024*1024: raise HTTPException(413, "Image too large (max 10MB)")
    try: img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception: raise HTTPException(400, "Invalid image")
    fn, classes = load(name)
    with torch.no_grad(): probs = torch.softmax(fn(img)[0], dim=0)
    top = torch.topk(probs, min(5, len(classes)))
    preds = [{"label": classes[i], "confidence": round(float(p),4)} for p,i in zip(top.values, top.indices)]
    return {"model": name, "prediction": preds[0]["label"],
            "confidence": preds[0]["confidence"], "top5": preds}

@app.post("/predict/butterfly")
async def predict_butterfly(file: UploadFile = File(...)): return await predict("butterfly", file)

@app.post("/predict/mri")
async def predict_mri(file: UploadFile = File(...)):
    r = await predict("mri", file)
    r["disclaimer"] = "Educational/demo model only — not a medical diagnosis. Consult a qualified doctor."
    return r

if (BASE/"static").exists():
    app.mount("/", StaticFiles(directory=BASE/"static", html=True), name="static")
