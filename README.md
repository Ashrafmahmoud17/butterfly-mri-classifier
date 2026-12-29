---
title: Butterfly and Brain MRI Classification
emoji: 🦋
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
---

# Butterfly & Brain MRI Classification — API + Frontend

FastAPI backend with a static frontend, trained on Colab (Tesla T4 GPU) from two notebooks:

- **Butterfly**: Swin Tiny (`swin_tiny_patch4_window7_224`, ImageNet-pretrained, frozen backbone)
  + trained head 768→512→100, 7 epochs, on the gpiosenka butterfly dataset
  (100 species, 12,594 train / 500 valid / 500 test).
  **Validation accuracy 92.2%, test accuracy 93.6%.**
- **Brain MRI**: ViT Base (`google/vit-base-patch16-224`, full fine-tune, 15 epochs, lr 2e-5)
  on the Masoud Nickparvar Brain Tumor MRI dataset (5,600 train / 1,600 test;
  glioma, meningioma, notumor, pituitary).
  **Validation accuracy 98.66%, test accuracy 94.25%**
  (per-class test: glioma 79.5%, meningioma 97.5%, notumor 100%, pituitary 100%).

Note: the original MRI notebook evaluated on the training set by mistake
(`DataLoader(dataset)` instead of `test_dataset`); training here fixed that and
evaluated on the real Testing split, hence the lower, honest test number.

At serve time the Swin backbone is loaded pretrained via timm and combined with
`models/butterfly_head.pt`; the MRI model loads `models/mri_vit.pt` into
ViTForImageClassification. First request per model is slow (download + load).

## API
- `GET /health` → status + which model files exist / are loaded
- `GET /models` → metrics.json
- `POST /predict/butterfly` (multipart `file`) → prediction + top-5
- `POST /predict/mri` (multipart `file`) → prediction + top-5 + disclaimer

## Run locally
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
uvicorn app:app --port 7860
```

## Deploy
- API + frontend together: Hugging Face Spaces (Docker SDK, port 7860) — see `hf-space/`.
- Frontend alone on Vercel: see `vercel-frontend/`; set `window.API_BASE` in
  `config.js` to the HF Space URL. The PyTorch API itself is too heavy for
  Vercel/Cloudflare serverless.

⚠️ **Medical disclaimer:** the MRI model is an educational/demo model only.
It is not a medical device and its output is not a medical diagnosis.
Always consult a qualified doctor.
