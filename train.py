import json, os, time, sys
from pathlib import Path
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms as T

BASE=Path(__file__).parent; DATA=BASE/"data"; WORK=BASE/"work"; MODELS=BASE/"models"
WORK.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
torch.set_num_threads(4)
LOG=open(WORK/"progress.log","a",buffering=1)
def log(*a): print(time.strftime("%H:%M:%S"),*a,file=LOG); print(*a,flush=True)

MEAN,STD=[0.485,0.456,0.406],[0.229,0.224,0.225]
TF={
 "butterfly":T.Compose([T.Resize(256),T.CenterCrop(224),T.ToTensor(),T.Normalize(MEAN,STD)]),
 "mri":T.Compose([T.Resize((224,224)),T.ToTensor()]),
}
# splits: name -> list of (split, folder)
SPLITS={
 "butterfly":[("train",DATA/"butterfly"/"train"),("valid",DATA/"butterfly"/"valid"),("test",DATA/"butterfly"/"test")],
 "mri":[("train",DATA/"mri"/"Training"),("test",DATA/"mri"/"Testing")],
}

def backbone(name):
    if name=="butterfly":
        import timm
        m=timm.create_model("swin_tiny_patch4_window7_224",pretrained=True,num_classes=0)
        return m, lambda m,x: m(x)
    from transformers import ViTModel
    m=ViTModel.from_pretrained("google/vit-base-patch16-224")
    return m, lambda m,x: m(pixel_values=x).last_hidden_state[:,0]

def extract(name):
    model,fn=backbone(name); model.eval()
    for p in model.parameters(): p.requires_grad=False
    classes=None
    for split,folder in SPLITS[name]:
        out=WORK/f"{name}_{split}_features.pt"
        ds=datasets.ImageFolder(folder,transform=TF[name])
        if classes is None: classes=ds.classes
        assert ds.classes==classes,(ds.classes,classes)
        if out.exists():
            d=torch.load(out,weights_only=True)
            if len(d["y"])==len(ds): log(name,split,"cached",len(ds)); continue
        loader=DataLoader(ds,batch_size=32,shuffle=False,num_workers=2)
        feats,labels=[],[]; t0=time.time(); done=0
        with torch.inference_mode():
            for x,y in loader:
                feats.append(fn(model,x)); labels.append(y); done+=len(y)
                if done%640<32: log(name,split,f"{done}/{len(ds)}",f"{time.time()-t0:.0f}s")
        torch.save({"x":torch.cat(feats),"y":torch.cat(labels),"classes":classes},out)
        log(name,split,"done",len(ds),f"{time.time()-t0:.0f}s")
    return model,classes

class Head(nn.Module):
    def __init__(s,in_f,n):
        super().__init__(); s.net=nn.Sequential(nn.Linear(in_f,512),nn.ReLU(),nn.Dropout(0.3),nn.Linear(512,n))
    def forward(s,x): return s.net(x)

def train_head(name,classes):
    tr=torch.load(WORK/f"{name}_train_features.pt",weights_only=True)
    X,y=tr["x"],tr["y"]
    # deterministic 90/10 val split stratified-ish by shuffle seed
    g=torch.Generator().manual_seed(42); idx=torch.randperm(len(y),generator=g)
    nval=max(200,int(0.1*len(y))) if name=="mri" else 0
    if name=="butterfly":
        va=torch.load(WORK/f"{name}_valid_features.pt",weights_only=True); Xv,yv=va["x"],va["y"]
        Xtr,ytr=X,y
    else:
        vi,ti=idx[:nval],idx[nval:]; Xv,yv=X[vi],y[vi]; Xtr,ytr=X[ti],y[ti]
    torch.manual_seed(42)
    head=Head(X.shape[1],len(classes))
    # label smoothing for butterfly as notebook; plain CE for mri as notebook
    crit=nn.CrossEntropyLoss(label_smoothing=0.1 if name=="butterfly" else 0.0)
    opt=torch.optim.AdamW(head.parameters(),lr=1e-3,weight_decay=1e-4)
    epochs=60; sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs)
    best=0; best_sd=None; bs=256
    for ep in range(epochs):
        head.train(); perm=torch.randperm(len(ytr))
        for i in range(0,len(ytr),bs):
            j=perm[i:i+bs]; opt.zero_grad()
            loss=crit(head(Xtr[j]),ytr[j]); loss.backward(); opt.step()
        sched.step(); head.eval()
        with torch.no_grad(): acc=(head(Xv).argmax(1)==yv).float().mean().item()
        if acc>best: best=acc; best_sd={k:v.clone() for k,v in head.state_dict().items()}
        if ep%10==0 or ep==epochs-1: log(name,f"epoch {ep} val_acc={acc:.4f} best={best:.4f}")
    head.load_state_dict(best_sd); head.eval()
    te=torch.load(WORK/f"{name}_test_features.pt",weights_only=True)
    with torch.no_grad():
        pred=head(te["x"]).argmax(1); yt=te["y"]
        test_acc=(pred==yt).float().mean().item()
        per={}
        for i,c in enumerate(classes):
            m=yt==i; per[c]=round(float((pred[m]==yt[m]).float().mean()),4) if m.any() else None
    log(name,f"RESULT val={best:.4f} test={test_acc:.4f} n_test={len(yt)}")
    return head,best,test_acc,per,len(y),len(yt)

if __name__=="__main__":
    names=sys.argv[1:] or ["butterfly","mri"]
    for name in names:
        log("START",name)
        model,classes=extract(name)
        head,val,test,per,ntr,nte=train_head(name,classes)
        torch.save({"backbone":model.state_dict(),"head":head.state_dict()},MODELS/f"{name}.pt")
        meta={"model":name,"classes":classes,"val_accuracy":round(val,4),"test_accuracy":round(test,4),
              "per_class_test_accuracy":per,"train_images":ntr,"test_images":nte,
              "method":"pretrained backbone frozen, feature extraction + trained 768-512-N head (CPU-feasible; MRI notebook originally full fine-tune)"}
        (MODELS/f"{name}_meta.json").write_text(json.dumps(meta,indent=2))
        log("SAVED",name,meta["val_accuracy"],meta["test_accuracy"])
    log("ALL DONE")
