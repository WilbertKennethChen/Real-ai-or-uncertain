"""One update per arm on an artificial pair. Never reads a private archive."""
import torch
from PIL import Image
from torch.utils.data import DataLoader
from src.model import build_model
from src.dataset import view_tensor
from src.preprocessing import build_global_view
from src.patch_extraction import build_local_views
from src.train import ImageViewsSample, evaluate_images, _train_one_epoch
from src.mask_crops import paired_view

torch.set_num_threads(2)
cpu=torch.device("cpu")
a=Image.new("RGB",(1000,800),"white")
b=a.copy()
m=Image.new("L",a.size)
b.paste("black",(980,780,1000,800))
m.paste(255,(980,780,1000,800))
r=dict(split="train",subtype="edited_document",mask_type="region")
samples=[]
for i,im in enumerate((a,b)):
    samples.append(ImageViewsSample(f"fixture_{i}","synthetic","val",i,
        ("genuine_scan","edited_document")[i],view_tensor(build_global_view(im)),
        [view_tensor(v) for v in build_local_views(im)]))
for arm in ("grid","mixture"):
    torch.manual_seed(42)
    model=build_model(pretrained=False)
    x,y,kind=paired_view(a,b,m,r,arm=arm,epoch=0,approved=True)
    data=[(view_tensor(v),i%2) for i,v in enumerate((build_global_view(a),build_global_view(b),x,y))]
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    loss=_train_one_epoch(model,DataLoader(data,batch_size=4),opt,torch.nn.BCEWithLogitsLoss(),cpu)
    _,records=evaluate_images(model,samples,cpu)
    assert len(records)==2 and all(len(row.to_dict()["local_logits"])==9 for row in records)
    print(arm,kind,"update and image-only scoring passed")
