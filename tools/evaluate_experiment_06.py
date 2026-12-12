"""Evaluate V4/V5/V6 checkpoints on original and held-out Recording_08 data."""
from __future__ import annotations
import argparse, csv, json, sys
from pathlib import Path
import cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch, torch.nn as nn
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from models.unet import UNet
from training.dataset_loader import TrackDataset
from tools.evaluate_experiment_05 import evaluate, raw_image
WIDTH,HEIGHT=320,240; ORIGINAL=ROOT/"dataset/processed"; EXP6=ROOT/"dataset/processed_experiment_06"; OUT=ROOT/"results/experiment_06"
CHECKPOINTS={"v4_best":ROOT/"saved_models/unet_test_v4_best.pth","v5_best":ROOT/"saved_models/unet_test_v5_best.pth","v5_final":ROOT/"saved_models/unet_test_v5.pth","v6a_best":ROOT/"saved_models/unet_test_v6a_best.pth","v6b_best":ROOT/"saved_models/unet_test_v6b_best.pth"}

def load(path,device):
    model=UNet(3,1).to(device); model.load_state_dict(torch.load(path,map_location=device,weights_only=True)); model.eval(); return model

def write_per_image(rows,names,path):
    fields=["index","image","height","width"]+[f"{name}_{metric}" for name in names for metric in ("loss","inference_ms","iou","dice","pixel_accuracy")]
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows({field:row[field] for field in fields} for row in rows)

def save_all(path,image,target,predictions,title):
    size=(480,360); base=cv2.resize(image,size,interpolation=cv2.INTER_AREA); target=cv2.resize(target.astype("uint8"),size,interpolation=cv2.INTER_NEAREST).astype(bool)
    def label(panel,text): cv2.putText(panel,text,(8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,255,255),1,cv2.LINE_AA); return panel
    def mask(value): return cv2.cvtColor(cv2.resize(value.astype("uint8"),size,interpolation=cv2.INTER_NEAREST)*255,cv2.COLOR_GRAY2BGR)
    def over(value):
        colored=base.copy(); colored[cv2.resize(value.astype("uint8"),size,interpolation=cv2.INTER_NEAREST).astype(bool)]=(0,255,0); return cv2.addWeighted(base,.6,colored,.4,0)
    panels=[label(base.copy(),"Original"),label(mask(target),"Ground truth")]
    for name,pred in predictions.items(): panels.append(label(mask(pred),name+" prediction"))
    for name,pred in predictions.items(): panels.append(label(over(pred),name+" overlay"))
    while len(panels)%4: panels.append(__import__('numpy').zeros_like(base))
    grid=__import__('numpy').vstack([__import__('numpy').hstack(panels[i:i+4]) for i in range(0,len(panels),4)]); cv2.putText(grid,title,(8,grid.shape[0]-10),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA); cv2.imwrite(str(path),grid)

def summary_rows(results,names,dataset_label):
    rows=[]
    for name in names:
        values=results[name].copy(); values.update({"dataset":dataset_label,"checkpoint":name}); rows.append(values)
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--device",choices=("cuda","cpu","auto"),default="auto"); parser.add_argument("--independent-dataset",type=Path,help="optional future dataset root containing train/val/test or a test directory") ; args=parser.parse_args(); device=torch.device("cuda" if args.device=="cuda" or (args.device=="auto" and torch.cuda.is_available()) else "cpu")
    if args.device=="cuda" and not torch.cuda.is_available(): raise SystemExit("CUDA was requested but is unavailable")
    missing=[path for path in CHECKPOINTS.values() if not path.is_file()]
    if missing: raise SystemExit("Missing checkpoint(s):\n"+"\n".join(str(path) for path in missing))
    output=OUT; comparison=OUT/"comparisons"; output.mkdir(parents=True,exist_ok=True); comparison.mkdir(parents=True,exist_ok=True); models={name:load(path,device) for name,path in CHECKPOINTS.items()}; names=list(models); criterion=nn.BCEWithLogitsLoss()
    for model in models.values():
        with torch.inference_mode(): model(torch.zeros(1,3,HEIGHT,WIDTH,device=device))
    datasets={"original_test":TrackDataset(ORIGINAL/"test/images",ORIGINAL/"test/masks",WIDTH,HEIGHT),"recording08_test":TrackDataset(EXP6/"test/images",EXP6/"test/masks",WIDTH,HEIGHT)}
    if args.independent_dataset:
        candidate=args.independent_dataset/"test" if (args.independent_dataset/"test").is_dir() else args.independent_dataset; datasets["independent_test"]=TrackDataset(candidate/"images",candidate/"masks",WIDTH,HEIGHT)
    all_summary=[]
    for label,dataset in datasets.items():
        result,per_image=evaluate(dataset,models,device,criterion,True)
        for name, model in models.items(): result["summary"][name]["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
        write_per_image(per_image,names,output/f"{label}_per_image.csv"); all_summary.extend(summary_rows(result["summary"],names,label))
        if label in {"original_test","recording08_test"}:
            indices=range(min(4,len(dataset)))
            for index in indices:
                image=raw_image(dataset,index); target=dataset[index][1][0].numpy()>=.5; predictions={name:result["predictions"][name][dataset.samples[index][0].name] for name in names}; qualification="independent original test" if label=="original_test" else "Recording_08 held-out subset; V5 trained on Recording_08, descriptive only"; save_all(comparison/f"{label}_{index+1:02d}_{dataset.samples[index][0].stem}.png",image,target,predictions,qualification)
    fields=["dataset","checkpoint",*result["summary"][names[0]].keys()]
    with (output/"model_comparison_summary.csv").open("w",newline="") as stream: writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows(all_summary)
    original=[row for row in all_summary if row["dataset"]=="original_test"]; fig,axes=plt.subplots(1,3,figsize=(15,5));
    for axis,key,title in zip(axes,("mean_iou","dice","pixel_accuracy"),("IoU","Dice","Pixel accuracy")): axis.bar([r["checkpoint"] for r in original],[r[key] for r in original]); axis.set_title(title); axis.tick_params(axis="x",rotation=35); axis.grid(axis="y",alpha=.25)
    fig.suptitle("Experiment 6 model comparison on original test set"); fig.tight_layout(); fig.savefig(output/"model_comparison_original_test.png",dpi=180); plt.close(fig)
    (output/"evaluation_metadata.json").write_text(json.dumps({"models":{name:str(path) for name,path in CHECKPOINTS.items()},"original_test_images":len(datasets["original_test"]),"recording08_test_images":len(datasets["recording08_test"]),"recording08_status":"held-out subset of training recording; V5 has seen Recording_08 during training and is not independent","preprocessing":"TrackDataset tensors; 320x240; nearest-neighbor masks; binary threshold 0.5","independent_dataset_argument":str(args.independent_dataset) if args.independent_dataset else None},indent=2)+"\n")
    print(json.dumps(original,indent=2)); print(f"Saved results to {output}")
if __name__=="__main__": main()
