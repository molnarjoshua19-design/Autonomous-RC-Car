"""Compare the V4/V5 checkpoints with the existing preprocessing and metrics."""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path
import cv2, matplotlib, numpy as np, torch
import torch.nn as nn
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
from models.unet import UNet
from training.dataset_loader import TrackDataset
WIDTH, HEIGHT, THRESHOLD = 320, 240, .5
ORIGINAL = ROOT / "dataset" / "processed"; EXPERIMENT_05 = ROOT / "dataset" / "processed_experiment_05"; OUTPUT = ROOT / "results" / "experiment_05"
CHECKPOINTS = {"v4_best": ROOT/"saved_models/unet_test_v4_best.pth", "v5_best": ROOT/"saved_models/unet_test_v5_best.pth", "v5_final": ROOT/"saved_models/unet_test_v5.pth"}

def load_model(path, device):
    model = UNet(3, 1).to(device); model.load_state_dict(torch.load(path, map_location=device, weights_only=True)); model.eval(); return model

def sync(device):
    if device.type == "cuda": torch.cuda.synchronize()

@torch.inference_mode()
def predict_tensor(model, image, device):
    batch = image.unsqueeze(0).to(device); sync(device); start = time.perf_counter(); logits = model(batch); sync(device)
    elapsed = (time.perf_counter()-start)*1000; prediction = (torch.sigmoid(logits)>=THRESHOLD)[0,0].cpu().numpy()
    # Keep the model output batched and channel-preserving for BCEWithLogitsLoss.
    # Only the NumPy prediction is reduced to [H, W] for pixel metrics/visualization.
    return prediction, elapsed, logits

def aggregate(rows, name):
    keys = ["intersection", "union", "predicted_pixels", "target_pixels", "correct_pixels", "total_pixels"]
    totals = {key: sum(row[f"{name}_{key}"] for row in rows) for key in keys}; times = [row[f"{name}_inference_ms"] for row in rows]
    return {"images":len(rows), "test_loss":sum(row[f"{name}_loss"] for row in rows)/len(rows), "mean_iou":totals["intersection"]/(totals["union"]+1e-8), "dice":2*totals["intersection"]/(totals["predicted_pixels"]+totals["target_pixels"]+1e-8), "pixel_accuracy":totals["correct_pixels"]/totals["total_pixels"], "average_inference_ms":float(np.mean(times)), "median_inference_ms":float(np.median(times)), "p95_inference_ms":float(np.percentile(times,95))}

def evaluate(dataset, models, device, criterion, keep_predictions=False):
    rows=[]; visuals={name:{} for name in models}
    for index in range(len(dataset)):
        image, mask = dataset[index]; target=mask[0].numpy()>=.5
        if image.shape[-2:] != mask.shape[-2:]: raise ValueError(f"Dataset tensor shape mismatch at {index}: {image.shape} vs {mask.shape}")
        row={"index":index,"image":dataset.samples[index][0].name,"height":int(target.shape[0]),"width":int(target.shape[1])}
        for name, model in models.items():
            prediction, elapsed, logits=predict_tensor(model,image,device)
            if prediction.shape != target.shape: raise ValueError(f"Metric shape mismatch for {name}: {prediction.shape} vs {target.shape}")
            intersection=int(np.count_nonzero(prediction & target)); union=int(np.count_nonzero(prediction | target)); predicted=int(np.count_nonzero(prediction)); actual=int(np.count_nonzero(target)); correct=int(np.count_nonzero(prediction == target)); total=int(target.size)
            logits_batch = logits
            target_batch = mask.to(device).unsqueeze(0)
            if logits_batch.shape != target_batch.shape or logits_batch.shape != (1, 1, HEIGHT, WIDTH):
                raise ValueError(f"Loss shape mismatch for {name}: logits={logits_batch.shape}, target={target_batch.shape}")
            row.update({f"{name}_loss":float(criterion(logits_batch,target_batch).item()),f"{name}_inference_ms":elapsed,f"{name}_intersection":intersection,f"{name}_union":union,f"{name}_predicted_pixels":predicted,f"{name}_target_pixels":actual,f"{name}_correct_pixels":correct,f"{name}_total_pixels":total,f"{name}_iou":intersection/(union+1e-8),f"{name}_dice":2*intersection/(predicted+actual+1e-8),f"{name}_pixel_accuracy":correct/total})
            if keep_predictions: visuals[name][dataset.samples[index][0].name]=prediction
        rows.append(row)
    return {"summary":{name:aggregate(rows,name) for name in models},"predictions":visuals}, rows

def raw_image(dataset,index):
    image=cv2.imread(str(dataset.samples[index][0]),cv2.IMREAD_COLOR)
    if image is None: raise ValueError(f"Could not read {dataset.samples[index][0]}")
    return image

def save_comparison(path,image,target,predictions,title):
    size=(640,480); base=cv2.resize(image,size,interpolation=cv2.INTER_AREA); target=cv2.resize(target.astype(np.uint8),size,interpolation=cv2.INTER_NEAREST).astype(bool)
    def label(panel,text): cv2.putText(panel,text,(12,30),cv2.FONT_HERSHEY_SIMPLEX,.75,(0,255,255),2,cv2.LINE_AA); return panel
    def mask(value): return cv2.cvtColor(cv2.resize(value.astype(np.uint8),size,interpolation=cv2.INTER_NEAREST)*255,cv2.COLOR_GRAY2BGR)
    def over(value):
        colored=base.copy(); colored[cv2.resize(value.astype(np.uint8),size,interpolation=cv2.INTER_NEAREST).astype(bool)]=(0,255,0); return cv2.addWeighted(base,.6,colored,.4,0)
    panels=[label(base.copy(),"Original"),label(mask(target),"Ground truth")]
    for name,prediction in predictions.items(): panels.append(label(mask(prediction),f"{name} prediction"))
    for name,prediction in predictions.items(): panels.append(label(over(prediction),f"{name} overlay"))
    while len(panels)<6: panels.append(np.zeros_like(base))
    grid=np.vstack((np.hstack(panels[:3]),np.hstack(panels[3:6]))); cv2.putText(grid,title,(12,grid.shape[0]-15),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2,cv2.LINE_AA)
    if not cv2.imwrite(str(path),grid): raise IOError(f"Could not write {path}")

def save_plots(summary,output):
    names=list(summary); metrics=[("test_loss","Test loss"),("mean_iou","IoU"),("dice","Dice"),("pixel_accuracy","Pixel accuracy"),("average_inference_ms","Average inference (ms)"),("median_inference_ms","Median inference (ms)"),("p95_inference_ms","95th-percentile inference (ms)"),("parameter_count","Parameters")]
    figure,axes=plt.subplots(2,4,figsize=(15,7))
    for axis,(key,title) in zip(axes.flat,metrics): axis.bar(names,[summary[name][key] for name in names]); axis.set_title(title); axis.tick_params(axis="x",rotation=25); axis.grid(axis="y",alpha=.25)
    axes.flat[-1].axis("off"); figure.suptitle("Experiment 5 checkpoint comparison on original test set"); figure.tight_layout(); figure.savefig(output/"checkpoint_comparison.png",dpi=180); plt.close(figure)

def write_summary_csv(summary,path):
    fields=["checkpoint",*next(iter(summary.values())).keys()]
    with path.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
        for name,values in summary.items(): writer.writerow({"checkpoint":name,**values})

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--device",choices=("cuda","cpu","auto"),default="auto"); args=parser.parse_args(); device=torch.device("cuda" if args.device=="cuda" or (args.device=="auto" and torch.cuda.is_available()) else "cpu")
    if args.device=="cuda" and not torch.cuda.is_available(): raise SystemExit("CUDA was requested but is unavailable")
    missing=[path for path in CHECKPOINTS.values() if not path.is_file()]
    if missing: raise SystemExit("Missing checkpoint(s):\n"+"\n".join(str(path) for path in missing))
    OUTPUT.mkdir(parents=True,exist_ok=True); comparison=OUTPUT/"comparison"; comparison.mkdir(parents=True,exist_ok=True); models={name:load_model(path,device) for name,path in CHECKPOINTS.items()}
    for model in models.values():
        with torch.inference_mode(): model(torch.zeros(1,3,HEIGHT,WIDTH,device=device))
    test=TrackDataset(ORIGINAL/"test/images",ORIGINAL/"test/masks",WIDTH,HEIGHT); test_result,test_rows=evaluate(test,models,device,nn.BCEWithLogitsLoss(),True)
    for name, model in models.items(): test_result["summary"][name]["parameter_count"] = sum(parameter.numel() for parameter in model.parameters())
    write_summary_csv(test_result["summary"],OUTPUT/"checkpoint_comparison_summary.csv"); save_plots(test_result["summary"],OUTPUT)
    fields=["index","image","height","width"]+[f"{name}_{metric}" for name in models for metric in ("loss","inference_ms","iou","dice","pixel_accuracy")]
    with (comparison/"test_per_image.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader(); writer.writerows({field:row[field] for field in fields} for row in test_rows)
    for index in range(min(6,len(test))):
        image=raw_image(test,index); target=test[index][1][0].numpy()>=.5; name=test.samples[index][0].stem; predictions={model_name:test_result["predictions"][model_name][test.samples[index][0].name] for model_name in models}; save_comparison(comparison/f"test_{index+1:02d}_{name}.png",image,target,predictions,"Original test set")
    recording08=TrackDataset(EXPERIMENT_05/"train/images",EXPERIMENT_05/"train/masks",WIDTH,HEIGHT); candidates=[index for index,(image_path,_) in enumerate(recording08.samples) if image_path.name.startswith("Recording from 2026-12-06")]
    if not candidates: raise SystemExit("No Recording_08 images found in the Experiment 5 training set")
    qualitative=sorted({candidates[0],candidates[len(candidates)//2],candidates[-1]}); qualitative_result,_=evaluate(recording08,models,device,nn.BCEWithLogitsLoss(),True)
    for index in qualitative:
        image=raw_image(recording08,index); target=recording08[index][1][0].numpy()>=.5; name=recording08.samples[index][0].stem; predictions={model_name:qualitative_result["predictions"][model_name][recording08.samples[index][0].name] for model_name in models}; save_comparison(comparison/f"recording08_train_{index:03d}_{name}.png",image,target,predictions,"Recording_08 training-set qualitative evaluation (not independent test data)")
    metadata={"test_dataset":str(ORIGINAL/"test"),"test_count":len(test),"recording08_count":len(candidates),"recording08_is_training_data":True,"checkpoints":{name:str(path) for name,path in CHECKPOINTS.items()},"preprocessing":"TrackDataset tensors; 320x240; nearest-neighbor mask resize; mask > 0.5","metric_alignment_verified":True}; (OUTPUT/"comparison_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(test_result["summary"],indent=2)); print(f"Saved results to {OUTPUT}")

if __name__=="__main__": main()
