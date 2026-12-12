"""Train Experiment 6A (scratch) or 6B (V4 fine-tune) on Recording_08 only."""
from __future__ import annotations
import argparse, csv, json, re, sys, time
from pathlib import Path
import cv2, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from models.unet import UNet
from training.dataset_loader import TrackDataset
DATA=ROOT/"dataset/processed_experiment_06"; V4=ROOT/"saved_models/unet_test_v4_best.pth"; WIDTH,HEIGHT,BATCH,THRESHOLD,SEED=320,240,2,.5,42

def metrics(model,loader,criterion,device):
    model.eval(); loss_sum=samples=inter=union=predicted=target=correct=pixels=0
    with torch.no_grad():
        for images,masks in loader:
            images,masks=images.to(device),masks.to(device); logits=model(images); loss=criterion(logits,masks); loss_sum+=loss.item()*images.size(0); samples+=images.size(0); p,t=torch.sigmoid(logits)>=THRESHOLD,masks>=.5; inter+=(p&t).sum().item(); union+=(p|t).sum().item(); predicted+=p.sum().item(); target+=t.sum().item(); correct+=(p==t).sum().item(); pixels+=t.numel()
    return loss_sum/samples,inter/(union+1e-8),2*inter/(predicted+target+1e-8),correct/pixels

def plot_history(history,best_epoch,output):
    columns=[(1,5,"Loss","loss.png"),(2,6,"IoU","iou.png"),(3,7,"Dice","dice.png"),(4,8,"Pixel accuracy","accuracy.png")]; epochs=[r[0] for r in history]
    for a,b,title,filename in columns:
        fig,axis=plt.subplots(figsize=(9,5)); axis.plot(epochs,[r[a] for r in history],label="Training"); axis.plot(epochs,[r[b] for r in history],label="Validation"); axis.axvline(best_epoch,ls="--",label=f"Best epoch: {best_epoch}"); axis.set_title(f"Experiment 6 - {title}"); axis.set_xlabel("Epoch"); axis.grid(alpha=.25); axis.legend(); fig.tight_layout(); fig.savefig(output/filename,dpi=180); plt.close(fig)

def test_outputs(model,dataset,device,criterion,output):
    output.mkdir(parents=True,exist_ok=True); rows=[]; times=[]; model.eval()
    with torch.inference_mode():
        for index in range(len(dataset)):
            image,mask=dataset[index]; target=mask[0].numpy()>=.5; batch=image.unsqueeze(0).to(device); mask_device=mask.to(device); 
            if device.type=="cuda": torch.cuda.synchronize()
            start=time.perf_counter(); logits=model(batch)
            if device.type=="cuda": torch.cuda.synchronize()
            elapsed=(time.perf_counter()-start)*1000; times.append(elapsed); prediction=(torch.sigmoid(logits)>=THRESHOLD)[0,0].cpu().numpy(); inter=int(np.count_nonzero(prediction&target)); union=int(np.count_nonzero(prediction|target)); actual=int(target.sum()); predicted=int(prediction.sum()); correct=int(np.count_nonzero(prediction==target)); target_batch=mask_device.unsqueeze(0); assert logits.shape==target_batch.shape==(1,1,HEIGHT,WIDTH); rows.append({"image":dataset.samples[index][0].name,"loss":criterion(logits,target_batch).item(),"iou":inter/(union+1e-8),"dice":2*inter/(actual+predicted+1e-8),"pixel_accuracy":correct/target.size,"inference_ms":elapsed,"height":target.shape[0],"width":target.shape[1]})
    with (output/"test_per_image.csv").open("w",newline="") as stream: writer=csv.DictWriter(stream,fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    summary={"images":len(rows),"test_loss":float(np.mean([r["loss"] for r in rows])),"mean_iou":float(np.mean([r["iou"] for r in rows])),"mean_dice":float(np.mean([r["dice"] for r in rows])),"mean_pixel_accuracy":float(np.mean([r["pixel_accuracy"] for r in rows])),"average_inference_ms":float(np.mean(times)),"median_inference_ms":float(np.median(times)),"p95_inference_ms":float(np.percentile(times,95))}
    visual_output=output/"test_comparisons"; visual_output.mkdir(parents=True,exist_ok=True)
    for index in range(min(6,len(dataset))):
        image=cv2.imread(str(dataset.samples[index][0]),cv2.IMREAD_COLOR); target=cv2.resize(dataset[index][1][0].numpy().astype(np.uint8),(640,360),interpolation=cv2.INTER_NEAREST); prediction=cv2.resize((torch.sigmoid(model(dataset[index][0].unsqueeze(0).to(device)))>=THRESHOLD)[0,0].cpu().numpy().astype(np.uint8),(640,360),interpolation=cv2.INTER_NEAREST); image=cv2.resize(image,(640,360),interpolation=cv2.INTER_AREA); truth=cv2.cvtColor(target*255,cv2.COLOR_GRAY2BGR); pred=cv2.cvtColor(prediction*255,cv2.COLOR_GRAY2BGR); overlay=image.copy(); overlay[prediction.astype(bool)]=(0,255,0); overlay=cv2.addWeighted(image,.6,overlay,.4,0); panels=[image,truth,pred,overlay]; labels=["Original","Ground truth","Prediction","Overlay"]
        for panel,label in zip(panels,labels): cv2.putText(panel,label,(8,24),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,255),1,cv2.LINE_AA)
        cv2.imwrite(str(visual_output/f"{index+1:02d}_{dataset.samples[index][0].stem}.png"),np.hstack(panels))
    return summary

def recover_training_metadata(output):
    metadata={"metadata_source":[]}
    config_path=output/"training_config.json"; history_path=output/"training_history.csv"; log_path=output/"training_terminal_output.txt"
    if config_path.is_file(): metadata["training_config_recovered"]=json.loads(config_path.read_text()); metadata["metadata_source"].append(str(config_path))
    if history_path.is_file():
        with history_path.open(newline="") as stream: history=list(csv.DictReader(stream))
        best=max(history,key=lambda row:float(row["Validation IoU"])); metadata.update({"completed_epochs":len(history),"best_epoch":int(best["Epoch"]),"best_validation_iou":float(best["Validation IoU"]),"final_recorded_training_iou":float(history[-1]["Training IoU"]),"final_recorded_validation_iou":float(history[-1]["Validation IoU"])}); metadata["metadata_source"].append(str(history_path))
    if log_path.is_file():
        durations=[float(value) for value in re.findall(r"Time:\s*([0-9.]+)s",log_path.read_text())]
        if durations: metadata["training_duration_seconds_from_epoch_logs"]=sum(durations); metadata["metadata_source"].append(str(log_path))
    return metadata

def evaluate_only(model,dataset,device,criterion,output,best_path,final_path,checkpoint_name):
    checkpoint=best_path if checkpoint_name=="best" else final_path
    if not checkpoint.is_file(): raise SystemExit(f"Missing checkpoint for evaluation: {checkpoint}")
    model.load_state_dict(torch.load(checkpoint,map_location=device,weights_only=True)); output.mkdir(parents=True,exist_ok=True); summary=test_outputs(model,dataset,device,criterion,output); metadata=recover_training_metadata(output); metadata.update({"evaluation_only":True,"evaluated_checkpoint":str(checkpoint),"best_checkpoint":str(best_path),"final_checkpoint":str(final_path),**summary}); (output/"training_summary.json").write_text(json.dumps(metadata,indent=2)+"\n"); print(json.dumps(metadata,indent=2))

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument("--mode",choices=("scratch","finetuned"),required=True); parser.add_argument("--device",choices=("cuda","cpu","auto"),default="cuda"); parser.add_argument("--smoke-test",action="store_true"); parser.add_argument("--evaluate-only",action="store_true"); parser.add_argument("--checkpoint",choices=("best","final"),default="best"); args=parser.parse_args()
    device=torch.device("cuda" if args.device=="cuda" or (args.device=="auto" and torch.cuda.is_available()) else "cpu")
    if args.device=="cuda" and not torch.cuda.is_available(): raise SystemExit("CUDA was requested but is unavailable")
    mode_dir="scratch" if args.mode=="scratch" else "finetuned"; output=ROOT/"results/experiment_06"/mode_dir; best_path=ROOT/f"saved_models/unet_test_v6{'a' if args.mode=='scratch' else 'b'}_best.pth"; final_path=ROOT/f"saved_models/unet_test_v6{'a' if args.mode=='scratch' else 'b'}.pth"
    if not args.smoke_test and not args.evaluate_only and (best_path.exists() or final_path.exists()): raise SystemExit(f"Refusing to overwrite existing checkpoint: {best_path if best_path.exists() else final_path}")
    torch.manual_seed(SEED); 
    if device.type=="cuda": torch.cuda.manual_seed_all(SEED)
    datasets={name:TrackDataset(DATA/name/"images",DATA/name/"masks",WIDTH,HEIGHT) for name in ("train","val","test")}; loaders={name:DataLoader(dataset,batch_size=BATCH,shuffle=name=="train",num_workers=0,pin_memory=device.type=="cuda") for name,dataset in datasets.items()}
    model=UNet(3,1).to(device)
    if args.mode=="finetuned": model.load_state_dict(torch.load(V4,map_location=device,weights_only=True))
    criterion=nn.BCEWithLogitsLoss(); optimizer=torch.optim.Adam(model.parameters(),lr=.001 if args.mode=="scratch" else .0001); max_epochs=50 if args.mode=="scratch" else 20; patience=7 if args.mode=="scratch" else 5; epochs=1 if args.smoke_test else max_epochs; max_batches=2 if args.smoke_test else None
    if args.evaluate_only:
        evaluate_only(model,datasets["test"],device,criterion,output,best_path,final_path,args.checkpoint); return
    if not args.smoke_test:
        output.mkdir(parents=True,exist_ok=True); (output/"training_config.json").write_text(json.dumps({"mode":args.mode,"dataset":str(DATA),"initialization":"random" if args.mode=="scratch" else str(V4),"architecture":"models.unet.UNet","parameters":sum(p.numel() for p in model.parameters()),"epochs_max":max_epochs,"batch_size":BATCH,"learning_rate":optimizer.param_groups[0]["lr"],"early_stopping_patience":patience,"threshold":THRESHOLD,"resolution":[WIDTH,HEIGHT],"loss":"BCEWithLogitsLoss","checkpoint_selection":"highest validation IoU","device":str(device),"counts":{k:len(v) for k,v in datasets.items()}},indent=2)+"\n")
    print(f"Experiment 6{'A' if args.mode=='scratch' else 'B'} | device={device} | train/val/test={len(datasets['train'])}/{len(datasets['val'])}/{len(datasets['test'])}")
    history=[]; best_iou=-1.; best_epoch=0; stale=0; started=time.time()
    for epoch in range(1,epochs+1):
        epoch_start=time.time(); model.train()
        for batch_index,(images,masks) in enumerate(loaders["train"]):
            images,masks=images.to(device),masks.to(device); optimizer.zero_grad(); loss=criterion(model(images),masks); loss.backward(); optimizer.step()
            if max_batches is not None and batch_index+1>=max_batches: break
        train=metrics(model,loaders["train"],criterion,device); val=metrics(model,loaders["val"],criterion,device); improved=val[1]>best_iou
        if improved: best_iou=val[1]; best_epoch=epoch; stale=0; 
        else: stale+=1
        if improved and not args.smoke_test: torch.save(model.state_dict(),best_path)
        history.append([epoch,*train,*val]); print(f"Epoch [{epoch:03d}/{epochs}] | Time: {time.time()-epoch_start:.2f}s"); print(f"  TRAIN | Loss: {train[0]:.4f} | IoU: {train[1]:.4f} | Dice: {train[2]:.4f} | Acc: {train[3]*100:.2f}%"); print(f"  VAL   | Loss: {val[0]:.4f} | IoU: {val[1]:.4f} | Dice: {val[2]:.4f} | Acc: {val[3]*100:.2f}%");
        if improved: print("  NEW BEST MODEL SAVED" if not args.smoke_test else "  SMOKE TEST BEST")
        if not args.smoke_test and stale>=patience: print(f"  EARLY STOPPING after {patience} epochs without validation IoU improvement"); break
    if args.smoke_test: print("Smoke test completed; no checkpoints or results written."); return
    torch.save(model.state_dict(),final_path); plot_history(history,best_epoch,output); 
    with (output/"training_history.csv").open("w",newline="") as stream: writer=csv.writer(stream); writer.writerow(["Epoch","Training Loss","Training IoU","Training Dice","Training Pixel Accuracy","Validation Loss","Validation IoU","Validation Dice","Validation Pixel Accuracy"]); writer.writerows(history)
    best_model=UNet(3,1).to(device); best_model.load_state_dict(torch.load(best_path,map_location=device,weights_only=True)); test_summary=test_outputs(best_model,datasets["test"],device,criterion,output); (output/"training_summary.json").write_text(json.dumps({"best_epoch":best_epoch,"best_validation_iou":best_iou,"training_duration_seconds":time.time()-started,"best_checkpoint":str(best_path),"final_checkpoint":str(final_path),**test_summary},indent=2)+"\n")
if __name__=="__main__": main()
