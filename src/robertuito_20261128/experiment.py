"""Ajuste de las seis capas finales de RoBERTuito para reseñas en español."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer


MODEL_ID = "pysentimiento/robertuito-sentiment-analysis"
REVISION = "a2cc0f67ebd705c55191e25a05ba23d885fcc09b"
WEIGHT_SHA = "dd3826c93c1fb39e3aca178e133ec8de9e10cb800d00feea68431e70e677a1ed"
CFG = dict(max_tokens=128, frozen_layers=6, batch_limit=32, token_budget=1536,
           lr=2e-5, epochs=4, warmup_fraction=.06, class_weights=[1.,1.42,1.],
           weight_decay=.01, seed=20261128)

def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def write_json(path, value):
    temp = path.with_suffix(".partial")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def batches(indices, lengths, shuffle=False, seed=1):
    rng = np.random.default_rng(seed)
    indices = np.asarray(indices)
    if shuffle:
        indices = rng.permutation(indices)
    groups = []
    for block in np.array_split(indices, max(1, math.ceil(len(indices)/1024)) if shuffle else 1):
        ordered = block[np.argsort(lengths[block], kind="stable")]
        batch = []
        for idx in ordered:
            if batch and (len(batch) == CFG["batch_limit"] or (len(batch)+1)*lengths[idx] > CFG["token_budget"]):
                groups.append(batch)
                batch = []
            batch.append(int(idx))
        if batch:
            groups.append(batch)
    if shuffle:
        rng.shuffle(groups)
    return groups

def attention(mask, dtype):
    return (~mask[:,None,None,:]).to(dtype) * torch.finfo(dtype).min

class Top(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.layers = torch.nn.ModuleList(list(model.roberta.encoder.layer[CFG["frozen_layers"]:]))
        self.head = model.classifier
    def forward(self, hidden, mask):
        attn = attention(mask, hidden.dtype)
        for layer in self.layers:
            hidden = layer(hidden, attention_mask=attn)[0]
        return self.head(hidden)

def new_model(path):
    model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True, attn_implementation="sdpa")
    assert model.config.id2label == {0:"NEG",1:"NEU",2:"POS"} and model.config.pad_token_id == 1
    return model

def build_cache(args, texts, identity):
    cache = args.run/"cache"
    cache.mkdir(exist_ok=True)
    fp_path, lengths_path, meta = cache/"hidden.f16", cache/"lengths.npy", cache/"identity.json"
    if meta.exists() and json.loads(meta.read_text()) == identity:
        lengths = np.load(lengths_path)
        if fp_path.stat().st_size == int(lengths.sum())*768*2:
            return lengths, np.memmap(fp_path, dtype=np.float16, mode="r", shape=(int(lengths.sum()),768))
    tok = AutoTokenizer.from_pretrained(args.pretrained, local_files_only=True)
    ids = tok(texts, max_length=CFG["max_tokens"], truncation=True, padding=False, return_attention_mask=False)["input_ids"]
    lengths = np.array(list(map(len,ids)), dtype=np.int64)
    offsets = np.r_[0,lengths.cumsum()]
    partial = cache/"hidden.f16.partial"
    values = np.memmap(partial, dtype=np.float16, mode="w+", shape=(int(offsets[-1]),768))
    model = new_model(args.pretrained).eval().to(args.device)
    checked = False
    started = time.perf_counter()
    with torch.inference_mode():
        for number, batch in enumerate(batches(range(len(texts)), lengths)):
            size = max(lengths[batch])
            tokens = np.full((len(batch), size),1,dtype=np.int64)
            for j,i in enumerate(batch):
                tokens[j,:lengths[i]] = ids[i]
            inputs = torch.as_tensor(tokens,device=args.device)
            mask = inputs.ne(1)
            with torch.autocast(args.device, torch.float16, enabled=args.device=="cuda"):
                hidden = model.roberta.embeddings(input_ids=inputs)
                attn = attention(mask, hidden.dtype)
                for layer in model.roberta.encoder.layer[:CFG["frozen_layers"]]:
                    hidden = layer(hidden, attention_mask=attn)[0]
                if not checked and size>=50:
                    top = Top(model).eval()
                    split = top(hidden.half().float(), mask)
                    reference = model(input_ids=inputs,attention_mask=mask).logits
                    error = float((reference-split).abs().max())
                    assert error<.08, error
                    print("Verificación contra el modelo completo, error máximo de logits",error,flush=True)
                    checked = True
            local = hidden.cpu().numpy().astype(np.float16)
            for j,i in enumerate(batch):
                values[offsets[i]:offsets[i+1]]=local[j,:lengths[i]]
            if (number+1)%400==0:
                print("Caché de capas congeladas, lotes",number+1,"segundos",round(time.perf_counter()-started),flush=True)
    assert checked
    values.flush()
    del values,model
    torch.cuda.empty_cache()
    partial.replace(fp_path)
    np.save(lengths_path,lengths)
    write_json(meta,identity)
    return lengths,np.memmap(fp_path,dtype=np.float16,mode="r",shape=(int(offsets[-1]),768))

def feature_batch(values, offsets, lengths, idx, device):
    n = int(max(lengths[idx]))
    array = np.zeros((len(idx),n,768),dtype=np.float16)
    for j,i in enumerate(idx):
        array[j,:lengths[i]]=values[offsets[i]:offsets[i+1]]
    mask = np.arange(n)[None,:]<lengths[idx,None]
    return torch.as_tensor(array,device=device).float(),torch.as_tensor(mask,device=device)

def predict(model,indices,cache,device):
    values,offsets,lengths=cache
    model.eval()
    result=np.empty((len(lengths),3),dtype=np.float32)
    with torch.inference_mode():
        for batch in batches(indices,lengths):
            x,mask=feature_batch(values,offsets,lengths,batch,device)
            logits=model(x,mask)
            result[batch]=logits.float().softmax(1).cpu().numpy()
    return result[indices]

def train(args, idx, labels, cache, epochs, tag, val=None):
    values,offsets,lengths=cache
    seed_everything(CFG["seed"])
    model=Top(new_model(args.pretrained)).to(args.device)
    opt=torch.optim.AdamW(model.parameters(),lr=CFG["lr"],weight_decay=CFG["weight_decay"],foreach=False)
    loss_fn=torch.nn.CrossEntropyLoss(weight=torch.tensor(CFG["class_weights"],device=args.device))
    # Calendario fijo por etapa: 6% de warmup de una época y descenso suave por época.
    best=-1.
    history=[]
    best_epoch=0
    for ep in range(1,epochs+1):
        started=time.perf_counter()
        model.train()
        groups=batches(idx,lengths,True,CFG["seed"]+ep)
        running=0.
        for b,group in enumerate(groups):
            progress=ep-1+(b+1)/len(groups)
            scale=min(1.,progress/CFG["warmup_fraction"])*max(.20,1.-.21*progress)
            opt.param_groups[0]["lr"]=CFG["lr"]*scale
            x,mask=feature_batch(values,offsets,lengths,group,args.device)
            y=torch.as_tensor(labels[group],device=args.device)
            opt.zero_grad(set_to_none=True)
            loss=loss_fn(model(x,mask),y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            running+=loss.item()
            if (b+1)%300==0:
                print(tag,ep,b+1,"/",len(groups),"loss",round(running/(b+1),4),"s",round(time.perf_counter()-started),flush=True)
        record={"epoch":ep,"loss":running/len(groups),"seconds":time.perf_counter()-started}
        best_now = ep==epochs
        if val is not None:
            p=predict(model,val,cache,args.device)
            score=float(f1_score(labels[val],p.argmax(1),average="macro"))
            record["f1_macro"]=score
            best_now=score>best
            if best_now:
                best=score
                np.save(args.run/"p_dev.npy",p)
        if best_now:
            best_epoch=ep
            dest=args.run/("best_dev.pt" if tag=="desarrollo" else "final.pt")
            torch.save(model.state_dict(),dest.with_suffix(".partial"))
            dest.with_suffix(".partial").replace(dest)
        history.append(record)
        write_json(args.run/(tag+"_historia.json"),history)
        print(tag, record,flush=True)
    return best_epoch,history

def evaluate_checkpoint(args,name,ids,cache):
    model=Top(new_model(args.pretrained)).to(args.device)
    model.load_state_dict(torch.load(args.run/name,map_location=args.device,weights_only=True))
    return predict(model,ids,cache,args.device)

def main():
    parser=argparse.ArgumentParser()
    for k in ("root","run","pretrained"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--stage",choices=["train","predict"],default="train")
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args()
    args.run.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(3)
    seed_everything(CFG["seed"])
    assert digest(args.pretrained/"model.safetensors")==WEIGHT_SHA
    train_path,test_path=[args.root/"datos"/name for name in ("train.csv","test.csv")]
    parts_path=args.root/"resultados/particiones.csv"
    df=pd.read_csv(train_path)
    test=pd.read_csv(test_path)
    parts=pd.read_csv(parts_path)
    assert df.id.equals(parts.id) and df.label.equals(parts.label)
    fit=np.flatnonzero(parts.partition.eq("desarrollo") & parts.cv_fold.ne(0))
    val=np.flatnonzero(parts.partition.eq("desarrollo") & parts.cv_fold.eq(0))
    hold=np.flatnonzero(parts.partition.eq("test_local"))
    test_idx=np.arange(len(df),len(df)+len(test))
    identity={"train":digest(train_path),"test":digest(test_path),"weights":WEIGHT_SHA,"layers":6,"max_length":CFG["max_tokens"],"revision":REVISION}
    lengths,values=build_cache(args,df.text.to_list()+test.text.to_list(),identity)
    cache=values,np.r_[0,lengths.cumsum()],lengths
    if args.stage=="predict":
        np.save(args.run/"p_test.npy",evaluate_checkpoint(args,"final.pt",test_idx,cache))
        return
    y=df.label.to_numpy(dtype=np.int64)
    ep,history=train(args,fit,y,cache,CFG["epochs"],"desarrollo",val)
    np.save(args.run/"p_hold.npy",evaluate_checkpoint(args,"best_dev.pt",hold,cache))
    result=dict(model_id=MODEL_ID,revision=REVISION,source_url="https://huggingface.co/"+MODEL_ID,config=CFG,history=history,best_epoch=ep,dev_rows=len(val),fit_rows=len(fit),hold_rows=len(hold),final_rows=len(df),labels=["NEG","NEU","POS"],partition_sha256=digest(parts_path),identity=identity)
    write_json(args.run/"training.json",result)
    train(args,np.arange(len(df)),y,cache,ep,"final")
    np.save(args.run/"p_test.npy",evaluate_checkpoint(args,"final.pt",test_idx,cache))
    print("Predicción final completa.",flush=True)

if __name__=="__main__":
    main()
