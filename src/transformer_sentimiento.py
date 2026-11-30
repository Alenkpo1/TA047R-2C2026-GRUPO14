"""Ajuste supervisado y bundles portables de ALBERT en español."""
import random,time,json
from pathlib import Path
import joblib
import numpy as np
import torch
from transformers import AutoTokenizer,AutoModelForSequenceClassification,AlbertConfig,PreTrainedTokenizerFast
from tokenizers import Tokenizer
from sklearn.metrics import f1_score

def configure(seed=2026,threads=4):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(threads)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def tokenize(tokenizer,texts,max_length=96):
    encoded=tokenizer(list(texts),truncation=True,max_length=max_length,padding=False)
    return [{k:encoded[k][i] for k in encoded} for i in range(len(encoded['input_ids']))]

def batch_tensors(rows,indices,device):
    length=max(len(rows[i]['input_ids']) for i in indices)
    return {key:torch.tensor([rows[i][key]+[0]*(length-len(rows[i][key])) for i in indices],dtype=torch.long,device=device) for key in rows[indices[0]]}

def predict_model(model,rows,device='cpu',batch_size=32):
    model.eval();result=np.zeros((len(rows),3),dtype=np.float64)
    order=sorted(range(len(rows)),key=lambda i:len(rows[i]['input_ids']))
    with torch.inference_mode():
        for start in range(0,len(order),batch_size):
            idx=order[start:start+batch_size];x=batch_tensors(rows,idx,device)
            result[idx]=torch.softmax(model(**x).logits,dim=1).cpu().numpy()
    return result

def save_bundle(path,model,tokenizer,metadata):
    payload={'format':'tp2_albert_numpy_v1','config':model.config.to_dict(),'tokenizer_json':tokenizer.backend_tokenizer.to_str(),'special_tokens_map':tokenizer.special_tokens_map,'metadata':metadata,'labels':[0,1,2],'state_dict':{k:v.detach().cpu().numpy().copy() for k,v in model.state_dict().items()}}
    joblib.dump(payload,Path(path),compress=3)

def load_bundle(path,device='cpu'):
    payload=joblib.load(path);assert payload['format']=='tp2_albert_numpy_v1'
    config=AlbertConfig.from_dict(payload['config'])
    model=AutoModelForSequenceClassification.from_config(config)
    model.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in payload['state_dict'].items()})
    model.to(device);model.eval()
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(payload['tokenizer_json']),**payload['special_tokens_map'],model_max_length=512)
    return model,tokenizer,payload['metadata']

def predict_bundle(path,texts,device='cpu',batch_size=32):
    model,tokenizer,meta=load_bundle(path,device)
    p=predict_model(model,tokenize(tokenizer,texts,meta['max_length']),device,batch_size)
    return p.argmax(axis=1).astype(int),p

def predict_hybrid(path,texts,device='cpu',batch_size=16):
    from ensamble_texto import component_probabilities
    bundle=joblib.load(path);texts=list(texts)
    p=bundle['transformer'];config=AlbertConfig.from_dict(p['config'])
    model=AutoModelForSequenceClassification.from_config(config)
    model.load_state_dict({k:torch.from_numpy(v.copy()) for k,v in p['state_dict'].items()});model.to(device)
    tokenizer=PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(p['tokenizer_json']),**p['special_tokens_map'],model_max_length=512)
    tp=predict_model(model,tokenize(tokenizer,texts,p['metadata']['max_length']),device,batch_size)
    del model
    if device=='cuda':torch.cuda.empty_cache()
    total=bundle['weights'][0]*tp
    if bundle['weights'][1]:total+=bundle['weights'][1]*component_probabilities(bundle['gru'],texts)
    if bundle['weights'][2]:total+=bundle['weights'][2]*bundle['logistic'].predict_proba(bundle['vectorizer'].transform(texts))
    total/=sum(bundle['weights']);total[:,1]*=bundle['neutral_multiplier'];total/=total.sum(axis=1,keepdims=True)
    return total.argmax(axis=1).astype(int),total

def train(pretrained,tokenizer,texts,y,output,config,seed=2026,validation=None):
    configure(seed)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    provenance=json.loads((Path(pretrained)/'provenance.json').read_text())
    model=AutoModelForSequenceClassification.from_pretrained(str(pretrained),num_labels=3,local_files_only=True).to(device)
    rows=tokenize(tokenizer,texts,config['max_length'])
    valrows=tokenize(tokenizer,validation[0],config['max_length']) if validation is not None else None
    y=np.asarray(y,dtype=np.int64)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=0.01)
    lossfn=torch.nn.CrossEntropyLoss(weight=torch.tensor(config['class_weights'],dtype=torch.float32,device=device))
    batches_per_epoch=(len(rows)+config['batch_size']-1)//config['batch_size']
    updates_per_epoch=(batches_per_epoch+config['accumulation']-1)//config['accumulation']
    total_updates=updates_per_epoch*config['epochs'];warmup=max(1,int(.1*total_updates));step=0
    history=[];best=-1.;best_epoch=0;started=time.perf_counter()
    for epoch in range(1,config['epochs']+1):
        model.train();order=np.random.permutation(len(rows));batches=[]
        for start in range(0,len(order),512):
            chunk=sorted(order[start:start+512].tolist(),key=lambda i:len(rows[i]['input_ids']))
            batches.extend([chunk[s:s+config['batch_size']] for s in range(0,len(chunk),config['batch_size'])])
        random.shuffle(batches);optimizer.zero_grad(set_to_none=True);loss_sum=0.;seen=0;et=time.perf_counter()
        for b,idx in enumerate(batches):
            x=batch_tensors(rows,idx,device);target=torch.tensor(y[idx],device=device)
            logits=model(**x).logits;loss=lossfn(logits,target)
            (loss/config['accumulation']).backward();loss_sum+=float(loss.detach())*len(idx);seen+=len(idx)
            if (b+1)%config['accumulation']==0 or b+1==len(batches):
                step+=1;scale=step/warmup if step<=warmup else max(0.,(total_updates-step)/max(1,total_updates-warmup))
                for group in optimizer.param_groups:group['lr']=config['learning_rate']*scale
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);optimizer.step();optimizer.zero_grad(set_to_none=True)
            if (b+1)%250==0:print('epoch',epoch,'batch',b+1,'/',len(batches),'loss',round(loss_sum/seen,4),'segundos',round(time.perf_counter()-et,1),flush=True)
        row={'epoch':epoch,'train_loss':loss_sum/seen,'seconds':time.perf_counter()-et}
        if validation is not None:
            p=predict_model(model,valrows,device,config['batch_size']);score=float(f1_score(validation[1],p.argmax(axis=1),average='macro'));row['val_f1_macro']=score
            if score>best:
                best=score;best_epoch=epoch
                save_bundle(output,model,tokenizer,dict(**config,best_epoch=epoch,seed=seed,device=device,source_model=provenance['model'],source_revision=provenance['revision']))
        history.append(row);print('Fin época',row,flush=True)
    if validation is None:
        best_epoch=config['epochs'];save_bundle(output,model,tokenizer,dict(**config,best_epoch=best_epoch,seed=seed,device=device,source_model=provenance['model'],source_revision=provenance['revision']))
    return dict(history=history,best_epoch=best_epoch,best_val_f1=best if validation is not None else None,fit_seconds=time.perf_counter()-started,device=device,parameters=sum(p.numel() for p in model.parameters()))
