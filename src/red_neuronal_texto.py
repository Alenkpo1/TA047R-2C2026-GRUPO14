"""Clasificación de reseñas con embeddings y GRU en CPU.

Los bundles joblib contienen vocabulario, configuración y todos los pesos como
arrays de NumPy. No requieren descargar datos ni modelos preentrenados.
"""
from collections import Counter
from pathlib import Path
import copy
import random
import re
import time

import joblib
import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score

TOKEN_PATTERN = r'(?u)\b\w\w+\b'

def configure_cpu(threads=4):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def tokenize(text):
    return re.findall(TOKEN_PATTERN,str(text).lower())

def fit_vocabulary(texts,max_vocab=20000,min_freq=2):
    counts=Counter(token for text in texts for token in tokenize(text))
    terms=sorted(((word,count) for word,count in counts.items() if count>=min_freq),
                 key=lambda item:(-item[1],item[0]))[:max_vocab-2]
    return {word:i+2 for i,(word,_) in enumerate(terms)}

def encode(texts,vocab,max_len=96):
    texts=list(texts)
    arr=np.zeros((len(texts),max_len),dtype=np.int64)
    lengths=np.zeros(len(texts),dtype=np.int64)
    for i,text in enumerate(texts):
        ids=[vocab.get(token,1) for token in tokenize(text)[:max_len]] or [1]
        lengths[i]=len(ids)
        arr[i,:len(ids)]=ids
    return arr,lengths

class SentimentGRU(nn.Module):
    def __init__(self,vocab_size,embedding_dim=64,hidden_dim=64,dropout=0.3):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,embedding_dim,padding_idx=0)
        self.gru=nn.GRU(embedding_dim,hidden_dim,num_layers=1,batch_first=True)
        self.dropout=nn.Dropout(dropout)
        self.output=nn.Linear(hidden_dim,3)

    def forward(self,tokens,lengths):
        embedded=self.embedding(tokens)
        packed=pack_padded_sequence(embedded,lengths.cpu(),batch_first=True,enforce_sorted=False)
        _,hidden=self.gru(packed)
        return self.output(self.dropout(hidden[-1]))

def make_model(vocab,config):
    return SentimentGRU(len(vocab)+2,config['embedding_dim'],config['hidden_dim'],config['dropout'])

def probabilities(model,arrays,batch_size=256):
    tokens,lengths=arrays
    loader=DataLoader(TensorDataset(torch.from_numpy(tokens),torch.from_numpy(lengths)),
                      batch_size=batch_size,shuffle=False,num_workers=0)
    model.eval()
    out=[]
    with torch.inference_mode():
        for xb,lb in loader:
            out.append(torch.softmax(model(xb,lb),dim=1).numpy())
    return np.concatenate(out,axis=0)

def train_network(texts,y,config,seed,validation=None,max_epochs=6,patience=2,verbose=True):
    seed_all(seed)
    texts=list(texts);y=np.array(y,dtype=np.int64,copy=True)
    vocab=fit_vocabulary(texts,config['max_vocab'],config['min_freq'])
    arrays=encode(texts,vocab,config['max_len'])
    model=make_model(vocab,config)
    generator=torch.Generator().manual_seed(seed)
    loader=DataLoader(TensorDataset(torch.from_numpy(arrays[0]),torch.from_numpy(arrays[1]),torch.from_numpy(y)),
                      batch_size=config['batch_size'],shuffle=True,generator=generator,num_workers=0)
    loss_fn=nn.CrossEntropyLoss(weight=torch.tensor(config['class_weights'],dtype=torch.float32))
    optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    val_arrays=None
    if validation is not None:
        val_texts,val_y=validation
        val_arrays=encode(val_texts,vocab,config['max_len'])
        val_y=np.asarray(val_y,dtype=np.int64)
    history=[];best=-float('inf');best_epoch=0;best_state=None;stale=0
    start=time.perf_counter()
    for epoch in range(1,max_epochs+1):
        epoch_start=time.perf_counter();model.train();total_loss=0.;total_weight=0.
        for xb,lb,yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(xb,lb),yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)
            optimizer.step()
            weight=float(loss_fn.weight[yb].sum())
            total_loss+=float(loss.detach())*weight;total_weight+=weight
        row={'epoch':epoch,'train_loss':total_loss/total_weight,'seconds':time.perf_counter()-epoch_start}
        if val_arrays is not None:
            probs=probabilities(model,val_arrays,config['batch_size'])
            score=float(f1_score(val_y,probs.argmax(axis=1),average='macro'))
            row['val_f1_macro']=score
            if score>best+1e-6:
                best=score;best_epoch=epoch;best_state=copy.deepcopy(model.state_dict());stale=0
            else:stale+=1
        history.append(row)
        if verbose:print('epoch',epoch,'loss',round(row['train_loss'],5),
                         'val_f1',round(row.get('val_f1_macro',float('nan')),5),
                         'seconds',round(row['seconds'],1),flush=True)
        if val_arrays is not None and stale>=patience:break
    if val_arrays is not None:
        model.load_state_dict(best_state)
    else:best_epoch=max_epochs
    model.eval()
    metadata={'best_epoch':best_epoch,'best_val_f1':best if validation is not None else None,
              'fit_seconds':time.perf_counter()-start,'vocab_size':len(vocab)+2,
              'parameter_count':sum(p.numel() for p in model.parameters()),'seed':seed,
              'epochs_executed':len(history)}
    return model,vocab,history,metadata

def save_bundle(path,model,vocab,config,metadata):
    payload={'format':'tp2_gru_numpy_v1','model_type':'Embedding_GRU_Linear3',
             'vocab':vocab,'config':config,'metadata':metadata,'labels':[0,1,2],
             'token_pattern':TOKEN_PATTERN,
             'state_dict':{key:value.detach().cpu().numpy().copy() for key,value in model.state_dict().items()}}
    joblib.dump(payload,Path(path),compress=3)

def load_bundle(path):
    payload=joblib.load(Path(path))
    if payload['format']!='tp2_gru_numpy_v1':raise ValueError('Formato de bundle desconocido')
    model=make_model(payload['vocab'],payload['config'])
    model.load_state_dict({key:torch.from_numpy(value.copy()) for key,value in payload['state_dict'].items()})
    model.eval()
    return model,payload['vocab'],payload['config'],payload['metadata']

def predict_bundle(path,texts):
    model,vocab,config,_=load_bundle(path)
    probs=probabilities(model,encode(texts,vocab,config['max_len']),config['batch_size'])
    return probs.argmax(axis=1).astype(int),probs
