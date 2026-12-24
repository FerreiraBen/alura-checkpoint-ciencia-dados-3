import sys,io,zipfile,hashlib,json,copy
from predicao import *
from sklearn.metrics import classification_report,multilabel_confusion_matrix,accuracy_score,f1_score
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset,DataLoader

def load(path):
    data={k:[] for k in ['train','valid','test']}
    empty=0
    with zipfile.ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith('.jpg') or '/images/' not in name: continue
            part=name.split('/')[-3]
            lines=z.read(name.replace('/images/','/labels/')[:-4]+'.txt').decode().splitlines()
            ids={int(l.split()[0]) for l in lines if l.strip()}
            if not ids:
                empty+=1
                continue
            y=np.zeros(10,np.float32)
            y[list(ids)]=1
            image=prepare(Image.open(io.BytesIO(z.read(name))))
            data[part].append((image,y))
    print('Sem rótulo:',empty)
    seen=set()
    out={}
    for k in ['test','valid','train']:
        keep=[]
        for x,y in data[k]:
            key=hashlib.sha256(x.tobytes()).digest()
            if key not in seen: keep.append((x,y))
        seen.update(hashlib.sha256(x.tobytes()).digest() for x,y in keep)
        X,Y=map(np.stack,zip(*keep))
        out[k]=(torch.from_numpy(X[:,None]),torch.from_numpy(Y))
        print(k,len(X),'multirrótulo:',int((Y.sum(1)>1).sum()),'por classe:',Y.sum(0).astype(int).tolist())
    return out

def examples(data):
    X,Y=data['train']
    fig,axes=plt.subplots(2,5,figsize=(14,6))
    for i,ax in enumerate(axes.flat):
        idx=torch.where(Y[:,i]>0)[0][0]
        ax.imshow(X[idx,0],cmap='gray')
        ax.set_title(CLASSES[i])
        ax.axis('off')
    fig.tight_layout()
    return fig


def transfer(data):
    torch.manual_seed(27)
    m=Transfer(True).eval()
    with torch.no_grad():
        def extract(x):
            return torch.cat([m.encode(b).mean((2,3)) for b in x.split(24)])
        X=extract(data['train'][0])
        V=extract(data['valid'][0])
    Y=data['train'][1]
    T=data['valid'][1]
    opt=torch.optim.AdamW(m.head.parameters(),lr=.002)
    loss=nn.BCEWithLogitsLoss(pos_weight=((len(Y)-Y.sum(0))/Y.sum(0).clamp_min(1)).sqrt())
    history=[]
    best=float('inf')
    for i in range(60):
        for j in torch.randperm(len(Y)).split(64):
            opt.zero_grad()
            err=loss(m.head[-1](X[j]),Y[j])
            err.backward()
            opt.step()
        with torch.no_grad():
            val=loss(m.head[-1](V),T).item()
            history.append([loss(m.head[-1](X),Y).item(),val])
        if val<best-.0001:
            best,chosen,state=val,i,copy.deepcopy(m.head.state_dict())
        if i-chosen>=6: break
    m.head.load_state_dict(state)
    with torch.no_grad(): s=m.head[-1](V).sigmoid().numpy()
    score,b=max([(float(f1_score(T.numpy(),s>=k/100,average='micro',zero_division=0)),k/100) for k in range(10,91,5)],key=lambda a:a[0])
    return m,dict(model='Transfer',lr=.002,power=.5,history=history,epoch=chosen+1,threshold=b,valid=score)


def fit(data,arch,lr,power):
    torch.manual_seed(27)
    model=arch()
    X,Y=data['train']
    v,t=data['valid']
    loss=nn.BCEWithLogitsLoss(pos_weight=((len(Y)-Y.sum(0))/Y.sum(0).clamp_min(1))**power)
    opt=torch.optim.AdamW(model.parameters(),lr=lr)
    batches=DataLoader(TensorDataset(X,Y),batch_size=48,shuffle=True)
    best=float('inf')
    history=[]
    for epoch in range(20):
        model.train()
        total=0
        for x,y in batches:
            if torch.rand(1).item()<.5: x=x.flip(3)
            x=(x+torch.randn_like(x)*.015).clamp(-1,1)
            opt.zero_grad()
            err=loss(model(x),y)
            err.backward()
            opt.step()
            total+=err.item()*len(y)
        model.eval()
        with torch.no_grad(): val=loss(model(v),t).item()
        history.append([total/len(Y),val])
        print(arch.__name__,epoch+1,history[-1],flush=True)
        if val<best-1e-4:
            best,chosen=val,epoch
            state=copy.deepcopy(model.state_dict())
        if epoch-chosen>=4: break
    model.load_state_dict(state)
    with torch.no_grad(): s=model(v).sigmoid().numpy()
    values=[(float(f1_score(t.numpy(),s>=b/100,average='micro',zero_division=0)),b/100) for b in range(10,91,5)]
    score,threshold=max(values,key=lambda x:x[0])
    return model,dict(model=arch.__name__,lr=lr,power=power,epoch=chosen+1,history=history,threshold=threshold,valid=score)

def run(path):
    torch.set_num_threads(4)
    data=load(path)
    runs=[]
    for cfg in [(Net,.002,.5),(ResidualNet,.001,.5),(Net,.001,0)]:
        m,r=fit(data,*cfg)
        print(r,flush=True)
        runs.append((m,r))
    runs.append(transfer(data))
    model,meta=max(runs,key=lambda pair:pair[1]['valid'])
    torch.save(model.state_dict(),ROOT/'pesos.pt')
    x,y=data['test']
    truth=y.numpy()
    with torch.no_grad(): scores=model(x).sigmoid().numpy()
    pred=scores>=meta['threshold']
    naive=np.zeros_like(truth)
    naive[:,int(data['train'][1].sum(0).argmax())]=1
    report=classification_report(truth,pred,target_names=CLASSES,zero_division=0,output_dict=True)
    report.update(exact=accuracy_score(truth,pred),baseline=accuracy_score(truth,naive),
        baseline_f1=f1_score(truth,naive,average='micro'),runs=[r for _,r in runs],
        matrices=multilabel_confusion_matrix(truth,pred).tolist(),**meta)
    (ROOT/'metricas.json').write_text(json.dumps(report,indent=2))
    print(report['micro avg'],report['exact'])
if __name__=='__main__': run(sys.argv[1] if len(sys.argv)>1 else 'hbf.zip')