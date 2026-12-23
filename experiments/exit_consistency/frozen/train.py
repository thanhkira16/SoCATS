"""Single-job runner. All predictions from one fit are committed atomically. Never trains on evaluation rows."""
from pathlib import Path
import os,time,sys,hashlib,json,zipfile,io,math,datetime,shutil,argparse
import numpy as np
import torch
from model import Net,ARMS,objective
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
SEEDS=(831,1831,2831,3831,4831)
MAIN=('LOCAL','ORD','MOVE','LIST','JOINT','CAP')
MKT=[[0,1],[2,3,4],[5],[6,7],[8],[9]]
def log(*a):
    print(datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),*a,flush=True)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def atomic(p,buf):
    t=p.with_suffix(p.suffix+'.writing')
    with open(t,'wb') as file:
        file.write(buf);file.flush();os.fsync(file.fileno())
    os.replace(t,p)
def writejson(path,value):
    atomic(path,(json.dumps(value,indent=2,sort_keys=True,ensure_ascii=False)+'\n').encode('utf-8'))
def schedule():
    jobs=[]
    def put(kind,seeds,arms,folds,width=64,batch=16):
        for seed in seeds:
            for fold in folds:
                for arm in arms:
                    jobs.append(dict(mode=kind,seed=seed,fold=fold,arm=arm,width=width,batch=batch))
    put('main',SEEDS[:3],MAIN,range(6))
    put('main',SEEDS[:3],('ORDERLESS','COVER','VISION','SHUFFLE'),range(6))
    put('main',SEEDS[3:],ARMS,range(6))
    put('delay',SEEDS,MAIN,range(6))
    put('country',SEEDS,('LOCAL','MOVE','LIST','JOINT','CAP'),range(6))
    # Sensitivity to capacity, batch size and their interaction. No search for a winning seed.
    for w,b in [(128,16),(64,8),(128,8)]:
        put('size',SEEDS[:3],('MOVE','LIST','JOINT','CAP'),range(6),w,b)
    return jobs
def identifier(j):
    return '{mode}_f{fold}_s{seed}_{arm}_w{width}_b{batch}'.format(**j)
def load():
    with np.load('charts.npz',allow_pickle=False) as f:base=dict(f)
    with np.load('delayed.npz',allow_pickle=False) as f:delay=dict(f)
    assert (len(base['x']),base['K'].sum(),base['G'].sum())==(889,14230,12464)
    assert base['splits'].tolist()==[[599,599,889],[199,199,329],[329,329,459],[459,459,589],[589,589,719],[719,719,849]]
    for f in range(6):
        i=delay['tr'+str(f)];v=delay['te'+str(f)]
        assert len(i)>0 and len(v)>0 and delay['week'][i].max()<=delay['week'][v].min()-2
    return base,delay
def prepare(pack,j,device):
    d,t=pack;f=j['fold'];mode=j['mode'];src=d
    n,lo,hi=d['splits'][0 if mode=='country' else f]
    tr=np.arange(n);te=np.arange(lo,hi)
    if mode=='delay':
        tr=t['tr'+str(f)];te=t['te'+str(f)];src=t
    if mode=='country':
        held=np.isin(d['chart'],MKT[f])
        tr=tr[~held[tr]];te=te[held[te]]
        assert not set(d['chart'][tr])&set(d['chart'][te])
    assert src['week'][tr].max()<src['week'][te].min() and not np.intersect1d(tr,te).size
    valid=np.arange(20)<d['K'][:,None]
    active=np.arange(20)<d['G'][:,None]
    mem=(np.arange(20)[None,None,:]==d['gid'][tr,:,None])&valid[tr,:,None]
    allgone=~((src['y'][tr,:,None]>0)&mem).any(1)&active[tr]
    rescue=(np.count_nonzero(allgone&(src['ya'][tr]>0))+.5)/(allgone.sum()+1.)
    assert np.all(allgone|(src['ya'][tr]>0)|~active[tr])
    image=np.zeros_like(d['img0'])
    if j['arm'] in ['VISION','SHUFFLE','COVER']:
        assert mode=='main'
        image=d['img'+str(f)].copy()
        if j['arm']=='SHUFFLE':
            r=np.random.default_rng(j['seed']+10000+f)
            for a in range(len(image)):
                ii=np.flatnonzero(valid[a]&(image[a,:,-1]>0))
                image[a,ii,:40]=image[a,r.permutation(ii),:40]
    arr=[d['x'],d['artist'],d['K'],d['G'],d['gid'],np.eye(10,dtype=np.float32)[d['chart']],image,src['y'],src['ya']]
    batch=tuple(torch.as_tensor(x,dtype=(torch.long if k in [2,3,4,7] else torch.float32),device=device) for k,x in enumerate(arr))
    return batch,tr,te,rescue
def forward(net,data,idx):
    x,a,k,g,ids,c,img,y,ya=(torch.index_select(xx,0,idx) for xx in data)
    pred=net(x,a,k,g,ids,c,img)
    return pred,objective(pred,y,ya,k,net.joint)
@torch.no_grad()
def predict(net,data,te,device):
    net.eval()
    parts=[]
    for ix in np.array_split(te,math.ceil(len(te)/32)):
        idx=torch.as_tensor(ix,dtype=torch.long,device=device)
        pred=net(*(v.index_select(0,idx) for v in data[:7]))
        sc,p,a,q,pm,h,m,g,w=pred
        if pm is not None:
            assert (pm.sum(2)-m.float()).abs().max().item()<1e-5
            assert (pm[:,:,0]-p*m.float()).abs().max().item()<1e-5
            if net.arm=='CAP':assert pm[:,:,1:].sum(1).max().item()<1.0001
        if net.joint:
            parent=q.gather(1,data[4][idx])
            assert (parent[m]-p[m]).max().item()<1e-5
        first=torch.stack([sc*m,p*m,a*g,q*g,h*g],2)
        if pm is None:pm=first[:,:,:0]
        parts.append((first.cpu().numpy(),pm.cpu().numpy()))
    rows,pm=[np.concatenate(t) for t in zip(*parts)]
    assert np.isfinite(rows).all() and np.isfinite(pm).all()
    return rows,pm
def smoke(pack,device):
    for arm in ARMS:
        torch.manual_seed(441)
        j=dict(mode='main',fold=0,arm=arm,seed=831)
        data,tr,te,r=prepare(pack,j,device)
        net=Net(arm,r).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.001)
        ix=torch.tensor(tr[:12],device=device,dtype=torch.long)
        pred,loss=forward(net,data,ix)
        loss.backward()
        n=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        assert torch.isfinite(loss) and n>0
        opt.step()
        a,b=predict(net,data,te[:24],device)
        assert a.shape==(24,20,5)
        # Masked target substitution must not affect predictions.
        a2,b2=predict(net,data[:-2]+(data[-2]*0,data[-1]*0),te[:24],device)
        np.testing.assert_allclose(a,a2,atol=2e-5,rtol=2e-5)
        np.testing.assert_allclose(b,b2,atol=2e-5,rtol=2e-5)
        log('SMOKE',arm,'loss',round(loss.item(),6),'norm',round(n.item(),5))
    for mode in ['delay','country','size']:
        for fold in range(6):
            j=dict(mode=mode,fold=fold,arm='JOINT',seed=831)
            prepare(pack,j,device)
    log('SMOKE OK. Labels excluded from inference. Splits and probability checks passed.')
def runfit(pack,j,device,dest,epochs=48,break_after=None,progress=False):
    seed=j['seed']+j['fold']*97
    torch.manual_seed(seed)
    data,tr,te,r=prepare(pack,j,device)
    net=Net(j['arm'],r,j['width']).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.01)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00010)
    idx=torch.as_tensor(tr,device=device,dtype=torch.long)
    losses=[];vals={}
    for ep in range(1,epochs+1):
        net.train()
        indices=idx[torch.randperm(len(tr),device=device)]
        track=torch.zeros((),device=device)
        for b in indices.split(j['batch']):
            opt.zero_grad(set_to_none=True)
            out,loss=forward(net,data,b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
            track+=loss.detach()*len(b)
        sch.step()
        x=track.item()/len(tr)
        if not math.isfinite(x):raise ValueError('Non-finite loss')
        losses.append(x)
        if ep in (12,24,epochs):
            yhat,mass=predict(net,data,te,device)
            vals['pred'+str(ep)]=yhat
            if ep==epochs and mass.size:vals['pmf']=mass
        if progress and (ep==1 or ep%12==0):
            log('TRAIN',identifier(j),'epoch',ep,'/',epochs,'loss',round(x,5), 'peak GiB',round(torch.cuda.max_memory_allocated()/2**30,2) if device=='cuda' else 0)
        if break_after is not None and ep==break_after:return vals
    buf=io.BytesIO()
    np.savez_compressed(buf,**vals,idx=te.astype('int32'),loss=np.asarray(losses),rescue=float(r),n_train=len(tr),job=identifier(j))
    atomic(dest,buf.getvalue())
    return vals

def keypack(folder,files,flag,total,env,spent):
    summary=dict(status=flag,expected=total,committed=len(files),elapsed_training_s=spent,environment=env,files=files)
    writejson(folder/'status.json',summary)
    dest=folder.parent/'DATAMUSIC_RESULTS.zip'
    tmp=folder.parent/'DATAMUSIC_RESULTS.zip.building'
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
        for f in ['status.json','schedule.json','times.json','environment.json']:
            if (folder/f).is_file():z.write(folder/f,f)
        for f in ['MANIFEST.json','PROTOCOL.txt']:
            if Path(f).exists():z.write(f,f)
        for f,digest in files.items():
            assert sha(folder/f)==digest, 'Damaged committed fit '+f
            z.write(folder/f,'fits/'+f)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
        assert len([f for f in z.namelist() if f.startswith('fits/')])==len(files)
    os.replace(tmp,dest)
    log('VERIFIED',len(files),'/',total,flag)
    log('RETURN ONLY',dest.resolve())
    log('SHA256',sha(dest))
    return dest
def inspect_fit(f,j,epochs):
    with np.load(f,allow_pickle=False) as z:
        assert str(z['job'])==identifier(j)
        assert len(z['loss'])==epochs and np.isfinite(z['loss']).all()
        for ep in sorted(set([i for i in (12,24,epochs) if i<=epochs])):
            pred=z['pred'+str(ep)]
            assert pred.shape==(len(z['idx']),20,5) and np.isfinite(pred).all()
        if j['arm']!='LOCAL':
            assert z['pmf'].shape==(len(z['idx']),20,21) and np.isfinite(z['pmf']).all()
def run(device,folder,hours=9.5,tiny=False,pack_only=False,limit=0):
    folder.mkdir(exist_ok=True,parents=True)
    jobs=schedule();epochs=48
    if tiny:
        jobs=[jobs[i] for i in (0,4,5,110,111,304,484,630)]
        epochs=2
    pack=load()
    env=dict(manifest=sha('MANIFEST.json'),torch=str(torch.__version__),numpy=str(np.__version__),
             cuda=torch.version.cuda,device=device,gpu=torch.cuda.get_device_name(0) if device=='cuda' else 'CPU',
             python=sys.version.split()[0],epochs=epochs,tiny=tiny)
    log('Environment',env)
    assert len(set(map(identifier,jobs)))==len(jobs)
    info=folder/'environment.json'
    if info.exists():
        if json.loads(info.read_text('utf-8'))!=env:
            raise RuntimeError('Environment changed. Keep existing work. Use the same Python and GPU to resume.')
    else:writejson(info,env)
    writejson(folder/'schedule.json',jobs)
    tt=folder/'times.json'
    times=json.loads(tt.read_text('utf8')) if tt.exists() else {}
    files={};todo=[]
    for j in jobs:
        name=identifier(j)+'.npz'
        dest=folder/name
        if dest.is_file():
            try:
                inspect_fit(dest,j,epochs)
                h=sha(dest)
                if name in times and times[name]['sha256']!=h:raise ValueError('checksum mismatch')
                files[name]=h
                if name not in times:times[name]={'seconds':0,'sha256':h}
                continue
            except Exception as e:
                log('Corrupt fit was isolated. Will rerun',name,repr(e))
                dest.rename(folder/(name+'.invalid.'+str(time.time_ns())))
                times.pop(name,None)
        todo.append(j)
    spent=sum(times[key]['seconds'] for key in files)
    log('PREPARED',len(files),'verified,',len(todo),'pending. Limit',hours,'h excluding installation.')
    if pack_only or not todo:
        return keypack(folder,files,'COMPLETE' if not todo else 'PARTIAL',len(jobs),env,spent)
    smoke(pack,device)
    log('TRAIN',device,env['gpu'],'| restart at last verified fit. Keep the school computer awake.')
    start=time.monotonic();state='COMPLETE'
    try:
        for j in todo:
            if (spent+time.monotonic()-start)>=hours*3600 and files:
                state='TIME_BUDGET';break
            if limit and len(files)>=limit:
                state='CHECKPOINT';break
            name=identifier(j)+'.npz'
            dest=folder/name
            log('TRAIN',len(files)+1,'/',len(jobs),identifier(j))
            ts=time.monotonic()
            runfit(pack,j,device,dest,epochs=epochs,progress=len(files)<6 or (len(files)%18==0))
            inspect_fit(dest,j,epochs)
            dt=time.monotonic()-ts
            files[name]=sha(dest)
            times[name]=dict(seconds=round(dt,4),sha256=files[name])
            writejson(tt,times)
            budget=max(0,hours-(spent+time.monotonic()-start)/3600)
            proj=np.mean([times[k]['seconds'] for k in files])*(len(jobs)-len(files))/3600
            log('COMMITTED',len(files),'/',len(jobs),'fit_s',round(dt,2),'budget_h',round(budget,2),
                'rough_remaining_h',round(min(proj,budget),2))
            if shutil.disk_usage(folder).free<1250*2**20:
                state='DISK_LIMIT';break
    except KeyboardInterrupt:
        state='INTERRUPTED'
    except BaseException:
        if files:keypack(folder,files,'PARTIAL_ERROR',len(jobs),env,spent+time.monotonic()-start)
        raise
    return keypack(folder,files,state,len(jobs),env,spent+time.monotonic()-start)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pack',action='store_true')
    parser.add_argument('--test-dir')
    args=parser.parse_args()
    torch.set_num_threads(2)
    if args.test_dir:
        folder=Path(args.test_dir).resolve()
        assert folder!=HERE and not (folder/'work').exists()
        run('cpu',folder/'test_work',tiny=True)
        return
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable. No accidental full CPU fallback.')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    run('cuda',HERE/'work',pack_only=args.pack)
if __name__=='__main__':main()
