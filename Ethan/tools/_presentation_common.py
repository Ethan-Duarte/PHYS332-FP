"""Shared, simulation-independent presentation rendering helpers."""
import hashlib,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter

BG='#08090e'
COLORS={0:'#62d5e8',1:'#ffb968',2:'#f465b5',3:'#62d5e8'}


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def load(path):
    with np.load(path,allow_pickle=False) as d:
        x=d['x'];v=d['v'];m=d['m'].astype(float);c=d['component'];g=d['galaxy']
        t=d['t'].astype(float) if 't' in d else np.array([0.])
        meta=json.loads(d['metadata'].item()) if 'metadata' in d else {}
    if x.ndim==2:x=x[None];v=v[None]
    if x.shape!=v.shape or x.shape!=(len(t),len(m),3):raise ValueError('Expected positions and velocities shaped (frames,particles,3)')
    if not all(np.isfinite(a).all() for a in [t,x,v,m]) or np.any(m<=0) or np.any(np.diff(t)<=0):raise ValueError('Invalid trajectory arrays or times')
    if c.shape!=m.shape or g.shape!=m.shape:raise ValueError('Particle labels have wrong shape')
    return dict(t=t,x=x,v=v,m=m,c=c,g=g,meta=meta,path=str(Path(path).resolve()))


def frame(data,time,key='x'):
    times=data['t'];a=data[key]
    if len(times)==1:return a[0]
    if time<times[0]-1e-10 or time>times[-1]+1e-10:raise ValueError('Requested render time lies outside saved history')
    i=int(np.clip(np.searchsorted(times,time,side='right')-1,0,len(times)-2))
    q=float(np.clip((time-times[i])/(times[i+1]-times[i]),0,1))
    return (1-q)*a[i]+q*a[i+1]


def disk_frame(data):
    mask=data['c']==0
    if mask.sum()<3:mask=data['c']!=2
    w=data['m'][mask];x=data['x'][0,mask].astype(float);v=data['v'][0,mask].astype(float)
    center=np.average(x,axis=0,weights=w);bulk=np.average(v,axis=0,weights=w)
    x-=center;v-=bulk
    eig,basis=np.linalg.eigh((x*w[:,None]).T@x/w.sum());normal=basis[:,0]
    if normal@np.sum(w[:,None]*np.cross(x,v),axis=0)<0:normal=-normal
    e=np.array([1.,0,0])
    if abs(e@normal)>.9:e=np.array([0.,1.,0.])
    e-=normal*(e@normal);e/=np.linalg.norm(e)
    return center,np.stack([e,np.cross(normal,e),normal])


def camera(azimuth,elevation,roll=0):
    a,e,r=np.deg2rad([azimuth,elevation,roll])
    right=np.array([-np.sin(a),np.cos(a),0.])
    up=np.array([-np.sin(e)*np.cos(a),-np.sin(e)*np.sin(a),np.cos(e)])
    return np.array([[np.cos(r),-np.sin(r)],[np.sin(r),np.cos(r)]])@np.stack([right,up])


def style():
    plt.rcParams.update({'figure.facecolor':BG,'axes.facecolor':BG,'savefig.facecolor':BG,
        'text.color':'#f1f1f6','axes.labelcolor':'#bdbdcc','xtick.color':'#aaaabb',
        'ytick.color':'#aaaabb','axes.edgecolor':'#454553','font.family':'DejaVu Sans',
        'font.size':10,'legend.facecolor':BG,'legend.edgecolor':BG,'legend.labelcolor':'white'})


def setup_axes(ax,lim,yfactor=1,labels=True):
    ax.set_xlim(-lim,lim);ax.set_ylim(-lim*yfactor,lim*yfactor)
    ax.set_aspect('equal',adjustable='box')
    ax.spines[['top','right']].set_visible(False)
    if labels:ax.set_xlabel('Code length');ax.set_ylabel('Code length')
    else:ax.axis('off')


def component_artists(ax,data,show_halo=True,marker_size=3.):
    series=[]
    for component in [2,0,3,1]:
        mask=data['c']==component
        if not mask.any() or (component==2 and not show_halo):continue
        size=marker_size*(.3 if component==2 else 1.25 if component==1 else 1)
        alpha=.09 if component==2 else .80 if component==1 else .66
        artist=ax.scatter([],[],s=size,c=COLORS[component],alpha=alpha,linewidths=0)
        series.append((artist,mask))
    return series


def set_components(series,points):
    for artist,mask in series:artist.set_offsets(points[mask])


def destination(path):
    path=Path(path)
    if path.suffix.lower()!='.gif':raise ValueError('Animation output must end in .gif')
    if path.exists():raise ValueError(f'Output exists; choose a new filename: {path}')
    path.parent.mkdir(parents=True,exist_ok=True)
    return path


def finish(fig,update,times,path,fps,metadata):
    path=destination(path)
    update(0);fig.savefig(path.with_name(path.stem+'_initial.png'),dpi=150)
    update(len(times)-1);fig.savefig(path.with_name(path.stem+'_preview.png'),dpi=150)
    print(f'Rendering {len(times)} GIF frames. Simulation data will not be changed.',flush=True)
    movie=FuncAnimation(fig,update,frames=len(times),interval=1000/fps,blit=False,repeat=True)
    def progress(i,n):
        if i%20==0 or i==n-1:print(f'GIF frame {i+1}/{n}',flush=True)
    try:
        movie.save(str(path),writer=PillowWriter(fps=fps),dpi=100,progress_callback=progress)
    except BaseException:
        path.unlink(missing_ok=True)
        plt.close(fig)
        raise
    plt.close(fig)
    record=dict(metadata,output=str(path.resolve()),frames=len(times),fps=fps,
        interpolation=metadata.get('interpolation','Linear interpolation of saved positions/velocities for display only; no integration.'),
        note='Fixed display scales; measurements concern the saved model, not an observational certification.')
    path.with_suffix('.render.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print('Saved:',path.resolve(),flush=True)
