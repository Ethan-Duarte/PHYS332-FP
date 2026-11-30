"""Render the recorded camera at the matched age after live first passage."""
import argparse,json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from metrics import trial

HERE=Path(__file__).resolve().parent
def preview(out):
    with np.load(out/'stellar_trajectory.npz') as z:
        x,v,t,m,c,g,centers=(z[k] for k in ['x','v','t','m','component','galaxy','centers'])
    if t[-1]<2.9:
        print('Short smoke output saved; full encounter overlay awaits a complete run.')
        return
    with np.load(HERE/'control_projection.npz') as z:sky=z['oldmarks'][:2];ridge=z['ridge']
    cfg=json.loads((HERE/'control_diagnostics.json').read_text())
    camera=cfg['preferred_i20'];obs=cfg['measurement']
    sep=np.linalg.norm(centers[:,0]-centers[:,1],axis=1)
    peri=np.flatnonzero(t<=2.4)[np.argmin(sep[t<=2.4])]
    frame=int(np.argmin(abs(t-t[peri]-.71875)))
    a,b=np.deg2rad([camera['camera_az_deg'],camera['camera_el_deg']])
    n=np.array([np.cos(b)*np.cos(a),np.cos(b)*np.sin(a),np.sin(b)])
    delta=centers[frame,1]-centers[frame,0]
    p=delta-n*(delta@n);s=np.linalg.norm(p);p/=s;q=np.cross(n,p)
    dx,dy=(sky[1]-sky[0])/s
    matrix=np.array([dx*p+dy*q,dy*p-dx*q])
    xy=(x[frame].astype(float)-centers[frame,0])@matrix.T+sky[0]
    angle=next(r for r in json.loads((HERE/'observed_apertures.json').read_text()) if r['aperture_arcsec']==15)['image_screen_deg']
    raw=(x.astype(float),v.astype(float),centers,(g==0).astype(int),c==0,m,t)
    stats=trial(raw,(sky,ridge,obs['pixels_between_core_anchors']/obs['core_arcsec'],angle),
                frame,camera['camera_az_deg'],camera['camera_el_deg'])
    stats.update(peri_t=float(t[peri]),lag=float(t[frame]-t[peri]),projected_sep_kpc=s*39.5)
    (out/'matched.json').write_text(json.dumps(stats,indent=2,default=lambda o:o.item()))
    indices=np.arange(max(0,frame-4),min(len(t),frame+5))
    np.savez_compressed(out/'matched_stellar_frames.npz',t=t[indices],x=x[indices],v=v[indices],
                        m=m,component=c,galaxy=g,centers=centers[indices],source_frames=indices)
    bg=np.asarray(Image.open(HERE/'hst.jpg').convert('RGB'))/255
    fig,axes=plt.subplots(2,1,figsize=(10,10),facecolor='#10151b')
    for i,ax in enumerate(axes):
        ax.imshow(bg**.76)
        if i:
            for h,col in [(1,'#3de2ec'),(0,'#ff54aa')]:
                pts=xy[(g==h)&(c==0)]
                ax.scatter(*pts.T,s=.5,alpha=.5,color=col,linewidths=0)
        ax.set(xlim=(0,899),ylim=(654,205));ax.axis('off')
        ax.set_title('Hubble observation' if i==0 else f'65,536 particles  |  t={t[frame]:.5f}',color='white',loc='left')
    fig.text(.5,.035,'Fixed viewing direction; shared nuclear registration. HST: NASA / ESA / ACS Science Team.',color='#becbd2',ha='center',fontsize=9)
    fig.savefig(out/'overlay.jpg',dpi=150,facecolor=fig.get_facecolor(),bbox_inches='tight');plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);preview(p.parse_args().out)
