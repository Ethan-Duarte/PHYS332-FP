"""GIF presentation animations and PNG stills from existing NPZ trajectories."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize,LinearSegmentedColormap
try:
    from ._presentation_common import *
except ImportError:
    from _presentation_common import *


def render_times(data,args):
    end=data['t'][-1] if args.end_time is None else args.end_time
    if not data['t'][0]<=end<=data['t'][-1]:raise ValueError('end-time is outside saved data')
    return np.linspace(data['t'][0],end,args.frames)


def components(args):
    data=load(args.input)
    if len(np.unique(data['g']))!=1:raise ValueError('Component views expect one galaxy')
    times=render_times(data,args);center,basis=disk_frame(data)
    disk=data['c']==0
    if not disk.any():disk=data['c']!=2
    initial=(data['x'][0]-center)@basis.T
    lim=args.limit or float(np.quantile(np.linalg.norm(initial[disk,:2],axis=1),.995)*1.15)
    fig,axs=plt.subplots(2,1,figsize=(9.6,8.2),gridspec_kw={'height_ratios':[3.4,1.2]})
    series=[]
    for ax,title,cols,yfactor in zip(axs,['Face-on','Edge-on'],[(0,1),(0,2)],[1,.24]):
        setup_axes(ax,lim,yfactor);ax.set_title(title,loc='left',fontweight='bold',fontsize=13)
        series.append((component_artists(ax,data,True,args.marker_size),cols))
    # A wide field inset prevents the cropped main stellar views from hiding halo extent.
    inset=axs[0].inset_axes([.72,.72,.26,.26]);halo=data['c']==2
    wide=float(np.quantile(np.linalg.norm(initial[halo,:2],axis=1),.95)*1.15) if halo.any() else lim
    setup_axes(inset,wide,labels=False);inset.set_axis_on();inset.set_xticks([]);inset.set_yticks([]);inset.set_facecolor(BG);inset.set_title('Wide field',fontsize=8)
    wide_series=component_artists(inset,data,True,.6)
    for k,name in [(0,'Disk'),(1,'Bulge'),(2,'Halo')]:axs[0].scatter([],[],c=COLORS[k],s=18,label=name)
    axs[0].legend(loc='upper left',frameon=False,ncol=3,fontsize=9)
    label=fig.text(.5,.025,'',ha='center',color='#bdbdcc',fontsize=10)
    fig.subplots_adjust(top=.96,bottom=.10,hspace=.30)
    def update(k):
        points=(frame(data,times[k])-center)@basis.T
        for artists,cols in series:set_components(artists,points[:,cols])
        set_components(wide_series,points[:,:2])
        label.set_text(f'N = {len(data["m"]):,}  ·  t = {times[k]:.3f}  ·  fixed initial disk frame')
        return []
    finish(fig,update,times,args.out,args.fps,dict(mode='components',source=data['path'],
        source_sha256=digest(data['path']),center=center.tolist(),basis=basis.tolist(),main_limit=lim,
        halo_inset_limit=wide,marker_size=args.marker_size,main_view='Stellar region cropped; halo extent shown in inset.'))


def comparison(args):
    direct=load(args.direct);tree=load(args.tree)
    if len(np.unique(direct['g']))!=1:raise ValueError('Comparison expects a single isolated galaxy')
    for key in ['m','c','g']:
        if not np.array_equal(direct[key],tree[key]):raise ValueError('Particle masses, order or labels differ: '+key)
    if not np.isclose(direct['t'][0],tree['t'][0]):raise ValueError('Different initial times')
    for key in ['x','v']:
        if not np.allclose(direct[key][0],tree[key][0],rtol=1e-10,atol=1e-12):raise ValueError('Initial phase space differs; do not compare unmatched runs')
    for key in ['eps','dt']:
        if key not in direct['meta'] or key not in tree['meta']:raise ValueError('Comparison requires recorded '+key)
        if not np.isclose(direct['meta'][key],tree['meta'][key],rtol=0,atol=1e-14):raise ValueError('Different '+key)
    solver=tree['meta'].get('solver','')
    if solver not in ['fast_barnes_hut','tree','barnes_hut']:raise ValueError('Tree file must identify solver as fast_barnes_hut/tree/barnes_hut; do not relabel another backend')
    if direct['meta'].get('solver','') not in ['parallel_direct','direct','fast_direct']:raise ValueError('Direct file must identify its direct backend')
    end=min(direct['t'][-1],tree['t'][-1]) if args.end_time is None else args.end_time
    if end>min(direct['t'][-1],tree['t'][-1]):raise ValueError('end-time exceeds one history')
    times=np.linspace(direct['t'][0],end,args.frames);center,basis=disk_frame(direct)
    cols=[0,1] if args.view=='face' else [0,2]
    shown=np.ones(len(direct['m']),bool) if args.show_halo else direct['c']!=2
    initial=(direct['x'][0]-center)@basis.T
    lim=args.limit or float(np.quantile(np.linalg.norm(initial[shown,:2],axis=1),.99)*1.20)
    # One velocity scale for every movie frame; never normalize each frame separately.
    samples=np.linspace(times[0],times[-1],min(40,len(times)))
    values=np.concatenate([np.linalg.norm(frame(tree,t,'v')-frame(direct,t,'v'),axis=1)[shown] for t in samples])
    cap=args.delta_max if args.delta_max is not None else float(np.quantile(values,.995))
    if cap<=0:cap=1e-12
    fig,axs=plt.subplots(1,3,figsize=(14.4,5.2));theta=tree['meta'].get('theta','?')
    titles=['Direct summation',r'$|\Delta\mathbf{v}|$ at direct-run positions',f'Barnes–Hut · θ = {theta}']
    for ax,title in zip(axs,titles):setup_axes(ax,lim,.28 if args.view=='edge' else 1);ax.set_title(title,fontsize=12)
    left=component_artists(axs[0],direct,args.show_halo,args.marker_size)
    right=component_artists(axs[2],tree,args.show_halo,args.marker_size)
    error_cmap=LinearSegmentedColormap.from_list('velocity_error',['#465584','#62d5e8','#f465b5','#ffdd91'])
    middle=axs[1].scatter([],[],s=args.marker_size,alpha=.85,c=[],cmap=error_cmap,norm=Normalize(0,cap),linewidths=0)
    colorbar_ax=fig.add_axes([.39,.15,.26,.025])
    cb=fig.colorbar(middle,cax=colorbar_ax,orientation='horizontal',extend='max')
    cb.set_label('Velocity difference (code units)',fontsize=9)
    status=fig.text(.5,.025,'',ha='center',fontsize=10,color='#bdbdcc')
    fig.subplots_adjust(left=.05,right=.98,top=.86,bottom=.29,wspace=.28)
    history=[]
    def update(k):
        time=times[k];xd=frame(direct,time);xt=frame(tree,time)
        vd=frame(direct,time,'v');vt=frame(tree,time,'v');delta=np.linalg.norm(vt-vd,axis=1)
        pd=((xd-center)@basis.T)[:,cols];pt=((xt-center)@basis.T)[:,cols]
        set_components(left,pd);set_components(right,pt)
        middle.set_offsets(pd[shown]);middle.set_array(delta[shown])
        rms=float(np.sqrt(np.average(delta[shown]**2,weights=direct['m'][shown])))
        display='all particles' if args.show_halo else 'disk + bulge'
        status.set_text(f't = {time:.3f}  ·  N = {len(direct["m"]):,}  ·  {display} shown  ·  RMS Δv = {rms:.4g}')
        return []
    for time in times:
        delta=np.linalg.norm(frame(tree,time,'v')-frame(direct,time,'v'),axis=1)
        history.append(dict(time=float(time),rms_delta_v=float(np.sqrt(np.average(delta[shown]**2,weights=direct['m'][shown])))))
    finish(fig,update,times,args.out,args.fps,dict(mode='compare',direct=direct['path'],tree=tree['path'],
        direct_sha256=digest(direct['path']),tree_sha256=digest(tree['path']),view=args.view,
        shown='all' if args.show_halo else 'stars',delta_color_max=cap,history=history,
        delta_definition='Particle-by-particle velocity difference; positions in middle panel are from direct run. No per-run recentering or time stretching.'))


def encounter(args):
    data=load(args.input)
    if len(np.unique(data['g']))!=2:raise ValueError('Encounter renderer expects two galaxy IDs')
    times=render_times(data,args);center=np.average(data['x'][0],axis=0,weights=data['m'])
    stars=data['c']!=2
    gids=np.unique(data['g']);fig,ax=plt.subplots(figsize=(12.8,7.2))
    if args.limit is None:
        final=(frame(data,times[-1])-center)@camera(args.end_azimuth,args.end_elevation,args.roll).T
        # Fit final stellar extent; user may set a wider fixed limit for the opening.
        lim=float(np.quantile(np.max(abs(final[stars]),axis=1),.995)*1.3)
    else:lim=args.limit
    setup_axes(ax,lim,labels=False);ax.set_ylim(-lim*.5625,lim*.5625)
    artists=[]
    for gid,color in zip(gids,['#62d5e8','#f465b5']):
        for component in [0,1,3]:
            mask=(data['g']==gid)&(data['c']==component)
            if not mask.any():continue
            artist=ax.scatter([],[],s=args.marker_size*(1.25 if component==1 else 1),
                color='#ffb968' if component==1 else color,alpha=.76 if component==1 else .68,linewidths=0)
            artists.append((artist,mask))
    title=fig.text(.04,.94,'A Mice-inspired encounter',fontsize=18)
    status=fig.text(.04,.045,'',fontsize=10,color='#bdbdcc')
    fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
    def update(k):
        u=k/max(len(times)-1,1)
        q=np.clip(u/.78,0,1);q=q*q*(3-2*q)
        az=args.start_azimuth+(args.end_azimuth-args.start_azimuth)*q
        elev=args.start_elevation+(args.end_elevation-args.start_elevation)*q
        points=(frame(data,times[k])-center)@camera(az,elev,args.roll*q).T
        for artist,mask in artists:artist.set_offsets(points[mask])
        status.set_text(f't = {times[k]:.3f}  ·  N = {len(data["m"]):,}  ·  collisionless model')
        return []
    finish(fig,update,times,args.out,args.fps,dict(mode='encounter',source=data['path'],source_sha256=digest(data['path']),
        start_camera=[args.start_azimuth,args.start_elevation,0],end_camera=[args.end_azimuth,args.end_elevation,args.roll],
        camera_settles_at_movie_fraction=.78,fixed_limit=lim,
        caveat='Cinematic rendering of supplied dynamics; no geometric fit or observational validation is inferred.'))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    for name in ['components','compare','encounter']:
        q=sub.add_parser(name)
        if name=='compare':
            q.add_argument('--direct',type=Path,required=True);q.add_argument('--tree',type=Path,required=True)
            q.add_argument('--view',choices=['face','edge'],default='face');q.add_argument('--show-halo',action='store_true');q.add_argument('--delta-max',type=float)
        else:q.add_argument('--input',type=Path,required=True)
        q.add_argument('--out',type=Path,required=True);q.add_argument('--frames',type=int,default=120);q.add_argument('--fps',type=int,default=12)
        q.add_argument('--marker-size',type=float,default=3.);q.add_argument('--limit',type=float);q.add_argument('--end-time',type=float)
        if name=='encounter':
            q.add_argument('--start-azimuth',type=float,default=-25);q.add_argument('--start-elevation',type=float,default=35)
            q.add_argument('--end-azimuth',type=float,default=75);q.add_argument('--end-elevation',type=float,default=0);q.add_argument('--roll',type=float,default=0)
    args=p.parse_args()
    if args.frames<2 or args.fps<1 or args.marker_size<=0 or (args.limit is not None and args.limit<=0):p.error('Positive fps/size/limit and at least two frames required')
    style()
    try:
        destination(args.out)
        {'components':components,'compare':comparison,'encounter':encounter}[args.mode](args)
    except (ValueError,OSError,KeyError) as error:p.exit(1,str(error)+'\n')


if __name__=='__main__':main()
