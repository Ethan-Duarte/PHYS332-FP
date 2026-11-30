"""Initial-geometry GIF, viewing PNGs and registered cinematic Mice GIF."""
import argparse,json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
try:
    from ._presentation_common import *
except ImportError:
    from _presentation_common import *


def unit(x):
    length=np.linalg.norm(x)
    if length<1e-14:raise ValueError('Undefined orientation')
    return x/length


def centers(data):
    ids=np.unique(data['g'])
    if len(ids)!=2:raise ValueError('Expected two galaxies')
    result=[]
    for j in ids:
        mask=(data['g']==j)&(data['c']==1)
        if not mask.any():raise ValueError('Need bulge particles to track the cores')
        result.append(np.median(data['x'][:,mask],axis=1))
    return np.stack(result,axis=1)


def first_pass(data):
    core=centers(data);sep=np.linalg.norm(core[:,1]-core[:,0],axis=1)
    # First sustained local minimum, not the smallest separation anywhere in
    # the run (which could be a later passage).
    for i in range(2,len(sep)-3):
        if sep[i]<=sep[i-1] and sep[i]<sep[i+1] and np.median(sep[i+1:i+4])>sep[i]:
            return i,core,sep
    raise ValueError('No first-passage minimum with a saved post-passage interval found')


def geometry(args):
    data=load(args.input);meta=data['meta'];x=data['x'][0];v=data['v'][0];m=data['m'];c=data['c'];g=data['g'];ids=np.unique(g)
    if len(ids)!=2:raise ValueError('Need the prepared pair, not one isolated galaxy')
    position=[np.average(x[g==j],axis=0,weights=m[g==j]) for j in ids]
    velocity=[np.average(v[g==j],axis=0,weights=m[g==j]) for j in ids]
    normals=[]
    for j in ids:
        mask=(g==j)&(c==0);w=m[mask];xx=x[mask]-np.average(x[mask],axis=0,weights=w);vv=v[mask]-np.average(v[mask],axis=0,weights=w)
        normals.append(unit(np.sum(w[:,None]*np.cross(xx,vv),axis=0)))
    orbit=unit(np.cross(position[1]-position[0],velocity[1]-velocity[0]))
    angles=[float(np.degrees(np.arccos(np.clip(n@orbit,-1,1)))) for n in normals]
    rp=float(meta['nominal_pericenter']);sep=float(meta['nominal_separation']);phi=float(meta['reference_pericenter_angle_deg'])
    f0=-np.arccos(2*rp/sep-1);f=np.linspace(f0,-f0,300);r=2*rp/(1+np.cos(f))
    rel=np.column_stack([r*np.cos(f+np.deg2rad(phi)),r*np.sin(f+np.deg2rad(phi)),np.zeros(len(f))])
    fig=plt.figure(figsize=(12.8,7.2));ax=fig.add_axes([0,.04,.75,.88],projection='3d');ax.set_proj_type('ortho')
    colors=['#62d5e8','#f465b5'];radius=args.disk_radius
    for j,color,origin,normal in zip(ids,colors,position,normals):
        e=np.array([1.,0.,0.])
        if abs(e@normal)>.9:e=np.array([0.,1.,0.])
        e=unit(e-normal*(e@normal));b=np.cross(normal,e)
        a=np.linspace(0,2*np.pi,100)
        circle=origin+radius*(np.cos(a)[:,None]*e+np.sin(a)[:,None]*b)
        ax.add_collection3d(Poly3DCollection([circle],facecolors=color,edgecolors=color,alpha=.18,linewidths=.8))
        for factor in [.33,.66,1]:
            ring=origin+factor*radius*(np.cos(a)[:,None]*e+np.sin(a)[:,None]*b)
            ax.plot(*ring.T,color=color,lw=.75,alpha=.8)
        ax.scatter(*origin,color='#ffb968',s=34,depthshade=False)
        ax.quiver(*origin,*(normal*.35),color=color,linewidth=1.7,arrow_length_ratio=.15)
        ax.text(*(origin+normal*.4),f'Spin {int(j)+1}',color=color,fontsize=10)
        sign=-.5 if j==ids[0] else .5
        ax.plot(*(sign*rel).T,color=color,lw=1.2,ls='--',alpha=.7)
        direction=unit(velocity[int(j)])*.20
        ax.quiver(*origin,*direction,color='white',linewidth=1.1,arrow_length_ratio=.25)
    ax.quiver(0,0,-.45,0,0,.9,color='#8d8d9f',linewidth=.8,arrow_length_ratio=.05)
    ax.text(0,0,.56,'Orbital L',color='#aaaabb',fontsize=9)
    ax.set(xlim=(-.8,.8),ylim=(-.8,.8),zlim=(-.5,.5));ax.set_box_aspect([1.6,1.6,1],zoom=1.35);ax.set_axis_off()
    fig.text(.05,.94,'Setting up the encounter',fontsize=20,fontweight='bold')
    text=(f'Equal-mass pair\n\n{len(m):,} particles\n\nInitial separation  {sep:g}\nNominal pericenter  {rp:g}\nReference eccentricity  1\n\nMeasured spin inclinations\n{angles[0]:.1f}°  /  {angles[1]:.1f}°')
    fig.text(.75,.70,text,fontsize=12,va='top',linespacing=1.6)
    fig.text(.05,.035,'Disk glyphs show orientation, not density. Lengths are code units. Dashed paths are point-mass references.',fontsize=9,color='#bdbdcc')
    times=np.arange(args.frames)/args.fps
    def update(k):
        ax.view_init(elev=23+5*np.sin(2*np.pi*k/max(args.frames-1,1)),azim=35+360*k/max(args.frames-1,1));return []
    finish(fig,update,times,args.out,args.fps,dict(mode='initial_geometry',source=data['path'],source_sha256=digest(data['path']),
        interpolation='No dynamics interpolation: fixed initial-state orientation glyphs with a moving camera.',glyph_radius=radius,measured_inclinations_deg=angles,paths='Point-mass reference only, not live integrated core trajectories.'))


def views(args):
    data=load(args.input);ip,core,sep=first_pass(data)
    requested=[data['t'][ip]+a for a in args.after]
    if max(requested)>data['t'][-1]:raise ValueError('Requested epochs exceed the saved encounter')
    angles=[(a,e) for e in args.elevations for a in args.azimuths]
    fig,axs=plt.subplots(len(requested),len(angles),figsize=(2.1*len(angles),2.3*len(requested)),squeeze=False)
    mask=data['c']==0;ids=np.unique(data['g']);origin=np.average(data['x'][0],axis=0,weights=data['m'])
    records=[];reference=None;target=None
    if args.registered:
        reference=np.asarray(Image.open(args.reference).convert('RGB'));alignment=json.loads(args.alignment.read_text())
        target=np.array(alignment['cores_pixels_top_left_origin'],float);target[:,1]*=-1
        if args.swap_cores:target=target[::-1]
    for row,time in enumerate(requested):
        points=frame(data,time)-origin
        for col,(az,el) in enumerate(angles):
            b=camera(az,el,args.roll);projected=points@b.T;ax=axs[row,col]
            if args.registered:
                current_core=np.array([[np.interp(time,data['t'],core[:,j,k]) for k in range(3)] for j in range(2)])
                matrix,translation=similarity((current_core-origin)@b.T,target)
                projected=projected@matrix.T+translation
                ax.imshow(reference,extent=(0,reference.shape[1],-reference.shape[0],0),origin='upper',alpha=.55)
            for j,color in zip(ids,['#62d5e8','#f465b5']):
                take=mask&(data['g']==j);ax.scatter(projected[take,0],projected[take,1],s=.5,color=color,alpha=.6,linewidths=0,rasterized=True)
            if args.registered:
                ax.set(xlim=(300,2047),ylim=(-1100,-150),aspect='equal');ax.axis('off')
            else:setup_axes(ax,args.limit,labels=False)
            ax.set_title(f'az {az:g}° · el {el:g}°',fontsize=8)
            if col==0:ax.text(-.14,.5,f't={time:.3f}\n+{args.after[row]:.3f} after passage',transform=ax.transAxes,ha='right',va='center',rotation=90,fontsize=9)
            records.append(dict(row=row+1,column=col+1,time=float(time),azimuth=az,elevation=el,roll=args.roll))
    fig.suptitle('Production encounter: global viewing search',fontsize=16)
    fig.tight_layout(rect=[.035,.03,1,.94]);args.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out,dpi=140);plt.close(fig)
    args.out.with_suffix('.json').write_text(json.dumps(dict(first_pass_time=float(data['t'][ip]),first_pass_separation=float(sep[ip]),cells=records),indent=2))
    print('Saved:',args.out)


def similarity(a,b):
    u=a[1]-a[0];v=b[1]-b[0]
    if np.linalg.norm(u)<1e-10:raise ValueError('Projected cores are degenerate')
    angle=np.arctan2(v[1],v[0])-np.arctan2(u[1],u[0]);c,s=np.cos(angle),np.sin(angle)
    matrix=np.linalg.norm(v)/np.linalg.norm(u)*np.array([[c,-s],[s,c]])
    translation=b[0]-matrix@a[0]
    return matrix,translation


def smooth_histogram(points,weights,width,height,sigma=1.0):
    """Projected mass bins with fixed, explicitly visual Gaussian smoothing."""
    nx,ny=512,384
    image=np.histogram2d(points[:,1],points[:,0],bins=[ny,nx],range=[[-height,0],[0,width]],weights=weights)[0]
    radius=3;offsets=np.arange(-radius,radius+1);kernel=np.exp(-.5*(offsets/sigma)**2);kernel/=kernel.sum()
    for axis in [0,1]:
        pads=[(0,0),(0,0)];pads[axis]=(radius,radius);padded=np.pad(image,pads)
        parts=[]
        for i,k in enumerate(kernel):
            sl=[slice(None),slice(None)];sl[axis]=slice(i,i+image.shape[axis]);parts.append(k*padded[tuple(sl)])
        image=sum(parts)
    return image


def density_rgba(points,data,width,height,scale):
    layers=[];colors=[]
    for gid,color in zip(np.unique(data['g']),['#62d5e8','#f465b5']):
        mask=(data['g']==gid)&(data['c']==0)
        layers.append(smooth_histogram(points[mask],data['m'][mask],width,height));colors.append(color)
    mask=data['c']==1
    layers.append(smooth_histogram(points[mask],data['m'][mask],width,height));colors.append('#ffb968')
    lights=[np.arcsinh(layer/scale)/np.arcsinh(30.) for layer in layers]
    total=sum(lights);rgb=np.zeros((*total.shape,3))
    for light,color in zip(lights,colors):
        color=np.array([int(color[i:i+2],16)/255 for i in [1,3,5]])
        rgb+=light[...,None]*color
    rgb/=np.maximum(total[...,None],1e-20)
    return np.dstack([np.clip(rgb,0,1),np.clip(total*.95,0,.97)])


def cinematic(args):
    data=load(args.input);ip,core,sep=first_pass(data)
    endpoint=float(args.time if args.time is not None else data['t'][ip]+args.after)
    if not data['t'][0]<endpoint<=data['t'][-1]:raise ValueError('Selected endpoint is outside the saved run')
    origin=np.average(data['x'][0],axis=0,weights=data['m']);end_camera=camera(args.azimuth,args.elevation,args.roll)
    end_core=np.stack([np.interp(endpoint,data['t'],core[:,j,k]) for j in range(2) for k in range(3)]).reshape(2,3)
    alignment=json.loads(args.alignment.read_text());reference=np.asarray(Image.open(args.reference).convert('RGB'))
    height,width=reference.shape[:2]
    if [width,height]!=alignment['image_size']:raise ValueError('Alignment coordinates do not match reference-image dimensions')
    target=np.array(alignment['cores_pixels_top_left_origin'],float)
    if args.swap_cores:target=target[::-1]
    target[:,1]*=-1
    matrix,translation=similarity((end_core-origin)@end_camera.T,target)
    fig,ax=plt.subplots(figsize=(10.24,7.68));fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
    ax.set(xlim=(0,width),ylim=(-height,0),aspect='equal');ax.axis('off')
    picture=ax.imshow(reference,extent=(0,width,-height,0),origin='upper',alpha=0,zorder=0)
    artists=[]
    density_artist=None;density_scale=None
    if args.style=='density':
        end_points=((frame(data,endpoint)-origin)@end_camera.T)@matrix.T+translation
        stars=data['c']!=2
        hist=smooth_histogram(end_points[stars],data['m'][stars],width,height)
        density_scale=max(float(hist.max())/30,1e-20)
        density_artist=ax.imshow(density_rgba(end_points,data,width,height,density_scale),extent=(0,width,-height,0),origin='lower',zorder=2)
    for j,color in zip(np.unique(data['g']),['#62d5e8','#f465b5']):
        for component in [0,1]:
            take=(data['g']==j)&(data['c']==component)
            artist=ax.scatter([],[],s=args.marker_size*(1.2 if component==1 else 1),color='#ffb968' if component==1 else color,alpha=.73,linewidths=0,zorder=2)
            artist.set_visible(args.style=='points');artists.append((artist,take))
    title=fig.text(.04,.95,'A collisionless Mice-inspired encounter',fontsize=17)
    status=fig.text(.04,.04,'',fontsize=9,color='#d0d0db')
    if args.reference_opacity>0:
        fig.text(.04,.018,'Hubble reference: NASA / ESA / ACS team · illustrative core alignment',fontsize=8,color='#bdbdcc')
    else:
        fig.text(.04,.018,'Particle labels / projected stellar mass; no gas or stellar-light synthesis',fontsize=8,color='#bdbdcc')
    times=[]
    for k in range(args.frames):
        u=k/max(args.frames-1,1);progress=min(u/.65,1)
        times.append(float(data['t'][0]+(endpoint-data['t'][0])*progress))
    times=np.array(times)
    def update(k):
        u=k/max(args.frames-1,1);q=np.clip(u/.65,0,1);q=q*q*(3-2*q)
        az=args.azimuth-100*(1-q);el=args.elevation+35*(1-q);roll=args.roll*q
        projected=(frame(data,times[k])-origin)@camera(az,el,roll).T
        pixels=projected@matrix.T+translation
        zoom=.72+.28*q;mid=np.array([width/2,-height/2]);pixels=(pixels-mid)*zoom+mid
        for artist,take in artists:artist.set_offsets(pixels[take])
        if density_artist is not None:density_artist.set_data(density_rgba(pixels,data,width,height,density_scale))
        blend=np.clip((u-.70)/.10,0,1);picture.set_alpha(args.reference_opacity*blend)
        status.set_text(f't − t_pass = {times[k]-data["t"][ip]:+.3f} code units  ·  {len(data["m"]):,} particles  ·  '+('model + observed reference' if blend>.1 and args.reference_opacity>0 else 'collisionless model'))
        return []
    finish(fig,update,times,args.out,args.fps,dict(mode='registered_cinematic',source=data['path'],source_sha256=digest(data['path']),
        first_saved_pass_time=float(data['t'][ip]),selected_endpoint=endpoint,camera=[args.azimuth,args.elevation,args.roll],
        reference=str(args.reference.resolve()),reference_sha256=digest(args.reference),alignment=alignment,swap_cores=args.swap_cores,
        display_style=args.style,reference_opacity=args.reference_opacity,density_display_smoothing='Fixed 512x384 projected stellar mass bins, Gaussian sigma=1 bin, fixed asinh tone scale; not a synthetic light/PSF model.' if args.style=='density' else None,
        pixel_matrix=matrix.tolist(),pixel_translation=translation.tolist(),camera_and_time_freeze_fraction=.65,reference_fade_fraction=[.70,.80],
        caveat='Two-core global similarity registration is illustrative. It does not fit tail morphology or kinematics and does not validate an orbit.'))


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    for mode in ['geometry','views','cinematic']:
        p=sub.add_parser(mode);p.add_argument('--input',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
        if mode!='views':p.add_argument('--frames',type=int,default=150);p.add_argument('--fps',type=int,default=15)
        if mode=='geometry':p.add_argument('--disk-radius',type=float,default=.3125)
        elif mode=='views':
            p.add_argument('--azimuths',nargs='+',type=float,default=[45,60,75,90,105]);p.add_argument('--elevations',nargs='+',type=float,default=[-15,0,15])
            p.add_argument('--after',nargs='+',type=float,default=[.125,.25,.375]);p.add_argument('--roll',type=float,default=0);p.add_argument('--limit',type=float,default=1.1)
            p.add_argument('--registered',action='store_true');p.add_argument('--swap-cores',action='store_true')
            p.add_argument('--reference',type=Path,default=Path(__file__).with_name('mice_reference.png'));p.add_argument('--alignment',type=Path,default=Path(__file__).with_name('reference_alignment.json'))
        else:
            p.add_argument('--reference',type=Path,default=Path(__file__).with_name('mice_reference.png'));p.add_argument('--alignment',type=Path,default=Path(__file__).with_name('reference_alignment.json'))
            p.add_argument('--azimuth',type=float,default=75);p.add_argument('--elevation',type=float,default=0);p.add_argument('--roll',type=float,default=0)
            p.add_argument('--after',type=float,default=.25);p.add_argument('--time',type=float);p.add_argument('--swap-cores',action='store_true');p.add_argument('--marker-size',type=float,default=1.6)
            p.add_argument('--style',choices=['points','density'],default='density')
            p.add_argument('--reference-opacity',type=float,default=.82)
    args=parser.parse_args();style()
    if args.mode=='views' and args.out.suffix.lower()!='.png':parser.error('Viewing sheet must be PNG')
    if args.mode!='views' and (args.frames<2 or args.fps<1):parser.error('Require positive fps and at least two frames')
    if args.mode=='cinematic' and not 0<=args.reference_opacity<=1:parser.error('Reference opacity must be 0..1')
    try:{'geometry':geometry,'views':views,'cinematic':cinematic}[args.mode](args)
    except (OSError,ValueError,KeyError) as e:parser.exit(1,str(e)+'\n')


if __name__=='__main__':main()
