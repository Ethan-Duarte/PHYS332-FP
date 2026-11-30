"""Matched preflight metrics. Positions are in the physical mirrored frame."""
import numpy as np

def unit(v):
    return v/np.linalg.norm(v)

def trial(raw, obs, frame, az, el):
    pos,vel,centers,role,disk,mass,t=raw
    xy0,ridge,scale,hst_angle=obs
    angle,tilt=np.deg2rad((az,el))
    normal=np.array([np.cos(tilt)*np.cos(angle),np.cos(tilt)*np.sin(angle),np.sin(tilt)])
    delta=centers[frame,1]-centers[frame,0]
    along=unit(delta-normal*(delta@normal))
    across=np.cross(normal,along)
    dx,dy=(xy0[1]-xy0[0])/np.linalg.norm(delta-normal*(delta@normal))
    mat=np.array([dx*along+dy*across,dy*along-dx*across])
    xy=(pos[frame]-centers[frame,0])@mat.T+xy0[0]
    sep=np.linalg.norm(xy-xy0[role],axis=1)/scale
    inner=(role==1)&disk&(sep<15)
    ev=np.linalg.eigh(np.cov(xy[inner].T))[1][:,-1]
    screen=np.degrees(np.arctan2(-ev[1],ev[0]))
    residual=(screen-hst_angle+90)%180-90
    cuts=[]
    for parity,k in [(0,0),(0,1),(1,0),(1,1)]:
        offsets=[]
        segments=(ridge[:10] if k==0 else ridge[10:])[parity::2]
        for col,y0 in segments:
            mask=(role==k)&disk&(abs(xy[:,0]-col)<12.5)
            if mask.sum()>=5:
                offsets.append(abs(np.median(xy[mask,1])-y0))
        cuts.extend([len(offsets),np.median(offsets) if offsets else float('nan')])
    los=-(vel[frame]@normal)*165
    core=[np.average(los[(role==k)&(sep<2.5)],weights=mass[(role==k)&(sep<2.5)]) for k in [0,1]]
    near=xy0[1,1]+(xy[:,0]-xy0[1,0])*(ridge[11,1]-xy0[1,1])/(ridge[11,0]-xy0[1,0])
    tail=(role==1)&disk&(sep>=30)&(sep<=35)&(xy[:,0]>xy0[1,0])&(abs(xy[:,1]-near)<.12*np.linalg.norm(xy0[1]-xy0[0]))
    return dict(frame=frame,t=t[frame],az=az,el=el,inner_offset=residual,B_supported=cuts[0],B_offset=cuts[1],A_supported=cuts[2],A_offset=cuts[3],B_train_supported=cuts[4],B_train_offset=cuts[5],A_train_supported=cuts[6],A_train_offset=cuts[7],v_nuc=core[1]-core[0],v_tail=los[tail].mean()-core[1] if tail.any() else float('nan'),n_tail=tail.sum())

