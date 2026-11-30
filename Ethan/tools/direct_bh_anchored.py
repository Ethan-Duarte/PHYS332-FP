"""Face-on Direct / anchored Direct-minus-BH / Barnes-Hut GIF.
Requires: numpy matplotlib Pillow. Reads existing trajectories only.
Middle positions = x_initial + x_direct(t) - x_tree(t).
"""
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


def anchored_positions(initial, direct_positions, tree_positions):
    # Subtract first: identical histories return the initial positions exactly.
    return initial + (direct_positions - tree_positions)


def matched(direct, tree):
    if len(np.unique(direct['g'])) != 1 or len(np.unique(tree['g'])) != 1:
        raise ValueError('Use isolated single-galaxy histories, not a collision.')
    for key in ('m', 'c', 'g'):
        if not np.array_equal(direct[key], tree[key]):
            raise ValueError('Particle masses/order/component labels differ: ' + key)
    if not np.array_equal(direct['t'], tree['t']):
        raise ValueError('Saved time grids differ. Use matched histories for this comparison.')
    for key in ('x', 'v'):
        if not np.allclose(direct[key][0], tree[key][0], rtol=1e-10, atol=1e-12):
            raise ValueError('Initial positions or velocities differ: ' + key)
    for key in ('eps', 'dt'):
        a, b = direct['meta'].get(key), tree['meta'].get(key)
        if a is None or b is None or not np.isclose(a, b, rtol=0, atol=1e-14):
            raise ValueError('Missing or different numerical setting: ' + key)
    if direct['meta'].get('solver') not in ('parallel_direct', 'direct', 'fast_direct'):
        raise ValueError('Direct file does not identify a direct-summation backend.')
    if tree['meta'].get('solver') not in ('fast_barnes_hut', 'barnes_hut', 'tree'):
        raise ValueError('Tree file does not identify a native Barnes-Hut backend.')
    # If IDs were saved, check those as well. Old files use stable array order.
    with np.load(direct['path']) as a, np.load(tree['path']) as b:
        for key in ('id', 'ids', 'particle_id', 'particle_ids'):
            if (key in a) != (key in b):
                raise ValueError('Only one history contains particle IDs: ' + key)
            if key in a and not np.array_equal(a[key], b[key]):
                raise ValueError('Particle IDs differ: ' + key)
    x0 = direct['x'][0].astype(float)
    for k in (0, len(direct['t']) // 2, len(direct['t']) - 1):
        x = direct['x'][k].astype(float)
        if not np.array_equal(anchored_positions(x0, x, x), x0):
            raise ValueError('Direct-minus-itself failed to return the initial positions.')
    test = np.zeros_like(x0); test[0, 0] = 0.125
    if not np.allclose(anchored_positions(x0, x0 + test, x0), x0 + test, rtol=0, atol=1e-14):
        raise ValueError('Known-offset arithmetic check failed.')
    print('Matched initial phase space, labels, time grid, epsilon and dt.', flush=True)
    print('Self-subtraction and known-offset checks passed.', flush=True)
    print('Particle correspondence uses saved IDs when present; otherwise stable array order.', flush=True)


def find_pair(args):
    if args.direct is not None or args.tree is not None:
        if args.direct is None or args.tree is None:
            raise ValueError('Supply both --direct and --tree.')
        return args.direct, args.tree
    here = Path(__file__).resolve().parent
    candidates = [args.data_dir] if args.data_dir else [
        Path('results/presentation/movie_data'),
        Path('Mice_Production_Animations/movie_data'),
        Path('Presentation_Animation_Tools/movie_data'),
        here / 'movie_data', here.parent / 'movie_data',
    ]
    for directory in candidates:
        a, b = directory / 'direct_trajectory.npz', directory / 'tree_trajectory.npz'
        if a.is_file() and b.is_file():
            return a, b
    raise ValueError('Cannot locate paired histories. Pass --data-dir PATH_TO_movie_data, '
                     'or --direct FILE --tree FILE. These histories were included in the animation ZIP.')


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path)
    p.add_argument('--direct', type=Path); p.add_argument('--tree', type=Path)
    p.add_argument('--out', type=Path, default=Path('results/presentation/direct_bh_anchored_face.gif'))
    p.add_argument('--frames', type=int, default=120); p.add_argument('--fps', type=int, default=12)
    p.add_argument('--limit', type=float, default=0.6)
    p.add_argument('--marker-size', type=float, default=3.)
    p.add_argument('--end-time', type=float); p.add_argument('--show-halo', action='store_true')
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    if args.frames < 2 or args.fps < 1 or args.limit <= 0 or args.marker_size <= 0:
        p.error('Use at least 2 frames and positive fps, limit and marker size.')
    try:
        ap, bp = find_pair(args)
        print('Direct:', ap.resolve(), '\nBarnes-Hut:', bp.resolve(), flush=True)
        direct, tree = load(ap), load(bp)
        matched(direct, tree)
        center, basis = disk_frame(direct)
        x0 = direct['x'][0].astype(float)
        end = direct['t'][-1] if args.end_time is None else args.end_time
        if not direct['t'][0] < end <= direct['t'][-1]:
            raise ValueError('End time must be after the initial time and within both histories.')
        times = np.linspace(direct['t'][0], end, args.frames)
        shown = np.ones(len(direct['m']), dtype=bool) if args.show_halo else direct['c'] != 2
        if not shown.any(): raise ValueError('No particles selected for display.')
        if args.check_only:
            print('Checks complete; no animation rendered.'); return
        destination(args.out); style()
        fig, axs = plt.subplots(1, 3, figsize=(14.4, 5.2))
        theta = tree['meta'].get('theta', '?')
        titles = ['Direct summation', 'Initial galaxy + (Direct − Barnes–Hut)', f'Barnes–Hut · θ = {theta}']
        artists = []
        for ax, title in zip(axs, titles):
            setup_axes(ax, args.limit)
            ax.set_title(title, fontsize=12)
            artists.append(component_artists(ax, direct, args.show_halo, args.marker_size))
        for c, label in ((0, 'Disk'), (1, 'Bulge'), (2, 'Halo')):
            if (direct['c'] == c).any() and (c != 2 or args.show_halo):
                axs[0].scatter([], [], c=COLORS[c], s=18, label=label)
        axs[0].legend(loc='upper left', frameon=False, fontsize=9)
        fig.text(.5, .15, r'Middle: $\mathbf{x}_0+[\mathbf{x}_{\rm direct}(t)-\mathbf{x}_{\rm BH}(t)]$'
                 '  ·  actual difference, 1×', ha='center', color='#bdbdcc', fontsize=11)
        status = fig.text(.5, .055, '', ha='center', color='#bdbdcc', fontsize=10)
        fig.subplots_adjust(left=.05, right=.98, top=.86, bottom=.29, wspace=.28)
        def update(k):
            t = times[k]
            xd = frame(direct, t).astype(float); xb = frame(tree, t).astype(float)
            residual = anchored_positions(x0, xd, xb)
            for series, points in zip(artists, (xd, residual, xb)):
                set_components(series, ((points - center) @ basis.T)[:, :2])
            status.set_text(f't = {t:.3f}  ·  N = {len(direct["m"]):,}  ·  '
                            'fixed initial face-on frame  ·  colors identify components')
            return []
        history = []
        for t in times:
            delta = frame(direct, t).astype(float) - frame(tree, t).astype(float)
            history.append(dict(time=float(t), mass_weighted_rms_position_difference=float(
                np.sqrt(np.average(np.sum(delta[shown]**2, axis=1), weights=direct['m'][shown])))))
        finish(fig, update, times, args.out, args.fps, dict(
            mode='anchored_trajectory_difference', direct=direct['path'], tree=tree['path'],
            direct_sha256=digest(ap), tree_sha256=digest(bp),
            formula='x_middle(t) = x_direct(0) + [x_direct(t) - x_tree(t)]',
            difference_magnification=1, view='fixed_initial_face_on',
            center=center.tolist(), basis=basis.tolist(), fixed_limit=args.limit,
            colors='Component identity only: disk cyan, bulge orange, halo pink.',
            shown='all' if args.show_halo else 'disk and bulge', history=history,
            checks='Matched initial phase space, labels, saved time grid, eps/dt; self-subtraction and known-offset arithmetic.',
            particle_correspondence='Saved IDs checked when available; otherwise assumed stable array order from matched runner.',
            caveat='The middle panel is a residual display, not a third simulated galaxy. No independent recentering, rotation or rescaling.'))
    except (ValueError, OSError, KeyError) as error:
        p.exit(1, str(error) + '\n')


if __name__ == '__main__':
    main()
