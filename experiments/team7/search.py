from pathlib import Path
import ctypes as C, numpy as np, mujoco as mj, subprocess,sys,json,math
sys.path.insert(0,str(Path.cwd()))
import time
p=Path(mj.__file__).parent
lib=next(p.glob("libmujoco.so.*"))
source=Path(__file__).with_name('search.c')
native=Path('runs/search_native.so')
if not native.exists() or native.stat().st_mtime<source.stat().st_mtime:
    subprocess.run(['gcc','-O3','-shared','-fPIC','-fopenmp','-I'+str(p/'include'),str(source),str(lib),'-lm','-o',str(native)],check=True)
dll=C.CDLL(str(native.resolve()))
ptr=C.c_void_p
dll.simulate.argtypes=[ptr,ptr,ptr,C.c_int,C.c_int,C.c_int,C.c_double,C.c_double,ptr]
dll.simulate.restype=None
m=mj.MjModel.from_xml_path(str(Path('assets/models/scene_flat_terrain_no_head.xml').resolve()))
assert m.nu==10 and m.nq==17 and m.opt.timestep==.002
robot=json.load(open('configs/robot.json'))
assert all(m.actuator(i).name==n for i,n in enumerate(robot['joint_order']))
home=np.array(robot['default_joint_positions_rad'],np.float32)
bounds=np.array(robot['joint_limits_rad'],np.float32).T
servo=json.load(open('configs/servo_team7.json'))
sign=np.array([-1,-1,-1,1,1])
def init(mu=.6):
    m.geom_friction[m.geom('floor').id,0]=mu
    d=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,0)
    mj.mj_forward(m,d)
    floors=[]
    for leg in ['left','right']:
        g=m.geom(leg+'_foot_bottom_tpu').id
        i=m.geom_dataid[g]
        v=m.mesh_vert[m.mesh_vertadr[i]:m.mesh_vertadr[i]+m.mesh_vertnum[i]]
        floors.append(d.geom_xpos[g,2]+(v@d.geom_xmat[g].reshape(3,3)[2]).min())
    d.qpos[2]+=.0015-min(floors)
    mj.mj_forward(m,d)
    d.ctrl[:]=home
    for _ in range(50):
        mj.mj_step(m,d,nstep=10)
        mj.mj_forward(m,d)
    return d
d=init()
def sim(u):
    u=np.require(u,dtype='d',requirements=['C'])
    b,n,j=u.shape
    assert j==10 and np.isfinite(u).all()
    output=np.zeros((b,n,18))
    dll.simulate(m._address,d._address,u.ctypes.data,b,n,6,servo['max_acceleration_rad_s2'],servo['max_velocity_rad_s'],output.ctypes.data)
    return output
def wave(x,n=120,start=0,period=40):
    # 5 offsets, 5 cos, 5 sin, optional second harmonic
    angles=(np.arange(n)/period+start/40)*2*np.pi
    f=np.stack([np.ones(n),np.cos(angles),np.sin(angles),np.cos(2*angles),np.sin(2*angles)],1)
    f=f[:,:x.shape[-1]//5]
    x=x.reshape(len(x),-1,5)
    left=f@x
    right=(f*np.array([1,-1,-1,1,1])[:f.shape[1]])@x*sign
    cmd=np.concatenate([left,right],axis=2)
    return cmd
def control(x,n,start=0,period=40):
    cmd=wave(x,n,start,period)
    target=home+.25*np.clip(cmd/.25,-1,1).astype(np.float32)
    prev=np.broadcast_to(home,(len(x),10))
    for j in range(n):
        prev=target[:,j,:]=np.clip(np.clip(target[:,j,:],prev-.1048,prev+.1048),*bounds)
    return target
def score(y,start=0,period=40):
    b,n,_=y.shape
    pha=((np.arange(n)+1)/period+start/40)%1
    swing=np.array([np.clip(np.sin(2*np.pi*pha),0,1),np.clip(-np.sin(2*np.pi*pha),0,1)]).T
    strength=np.clip((swing-.23)/.77,0,1)
    ht=y[:,:,:2]; loads=y[:,:,2:4]
    share=loads/np.maximum(.1,loads.sum(2,keepdims=True))
    st=np.minimum(1,loads[:,:,::-1]/.45)
    shift=(st*np.clip((.55-share)/.55,-.6,1)*strength).sum(2)
    lift=(np.clip((ht-.0006)/.005,0,1)*st*strength).sum(2)
    lift2=(np.clip((ht-.0006)/.005,0,1)*st*(1-swing)).sum(2)
    foot=np.linalg.norm(y[:,:,10:14].reshape(b,n,2,2),axis=3).mean(2)
    slip=np.linalg.norm(np.diff(y[:,:,10:14].reshape(b,n,2,2),axis=1,prepend=y[:,0:1,10:14].reshape(b,1,2,2)),axis=3)
    slip=(loads*slip).sum(2)
    penalty=1.2*np.abs(y[:,:,6])+5*np.abs(y[:,:,4])+5*foot+45*slip+.5*np.abs(y[:,:,8])+10*np.maximum(0,.78-y[:,:,7])+8*(y[:,:,7]<.55)
    near=(st*np.exp(-share*10)*strength).sum(2)
    steps=2*shift+10*lift+2*near-.7*lift2-penalty
    return steps.mean(1)+.4*steps.reshape(b,-1,period//2).mean(2).min(1)
def desc(y):
    h=y[:,:2]
    print('range(mm)',np.round(h.max(0)*1000,1),'lift frames',np.sum((h>.001)&(y[:,2:4][:,::-1]>.35),0),'end(cm yaw)', np.round(y[-1,4:7]*[100,100,57.3],2),'load share',np.round((y[:,2]/np.maximum(.01,y[:,2:4].sum(1))).min(),3),'minZ',round(y[:,7].min(),3))
def optimize(tag,period=40,seed=106,iters=55,n=3,dim=15):
    rng=np.random.default_rng(seed)
    center=np.array([0.,0.,.045,-.093,.04,.0,.085,-.042,.08,-.04,0,0,0,0,0]+[0.]*(dim-15))
    scale=np.array([.025,.035,.03,.038,.04,.04,.06,.04,.05,.035,.04,.07,.035,.055,.04]+[.025]*(dim-15))
    if Path('runs/'+tag+'_start.json').exists():
        center[:]=json.load(open('runs/'+tag+'_start.json'))
        scale*=.32
    cov=np.eye(dim)
    t=time.perf_counter()
    best=-1e8
    for g in range(iters):
        samples=rng.multivariate_normal(np.zeros(dim),cov,64)
        pop=center+samples*scale
        pop[0]=center
        u=control(pop,n*period,0,period)
        y=sim(u)
        result=score(y,0,period)-4*(np.maximum(0,abs(wave(pop,period,0,period))-.245)).mean((1,2))
        if g>12:
            y2=sim(control(pop,n*period,20,period))
            v=score(y2,20,period)
            result=.35*(result+v)+.30*np.minimum(result,v)
        idx=np.argsort(result)[::-1][:12]
        if g==13:best=-1e8
        if result[idx[0]]>best:
            best=result[idx[0]]; winner=pop[idx[0]].copy()
            Path('runs/'+tag+'.json').write_text(json.dumps(winner.tolist()))
        w=np.log(13/np.arange(1,13));w/=w.sum()
        z=(pop[idx]-center)/scale
        move=w@z
        center+=scale*move
        cov=.72*cov+.23*(z.T*w)@z+.05*np.outer(move,move)*4+.005*np.eye(dim)
        if g%5==0 or g==iters-1:
            print(tag,'iteration',g,'elapsed',round(time.perf_counter()-t,2),'score',round(best,4))
            desc(y[idx[0]])
    for start in (0,20):
        desc(sim(control(winner[None],period*8,start,period))[0])
if __name__=='__main__':
    optimize(sys.argv[1],*map(int,sys.argv[2:]))
