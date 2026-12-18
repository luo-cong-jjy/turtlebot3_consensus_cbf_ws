"""Opt-in curved soft references. No change to MPC dynamics/constraints."""
import numpy as np
import casadi as ca

CACHE={}


def extend_targets(goals,times,dt):
    nodes=np.arange(len(goals))*dt
    result=np.column_stack([np.interp(times,nodes,goals[:,j]) for j in (0,1)])
    velocity=np.diff(goals[:,:2],axis=0)/dt
    angles=np.unwrap(np.arctan2(velocity[:,1],velocity[:,0]))
    # A local constant-turn hypothesis outside the original horizon; never world truth.
    rate=float(np.clip(np.median(np.diff(angles))/dt,-.6,.6))
    age=np.maximum(np.asarray(times)-nodes[-1],0.)
    speed=np.linalg.norm(velocity[-1]);angle=angles[-1]+.5*rate*dt
    if abs(rate)<1e-7:
        result+=age[:,None]*velocity[-1]
    else:
        displacement=np.c_[np.sin(angle+rate*age)-np.sin(angle),-np.cos(angle+rate*age)+np.cos(angle)]*speed/rate
        result+=displacement
    return result


def geometry(targets,dt):
    v=np.diff(targets,axis=0)/dt;v=np.vstack((v,v[-1]))
    speed=np.linalg.norm(v,axis=1)
    if np.any(speed<.005):raise ValueError('Curved reference tangent is degenerate')
    f=v/speed[:,None];n=np.c_[-f[:,1],f[:,0]]
    yaw=np.unwrap(np.arctan2(f[:,1],f[:,0]));rate=np.r_[np.diff(yaw)/dt,0.]
    return f,n,rate


def build(count,steps,dt,signed=False):
    key=(count,steps,float(dt))+((True,) if signed else ())
    if key in CACHE:return CACHE[key]
    initial=ca.MX.sym('initial',3);previous=ca.MX.sym('previous',2)
    targets=ca.MX.sym('targets',steps+1,2);center=ca.MX.sym('center',steps+1,2)
    support=ca.MX.sym('support',steps+1);forward=ca.MX.sym('forward',steps+1,2)
    normal=ca.MX.sym('normal',steps+1,2);turn=ca.MX.sym('turn',steps+1)
    descriptors=ca.MX.sym('descriptors',count,6);limits=ca.MX.sym('limits',8)
    start,length,y0,dy0,target,returning=[descriptors[:,i] for i in range(6)]
    lower,upper,omega,enabled,dv,dw,unused,now=[limits[i] for i in range(8)]
    clip=lambda x,lo,hi:ca.fmin(ca.fmax(x,lo),hi)
    def curve(age,duration,begin,rate,end):
        q=clip(age/duration,0.,1.)
        return begin+ca.times(end-begin,10*q**3-15*q**4+6*q**5)+ca.times(duration*rate,q-6*q**3+8*q**4-3*q**5)
    p=ca.repmat(initial.T,count,1);last=ca.repmat(previous.T,count,1)
    captured=ca.MX.zeros(count,1);return_at=ca.MX.zeros(count,1);xs=[p];us=[]
    reverse=ca.repmat(previous[0]<-1e-6,count,1)
    for j in range(steps):
        f=forward[j,:];n=normal[j,:];nn=normal[j+1,:]
        passed=ca.mtimes(p[:,:2]-ca.repmat(center[j,:],count,1),f.T)>support[j]+.12
        capture=ca.logic_and(ca.logic_and(passed,returning<.5),ca.logic_and(now+j*dt-start>=length,ca.logic_not(captured)))
        return_at=ca.if_else(capture,j*dt,return_at);captured=ca.logic_or(captured,capture)
        y=curve(now+j*dt-start,length,y0,dy0,target);yn=curve(now+(j+1)*dt-start,length,y0,dy0,target)
        y=ca.if_else(captured,curve(j*dt-return_at,6.,target,0.,0.),y)
        yn=ca.if_else(captured,curve((j+1)*dt-return_at,6.,target,0.,0.),yn)
        current=ca.repmat(targets[j,:],count,1)+ca.mtimes(y,n)
        following=ca.repmat(targets[j+1,:],count,1)+ca.mtimes(yn,nn)
        error=following-p[:,:2]
        velocity=(following-current)/dt+ca.mtimes(.6*ca.mtimes(error,f.T),f)+ca.mtimes(1.2*ca.mtimes(error,n.T),n)
        angle=ca.atan2(velocity[:,1],velocity[:,0])
        if signed:
            facing=ca.cos(angle-p[:,2])
            reverse=ca.logic_and(lower<0,ca.logic_or(facing<-.25,ca.logic_and(reverse,facing<.25)))
            angle=angle-ca.if_else(reverse,np.pi,0.)
        heading_error=ca.atan2(ca.sin(angle-p[:,2]),ca.cos(angle-p[:,2]))
        vmax=ca.fmin(.22,ca.if_else(reverse,-lower,upper)) if signed else ca.fmin(.22,upper)
        v=ca.times(ca.fmin(vmax,ca.sqrt(ca.sum2(velocity**2))),ca.fmax(ca.cos(heading_error),0.))
        if signed:v=ca.times(ca.if_else(reverse,-1.,1.),v)
        w=clip(turn[j]+3.*heading_error,-ca.fmin(.9,omega),ca.fmin(.9,omega))
        raw=last+dt/(.2+dt)*(ca.horzcat(v,w)-last)
        u=ca.horzcat(clip(raw[:,0],lower if signed else ca.fmax(0.,lower),upper if signed else vmax),clip(raw[:,1],-omega,omega))
        bounded=ca.horzcat(clip(u[:,0],last[:,0]-dv,last[:,0]+dv),clip(u[:,1],last[:,1]-dw,last[:,1]+dw))
        u=ca.if_else(enabled>.5,bounded,u);heading=p[:,2]+dt*u[:,1]
        point=p[:,:2]+dt*ca.times(ca.repmat(u[:,0],1,2),ca.horzcat(ca.cos(heading),ca.sin(heading)))
        p=ca.horzcat(point,heading);last=u;xs.append(p);us.append(u)
    function=ca.Function('curved_reference_%d_%d%s'%(count,steps,'_signed' if signed else ''),[initial,previous,targets,center,support,forward,normal,turn,descriptors,limits],[ca.horzcat(*xs),ca.horzcat(*us)])
    CACHE[key]=function;return function


def evaluate(state,previous,targets,center,support,now,start,duration,y0,dy0,target,returning,bounds,config,steps):
    signed=bool(config.get('curved_lifecycle',False))
    key=(len(start),steps,float(config['dt']))+((True,) if signed else ())
    if config.get('_preview_deadline') is not None and key not in CACHE:
        from mpc_dcbf_cached_solver import PreviewBudgetExceeded
        raise PreviewBudgetExceeded('Curved reference graph not warmed')
    function=build(len(start),steps,float(config['dt']),signed);f,n,rate=geometry(targets,config['dt'])
    descriptors=np.column_stack((start,duration,y0,dy0,target,returning))
    limits=[*bounds,config['omega_max'],float(config['delta_limit']),config['delta_v'],config['delta_w'],0.,now]
    xs,us=function(state,previous,targets,center,support,f,n,rate,descriptors,limits)
    return np.asarray(xs).reshape(len(start),steps+1,3),np.asarray(us).reshape(len(start),steps,2)
