"""Headless contact checks using external test forces and a prescribed pour."""
from pathlib import Path
import mujoco as mj
import numpy as np


def load(name):
    model = mj.MjModel.from_xml_path(str(Path(__file__).with_name(name+'_mujoco.xml')))
    return model, mj.MjData(model)


def laundry():
    m,d = load('doing_laundry')
    mj.mj_step(m,d,200)
    v = d.flexvert_xpos
    assert np.all(v.min(0) > [.093,.178,.759])
    assert np.all(v.max(0) < [.517,.522,.885])
    # Pull a patch near the hem upward and toward the collar, leaving the rest free.
    patch = m.flex_vertbodyid[(v[:,1]<.218) & (abs(v[:,0]-.305)<.036)]
    assert len(patch)
    for step in range(380):
        d.xfrc_applied[patch,:3] = np.array([0,.035,.16])*min(1,step/100)/len(patch)
        mj.mj_step(m,d)
    print('Lifted height range', v[:,2].min(),v[:,2].max(),flush=True)
    assert np.ptp(v[:,2])>.04 and v[:,2].max()<1.15
    d.xfrc_applied[:] = 0
    mj.mj_step(m,d,700)
    print('Released height range', v[:,2].min(),v[:,2].max())
    assert v[:,2].min()>.755 and v[:,2].max()<.87
    assert not d.warning.number.any()


def breakfast():
    m,d = load('serving_breakfast')
    grains = [m.body(f'cereal_{k:03}').id for k in range(180)]
    mj.mj_step(m,d,700)
    obj = d.body('object_2025_cereal')
    local = (d.xpos[grains]-obj.xpos)@obj.xmat.reshape(3,3)
    print('Settled bounds',local.min(0),local.max(0),flush=True)
    assert np.all(abs(local[:,:2])<[.069,.024])
    assert local[:,2].min()>.002 and local[:,2].max()<.178
    joint = d.joint('object_2025_cereal/free')
    start = joint.qpos[:3].copy()

    def pose(t):
        lift, tilt = np.clip([t/.55,(t-.55)/.8],0,1)
        z = .25*(1-np.cos(np.pi*lift))/2
        a = -2.25*(1-np.cos(np.pi*tilt))/2
        return np.array([start[0], start[1]+.115*lift, start[2]+z,
                         np.cos(a/2),np.sin(a/2),0,0])
    dt = m.opt.timestep
    for step in range(round(1.85/dt)):
        joint.qpos[:] = pose(step*dt)
        next_pose = pose((step+1)*dt)
        joint.qvel[:3] = (next_pose[:3]-joint.qpos[:3])/dt
        mj.mju_subQuat(joint.qvel[3:],next_pose[3:],joint.qpos[3:])
        joint.qvel[3:] /= dt
        mj.mj_step(m,d)
    offset = d.xpos[grains]-d.body('breakfast_bowl').xpos
    served = np.count_nonzero((np.linalg.norm(offset[:,:2],axis=1)<.081)
                              & (offset[:,2]>.008) & (offset[:,2]<.067))
    print('Pieces in bowl',served)
    assert served>90 and not d.warning.number.any()


if __name__ == '__main__':
    laundry()
    breakfast()
