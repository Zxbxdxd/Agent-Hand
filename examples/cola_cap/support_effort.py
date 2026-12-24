"""Redistribute the robot's load over measured foot/palm contacts during pose tracking."""
import mujoco as mj
import numpy as np
from scipy.optimize import lsq_linear


def hinge_reaction(session, side):
    """Return required sole pressure shift and measured contact force on the pulling hand.

    Take moments about the ground projection of the robot's CoM. Include the
    other hand's load. Internal and foot-ground contact pairs contribute no
    external manipulation wrench.
    """
    m, d = session.model, session.data
    root = m.body('robot_1/pelvis').id
    ground = m.geom('ground').id
    origin = d.subtree_com[root].copy()
    origin[2] = d.geom_xpos[ground,2]
    prefix = 'robot_1/' + session.runtime['mounts'][side]['hand_prefix']
    hand, force, moment = np.zeros((3,3))
    wrench = np.empty(6)
    for index, contact in enumerate(d.contact):
        if contact.efc_address < 0 or ground in contact.geom:
            continue
        first, second = m.geom_bodyid[contact.geom]
        on_first, on_second = m.body_rootid[first] == root, m.body_rootid[second] == root
        if on_first == on_second:
            continue
        mj.mj_contactForce(m,d,index,wrench)
        # MuJoCo returns the wrench on the second collision partner.
        if on_first:
            wrench *= -1.
        frame = contact.frame.reshape(3,3).T
        applied = frame @ wrench[:3]
        force += applied
        moment += np.cross(contact.pos-origin,applied) + frame @ wrench[3:]
        if m.body(int(first if on_first else second)).name.startswith(prefix):
            hand += applied
    weight = -m.body_subtreemass[root]*m.opt.gravity[2]
    normal = max(.3*weight,weight-force[2])
    shift = np.array([moment[1],-moment[0]]) / normal
    return shift * min(1.,.07/max(np.linalg.norm(shift),1.e-9)), hand


def radial_compliance(radius, force, previous):
    """Yield only to excessive radial force. Preserve the commanded tangential pull."""
    axis = radius/np.linalg.norm(radius)
    load = force @ axis
    # 4 N deadband, 3 mm/N compliance and a bounded 50 Hz response.
    demand = .003*np.sign(load)*max(0.,abs(load)-4.)
    # Saturating each Cartesian component separately adds a tangential
    # motion for oblique handles. Limit only the scalar radial displacement.
    prev = previous @ axis
    offset = prev + np.clip(.2*(demand-prev),-.0015,.0015)
    return axis * np.clip(offset,-.03,.03)


def sampled_damping(inverse_inertia, kd, timestep):
    """Bound the velocity removed by one explicit damping sample.

    For a stationary reference the damping-only step is v' = (I - h M⁻¹ D)v.
    In the free system, eigenvalues of h M⁻¹ D above two amplify alternating
    velocity. Cap only the fast modes at one (no sign reversal). Retain the
    symmetric positive dissipation and the original low-frequency gains.
    """
    root = np.sqrt(kd)
    modes, basis = np.linalg.eigh(timestep * (root[:, None] * inverse_inertia * root))
    gains = 1. / np.maximum(1., modes)
    scaled = root[:, None] * basis
    return (scaled * gains) @ scaled.T


class SupportEffort:
    def __init__(self, model, data, actuator_ids, *, support_side=None, support_geom_ids=(), sampled=False):
        self.m, self.d = model, data
        self.a = np.asarray(actuator_ids, dtype=int)
        joints = model.actuator_trnid[self.a,0]
        self.v = model.jnt_dofadr[joints]
        self.q = model.jnt_qposadr[joints]
        self.names = [model.joint(j).name.split('/')[-1] for j in joints]
        pelvis = model.body('robot_1/pelvis').id
        addr = model.jnt_dofadr[model.body_jntadr[pelvis]]
        self.base = np.arange(addr,addr+6)
        self.coordinates = np.r_[self.base,self.v]
        self.gear = model.actuator_gear[self.a,0]
        self.ankles = {model.body('robot_1/'+s+'_ankle_roll_link').id for s in ('left','right')}
        self.feet_geoms = set(np.where(np.isin(model.geom_bodyid,list(self.ankles)))[0])
        self.band = model.actuator_ctrlrange[self.a]
        self.ground = model.geom('ground').id
        self.support_geoms = frozenset(support_geom_ids) if support_side is not None else frozenset()
        self.support_hand = {b for b in range(model.nbody) if support_side is not None and
                             model.body(b).name.startswith('robot_1/revo2_'+support_side+'/')}
        self.pos_error = np.empty(model.nv)
        self.mass = np.zeros((model.nv,model.nv))
        self.linear = np.zeros((3,model.nv))
        self.angular = np.zeros((3,model.nv))
        self.kp = np.asarray([430. if n.startswith('waist') or any(s in n for s in ('hip','knee','ankle'))
                             else 140. if 'wrist' not in n else 44. for n in self.names])
        self.kd = np.asarray([13. if k>400 else 4.8 if k>100 else 1.8 for k in self.kp])
        self.ref = data.qpos[self.q].copy()
        self.feed = np.zeros(len(joints))
        self.damping = None
        self.axes = np.eye(model.nv)[self.v] if sampled else None
        if sampled:
            self.mobility = np.empty_like(self.axes)

    def reference(self, q_ref):
        m,d = self.m,self.d
        if self.axes is not None:
            # Use the current floating-base inertia, including joint coupling.
            # Gains refresh with the IK. Feedback uses every physics substep.
            mj.mj_solveM(m,d,self.mobility,self.axes)
            self.damping = sampled_damping(self.mobility[:,self.v],self.kd,m.opt.timestep)
        mj.mj_differentiatePos(m,self.pos_error,1.,d.qpos,q_ref)
        self.ref = q_ref[self.q].copy()

    def update_step(self, state, index):
        """Transfer the load between the measured soles with moving-body feedforward."""
        m,d=self.m,self.d
        self.reference(state['rows'][index])
        points,scale=[],[]
        rise=state['feet'][index,:,2]-state['feet'][0,:,2]
        for (body,cloud),height in zip(state['soles'],rise):
            load=1.-np.clip(height/.006,0.,1.)
            if load<=0.:
                continue
            for local in cloud:
                point=d.xpos[body]+d.xmat[body].reshape(3,3)@local
                mj.mj_jac(m,d,self.linear,None,point,body)
                points.append(self.linear[:,self.coordinates].T.copy())
                scale.append(load)
        if not points:
            raise ValueError('missing_step_support')
        mj.mj_fullM(m,self.mass,d.qM)
        velocity=state['vel'][index]
        accel=state['acc'][index].copy()
        accel[self.base]+=np.clip(25.*self.pos_error[self.base]+5.*(velocity[self.base]-d.qvel[self.base]),-3.,3.)
        root=state['root']
        accel[self.base[:2]]+=np.clip(55.*(state['path'][index]-d.subtree_com[root,:2])
                                   +10.*(state['com_vel'][index]-d.subtree_linvel[root,:2]),-3.,3.)
        need=d.qfrc_bias[self.coordinates]+self.mass[self.coordinates,:]@accel
        self.distribute(np.concatenate(points,axis=1),np.diag(scale),need)

    def update(self, q_ref):
        m,d=self.m,self.d
        self.reference(q_ref)
        points = []
        for c in d.contact:
            ids = [int(m.geom_bodyid[g]) for g in c.geom]
            if self.ground in c.geom and any(b in self.ankles for b in ids):
                b = next(b for b in ids if b in self.ankles)
            elif c.geom[0] in self.support_geoms and ids[1] in self.support_hand:
                b = ids[1]
            elif c.geom[1] in self.support_geoms and ids[0] in self.support_hand:
                b = ids[0]
            else:
                continue
            if b in self.support_hand:
                normal_on_hand = np.asarray(c.frame[:3]) * (1. if b == ids[1] else -1.)
                if normal_on_hand[2] < .93:
                    continue
            if c.efc_address < 0 or c.dist > .001:
                continue
            mj.mj_jac(m,d,self.linear,self.angular,c.pos,b)
            points.append(self.linear[:,self.coordinates].T.copy())
        if not points:
            self.feed = d.qfrc_bias[self.v].copy()
            return
        jac = np.concatenate(points,axis=1)
        count = len(points)
        mj.mj_fullM(m,self.mass,d.qM)
        accel = np.zeros(m.nv)
        accel[self.base] = np.clip(42.*self.pos_error[self.base] - 9.*d.qvel[self.base],-8.,8.)
        need = d.qfrc_bias[self.coordinates] + self.mass[self.coordinates] @ accel
        self.distribute(jac,np.eye(count),need)

    def distribute(self,jac,weights_per_contact,need):
        count = len(weights_per_contact)
        # Friction-pyramid rays, expressed in world coordinates. Their nonnegative
        # weights are a feasible unilateral load distribution for the supporting faces.
        rays = np.array([[.46,0.,-.46,0.],[0.,.46,0.,-.46],[1.,1.,1.,1.]])
        J = jac @ np.kron(weights_per_contact, rays)
        base_map = J[:6]
        # Normalize the moment rows to a representative foot support lever.
        weights = np.array([1.,1.,1.,7.,7.,4.])
        eq = weights[:,None]*base_map
        system = np.vstack((eq,.02*np.eye(4*count)))
        rhs = np.r_[weights*need[:6],np.zeros(4*count)]
        distribution = lsq_linear(system,rhs,bounds=(0.,np.inf),method='bvls').x
        self.feed = need[6:] - J[6:] @ distribution

    def effort(self):
        velocity = self.d.qvel[self.v]
        drag = self.kd*velocity if self.damping is None else self.damping @ velocity
        impedance = self.kp*(self.ref-self.d.qpos[self.q])-drag
        torque = self.feed + impedance
        return np.clip(torque/self.gear,self.band[:,0],self.band[:,1])
