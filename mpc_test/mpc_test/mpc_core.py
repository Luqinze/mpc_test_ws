# -*- coding: utf-8 -*-
"""
Linear MPC controller for a Rear-Wheel Steering Vehicle (Inverse Ackermann Model)
- State z = [x, y, v, yaw] (front axle center)
- Control u = [acceleration, rear_steer]
"""
import math
import numpy as np
import cvxpy

class Params:  #所有 MPC 与车辆参数
    NX = 4
    NU = 2
    T  = 15

    #Q  = np.diag([2.0, 2.0, 5.0, 2.0])
    #Qf = np.diag([2.0, 2.0, 5.0, 2.0])
    Q  = np.diag([4.0, 4.0, 2.0, 2.5])   # 原 [2,2,5,2]
    Qf = np.diag([6.0, 6.0, 2.0, 3.0])   # 原 [2,2,5,2]
    R  = np.diag([0.01, 0.1])
    Rd = np.diag([0.01, 0.08])

    dist_stop  = 1.5
    speed_stop = 0.5 / 3.6
    time_max   = 500.0
    target_speed = 9.0 / 3.6
    N_IND = 12
    dt    = 0.2
    d_dist = 1.0
    du_res = 0.1
    iter_max = 3

    # Vehicle size (cotton harvester estimates)
    RF = 7.83
    RB = 2.5
    W  = 5.535
    WD = 0.7 * W
    WB = 4.318
    TR = 0.44
    TW = 0.7

    steer_max = np.deg2rad(45.0)
    steer_change_max = np.deg2rad(60.0)
    speed_max = 55.0 / 3.6
    speed_min = 0.0
    acceleration_max = 1.0

class PathData:  #保存参考轨迹、提供最近点索引
    def __init__(self, cx, cy, cyaw):
        self.cx = np.asarray(cx)
        self.cy = np.asarray(cy)
        self.cyaw = np.asarray(cyaw)
        self.length = len(self.cx)
        self.ind_old = 0

    def nearest_index(self, x, y):
        ib = self.ind_old
        ie = min(self.length, ib + Params.N_IND)
        dx = self.cx[ib:ie] - x
        dy = self.cy[ib:ie] - y
        dist = np.hypot(dx, dy)
        ind_in_N = int(np.argmin(dist))
        ind = ib + ind_in_N
        self.ind_old = ind
        return ind

class Node:
    def __init__(self, x=0., y=0., yaw=0., v=0.):
        self.x=x; self.y=y; self.yaw=yaw; self.v=v

    def update(self, a, delta):
        delta = np.clip(delta, -Params.steer_max, Params.steer_max)
        self.x   += self.v * math.cos(self.yaw) * Params.dt
        self.y   += self.v * math.sin(self.yaw) * Params.dt
        self.yaw += self.v / Params.WB * math.tan(delta) * Params.dt
        self.v   += a * Params.dt
        self.v = float(np.clip(self.v, Params.speed_min, Params.speed_max))

def lateral_error(x, y, path: PathData):
    ind = path.nearest_index(x, y)
    rx, ry, ryaw = path.cx[ind], path.cy[ind], path.cyaw[ind]
    dx, dy = x - rx, y - ry
    return dy * math.cos(ryaw) - dx * math.sin(ryaw), ind

def calc_ref_traj(node: Node, path: PathData, sp):
    z_ref = np.zeros((Params.NX, Params.T+1))
    ind0 = path.nearest_index(node.x, node.y)
    z_ref[:,0] = [path.cx[ind0], path.cy[ind0], sp[ind0], path.cyaw[ind0]]
    dist_move = 0.0
    for i in range(1, Params.T+1):
        dist_move += Params.target_speed * Params.dt
        ind_move = int(round(dist_move / Params.d_dist))
        idx = min(ind0 + ind_move, path.length - 1)
        z_ref[:,i] = [path.cx[idx], path.cy[idx], sp[idx], path.cyaw[idx]]
    return z_ref, ind0

def predict_states(z0, a, delta):
    z_bar = np.zeros((Params.NX, Params.T+1))
    z_bar[:,0] = z0
    node = Node(*z0[0:2], z0[3], z0[2])
    for i in range(Params.T):
        node.update(a[i], delta[i])
        z_bar[0, i+1] = node.x
        z_bar[1, i+1] = node.y
        z_bar[2, i+1] = node.v
        z_bar[3, i+1] = node.yaw
    return z_bar

def linearized_mats(v, phi, delta):
    dt = Params.dt; WB = Params.WB
    A = np.array([[1.0, 0.0, dt*math.cos(phi), -dt*v*math.sin(phi)],
                  [0.0, 1.0, dt*math.sin(phi),  dt*v*math.cos(phi)],
                  [0.0, 0.0, 1.0,              0.0],
                  [0.0, 0.0, dt*math.tan(delta)/WB, 1.0]])
    B = np.array([[0.0, 0.0],
                  [0.0, 0.0],
                  [dt,  0.0],
                  [0.0, dt * v / (WB * math.cos(delta)**2 + 1e-9)]])
    # affine term from discretization (kept from your code)
    C = np.array([dt*v*math.sin(phi)*phi,
                  -dt*v*math.cos(phi)*phi,
                  0.0,
                  -dt*v*delta/(WB*math.cos(delta)**2 + 1e-9)])
    return A, B, C

def solve_mpc(z_ref, z_bar, z0, d_bar):
    NX, NU, T = Params.NX, Params.NU, Params.T
    z = cvxpy.Variable((NX, T+1))
    u = cvxpy.Variable((NU, T))
    cost = 0.0
    cons = []
    for t in range(T):
        cost += cvxpy.quad_form(u[:,t], Params.R)
        cost += cvxpy.quad_form(z_ref[:,t] - z[:,t], Params.Q)
        A,B,C = linearized_mats(z_bar[2,t], z_bar[3,t], d_bar[t])
        cons += [z[:,t+1] == A @ z[:,t] + B @ u[:,t] + C]
        if t < T-1:
            cost += cvxpy.quad_form(u[:,t+1] - u[:,t], Params.Rd)
            cons += [cvxpy.abs(u[1,t+1] - u[1,t]) <= Params.steer_change_max * Params.dt]
    cost += cvxpy.quad_form(z_ref[:,T] - z[:,T], Params.Qf)
    cons += [z[:,0] == z0]
    cons += [z[2,:] <= Params.speed_max, z[2,:] >= Params.speed_min]
    cons += [cvxpy.abs(u[0,:]) <= Params.acceleration_max]
    cons += [cvxpy.abs(u[1,:]) <= Params.steer_max]
    prob = cvxpy.Problem(cvxpy.Minimize(cost), cons)
    try:
        prob.solve(solver=cvxpy.OSQP, verbose=False)
    except cvxpy.error.SolverError:
        return None
        
        
    print("MPC status:", prob.status)
        
    if prob.status not in (cvxpy.OPTIMAL, cvxpy.OPTIMAL_INACCURATE):
        return None
    return u.value[0,:], u.value[1,:], z.value

class MPCCore:
    def __init__(self, path_cx, path_cy, path_cyaw, brake_zone_pct=0.10):
        self.P = Params
        self.path = PathData(path_cx, path_cy, path_cyaw)
        # build speed profile with braking zone at tail
        n = len(path_cx)
        sp = np.ones(n) * self.P.target_speed
        stop_pts = int(n * brake_zone_pct)
        if stop_pts > 1:
            for i in range(stop_pts):
                ratio = i / (stop_pts - 1)  # 0 -> 1
                sp[n - 1 - i] = self.P.target_speed * ratio
            sp[-1] = 0.0
        self.speed_profile = sp

        # init state
       # self.node = Node(x=2.0, y=-0.5, yaw=np.deg2rad(45.0), v=0.0)
       # self.node = Node(x=0.0, y=0.0, yaw=0.0, v=0.1)

        self.node = Node(
            x=float(path_cx[0]),
            y=float(path_cy[0]),
            yaw=float(path_cyaw[0]),
            v=0.1
        )
        self._a_old = None
        self._d_old = None

    def step(self):
        z_ref, ind = calc_ref_traj(self.node, self.path, self.speed_profile)
        z0 = np.array([self.node.x, self.node.y, self.node.v, self.node.yaw])

        # initialize warm start
        if self._a_old is None or self._d_old is None:
            self._a_old = np.zeros(self.P.T)
            self._d_old = np.zeros(self.P.T)

        a_old, d_old = self._a_old.copy(), self._d_old.copy()
        for _ in range(self.P.iter_max):
            z_bar = predict_states(z0, a_old, d_old)
            sol = solve_mpc(z_ref, z_bar, z0, d_old)
            if sol is None: break
            a_new, d_new, z_seq = sol
            du_a = np.max(np.abs(a_new - a_old))
            du_d = np.max(np.abs(d_new - d_old))
            a_old, d_old = a_new, d_new
            if max(du_a, du_d) < self.P.du_res: break

        if sol is None:
            # fallback: hold last
            a_exc = 0.15
            d_exc = 0.0
            z_seq = z_bar
        else:
            a_exc = float(a_old[0])
            d_exc = float(d_old[0])
            
            if abs(a_exc) < 1e-3 and self.node.v < 0.05:
                a_exc = 0.15
            self._a_old, self._d_old = a_old, d_old
          

        # apply to node
        self.node.update(a_exc, d_exc)

        # outputs for viz
        yaw_rate = self.node.v / self.P.WB * math.tan(d_exc)
        err_lat, _ = lateral_error(self.node.x, self.node.y, self.path)

        pred_x = z_seq[0,:]
        pred_y = z_seq[1,:]
        pred_yaw = z_seq[3,:]

        done = False
        dist_to_goal = math.hypot(self.node.x - self.path.cx[-1], self.node.y - self.path.cy[-1])
        if dist_to_goal < self.P.dist_stop and abs(self.node.v) < self.P.speed_stop:
            done = True

        return {
            'x': self.node.x, 'y': self.node.y, 'yaw': self.node.yaw, 'v': self.node.v,
            'a_cmd': a_exc, 'delta_cmd': d_exc, 'yaw_rate': yaw_rate,
            'lat_err': err_lat, 'target_speed': self.speed_profile[ind],
            'pred_x': pred_x, 'pred_y': pred_y, 'pred_yaw': pred_yaw,
            'done': done
        }
