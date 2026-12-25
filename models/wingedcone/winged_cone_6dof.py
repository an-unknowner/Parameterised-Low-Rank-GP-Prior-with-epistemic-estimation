
import numpy as np
import matplotlib.pyplot as plt
import pickle, os


from .earth import Earth
from .aerodynamics import Aerodynamics, Thrust
from .geometry import get_aerodynamic_angles, get_attitude_angles, mat_trans
from . import utils


# 2024.06.09 6DOF Winged-Cone模型（英制单位，欧美系）

def RKM_4(y, f, h):
    # Runge-Kutta methods四阶龙格库塔法
    # 功能：进行四阶龙格库塔法积分
    # 输入：y为初值；f是微分函数；h是积分步长
    # 输出：Y为积分结果
    if np.abs(h) < 1e-8:
        return y

    Y = y + f(y) * h

    return Y

class Winged_cone():
    """6DOF winged-cone model
    Coordinate System: European-American System (x-y-z: front-right-down)
    Units: Imperial Units
    """

    def __init__(self, delta_t=0.05, flag_test='attitude', W_force=None, W_moment=None,
                 b_moment=None):
        """
        delta_t : time step [float]
        flag_test : test type ['attitude': only 3DOF attitude dynamics, 'full state': 6DOF dynamics]
        """

        # Test condition
        self.flag_test = flag_test                  # test type ('attitude': only 3DOF attitude dynamics, 'full state': 6DOF dynamics)

        # Modules
        self.earth = Earth()                        # earth module
        self.ad = Aerodynamics(W_force, W_moment, b_moment)   # aerodynamics module

        # Time parameters
        self.reset_dt(delta_t)                      # set basic and current time step
        self.delta_t_old = delta_t                  # time step of last iteration
        self.t = 0.  # time

        # Vehicle parameter
        ## Mass parameters
        self.m = 9324.285  # mass
        # self.I_xx = 6.4e5  # inertial moment
        # self.I_yy = self.I_zz = 7e6
        self.I_xx = 6.4e4  # inertial moment
        self.I_yy = self.I_zz = 7e5
        self.I_vec = np.array([self.I_xx, self.I_yy, self.I_zz]).reshape(-1, 1)
        ## Geometry parameters
        self.S_ref = 3603   # reference area
        self.c = 80         # mean aerodynamic chord
        self.b = 60         # span
        self.len_vec = np.array([self.b, self.c, self.b]).reshape(-1, 1)
        self.param = {'m': self.m, 'S_ref': self.S_ref, 'I_vec': self.I_vec, 'len_vec': self.len_vec}
        ## Engine parameters
        ## asume engine dynamics as a 2nd-order system
        self.omg_engine, self.xi_engine = 4., 1.  # natural frequency, damping ratio of engine dynamics

        # State and Control input initialization
        ## State
        pos = np.array([0., 0., -60000.]).reshape(-1, 1)        # x, y, z [ft]
        vel = np.array([9000., 0., 0.]).reshape(-1, 1)          # V [ft/s], flight_path_angle [rad], heading_angle [rad]
        angle = np.array([0., 0.0315, 0.]).reshape(-1, 1)       # roll, pitch, yaw [rad]
        rate = np.array([0., 0., 0.]).reshape(-1, 1)            # omega_x/p, omega_y/q, omega_z/r [rad/s]
        thr_state = np.array([0., 0.]).reshape(-1, 1)           # throttle angle, throttle angular rate [rad, rad/s]
        self.x = np.vstack((pos, vel, angle, rate, thr_state))
        # Control inputs
        self.u = np.zeros((3, 1))  # control inputs (rudder angles)
        self.u_old = np.zeros((3, 1))  # last control inputs
        self.delta_a, self.delta_e, self.delta_r = self.u.ravel()  # right elevon, left elevon, rudder [rad]
        self.thr_c = 0.  # throttle angle command [rad]
        self.alpha_c = self.beta_c = self.phi_v_c = 0.

        # Guidance parameters
        self.K_PN = 2.2  # proportional Navigation gain
        self.roll_c, self.pitch_c, self.yaw_c = 0., 0., 0.  # attitude angle commands
        self.flag_perfect_lift = False  # flag whether using perfect lift model for guidance
        self.L_d_norm = np.nan  # desired lift's norm
        self.L_d_cal = np.nan  # Calculated lift

        # Target parameter
        self.center_tgt = np.array([1e5, 0., -6e4]).reshape(-1, 1)  # hover center position of target
        self.angle_tat0 = np.pi * 0.  # initial hover angle of target
        self.pos_rel_Su_his = []
        self.len_rel_his = 5

        # Controller parameters
        x1_d = np.array([0., 0.0315, 0.]).reshape(-1, 1)
        dot_x1_d = np.zeros((3, 1))
        self.x_ref = np.vstack((x1_d, dot_x1_d))  # reference state for angle subsystem
        self.x2_d = np.zeros((3, 1))  # filtered angular rate command
        self.xi_ref, self.omg_ref = 1., 25.  # natural frequency, damping ratio of reference model
        self.T_filter2 = 1 / self.omg_ref / 10  # filter (angular rate subsystem) time constant
        self.K1 = np.eye(3) * 5.0  # Gain matrix (angle subsystem)
        self.K2 = self.K1 * 10.  # Gain matrix (angular rate subsystem)

        # Initialize sensor
        ## Standard deviation of measurement noise
        self.sigma_p = 30.  # position
        self.sigma_v = 30.  # velocity
        self.sigma_angle = 0.1 / 57.3  # angle
        self.sigma_rate = 0.2 / 57.3  # angular rate
        ## initialization
        self.dot_omg_old = self.dynamics(self.x)[9:12, :]
        self.guidance_update()
        self.sensor_update()

    def update(self, u=None):
        """Update the state of vehicle"""

        # Update each modules
        self.guidance_update()
        if u is not None:
            self.u = np.array(u).reshape(-1, 1)
        else:
            self.controller_update()

        self.dot_omg_old = self.dynamics(self.x)[9:12, :]
        self.actuator_update()  # update actuator module
        self.x = RKM_4(self.x, self.dynamics, self.delta_t)  # update state of vehicle
        self.sensor_update()  # update sensor module
        self.t += self.delta_t  # update time

        # Dynamical adjustment of time step
        # self.delta_t_old = self.delta_t
        # if np.linalg.norm(self.pos_rel_Su_old) < 2e4:
        #     self.delta_t = self.delta_t0 / 2.
        # else:
        #     self.delta_t = self.delta_t0

    def guidance_update(self):
        """
        Generate attitude command by bounded random process.

        生成:
            alpha_c : 攻角指令
            beta_c  : 侧滑角指令，这里固定为 0
            phi_v_c : 速度滚转角/倾侧角指令

        约束:
            alpha_c ∈ [alpha_min, alpha_max]
            phi_v_c ∈ [phi_v_min, phi_v_max]

            |alpha_c[k] - alpha_c[k-1]| <= alpha_max_step
            |phi_v_c[k] - phi_v_c[k-1]| <= phi_v_max_step
        """

        # ===== 1. 读取当前状态 =====
        x, y, z, V, gamma, chi, roll, pitch, yaw, p, q, r, thr, thr_rate = self.x.ravel()
        alpha, beta, phi_v = get_aerodynamic_angles(gamma, chi, roll, pitch, yaw)

        # ===== 2. 参数设置 =====
        # 攻角范围，单位 rad
        alpha_min = -4.0 / 57.3
        alpha_max = 4.0 / 57.3

        # 速度滚转角范围，单位 rad
        phi_v_min = - 30.0/ 57.3
        phi_v_max = 30.0 / 57.3

        # 单步最大变化量，单位 rad / step
        alpha_max_step = getattr(self, "alpha_cmd_max_step", 1.0 * self.delta_t / 57.3)
        phi_v_max_step = getattr(self, "phi_v_cmd_max_step", 10.0 * self.delta_t / 57.3)

        # 平滑系数，越接近 1 越平滑
        alpha_smooth = getattr(self, "cmd_alpha_smooth", 0.80)
        phi_v_smooth = getattr(self, "cmd_phi_v_smooth", 0.90)

        # ===== 3. 初始化历史指令 =====
        if not hasattr(self, "alpha_c"):
            self.alpha_c = np.clip(alpha, alpha_min, alpha_max)

        if not hasattr(self, "phi_v_c"):
            self.phi_v_c = np.clip(phi_v, phi_v_min, phi_v_max)

        # ===== 4. 生成随机候选指令 =====
        alpha_rand = np.random.uniform(alpha_min, alpha_max)
        phi_v_rand = np.random.uniform(phi_v_min, phi_v_max)

        # 一阶平滑随机过程
        alpha_w = alpha_smooth  * self.alpha_c + (1.0 - alpha_smooth) * alpha_rand
        phi_v_w = phi_v_smooth * self.phi_v_c + (1.0 - phi_v_smooth) * phi_v_rand

        # ===== 5. 单步变化限幅 =====
        d_alpha = np.clip(alpha_w - self.alpha_c, -alpha_max_step, alpha_max_step)
        d_phi_v = np.clip(phi_v_w - self.phi_v_c, -phi_v_max_step, phi_v_max_step)

        self.alpha_c = self.alpha_c + d_alpha
        self.phi_v_c = self.phi_v_c + d_phi_v

        # ===== 6. 总幅值限幅 =====
        self.alpha_c = np.clip(self.alpha_c, alpha_min, alpha_max)
        self.phi_v_c = np.clip(self.phi_v_c, phi_v_min, phi_v_max)

        # ===== 7. 更新姿态指令 =====
        beta_c = 0.0
        self.att_cmd_update(self.alpha_c, beta_c, self.phi_v_c)

        # ===== 8. 可选：记录升力，用于保持接口一致 =====
        self.L_d_norm = None
        self.L_d_cal, _, _, _, _, _ = self.ad.get_force(
            -z,
            V,
            self.alpha_c,
            beta,
            self.u,
            np.array([p, q, r]),
            flag_pull=True
        )

    def controller_update(self):
        """Controller"""

        # Read states
        x, y, z, V, gamma, chi, roll, pitch, yaw, p, q, r, thr, thr_rate = self.x.ravel()
        alpha, beta, phi_v = get_aerodynamic_angles(gamma, chi, roll, pitch, yaw)
        omg = np.array([p, q, r]).reshape(-1, 1)
        h = -z

        # Subsystem 1: Angle
        # Calculate dynamic pressure
        h = -z
        dp = Earth.dp(h, V)

        ## kinematics
        ## Get error and error rate
        self.x1 = np.array([roll, pitch, yaw]).reshape(-1, 1)
        self.x1_c = np.array([self.roll_c, self.pitch_c, self.yaw_c]).reshape(-1, 1)
        e1 = self.x1 - self.x1_c

        trans_mat = np.array([[1, np.tan(pitch) * np.sin(roll), np.tan(pitch) * np.cos(roll)],
                              [0, np.cos(roll), -np.sin(roll)],
                              [0, np.sin(roll) / np.cos(pitch), np.cos(roll) / np.cos(pitch)]]).reshape(3, 3)

        # 外环，角度环，根据角度误差确定指令角速度
        def atti_e2omega_c(x_1):
            gamma, psi, phi = x_1.ravel()
            trans_mat_ = np.array([[1, np.tan(psi) * np.sin(gamma), np.tan(psi) * np.cos(gamma)],
                                   [0, np.cos(gamma), -np.sin(gamma)],
                                   [0, np.sin(gamma) / np.cos(psi), np.cos(gamma) / np.cos(psi)]]).reshape(3, 3)
            e_1 = np.array(x_1).reshape(-1, 1) - self.x1_c
            return -np.linalg.solve(trans_mat_, self.K1 @ e_1)

        x2_c = atti_e2omega_c(self.x1).reshape(3, 1)
        e2 = omg - x2_c

        ## Command: u
        fM, gM = self.ad.Calculate_fM_GM(h, V, alpha, beta, np.array([p, q, r]), flag_pull=True)
        I_vec = np.array([self.I_xx, self.I_yy, self.I_zz]).reshape(-1, 1)
        f2 = np.array([(self.I_yy - self.I_zz) * q * r,
                       (self.I_zz - self.I_xx) * p * r,
                       (self.I_xx - self.I_yy) * p * q]).reshape(-1, 1) + fM
        f2 = f2 / I_vec
        g2 = gM / I_vec
        inv_g2 = np.linalg.inv(g2)

        dot_omg_d = - trans_mat.T @ (self.K1 @ e1) - self.K2 @ e2

        self.u = inv_g2 @ (dot_omg_d - f2)

    def actuator_update(self):
        """Update actuator"""

        # max_change = 100000./57.3 * self.delta_t
        # self.u = np.clip(self.u, self.u_old - max_change, self.u_old + max_change)
        self.u = np.clip(self.u, -20. / 57.3, 20. / 57.3)
        self.u_old = self.u
        self.delta_a, self.delta_e, self.delta_r = self.u.ravel()

    def dynamics(self, x):
        """Dynamics of vehicle
        Arguments:
            x : state [ndarray]
        Returns:
            dot_x : state rate [ndarray]
        """

        # Read states and calculate aerodynamic angles
        x, y, z, V, gamma, chi, roll, pitch, yaw, p, q, r, thr, thr_rate = x.ravel()
        alpha, beta, phi_v = get_aerodynamic_angles(gamma, chi, roll, pitch, yaw)
        omg = np.array([p, q, r]).reshape(-1, 1)  # angular rate vector
        h = -z  # height

        # Calculate force and moment
        g = self.get_g(h)
        L, D, Y, M_roll, M_pitch, M_yaw = self.ad.get_force(h, V, alpha, beta, self.u, omg, flag_pull=True)
        T = Thrust(h, V, thr)

        # Flag whether to use linear dynamics and kinematics
        if self.flag_test == 'full state':
            flag_v_dynamic = 1.
        elif self.flag_test == 'attitude':
            flag_v_dynamic = 0.

        # Dynamics equations
        #    dot_V = (-g * np.sin(gamma) + (T * np.cos(beta) * np.cos(alpha) - D) / self.m) * flag_v_dynamic
        dot_V = (-g*np.sin(gamma) + (T*np.cos(beta)*np.cos(alpha)-D)/self.m)*flag_v_dynamic

        dot_chi = ((T * (np.sin(phi_v) * np.sin(alpha) - np.cos(phi_v) * np.sin(beta) * np.cos(alpha))
                    + Y * np.cos(phi_v) + L * np.sin(phi_v)) / self.m / V / np.cos(gamma)) * flag_v_dynamic
        dot_gamma = ((g * np.cos(gamma) + (
                T * (-np.sin(phi_v) * np.sin(beta) * np.cos(alpha) - np.cos(phi_v) * np.sin(alpha))
                + Y * np.sin(phi_v) - L * np.cos(phi_v)) / self.m) / (-V)) * flag_v_dynamic
        dot_p = ((self.I_yy - self.I_zz) * q * r + M_roll) / self.I_xx
        dot_q = ((self.I_zz - self.I_xx) * p * r + M_pitch) / self.I_yy
        dot_r = ((self.I_xx - self.I_yy) * p * q + M_yaw) / self.I_zz
        # print(f"M_roll:{M_roll}  M_pitch:{M_pitch},  M_yaw:{M_yaw}")

        # Kinematic equations
        dot_x, dot_y, dot_z = self.get_v_vec(V, gamma, chi).ravel() * flag_v_dynamic
        dot_roll = p + np.tan(pitch) * (q * np.sin(roll) + r * np.cos(roll))
        dot_pitch = q * np.cos(roll) - r * np.sin(roll)
        dot_yaw = (q * np.sin(roll) + r * np.cos(roll)) / np.cos(pitch)

        # Engine dynamics
        dot_thr = thr_rate
        dot_thr_rate = -2 * self.xi_engine * self.omg_engine * thr_rate + self.omg_engine ** 2 * (self.thr_c - thr)

        # State rate
        dot_x = np.array([dot_x, dot_y, dot_z, dot_V, dot_gamma, dot_chi,
                          dot_roll, dot_pitch, dot_yaw, dot_p, dot_q, dot_r, dot_thr, dot_thr_rate]).reshape(-1, 1)

        # print(f"dot_x: {dot_x}")

        return dot_x

    def att_cmd_update(self, alpha_c: float, beta_c: float, phi_v_c: float):
        """Update the attitude command"""
        self.alpha_c, self.beta_c, self.phi_v_c = alpha_c, beta_c, phi_v_c
        gamma = self.x.ravel()[4]
        chi = self.x.ravel()[5]
        self.roll_c, self.pitch_c, self.yaw_c = get_attitude_angles(
            gamma, chi, self.alpha_c, self.beta_c, self.phi_v_c)  # attitude angles command

        return self.roll_c, self.pitch_c, self.yaw_c

    def sensor_update(self):
        """Update sensor (all kinds of quantities and measurement)"""

        # Read data
        x, y, z, V, gamma, chi, roll, pitch, yaw, p, q, r, thr, thr_rate = self.x.ravel()
        alpha, beta, phi_v = get_aerodynamic_angles(gamma, chi, roll, pitch, yaw)
        omg = np.array([p, q, r])
        dot_omg = self.dynamics(self.x)[9:12, :]
        h = -z

        # Generate measurements
        rnd = np.random.randn
        x_mes, y_mes, z_mes = x + rnd() * self.sigma_p, y + rnd() * self.sigma_p, z + rnd() * self.sigma_p
        V_mes, gamma_mes, chi_mes = V + rnd() * self.sigma_v, gamma + rnd() * self.sigma_angle, chi + rnd() * self.sigma_angle * 0.3
        roll_mes, pitch_mes, yaw_mes = roll + rnd() * self.sigma_angle, pitch + rnd() * self.sigma_angle, yaw + rnd() * self.sigma_angle
        # alpha_mes, beta_mes, phi_v_mes = alpha + rnd() * self.sigma_angle, beta + rnd() * self.sigma_angle, phi_v + rnd() * self.sigma_angle
        alpha_mes, beta_mes, phi_v_mes = get_aerodynamic_angles(gamma_mes, chi_mes, roll_mes, pitch_mes, yaw_mes)
        p_mes, q_mes, r_mes = p + rnd() * self.sigma_rate, q + rnd() * self.sigma_rate, r + rnd() * self.sigma_rate
        _, _, _, Cl, Cm, Cn = self.ad.get_coef(h, V, alpha, beta, self.u, omg, flag_pull=True)
        _, _, _, Cl0, Cm0, Cn0 = self.ad.get_coef(h, V, alpha, beta, self.u, omg, flag_pull=False)
        Delta_Cl, Delta_Cm, Delta_Cn = Cl - Cl0, Cm - Cm0, Cn - Cn0

        # Sensor state
        self.state = {
            't': self.t,
            'x': x,
            'y': y,
            'z': z,
            'h': -z,
            'V': V,
            'gamma': gamma,
            'chi': chi,
            'roll': roll,
            'pitch': pitch,
            'yaw': yaw,
            'p': p,
            'q': q,
            'r': r,
            'omg': omg,
            'dot_omg': self.dot_omg_old,
            'thr': thr,
            'thr_rate': thr_rate,
            'alpha': alpha,
            'beta': beta,
            'phi_v': phi_v,
            'delta_a': self.delta_a,
            'delta_e': self.delta_e,
            'delta_r': self.delta_r,
            'roll_c': self.roll_c,
            'pitch_c': self.pitch_c,
            'yaw_c': self.yaw_c,
            'Q': 0.5 * self.earth.rho(-z) * V ** 2,
            'Ma': V / self.earth.V_sound(-z),
            'rho': self.earth.rho(-z),
            'Vs': self.earth.V_sound(-z),
            'alpha_c': self.alpha_c,
            'phi_v_c': self.phi_v_c,
            'x_mes': x_mes,
            'y_mes': y_mes,
            'z_mes': z_mes,
            'h_mes': -z_mes,
            'V_mes': V_mes,
            'gamma_mes': gamma_mes,
            'chi_mes': chi_mes,
            'roll_mes': roll_mes,
            'pitch_mes': pitch_mes,
            'yaw_mes': yaw_mes,
            'alpha_mes': alpha_mes,
            'beta_mes': beta_mes,
            'phi_v_mes': phi_v_mes,
            'p_mes': p_mes,
            'q_mes': q_mes,
            'r_mes': r_mes,
            'Delta_C': np.array([Delta_Cl, Delta_Cm, Delta_Cn]).reshape(-1, 1),
            'C': np.array([Cl, Cm, Cn]).reshape(-1, 1),
            "Cl": Cl,
            "Cm": Cm,
            "Cn": Cn,
            'C0': np.array([Cl0, Cm0, Cn0]).reshape(-1, 1),
        }

        return self.state

    def get_v_vec(self, V, gamma, chi):
        """Get velocity vector in system Su"""
        vel_Su = np.array([[V * np.cos(gamma) * np.cos(chi),
                            V * np.cos(gamma) * np.sin(chi),
                            -V * np.sin(gamma)]]).T

        return vel_Su

    def get_g(self, h):
        """Get gravity acceleration"""
        g = self.earth.mu / (self.earth.Re + h) ** 2
        return np.array(g).ravel()[0]

    def reset_dt(self, dt):
        """Reset time step"""
        dt = np.array(dt).ravel()[0]
        self.delta_t0 = dt
        self.delta_t = dt

class TestSingle:
    def __init__(self):
        self.wc = Winged_cone(delta_t=0.001)
        self.data_recorder = utils.DataRecorder()

    def data_record_update(self):
        self.data_name = list(self.wc.state.keys())
        self.data_vector = list(self.wc.state.values())
        self.data_recorder.data_add(self.data_name, self.data_vector)

    def run(self):
        tend = 30.
        ii = 0
        while 1:
            self.wc.update()
            self.data_record_update()

            ii += 1
            if ii % 100 == 0:
                print(f'ii = {ii}, t = %.2fs' % (self.wc.t))

            if self.wc.t > tend:
                break

        utils.save_pickle(self.data_recorder.database, "data/process.pkl")

def result_plot_single(dict):
    # load data from data recorder
    keys_list = list(dict.keys())
    for name in keys_list:
        d = dict[name]
        if name in globals():
            print(f'{name} is already defined in the global namespace.')
        globals()[name] = d

    # Full state profile
    fig1 = plt.figure(figsize=(16, 10))
    ax = fig1.add_subplot(5, 3, 1)
    plt.plot(t, x, label='x')
    plt.legend()
    plt.ylabel('[ft]')
    ax = fig1.add_subplot(5, 3, 2)
    plt.plot(t, y, label='y')
    plt.legend()
    plt.ylabel('[ft]')
    ax = fig1.add_subplot(5, 3, 3)
    plt.plot(t, -z, label='z')
    plt.legend()
    plt.ylabel('[ft]')
    ax = fig1.add_subplot(5, 3, 4)
    plt.plot(t, V, label='V')
    plt.legend()
    plt.ylabel('[ft/s]')
    ax = fig1.add_subplot(5, 3, 5)
    plt.plot(t, gamma * 57.3, label='flight path angle')
    plt.legend()
    plt.ylabel('[deg]')
    ax = fig1.add_subplot(5, 3, 6)
    plt.plot(t, chi * 57.3, label='heading angle')
    plt.legend()
    plt.ylabel('[deg]')
    ax = fig1.add_subplot(5, 3, 7)
    plt.plot(t, roll_c * 57.3, label='roll_c')
    # plt.plot(t, x1_d[:, 0] * 57.3, label='roll_d')
    plt.plot(t, roll * 57.3, label='roll')
    plt.legend()
    plt.ylabel('[deg]')
    ax = fig1.add_subplot(5, 3, 8)
    plt.plot(t, pitch_c * 57.3, label='pitch_c')
    # plt.plot(t, x1_d[:, 1] * 57.3, label='pitch_d')
    plt.plot(t, pitch * 57.3, label='pitch')
    plt.legend()
    plt.ylabel('[deg]')
    ax = fig1.add_subplot(5, 3, 9)
    plt.plot(t, yaw_c * 57.3, label='yaw_c')
    # plt.plot(t, x1_d[:, 2] * 57.3, label='yaw_d')
    plt.plot(t, yaw * 57.3, label='yaw')
    plt.legend()
    plt.ylabel('[deg]')
    ax = fig1.add_subplot(5, 3, 10)
    # plt.plot(t, x2_c[:, 0] * 57.3, label='p_c')
    # plt.plot(t, x2_d[:, 0] * 57.3, label='p_d')
    plt.plot(t, p * 57.3, label='p')
    plt.legend()
    plt.ylabel('[deg/s]')
    ax = fig1.add_subplot(5, 3, 11)
    # plt.plot(t, x2_c[:, 1] * 57.3, label='q_c')
    # plt.plot(t, x2_d[:, 1] * 57.3, label='q_d')
    plt.plot(t, q * 57.3, label='q')
    plt.legend()
    plt.ylabel('[deg/s]')
    ax = fig1.add_subplot(5, 3, 12)
    # plt.plot(t, x2_c[:, 2] * 57.3, label='r_c')
    # plt.plot(t, x2_d[:, 2] * 57.3, label='r_d')
    plt.plot(t, r * 57.3, label='r')
    plt.legend()
    plt.ylabel('[deg/s]')
    ax = fig1.add_subplot(5, 3, 13)
    plt.plot(t, delta_a * 57.3, label='$\delta_a$')
    plt.legend()
    plt.ylabel('[deg]')
    ax = fig1.add_subplot(5, 3, 14)
    plt.plot(t, delta_e * 57.3, label='$\delta_e$')
    plt.legend()
    plt.ylabel('[deg]')
    ax = fig1.add_subplot(5, 3, 15)
    plt.plot(t, delta_r * 57.3, label='$\delta_r$')
    plt.legend()
    plt.ylabel('[deg]')
    plt.subplots_adjust(left=0.08, bottom=0.08, right=0.97, top=0.95, wspace=0.3, hspace=0.18)
    fig1.savefig("res/full_state.png")

    fig2 = plt.figure(figsize=(16, 4))
    ax = fig2.add_subplot(241)
    plt.plot(t, Ma, label='Ma')
    plt.legend()
    ax = fig2.add_subplot(242)
    plt.plot(t, Q, label='$Q$')
    plt.legend()
    ax = fig2.add_subplot(243)
    plt.plot(t, rho, label=r'$\rho$')
    plt.legend()
    ax = fig2.add_subplot(244)
    plt.plot(t, Vs, label='$V_s$')
    plt.legend()
    ax = fig2.add_subplot(245)
    plt.plot(t, alpha_c * 57.3, label=r'$\alpha_c$')
    plt.plot(t, alpha * 57.3, label=r'$\alpha$')
    plt.legend()
    plt.ylabel('[deg]')
    ax = fig2.add_subplot(246)
    plt.plot(t, t * 0. * 57.3, label=r'$\beta_c$')
    plt.plot(t, beta * 57.3, label=r'$\beta$')
    plt.legend()
    plt.ylabel('[deg]')
    ax = fig2.add_subplot(247)
    plt.plot(t, phi_v_c * 57.3, label=r'$\phi_{v,c}$')
    plt.plot(t, phi_v * 57.3, label=r'$\phi_v$')
    plt.legend()
    plt.ylabel('[deg]')
    plt.subplots_adjust(left=None, bottom=0.15, right=None, top=None, wspace=0.3, hspace=None)
    fig2.savefig("res/guidance_info.png")
    #    fig2.show()

    fig3 = plt.figure()
    ax = fig3.add_subplot(111, projection='3d')
    ax.plot3D(x, y, -z, label='missile')
    ax.scatter3D(x.ravel()[0], y.ravel()[0], -z.ravel()[0], label='missile starting point', s=20, alpha=0.7)

    ax.legend()
    ax.set_xlabel('x [ft]')
    ax.set_ylabel('y [ft]')
    ax.set_zlabel('-z [ft]')
    fig3.savefig("res/3D_trajectory.png")
    plt.show()

class BatchSimulator:
    def __init__(self, model_class):
        """
        model_class: 传入 Winged_cone 类
        """
        self.model_class = model_class
        self.log = None

    def run(self, n_traj=20, T=20.0, dt=0.02, seed0=0, flag_test="attitude"):
        """
        批量仿真
        """
        n_step = int(T / dt)

        keys = {
            "t": 1,
            "roll": 1, "pitch": 1, "yaw": 1,
            "alpha": 1, "beta": 1, "phi_v": 1,
            "roll_c": 1, "pitch_c": 1, "yaw_c": 1,
            "alpha_c": 1, "phi_v_c": 1,
            "Cl": 1, "Cm": 1, "Cn": 1,
        }

        log = {
            key: np.zeros((n_traj, n_step, keys[key]))
            for key in keys
        }

        for i in range(n_traj):
            np.random.seed(seed0 + i)

            sim = self.model_class(delta_t=dt, flag_test=flag_test)

            for k in range(n_step):
                sim.update()
                s = sim.state   # 来自 sensor_update() :contentReference[oaicite:0]{index=0}

                for key in log:
                    log[key][i, k, :] = s[key]

                if k % 100 == 0:
                    print(f"{k} / {n_step} of {i}th traj")

            print(f"{i}th traj done")

        self.log = log
        utils.save_pickle(log, "data/dataset.pkl")

        return log

    # ========================
    # 绘图
    # ========================

def batch_plot(dataset, save_dir="figs"):

    os.makedirs(save_dir, exist_ok=True)

    t = dataset["t"][0]
    deg = 57.3

    # ===== 姿态角 =====
    plt.figure(figsize=(10, 7))
    keys = ["roll", "pitch", "yaw"]

    for i, key in enumerate(keys):
        plt.subplot(3, 1, i + 1)
        for traj in range(dataset[key].shape[0]):
            plt.plot(t, dataset[key][traj] * deg, alpha=0.5)

        plt.ylabel(f"{key} / deg")
        plt.grid(True)

    plt.xlabel("t / s")
    plt.suptitle("True Attitude Angles")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "attitude.png"), dpi=300)
    plt.show()

    # ===== 气动角 =====
    plt.figure(figsize=(10, 7))
    keys = ["alpha", "beta", "phi_v"]

    for i, key in enumerate(keys):
        plt.subplot(3, 1, i + 1)
        for traj in range(dataset[key].shape[0]):
            plt.plot(t, dataset[key][traj] * deg, alpha=0.5)

        plt.ylabel(f"{key} / deg")
        plt.grid(True)

    plt.xlabel("t / s")
    plt.suptitle("True Aerodynamic Angles")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "aero.png"), dpi=300)
    plt.show()

    # ===== 气动角 =====
    plt.figure(figsize=(10, 7))
    keys = ["alpha_c", "phi_v_c"]

    for i, key in enumerate(keys):
        plt.subplot(2, 1, i + 1)
        for traj in range(dataset[key].shape[0]):
            plt.plot(t, dataset[key][traj] * deg, alpha=0.5)

        plt.ylabel(f"{key} / deg")
        plt.grid(True)

    plt.xlabel("t / s")
    plt.suptitle("cmd Aerodynamic Angles")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "aero_c.png"), dpi=300)
    plt.show()

    # ===== 气动力矩系数 =====
    plt.figure(figsize=(10, 7))
    keys = ["Cl", "Cm", "Cn"]

    for i, key in enumerate(keys):
        plt.subplot(3, 1, i + 1)
        for traj in range(dataset[key].shape[0]):
            plt.plot(t, dataset[key][traj], alpha=0.5)

        plt.ylabel(f"{key}")
        plt.grid(True)

    plt.xlabel("t / s")
    plt.suptitle("Aerodynamic moment coefficients")
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "moment_coef.png"), dpi=300)
    plt.show()

if __name__ == "__main__":
    flag_read = False
    utils.set_seed(444)

    if not flag_read:
        sim = BatchSimulator(Winged_cone)

        data = sim.run(
            n_traj=40,
            T=20.0,
            dt=0.02
        )
    else:
        data = utils.load_pickle("data/dataset.pkl")

    batch_plot(data, "res")

    print('done...for now')

