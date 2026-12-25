import numpy as np
import copy

from numpy import ndarray
from .earth import Earth


kk = 2.

def Np2Num(x):
    return np.array(x).ravel()[0]

def fun_CL(Ma: float, aph: float, u: ndarray)->float:
    da, de, dr = u.ravel()

    CL_a = -8.19e-02 + Ma * 4.70e-02 + aph * 1.86e-02 - (aph * Ma) * 4.73e-04 \
           - (Ma ** 2) * 9.19e-03 - (aph ** 2) * 1.52e-04 + ((aph * Ma) ** 2) * 5.99e-07 \
           + (Ma ** 3) * 7.74e-04 + (aph ** 3) * 4.08e-06 - (Ma ** 4) * 2.93e-05 \
           - (aph ** 4) * 3.91e-07 + (Ma ** 5) * 4.12e-07 + (aph ** 5) * 1.30e-08

    def fun_CL_da(Ma, aph, da):
        return -1.45e-05 + aph * 1.01e-04 + Ma * 7.10e-06 - da * 4.14e-04 - (aph * da) * 3.51e-06 \
            + (aph * Ma) * 4.70e-06 + (Ma * da) * 8.72e-06 - ((aph * Ma) * da) * 1.70e-07

    CL_da = fun_CL_da(Ma, aph, da)
    CL_de = fun_CL_da(Ma, aph, de)
    CL = CL_a + CL_da + CL_de

    return CL * 2.


def fun_CD(Ma, aph, u):
    da, de, dr = u.ravel()
    aph = np.abs(aph)

    CD_a = 8.717e-02 - Ma * 3.307e-02 + aph * 3.179e-03 - (aph * Ma) * 1.250e-04 \
           + (Ma ** 2) * 5.036e-03 - (aph ** 2) * 1.100e-03 \
           + ((aph * Ma) ** 2) * 1.405e-07 - (Ma ** 3) * 3.658e-04 + (aph ** 3) * 3.175e-04 \
           + (Ma ** 4) * 1.274e-05 - (aph ** 4) * 2.985e-05 \
           - (Ma ** 5) * 1.705e-07 + (aph ** 5) * 9.766e-07

    def fun_CD_da(Ma, aph, da):
        return 4.5548e-04 + aph * 2.5411e-05 + Ma * (-1.1436e-04) + da * (-3.6417e-05) \
            + ((aph * Ma) * da) * (-5.3015e-07) + (aph ** 2) * 3.2187e-06 \
            + (Ma ** 2) * 3.0140e-06 + (da ** 2) * 6.9629e-06 \
            + (((aph * Ma) * da) ** 2) * 2.1026e-012

    CD_da = fun_CD_da(Ma, aph, da)
    CD_de = fun_CD_da(Ma, aph, de)
    CD_dr = 7.50e-04 - aph * 2.2900e-05 - Ma * 9.6900e-05 - dr * 1.8300e-06 \
            + ((aph * Ma) * dr) * 9.13e-09 + (aph ** 2) * 8.7600e-07 \
            + (Ma ** 2) * 2.7000e-06 + (dr ** 2) * 1.9701e-06 \
            - (((aph * Ma) * dr) ** 2) * 1.7702e-11

    CD = CD_a + CD_da + CD_de + CD_dr

    return CD


def fun_CY(Ma, aph, beta, u):
    da, de, dr = u.ravel()

    CY_beta = - 2.9253e-001 + aph * 2.803e-003 + (aph * Ma) * (-2.8943e-004) \
              + (Ma ** 2) * 5.4822e-002 + (aph ** 2) * 7.3535e-004 + ((aph * Ma) ** 2) * (-4.6490e-009) \
              + ((aph ** 2) * Ma) ** 2 * (-2.0675e-008) + ((aph * Ma) ** 2) * 4.6205e-006 \
              + ((aph ** 2) * Ma ** 2) ** 2 * 2.6144e-011 + (Ma ** 3) * (-4.3203e-003) \
              + (aph ** 3) * (-3.7405e-004) + (Ma ** 4) * 1.5495e-004 \
              + (aph ** 4) * 2.8183e-005 + (Ma ** 5) * (-2.0829e-006) + (aph ** 5) * (-5.2083e-007)

    def fun_CY_da(Ma, aph, da):
        return -1.02e-06 - aph * 1.12e-07 + Ma * 4.48e-07 + da * 2.27e-07 \
            + ((aph * Ma * da) * 4.11e-09 + (aph ** 2) * 2.82e-09 - (Ma ** 2) * 2.36e-08 \
               - (da ** 2) * 5.04e-08 + ((aph * Ma * da) ** 2) * 4.50e-14)

    CY_da = fun_CY_da(Ma, aph, da)
    CY_de = -fun_CY_da(Ma, aph, de)
    CY_dr = -1.43e-18 + aph * 4.86e-20 + Ma * 1.86e-19 + dr * 3.84e-04 \
            - (aph * dr) * 1.17e-05 - (Ma * dr) * 1.07e-05 + ((aph * Ma) * dr) * 2.60e-07

    CY = -CY_beta * beta + CY_da + CY_de + CY_dr

    return CY


def fun_Cl(Ma, aph, beta, u, omg, l_V, gain, flag_pull, pull_coef):
    da, de, dr = u.ravel()
    p, q, r = omg.ravel()
    b, c, V = l_V.ravel()
    gain_delta, gain_omg = gain
    flag_quad = 1 * int(flag_pull)  # whether to use quadratic term w.r.t control inputs

    Cl_beta = -1.402e-01 + Ma * 3.326e-02 - aph * 7.590e-04 + (aph * Ma) * 8.596e-06 \
              + (Ma ** 2) * (-3.794e-03) + (aph ** 2) * 2.354e-06 - ((aph * Ma) ** 2) * 1.044e-08 \
              + (Ma ** 3) * 2.219e-04 - (aph ** 3) * 8.964e-18 - (Ma ** 4) * 6.462e-06 \
              + (aph ** 4) * 3.803e-19 + (Ma ** 5) * 7.419e-08 - (aph ** 5) * 3.353e-21

    def fun_Cl_da(Ma, aph, da):
        return 3.570e-04 - aph * 9.569e-05 - Ma * 3.598e-05 + da * 1.170e-04 * gain_delta \
            + ((aph * Ma) * da) * 2.794e-08 + (aph ** 2) * 4.950e-06 \
            + (Ma ** 2) * 1.411e-06 - (da ** 2) * 1.160e-06 * flag_quad \
            - ((aph * Ma) * da) ** 2 * 4.641e-11 * flag_quad  # select affine baseline model

    Cl_da = fun_Cl_da(Ma, aph, da)
    Cl_de = -fun_Cl_da(Ma, aph, de)
    Cl_dr = -5.0103e-19 + aph * 6.2723e-20 + Ma * 2.3418e-20 + dr * 1.1441e-04 \
            - (aph * dr) * 2.684e-06 - (aph * Ma) * 3.4201e-21 \
            - (Ma * dr) * 3.5496e-06 + ((aph * Ma) * dr) * 5.5547e-08
    Cl_r = 3.82e-01 - Ma * 1.06e-01 + aph * 1.94e-03 - (aph * Ma) * 8.15e-05 \
           + (Ma ** 2) * 1.45e-02 - (aph ** 2) * 9.76e-06 + ((aph * Ma) ** 2) * 4.49e-08 \
           - (Ma ** 3) * 1.02e-03 - (aph ** 3) * 2.70e-07 + (Ma ** 4) * 3.56e-05 \
           + (aph ** 4) * 3.19e-08 - (Ma ** 5) * 4.81e-07 - (aph ** 5) * 1.06e-09
    Cl_p = -2.99e-01 + Ma * 7.47e-02 + aph * 1.38e-03 - (aph * Ma) * 8.78e-05 \
           - (Ma ** 2) * 9.13e-03 - (aph ** 2) * 2.04e-04 - ((aph * Ma) ** 2) * 1.52e-07 \
           + (Ma ** 3) * 5.73e-04 - (aph ** 3) * 3.86e-05 - (Ma ** 4) * 1.79e-05 \
           + (aph ** 4) * 4.21e-06 + (Ma ** 5) * 2.20e-07 - (aph ** 5) * 1.15e-07

    wl_a, wl_e, wl_r = pull_coef['wl_a'] * kk, pull_coef['wl_e'] * kk, pull_coef['wl_r'] * kk
    Cl = Cl_beta * beta + wl_a * Cl_da + wl_e * Cl_de + wl_r * Cl_dr \
         + Cl_r * (r * b / 2 / V) * gain_omg + Cl_p * (p * b / 2 / V) * gain_omg + pull_coef['bl']

    return Cl


def fun_Cm(Ma, aph, u, omg, l_V, gain, flag_pull, pull_coef):
    da, de, dr = u.ravel()
    p, q, r = omg.ravel()
    b, c, V = l_V.ravel()
    gain_delta, gain_omg = gain
    flag_quad = 1 * int(flag_pull)  # whether to use quadratic term w.r.t control inputs

    Cm_a = -2.192e-02 + Ma * 7.739e-03 - aph * 2.260e-03 + (aph * Ma) * 1.808e-04 \
           - (Ma ** 2) * 8.849e-04 + (aph ** 2) * 2.616e-04 - ((aph * Ma) ** 2) * 2.880e-07 \
           + (Ma ** 3) * 4.617e-05 - (aph ** 3) * 7.887e-05 - (Ma ** 4) * 1.143e-06 \
           + (aph ** 4) * 8.288e-06 + (Ma ** 5) * 1.082e-08 - (aph ** 5) * 2.789e-07

    def fun_Cm_da(Ma, aph, da):
        return -5.67e-05 - aph * 6.59e-05 - Ma * 1.51e-06 + da * 2.89e-04 * gain_delta \
            + (aph * da) * 4.48e-06 - (aph * Ma) * 4.46e-06 - (Ma * da) * 5.87e-06 \
            + ((aph * Ma) * da) * 9.72e-08

    Cm_da = fun_Cm_da(Ma, aph, da)
    Cm_de = fun_Cm_da(Ma, aph, de)
    Cm_dr = aph * (-2.79e-05) - (aph ** 2) * 5.89e-08 + (Ma ** 2) * 1.58e-03 \
            + (aph ** 3) * 6.42e-08 - (Ma ** 3) * 6.69e-04 - (aph ** 4) * 2.10e-08 \
            + (Ma ** 4) * 1.05e-04 + (dr ** 4) * 1.43e-07 * flag_quad + (aph ** 5) * 3.14e-09 \
            - (Ma ** 5) * 7.74e-06 - (dr ** 5) * 4.77e-22 * flag_quad - (aph ** 6) * 2.18e-10 \
            + (Ma ** 6) * 2.70e-07 - (dr ** 6) * 3.38e-10 * flag_quad + (aph ** 7) * 5.74e-12 \
            - (Ma ** 7) * 3.58e-9 + (dr ** 7) * 2.63e-24 * flag_quad

    Cm_q = -1.36e+00 + Ma * 3.86e-01 + aph * 7.85e-04 + (aph * Ma) * 1.40e-04 \
           - (Ma ** 2) * 5.42e-02 + (aph ** 2) * 2.36e-03 - ((aph * Ma) ** 2) * 1.95e-06 \
           + (Ma ** 3) * 3.80e-03 - (aph ** 3) * 1.48e-03 - (Ma ** 4) * 1.30e-04 \
           + (aph ** 4) * 1.69e-04 + (Ma ** 5) * 1.71e-06 - (aph ** 5) * 5.93e-06

    wm_0, wm_a, wm_e, wm_r = pull_coef['wm_0'], pull_coef['wm_a'] * kk, pull_coef['wm_e'] * kk, pull_coef['wm_r'] * kk
    Cm = wm_0 * Cm_a + wm_a * Cm_da + wm_e * Cm_de + wm_r * Cm_dr + Cm_q * (q * c / 2 / V) * gain_omg + pull_coef['bm']

    return Cm


def fun_Cn(Ma, aph, beta, u, omg, l_V, gain, flag_pull, pull_coef):
    da, de, dr = u.ravel()
    p, q, r = omg.ravel()
    b, c, V = l_V.ravel()
    gain_delta, gain_omg = gain
    flag_quad = 1 * int(flag_pull)  # whether to use quadratic term w.r.t control inputs

    Cn_beta = aph * 6.998e-04 + Ma * 5.915e-02 + (aph * Ma) * (-7.525e-05) \
              + (aph ** 2) * 2.516e-04 + (Ma ** 2) * (-1.482e-02) + ((aph * Ma) ** 2) * (-2.192e-07) \
              + (aph ** 3) * (-1.0777e-04) + (Ma ** 3) * 1.269e-03 + ((aph * Ma) ** 3) * 1.077e-08 \
              + (aph ** 4) * 9.499e-06 + (Ma ** 4) * (-4.709e-05) + ((aph * Ma) ** 4) * (-5.547e-011) \
              + (aph ** 5) * (-2.595e-07) + (Ma ** 5) * 6.428e-07 + ((aph * Ma) ** 5) * 8.586e-014

    def fun_Cn_da(Ma, aph, da):
        return 2.10e-04 + aph * 1.83e-05 - Ma * 3.56e-05 - da * 1.30e-05 \
            - ((aph * Ma) * da) * 8.93e-08 - (aph ** 2) * 6.39e-07 \
            + (Ma ** 2) * 8.16e-07 + (da ** 2) * 1.97e-06 * flag_quad \
            + ((aph * Ma) * da) ** 2 * 1.41e-11 * flag_quad

    Cn_da = fun_Cn_da(Ma, aph, da)
    Cn_de = -fun_Cn_da(Ma, aph, de)
    Cn_dr = 2.85e-18 - aph * 3.59e-19 - Ma * 1.26e-19 - dr * 5.28e-04 * gain_delta \
            + (aph * dr) * 1.39e-05 + (aph * Ma) * 1.57e-20 \
            + (Ma * dr) * 1.65e-05 - ((aph * Ma) * dr) * 3.13e-07
    Cn_p = 3.68e-01 - Ma * 9.79e-02 + aph * 7.61e-16 + (Ma ** 2) * 1.24e-02 \
           - (aph ** 2) * 4.64e-16 - (Ma ** 3) * 8.05e-04 + (aph ** 3) * 1.01e-16 \
           + (Ma ** 4) * 2.57e-05 - (aph ** 4) * 9.18e-18 - (Ma ** 5) * 3.20e-07 \
           + (aph ** 5) * 2.96e-19
    Cn_r = -2.41e+00 + Ma * 5.96e-01 - aph * 2.74e-03 + (aph * Ma) * 2.09e-04 \
           - (Ma ** 2) * 7.57e-02 + (aph ** 2) * 1.15e-03 - ((aph * Ma) ** 2) * 6.53e-08 \
           + (Ma ** 3) * 4.90e-03 - (aph ** 3) * 3.87e-04 - (Ma ** 4) * 1.57e-04 \
           + (aph ** 4) * 3.60e-05 + (Ma ** 5) * 1.96e-06 - (aph ** 5) * 1.18e-06

    wn_a, wn_e, wn_r = pull_coef['wn_a'] * kk, pull_coef['wn_e'] * kk, pull_coef['wn_r'] * kk
    Cn = Cn_beta * beta + wn_a * Cn_da + wn_e * Cn_de + wn_r * Cn_dr + Cn_r * (r * b / 2 / V) * gain_omg + Cn_p * (
                p * b / 2 / V) * gain_omg + pull_coef['bn']

    return Cn


class Aerodynamics():
    """Aerodynamics model including get aerodynamics force/moments and coefficients where
    baseline model : original force model and original affine moment model
    true model : pulled force model and pulled moment model
    """

    def __init__(self, W_force=None, W_moment=None, b_moment=None):
        self.W_force = np.array([1.2, 1.4, 0.6]) if W_force is None else np.array(W_force).ravel() # pull coefficients for lift model
        self.W_moment = np.array([1.4, 0.6, 1.4]) if W_moment is None else np.array(W_moment).ravel() # pull coefficients for moment model
        # Constant additive moment-coefficient bias.  The defaults are about
        # 5% of the RMS unpulled Cl/Cm/Cn measured over the control envelope.
        self.b_moment = (
            np.array([3.0e-5, 2.0e-5, 2.0e-5])
            if b_moment is None
            else np.asarray(b_moment, dtype=float).ravel()
        )
        if self.b_moment.shape != (3,) or not np.isfinite(self.b_moment).all():
            raise ValueError("b_moment must contain three finite constants")
        self.pull_coef = {}
        self.pull_coef['wl_a'], self.pull_coef['wl_e'], self.pull_coef['wl_r'] = 1., 1., 1.
        self.pull_coef['wm_0'], self.pull_coef['wm_a'], self.pull_coef['wm_e'], self.pull_coef['wm_r'] = 1., 1., 1., 1.
        self.pull_coef['wn_a'], self.pull_coef['wn_e'], self.pull_coef['wn_r'] = 1., 1., 1.
        self.pull_coef['bl'], self.pull_coef['bm'], self.pull_coef['bn'] = 0., 0., 0.
        # Gain of control effectiveness and rotation damping
        self.gain_delta, self.gain_omg = 1., 0.
        self.gain = [self.gain_delta, self.gain_omg]
        # Geometry parameters
        self.S_ref = 3603  # reference area
        self.c = 80  # mean aerodynamic chord
        self.b = 60  # span

    def get_force(self, h, V, alpha, beta, u, omg, flag_pull=False):
        """Calculate aerodynamics forces and moments in the hypersonic phase (Ma >= 2.5)
        Arguments:
            h : height [float, ft]
            V : velocity [float, ft/s]
            alpha : attack of angle [float, rad]
            beta : sideslip angle [float, rad]
            u : control inputs (delta_a, delta_e, delta_r) [3darray, rad]
            omg : angular rate (p, q, r) [3darray, rad/s]
            flag_pull : flag whether to pull the model parameters [bool]
        Returns:
            - L : lift force [float]
            - D : drag force [float]
            - Y : side force (right) [float]
            - M_roll : roll moment [float]
            - M_pitch : pitch moment [float]
            - M_yaw : yaw moment [float]
        """

        # dynamic pressure
        rho = Earth.rho(h)  # air density
        dp = 0.5 * rho * V ** 2  # dynamic pressure

        # Forces and moments
        CL, CD, CY, Cl, Cm, Cn = self.get_coef(h, V, alpha, beta, u, omg, flag_pull)

        # print(f"h:{h} V:{V}  alpha:{alpha} beta:{beta} flag_pull：{flag_pull}")
        # print(f"u:{u} omg:{omg}")
        #
        # print(f"Cl:{Cl}  Cm:{Cm,}, Cn:{Cn}")

        L = dp * self.S_ref * CL
        D = dp * self.S_ref * CD
        Y = dp * self.S_ref * CY
        M_roll = dp * self.S_ref * self.b * Cl
        M_pitch = dp * self.S_ref * self.c * Cm
        M_yaw = dp * self.S_ref * self.b * Cn

        return Np2Num(L), Np2Num(D), Np2Num(Y), Np2Num(M_roll), Np2Num(M_pitch), Np2Num(M_yaw)

    def get_coef(self, h, V, alpha, beta, u, omg, flag_pull=False):
        """Calculate aerodynamics force and moment coefficients in the hypersonic phase (Ma >= 2.5)
        Arguments:
            h : height [float]
            V : velocity [float]
            alpha : attack of angle [float, rad]
            beta : sideslip angle [float, rad]
            u : control inputs (delta_a, delta_e, delta_r) [3darray, rad]
            omg : angular rate (p, q, r) [3darray, rad/s]
            flag_pull : flag whether to pull the model parameters [bool]
        Returns:
            CL : lift force coefficient [float]
            CD : drag force coefficient [float]
            CY : side force (right) coefficient [float]
            Cl : roll moment coefficient [float]
            Cm : pitch moment coefficient [float]
            Cn : yaw moment coefficient [float]
        """

        # Unit conversion: except for the sideslip angle, all other angles and angular rates are in degrees
        alpha = alpha * 57.3
        u = u.ravel() * 57.3
        omg = omg.ravel() * 57.3

        # Limit the quantities within the valid range
        Ma = Earth.Ma(h, V)
        Ma = np.clip(Ma, 2.5, 24)
        alpha = np.clip(alpha, -4., 12.)
        u = np.clip(u, -20., 20.)

        # Geometry parameters
        c, b = 80, 60  # mean aerodynamic chord, span
        l_V = np.array([b, c, V])

        # Pull coefficients
        pull_coef = copy.deepcopy(self.pull_coef)
        if flag_pull:
            wL, wD, wY = self.W_force.ravel()
            wa, we, wr = self.W_moment.ravel()
            bl, bm, bn = self.b_moment.ravel()
        else:
            wL, wD, wY = 1., 1., 1.
            wa, we, wr = 1., 1., 1.
            bl, bm, bn = 0., 0., 0.

        pull_coef['wl_a'], pull_coef['wl_e'], pull_coef['wl_r'] = wa, we, wr
        pull_coef['wm_a'], pull_coef['wm_e'], pull_coef['wm_r'] = wa, we, wr
        pull_coef['wn_a'], pull_coef['wn_e'], pull_coef['wn_r'] = wa, we, wr
        pull_coef['bl'], pull_coef['bm'], pull_coef['bn'] = bl, bm, bn

        # aerodynamic coefficients
        CL = fun_CL(Ma, alpha, u) * wL
        CD = fun_CD(Ma, alpha, u) * wD
        CY = fun_CY(Ma, alpha, beta, u) * wY
        Cl = fun_Cl(Ma, alpha, beta, u, omg, l_V, self.gain, flag_pull, pull_coef)
        Cn = fun_Cn(Ma, alpha, beta, u, omg, l_V, self.gain, flag_pull, pull_coef)
        Cm = fun_Cm(Ma, alpha, u, omg, l_V, self.gain, flag_pull, pull_coef)

        return Np2Num(CL), Np2Num(CD), Np2Num(CY), Np2Num(Cl), Np2Num(Cm), Np2Num(Cn)

    def Calculate_fL_gL(self, h, V, flag_pull=False):
        """Calculate fL and gL
        Arguments:
            h : height [float]
            V : velocity [float]
            flag_pull : flag whether to pull the model parameters [bool]
        Returns:
            fL : fL [float]
            gL : gL [float]
        """
        alpha_min, alpha_max = 4. / 57.3, 12. / 57.3
        L_min = \
        self.get_force(h, V, alpha_min, 0., np.zeros((3, 1)), np.zeros((3, 1)), flag_pull)[0]
        L_max = \
        self.get_force(h, V, alpha_max, 0., np.zeros((3, 1)), np.zeros((3, 1)), flag_pull)[0]

        gL = (L_max - L_min) / (alpha_max - alpha_min)
        fL = L_min - gL * alpha_min

        return fL, gL

    def Calculate_fM_GM(self, h, V, alpha, beta, omg, flag_pull=False):
        """Calculate fM and gM
        Arguments:
            h : height [float]
            V : velocity [float]
            alpha : angle of attack [float]
            beta : sideslip angle [float]
            omg : angular rate (p, q, r) [3darray, rad/s]
            flag_pull : flag whether to pull the model parameters [bool]
        Returns:
            fM : fM [float]
            gM : gM [float]
        """

        def fun_moment(da, de, dr):
            _, _, _, M_roll, M_pitch, M_yaw = self.get_force(h, V, alpha, beta, np.array([da, de, dr]), omg, flag_pull)
            return np.array([M_roll, M_pitch, M_yaw]).reshape(-1, 1)

        fM = fun_moment(0., 0., 0.)

        dmin, dmax = -10. / 57.3, 10. / 57.3
        M_min = fun_moment(dmin, 0., 0.)
        M_max = fun_moment(dmax, 0., 0.)
        g1 = M_max - M_min

        M_min = fun_moment(0., dmin, 0.)
        M_max = fun_moment(0., dmax, 0.)
        g2 = M_max - M_min

        M_min = fun_moment(0., 0., dmin)
        M_max = fun_moment(0., 0., dmax)
        g3 = M_max - M_min

        gM = np.hstack((g1, g2, g3)) / (dmax - dmin)

        da, de, dr = 3 / 57.3, -5 / 57.3, 7 / 57.3
        M = fun_moment(da, de, dr)
        M_pre = fM + gM @ np.array([da, de, dr]).reshape(-1, 1)
        # print(f'M = {M.ravel()}')
        # print(f'M_pre = {M_pre.ravel()}')

        return fM, gM


def Thrust(h, V, thr):
    """Calculate thrust
    Arguments:
        h : height [float]
        V : velocity [float]
        thr : throttle angle [float]
    Returns:
        T : thrust [float]
    """

    S_ref = 3603  # reference area
    earth = Earth()
    rho = earth.rho(h)
    CT = 0.02576 * thr if thr < 1 else 0.0224 + 0.00336 * thr
    T = 0.5 * rho * V ** 2 * S_ref * CT

    return T
