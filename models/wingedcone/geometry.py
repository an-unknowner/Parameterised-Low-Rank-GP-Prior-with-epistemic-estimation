import numpy as np

def mat_trans(axis, angle):
    """Coordinate transformation matrix
    Arguments:
        axis : axis of rotation (x, y, z) --> [int: 0, 1, 2]
        angle : rotation angle [float, rad]
    Returns:
        mat : Rotation matrix [type]
    """
    angle = np.array(angle).ravel()[0]
    sina = np.sin(angle)
    cosa = np.cos(angle)

    if axis == 0:
        mat = [[1., 0., 0.], [0., cosa, sina], [0., -sina, cosa]]
    elif axis == 1:
        mat = [[cosa, 0., -sina], [0., 1., 0.], [sina, 0., cosa]]
    elif axis == 2:
        mat = [[cosa, sina, 0.], [-sina, cosa, 0.], [0., 0., 1.]]
    mat = np.array(mat)

    return mat

def get_Lbu(roll, pitch, yaw):
    """Coordinate transformation matrix from Su to Sb
        Arguments:
            roll pitch yaw : float
        Returns:
            mat : Rotation matrix [type]
        """
    Lbu = mat_trans(0, roll) @ mat_trans(1, pitch) @ mat_trans(2, yaw)
    return Lbu

def get_aerodynamic_angles(gamma, chi, roll, pitch, yaw):

    Lkb = mat_trans(1, gamma) @ mat_trans(2, chi) @ mat_trans(2, -yaw) @ mat_trans(1, -pitch) @ mat_trans(0, -roll)
    beta = np.arcsin(Lkb[0, 1])
    alpha = np.arcsin(Lkb[0, 2] / np.cos(beta))
    phi_v = np.arcsin(Lkb[2, 1] / np.cos(beta))

    return alpha, beta, phi_v

def get_attitude_angles(gamma, chi, alpha, beta, phi_v):

    Lbu = mat_trans(1, alpha) @ mat_trans(2, -beta) @ mat_trans(0, phi_v) @ mat_trans(1, gamma) @ mat_trans(2, chi)
    pitch = -np.arcsin(Lbu[0, 2])
    yaw = np.arcsin(Lbu[0, 1] / np.cos(pitch))
    roll = np.arcsin(Lbu[1, 2] / np.cos(pitch))

    return roll, pitch, yaw

def get_quaternion(R):
    """
        Arguments:
            R : rotate matrix
        Returns:
            q : quaternion in the form of a 4 dimension vector
    """
    R = R.reshape(3, 3)
    q0 = 0.5 * np.sqrt(1 + R.trace())
    q1 = (R[2, 1] - R[1, 2]) / (4 * q0)
    q2 = (R[0, 2] - R[2, 0]) / (4 * q0)
    q3 = (R[1, 0] - R[0, 1]) / (4 * q0)
    q = np.array([q0, q1, q2, q3])

    return q

def get_rotate_matrix(q):
    """
            Arguments:
                q : quaternion in the form of a 4 dimension vector
            Returns:
                R : rotate matrix
            """
    q0, q1, q2, q3 = q.ravel()
    R = np.array([[1 - 2*(q2**2) - 2*(q3**2), 2*q1*q2 - 2*q0*q3, 2*q0*q2 + 2*q1*q3],
                 [2*q1*q2 + 2*q0*q3, 1 - 2*(q1**2) - 2*(q3**2), 2*q2*q3-2*q0*q1],
                 [2*q1*q3 - 2*q0*q2, 2*q0*q1 + 2*q2*q3, 1 - 2*(q1**2) - 2*(q2**2)]]).reshape(3, 3)
    return R

def get_attitude_angles_from_matrix(Lbu):
    pitch = -np.arcsin(Lbu[0, 2])
    yaw = np.arcsin(Lbu[0, 1] / np.cos(pitch))
    roll = np.arcsin(Lbu[1, 2] / np.cos(pitch))

    return roll, pitch, yaw

def get_rotate_angles_from_q(q):
    return np.arccos(q.ravel()[0]) * 2.

def get_rotate_angles_from_matrix(R):
    return get_rotate_angles_from_q(get_quaternion(R))



if __name__ == '__main__':
    gamma, chi = 0., 0.
    roll, pitch, yaw = get_attitude_angles(gamma, chi, 0./57.3, 0., 0./57.3)
    alpha, beta, phi_v = get_aerodynamic_angles(gamma, chi, roll, pitch, yaw)
    print(roll * 57.3, pitch * 57.3, yaw * 57.3)
    print(alpha * 57.3, beta * 57.3, phi_v * 57.3)