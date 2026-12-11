import numpy as np
import ball

model = ball.model
data = ball.data

joint_angles = data.qpos[:6].copy()

def fk(q):

    # world to base
    Tw_base = np.array([
    [-1,  0, 0, 0],
    [ 0, -1, 0, 0],
    [ 0,  0, 1, 0],
    [ 0,  0, 0, 1],
    ])

    # base to j1 int (joint axis alignment)
    Tbase_j1_int = np.array([
        [1,  0, 0, 0],
        [ 0, 1, 0, 0],
        [ 0,  0, 1, 0.163],
        [ 0,  0, 0, 1],
    ])

    q1 = q[0]
    c1 = np.cos(q1)
    s1 = np.sin(q1)

    # j1 int to j1 (rot about z)
    Tj1_int_j1 = np.array([
        [c1,  -s1, 0, 0],
        [ s1, c1, 0, 0],
        [ 0,  0, 1, 0],
        [ 0,  0, 0, 1],
    ])

    Tj1_j2_int = np.array([
        [1,  0, 0, 0],
        [0,  0, 1, 0.138],
        [0, -1, 0, 0],
        [0,  0, 0, 1],
    ])

    q2 = q[1]
    c2, s2 = np.cos(q2), np.sin(q2)
    Tj2_int_j2 = np.array([
        [c2, -s2, 0, 0],
        [s2,  c2, 0, 0],
        [ 0,   0, 1, 0],
        [ 0,   0, 0, 1],
    ])


    Tj2_j3_int = np.array([
        [1, 0, 0,  0.425],
        [0, 1, 0,  0],
        [0, 0, 1, -0.131],
        [0, 0, 0,  1],
    ])


    q3 = q[2]
    c3, s3 = np.cos(q3), np.sin(q3)
    Tj3_int_j3 = np.array([
        [c3, -s3, 0, 0],
        [s3,  c3, 0, 0],
        [ 0,   0, 1, 0],
        [ 0,   0, 0, 1],
    ])


    Tj3_j4_int = np.array([
        [1, 0, 0, 0.392],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
    ])


    q4 = q[3]
    c4, s4 = np.cos(q4), np.sin(q4)
    Tj4_int_j4 = np.array([
        [c4, -s4, 0, 0],
        [s4,  c4, 0, 0],
        [ 0,   0, 1, 0],
        [ 0,   0, 0, 1],
    ])

    Tj4_j5_int = np.array([
        [1,  0, 0, 0],
        [0,  0, 1, 0],
        [0, -1, 0, 0.127],
        [0,  0, 0, 1],
    ])


    q5 = q[4]
    c5, s5 = np.cos(q5), np.sin(q5)
    Tj5_int_j5 = np.array([
        [c5, -s5, 0, 0],
        [s5,  c5, 0, 0],
        [ 0,   0, 1, 0],
        [ 0,   0, 0, 1],
    ])


    Tj5_j6_int = np.array([
        [1, 0,  0, 0],
        [0, 0, -1, 0],
        [0, 1,  0, 0.1],
        [0, 0,  0, 1],
    ])


    q6 = q[5]
    c6, s6 = np.cos(q6), np.sin(q6)
    Tj6_int_j6 = np.array([
        [c6, -s6, 0, 0],
        [s6,  c6, 0, 0],
        [ 0,   0, 1, 0],
        [ 0,   0, 0, 1],
    ])


    Tj6_paddle_center = np.array([
        [0, 0, -1, 0],
        [0, -1, 0, 0],
        [-1, 0, 0, 0.275],
        [0, 0, 0, 1],
    ])

    T_world_1prime = Tw_base @ Tbase_j1_int

    T_world_1 = T_world_1prime @ Tj1_int_j1

    T_world_2prime = T_world_1 @ Tj1_j2_int

    T_world_2 = T_world_2prime @ Tj2_int_j2

    T_world_3prime = T_world_2 @ Tj2_j3_int

    T_world_3 = T_world_3prime @ Tj3_int_j3

    T_world_4prime = T_world_3 @ Tj3_j4_int

    T_world_4 = T_world_4prime @ Tj4_int_j4

    T_world_5prime = T_world_4 @ Tj4_j5_int

    T_world_5 = T_world_5prime @ Tj5_int_j5

    T_world_6prime = T_world_5 @ Tj5_j6_int

    T_world_6 = T_world_6prime @ Tj6_int_j6

    T_world_center = T_world_6 @ Tj6_paddle_center

    p_center = T_world_center[:3, 3]
    r_center = T_world_center[:3, :3]

    joint_frames = [
        T_world_1prime, T_world_2prime, T_world_3prime,
        T_world_4prime, T_world_5prime, T_world_6prime,
    ]

    return p_center,r_center, joint_frames


def Jacob_pos(joints):

    paddle_loc, paddle_normal, joint_frames = fk(joints)

    j1 = joint_frames[0]
    col1 = np.cross(j1[:3, 2], paddle_loc - j1[:3, 3])

    j2 = joint_frames[1]
    col2 = np.cross(j2[:3, 2], paddle_loc - j2[:3, 3])

    j3 = joint_frames[2]
    col3 = np.cross(j3[:3, 2], paddle_loc - j3[:3, 3])

    j4 = joint_frames[3]
    col4 = np.cross(j4[:3, 2], paddle_loc - j4[:3, 3])

    j5 = joint_frames[4]
    col5 = np.cross(j5[:3, 2], paddle_loc - j5[:3, 3])

    j6 = joint_frames[5]
    col6 = np.cross(j6[:3, 2], paddle_loc - j6[:3, 3])

    J_pos = np.column_stack((col1, col2, col3, col4, col5, col6))

    return J_pos


def Jacob_rot(joints):
    paddle_loc, paddle_normal, joint_frames = fk(joints)
    j1 = joint_frames[0]
    col1 = j1[:3, 2]

    j2 = joint_frames[1]
    col2 = j2[:3, 2]

    j3 = joint_frames[2]
    col3 = j3[:3, 2]

    j4 = joint_frames[3]
    col4 = j4[:3, 2]

    j5 = joint_frames[4]
    col5 = j5[:3, 2]

    j6 = joint_frames[5]
    col6 = j6[:3, 2]

    J_angular = np.column_stack((col1, col2, col3, col4, col5, col6))
    return J_angular

def ik(desired_pos, desired_normal):
    q = joint_angles.copy()
    best_q = None
    best_handle_error = float("inf")

    desired_pos = np.asarray(desired_pos, dtype=float)
    desired_normal = np.asarray(desired_normal, dtype=float)
    desired_normal /= np.linalg.norm(desired_normal)

    for _ in range(100):
        pos, R, _ = fk(q)
        normal = R[:, 2]

        pos_error = desired_pos - pos
        face_error = np.cross(normal, desired_normal)

        # First calculate handle_error.
        handle = R[:, 0]
        to_base = data.body("base").xpos - pos
        wanted_handle = to_base - np.dot(to_base, normal) * normal

        if np.linalg.norm(wanted_handle) < 1e-8:
            handle_error = 0.0
        else:
            wanted_handle /= np.linalg.norm(wanted_handle)
            handle_error = np.arctan2(
                np.dot(normal, np.cross(handle, wanted_handle)),
                np.dot(handle, wanted_handle),
            )

        # Position and face direction must work; handle direction is a preference.
        if np.linalg.norm(pos_error) < 0.01 and np.dot(normal, desired_normal) > 0.999:
            if abs(handle_error) < best_handle_error:
                best_q = q.copy()
                best_handle_error = abs(handle_error)
            if abs(handle_error) < 0.05:
                return q

        A = R[:, :2].T
        J = np.vstack((Jacob_pos(q), A @ Jacob_rot(q)))
        error = np.concatenate((pos_error, A @ face_error))

        # Replace your old delta_q and q update with this block.
        J_inverse = np.linalg.pinv(J)
        delta_q = J_inverse @ error

        N = np.eye(6) - J_inverse @ J
        spin = Jacob_rot(q).T @ normal
        free_spin = N @ spin

        if np.dot(spin, free_spin) > 1e-8:
            delta_q += (
                0.2 * handle_error
                * free_spin / np.dot(spin, free_spin)
            )

        q = q + delta_q

    return best_q


