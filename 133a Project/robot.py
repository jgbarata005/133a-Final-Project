import mujoco
import ball
import numpy as np
import kinematics
import time

model = ball.model
data = ball.data

p0, pv1 = ball.vec_dir()  

prediction = mujoco.MjData(model)
prediction.qpos[:] = data.qpos
prediction.qvel[:] = data.qvel
prediction.time = data.time
mujoco.mj_forward(model, prediction)

ball_radius = model.geom("ball").size[0]
trajectory = []

while prediction.time < 5.0:
    ball_joint = prediction.joint("ball_free")
    position = ball_joint.qpos[:3].copy()
    velocity = ball_joint.qvel[:3].copy()

    
    if position[2] <= ball_radius + 0.005:
        break

    trajectory.append((prediction.time, position, velocity))
    mujoco.mj_step(model, prediction)



target = data.site("target").xpos.copy()
ball_radius = model.geom("ball").size[0]
paddle_half_thickness = model.geom("paddle_blade").size[1]
gravity = model.opt.gravity
flight_time = 0.3

reachable = [] # paddle can reach ball positions while facing toward the target

for t, ball_pos, ball_vel in trajectory:
    target_dir = target - ball_pos

    outgoing_vel = (
        target_dir / flight_time
        - 0.5 * gravity * flight_time
    )

    velocity_change = outgoing_vel - ball_vel
    size = np.linalg.norm(velocity_change)

    if size < 1e-8:
        continue

    hit_normal = velocity_change / size
    paddle_center = ball_pos - (ball_radius + paddle_half_thickness) * hit_normal

    q_hit = kinematics.ik(paddle_center, hit_normal)

    if q_hit is not None:
        reachable.append((t, ball_pos, ball_vel, q_hit, hit_normal, outgoing_vel))


def quintic(q0, qf, v0, vf, T): # D = qf - q0 - v0T, V = (vf-v0)T
    change = qf - q0

    c0 = q0
    c1 = v0
    c2 = np.zeros(6)
    c3 = 10 * change / T**3 - (6 * v0 + 4 * vf) / T**2
    c4 = -15 * change / T**4 + (8 * v0 + 7 * vf) / T**3
    c5 = 6 * change / T**5 - 3 * (v0 + vf) / T**4

    return c0, c1, c2, c3, c4, c5

def spline_state(coefficients, t):
    c0, c1, c2, c3, c4, c5 = coefficients

    q = c0 + c1*t + c2*t**2 + c3*t**3 + c4*t**4 + c5*t**5
    qdot = c1 + 2*c2*t + 3*c3*t**2 + 4*c4*t**3 + 5*c5*t**4

    return q, qdot


q_start = data.qpos[:6].copy()
e = 0.7
swings = []
still = np.zeros(6)

for t_hit, ball_pos, v_in, q_hit, hit_normal, v_out in reachable:
    T = t_hit - data.time
    if T < 0.4:  # leave time for a backswing
        continue

#####################
    q_hit = q_start + (q_hit - q_start + np.pi) % (2 * np.pi) - np.pi


    limits = model.jnt_range[:6]
    if np.any(q_hit < limits[:, 0]) or np.any(q_hit > limits[:, 1]):
        continue
#######################

    paddle_center = ball_pos - (ball_radius + paddle_half_thickness) * hit_normal
    q_back = kinematics.ik(paddle_center - 0.15 * hit_normal, hit_normal)
    if q_back is None:
        continue
    q_back = q_start + (q_back - q_start + np.pi) % (2 * np.pi) - np.pi
    if np.any(q_back < limits[:, 0]) or np.any(q_back > limits[:, 1]):
        continue

    T_back = 0.3 * T
    paddle_speed = (np.dot(v_out, hit_normal) + e * np.dot(v_in, hit_normal)) / (1 + e)

    qdot_hit = np.linalg.pinv(kinematics.Jacob_pos(q_hit)) @ (paddle_speed * hit_normal)

    backswing = quintic(q_start, q_back, still, still, T_back)
    to_ball = quintic(q_back, q_hit, still, qdot_hit, T - T_back)

    back_home = quintic(q_hit, q_start, qdot_hit, still, 1.5)

    swings.append((t_hit, q_hit, backswing, to_ball, back_home, T_back))







###############################################

def hits_floor(swing, test):
    t_hit, _, backswing, to_ball, back_home, T_back = swing
    floor = model.geom("floor").id
    ball_body = model.body("ball").id

    for spline, duration in (
        (backswing, T_back),
        (to_ball, t_hit - data.time - T_back),
        (back_home, 1.5),
    ):
        for t in np.linspace(0, duration, max(2, int(duration / 0.01) + 1)):
            q, _ = spline_state(spline, t)
            test.qpos[:6] = q
            mujoco.mj_forward(model, test)

            for i in range(test.ncon):
                contact = test.contact[i]
                if contact.geom1 == floor:
                    other = contact.geom2
                elif contact.geom2 == floor:
                    other = contact.geom1
                else:
                    continue

                if model.geom_bodyid[other] != ball_body:
                    return True

    return False


###########################################




def choose_swing(swings):
    test = mujoco.MjData(model)
    test.qpos[:] = data.qpos

    best = None
    shortest = float("inf")

    for swing in swings:
        if hits_floor(swing, test):
            continue

        t_hit, q_hit, backswing, to_ball, back_home, T_back = swing
        T_strike = t_hit - data.time - T_back

        back_path = np.array([
            spline_state(backswing, t)[0]
            for t in np.linspace(0, T_back, 50)
        ])
        strike_path = np.array([
            spline_state(to_ball, t)[0]
            for t in np.linspace(0, T_strike, 50)
        ])
        return_path = np.array([
            spline_state(back_home, t)[0]
            for t in np.linspace(0, 1.5, 50)
        ])

        travel = (
            np.sum(np.linalg.norm(np.diff(back_path, axis=0), axis=1))
            + np.sum(np.linalg.norm(np.diff(strike_path, axis=0), axis=1))
            + np.sum(np.linalg.norm(np.diff(return_path, axis=0), axis=1))
        )

        if travel < shortest:
            shortest = travel
            best = swing

    return best


best_swing = choose_swing(swings)






###################################################


if best_swing is None:
    raise RuntimeError("No reachable swing was found.")

t_hit, q_hit, backswing, to_ball, back_home, T_back = best_swing
start_time = data.time


with mujoco.viewer.launch_passive(model, data) as viewer:
    with viewer.lock():
        viewer.user_scn.ngeom = 0

        markers = [
            (p0,     [0, 1, 1, 0.8], 0.07),  # ball launch: cyan
            (pv1,    [1, 0, 1, 1],   0.04),  # second trajectory point: magenta
            (target, [1, 0, 0, 1],   0.04),  # target: red
        ]

        for t, ball_pos, *_ in reachable[::5]:
            markers.append((ball_pos, [0, 1, 0, 0.8], 0.015))  # reachable: green

        for position, color, radius in markers[:viewer.user_scn.maxgeom]:
            marker = viewer.user_scn.geoms[viewer.user_scn.ngeom]

            mujoco.mjv_initGeom(
                marker,
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=[radius, 0, 0],
                pos=position,
                mat=np.eye(3).flatten(),
                rgba=color,
            )

            viewer.user_scn.ngeom += 1

    viewer.sync()

    step_count = 0

    while viewer.is_running():
        now = data.time

        if now < start_time + T_back:
            q, qdot = spline_state(backswing, now - start_time)

        elif now < t_hit:
            q, qdot = spline_state(to_ball, now - start_time - T_back)

        elif now < t_hit + 1.5:
            q, qdot = spline_state(back_home, now - t_hit)

        else:
            q = q_start
            qdot = np.zeros(6)

        # Put the robot at the planned joint position and velocity.
        data.qpos[:6] = q
        data.qvel[:6] = qdot

        # Advance the ball and collision physics.
        mujoco.mj_step(model, data)

        step_count += 1
        if step_count % 10 == 0:
            viewer.sync()
            time.sleep(0.05)










