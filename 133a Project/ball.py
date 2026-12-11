import mujoco
import numpy as np

model = mujoco.MjModel.from_xml_path('scene.xml')
data = mujoco.MjData(model)

data.qpos[:6] = [0, -np.pi / 2, -np.pi / 2, -np.pi, -np.pi / 2, 0]
mujoco.mj_forward(model, data)

p_base = data.body('base').xpos.copy()
p_tip = data.site('paddle_tip').xpos.copy()
distance = np.linalg.norm(p_tip - p_base)
rng = np.random.default_rng()


def vec_dir():
    # Pick a varied point from poses the paddle itself can reach.
    sample = mujoco.MjData(model)
    while True:
        q = data.qpos[:6] + rng.uniform(-0.5, 0.5, 6)
        q[0] = rng.uniform(-np.pi, np.pi)  # reach around the whole base
        q[1] += rng.uniform(-0.4, 0.4)
        q[2] += rng.uniform(-0.4, 0.4)
        sample.qpos[:6] = q
        mujoco.mj_forward(model, sample)
        hit = sample.site('paddle_center').xpos.copy()
        radius = np.linalg.norm(hit[:2] - p_base[:2])
        if 0.45 <= hit[2] <= 1.2 and 0.45 <= radius <= 1.0:
            break

    outward = hit[:2] - p_base[:2]
    outward /= np.linalg.norm(outward)
    sideways = np.array([-outward[1], outward[0]])

    # The hit point can be anywhere around the base; vary both directions too.
    launch_angle = rng.uniform(-1.2, 1.2)
    target_angle = rng.uniform(-np.pi, np.pi)
    launch_dir = np.cos(launch_angle) * outward + np.sin(launch_angle) * sideways
    target_dir = np.cos(target_angle) * outward + np.sin(target_angle) * sideways

    # Launchse from outside the robot toward the chosen hit point.
    p0 = p_base.copy()
    p0[:2] += rng.uniform(1.5, 2.1) * launch_dir
    p0[2] = rng.uniform(0.75, 1.7)
    hit_time = rng.uniform(0.8, 1.1)
    v0 = (hit - p0 - 0.5 * model.opt.gravity * hit_time**2) / hit_time

    # The target can be anywhere around the robot
    target = p_base.copy()
    target[:2] += rng.uniform(1.5, 2.7) * target_dir
    target[2] = rng.uniform(0.6, 1.5)
    model.site('target').pos[:] = target

    data.joint('ball_free').qpos[:3] = p0
    data.joint('ball_free').qvel[:3] = v0
    mujoco.mj_forward(model, data)
    return p0.copy(), hit.copy()
