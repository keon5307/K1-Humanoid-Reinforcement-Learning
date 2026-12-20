#!/usr/bin/env python3
"""Native MuJoCo Split_DualHurdle demo & MP4 recorder.
Combines k1_demo_lite06b.py with NN10 Split_DualHurdle switching:
  - General sections: k1_stairs.onnx (base)
  - 14.3cm low hurdles: NN10_V2 best_20cm.pt
  - 35cm high hurdle: NN10_V4 best_35cm.pt
"""
from __future__ import annotations
import argparse
import math
import shutil
import subprocess
import time
from pathlib import Path
import numpy as np
import mujoco
import onnxruntime as ort
import torch
from torch import nn

JOINTS = [f'{side}_{j}_joint' for side in ('left', 'right') for j in
          ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')]
JOINTS += ['waist_yaw_joint']
JOINTS += [f'{side}_{j}_joint' for side in ('left', 'right') for j in
           ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll')]
SCALE = np.array(
    [0.5299864397817197 if ('ankle_roll' in j or any(k in j for k in ('shoulder', 'elbow', 'wrist')))
     else 0.31674936343787685 for j in JOINTS],
    dtype=np.float32,
)
DT = 0.02


def mid(model, obj, name):
    idx = mujoco.mj_name2id(model, obj, name)
    if idx < 0:
        raise RuntimeError(f'Missing model name: {name}')
    return idx


class ResidualDelta(nn.Module):
    """Exact ResidualActorV3 delta branch (base output comes from ONNX)."""
    def __init__(self):
        super().__init__()
        self.res = nn.Sequential(
            nn.Linear(157, 256), nn.LayerNorm(256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, 23),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        t = x[:, 80:]
        inp = torch.cat([x[:, :80], (t * 5.0).clamp(-3.0, 3.0)], dim=1)
        raw_delta = 2.2 * torch.tanh(self.res(inp))
        gate = ((t.abs().amax(dim=1, keepdim=True) - 0.02) / 0.04).clamp(0.0, 1.0)
        return gate * raw_delta


def load_residual_checkpoint(path: Path) -> ResidualDelta:
    ck = torch.load(path, map_location='cpu', weights_only=True)
    sd = ck['net'] if isinstance(ck, dict) and 'net' in ck else ck
    mapped = {}
    for prefix in ('actor.res.', 'res.'):
        mapped = {f'res.{k[len(prefix):]}': v for k, v in sd.items() if k.startswith(prefix)}
        if mapped:
            break
    if not mapped:
        raise RuntimeError(f'Could not find residual weights in {path}')
    net = ResidualDelta()
    net.load_state_dict(mapped, strict=True)
    net.eval().requires_grad_(False)
    for t in net.state_dict().values():
        if not torch.isfinite(t).all():
            raise RuntimeError(f'Nonfinite weight in {path}')
    return net


class HurdleTerrainSampler:
    """Exact 77-dim local height grid (9 sub-samples/cell) matching terrain_map.py."""
    def __init__(self, c):
        self.boxes = []
        w = c.half_w
        for y0, y1, z in c.stair_treads():
            self.boxes.append((c.L - w, c.L + w, y0, y1, z))
        for y in c.low_hurdles:
            self.boxes.append((-w, w, y - c.hurdle_thickness / 2, y + c.hurdle_thickness / 2, c.low_hurdle_height))
        if c.high_hurdle_height > 0:
            y = c.high_hurdle_y
            self.boxes.append((-w, w, y - c.hurdle_thickness / 2, y + c.hurdle_thickness / 2, c.high_hurdle_height))
        f = np.arange(-1, 10, dtype=np.float32) * 0.1
        l = np.arange(-3, 4, dtype=np.float32) * 0.1
        L, F = np.meshgrid(l, f, indexing='ij')
        sub = np.array([-0.04, 0.0, 0.04], dtype=np.float32)
        U, V = np.meshgrid(sub, sub, indexing='ij')
        self.f = F.reshape(-1, 1) + U.reshape(1, -1)  # (77, 9)
        self.l = L.reshape(-1, 1) + V.reshape(1, -1)  # (77, 9)

    def raw(self, pos: np.ndarray, yaw: float) -> np.ndarray:
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        x = pos[0] + cos_y * self.f - sin_y * self.l
        y = pos[1] + sin_y * self.f + cos_y * self.l
        h = np.zeros_like(x, dtype=np.float32)
        for x0, x1, y0, y1, z in self.boxes:
            hit = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            h = np.maximum(h, np.where(hit, z, 0.0).astype(np.float32))
        return h.max(axis=-1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    home = Path.home()
    p.add_argument('--assets', type=Path, default=home / 'k1_experiments/DEMO-LITE-03')
    p.add_argument('--onnx', type=Path, default=home / 'k1_experiments/BASELINE-POLICIES/k1_stairs.onnx')
    p.add_argument('--low-ckpt', type=Path, default=home / 'Downloads/K1_FINAL_NN10/best_20cm.pt')
    p.add_argument('--high-ckpt', type=Path, default=home / 'Downloads/K1_FINAL_NN10/best_35cm.pt')
    p.add_argument('--headless', action='store_true')
    p.add_argument('--record', type=Path, default=None, help='Save MP4 video directly via offscreen renderer + ffmpeg')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--cam-distance', type=float, default=3.8)
    p.add_argument('--cam-elevation', type=float, default=-32.0)
    p.add_argument('--cam-azimuth', type=float, default=205.0)
    p.add_argument('--seconds', type=float, default=180.0)
    p.add_argument('--fps', type=float, default=25.0)
    p.add_argument('--speed-scale', type=float, default=1.0)
    p.add_argument('--driver', help='Existing driver factory file.py:make_driver')
    p.add_argument('--stop-at-normal-line', action='store_true')
    p.add_argument('--spawn-seed', type=int, default=-1, help='Apply +-spawn-noise XY offset if >=0')
    p.add_argument('--spawn-noise', type=float, default=0.05)
    p.add_argument('--stop-at-bonus-line', action='store_true',
                   help='Stop after crossing the 35cm high-hurdle bonus finish line')
    a = p.parse_args()

    from k1_course import CourseCfg, CourseFollower, POLICY_TASK_ID
    from k1_course.controller import CourseState
    from mjlab.tasks.registry import load_rl_cfg
    clip = load_rl_cfg(POLICY_TASK_ID).clip_actions
    act_bound = min(4.0, float(clip)) if clip is not None else 4.0
    print(f'[CONFIG] clip_actions={clip} effective_bound={act_bound}', flush=True)

    c = CourseCfg()
    if a.driver:
        import sys
        from k1_course.policy import load_object
        target = a.driver.partition(':')[0]
        if target.endswith('.py'):
            sys.path.insert(0, str(Path(target).resolve().parent))
        driver = load_object(a.driver)(c, 0)
        print(f'[CONFIG] driver={a.driver}', flush=True)
    else:
        driver = CourseFollower(c, speed_scale=a.speed_scale)
    driver.reset()

    low_net = load_residual_checkpoint(a.low_ckpt)
    high_net = load_residual_checkpoint(a.high_ckpt)
    terrain = HurdleTerrainSampler(c)
    print(f'[CONFIG] Split_DualHurdle loaded: low={a.low_ckpt.name}, high={a.high_ckpt.name}', flush=True)

    model = mujoco.MjModel.from_binary_path(str(a.assets / 'course.mjb'))
    data = mujoco.MjData(model)
    with np.load(a.assets / 'initial_state.npz', allow_pickle=False) as z:
        initial = {k: z[k].copy() for k in z.files}
    decimation = round(DT / model.opt.timestep)
    ids = [mid(model, mujoco.mjtObj.mjOBJ_JOINT, 'robot/' + j) for j in JOINTS]
    qadr = np.asarray(model.jnt_qposadr)[ids]
    vadr = np.asarray(model.jnt_dofadr)[ids]
    aids = []
    for jid in ids:
        matches = np.flatnonzero(
            (model.actuator_trnid[:, 0] == jid) & (model.actuator_trntype == int(mujoco.mjtTrn.mjTRN_JOINT))
        )
        if len(matches) != 1:
            raise RuntimeError(f'Expected 1 actuator for joint {jid}')
        aids.append(int(matches[0]))

    base_jid = mid(model, mujoco.mjtObj.mjOBJ_JOINT, 'robot/floating_base_joint')
    ball_jid = mid(model, mujoco.mjtObj.mjOBJ_JOINT, 'ball/ball_joint')
    bq, lq = int(model.jnt_qposadr[base_jid]), int(model.jnt_qposadr[ball_jid])
    sensor = mid(model, mujoco.mjtObj.mjOBJ_SENSOR, 'robot/imu_ang_vel')
    sa = int(model.sensor_adr[sensor])

    default = initial['default_joint_pos'].reshape(23).astype(np.float32)
    default_vel = initial['default_joint_vel'].reshape(23).astype(np.float32)
    initial_obs = initial['sample_actor'].reshape(80).astype(np.float32)
    prev = initial_obs[57:80].copy()
    for k in ('qpos', 'qvel', 'ctrl', 'act', 'qacc_warmstart'):
        if k in initial:
            getattr(data, k)[:] = initial[k].reshape(-1)
    data.time = float(initial['time'].reshape(-1)[0])
    origin = data.qpos[bq:bq + 3].copy() - initial['default_root_state'].reshape(13)[:3]
    if a.spawn_seed >= 0:
        rng = np.random.default_rng(a.spawn_seed)
        dx, dy = rng.uniform(-a.spawn_noise, a.spawn_noise, size=2)
        data.qpos[bq] += dx
        data.qpos[bq + 1] += dy
        print(f'[SPAWN] seed={a.spawn_seed} dx={dx:+.4f} dy={dy:+.4f}', flush=True)
    mujoco.mj_forward(model, data)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(a.onnx), sess_options=options, providers=['CPUExecutionProvider'])
    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    def infer_base_raw(obs80: np.ndarray) -> np.ndarray:
        y = np.asarray(sess.run([out_name], {inp_name: obs80.reshape(1, 80).astype(np.float32)})[0],
                       dtype=np.float32).reshape(23)
        if not np.isfinite(y).all():
            raise RuntimeError('Nonfinite ONNX action')
        return y

    def pose():
        pos = data.qpos[bq:bq + 3] - origin
        mat = np.empty(9, dtype=np.float64)
        mujoco.mju_quat2Mat(mat, data.qpos[bq + 3:bq + 7])
        rot = mat.reshape(3, 3)
        gravity = -rot[2, :]
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        bp = data.qpos[lq:lq + 3] - origin
        return pos, gravity, yaw, bp

    def observe(cmd, phase):
        _, grav, _, _ = pose()
        return np.concatenate((
            data.sensordata[sa:sa + 3], grav, cmd, phase,
            data.qpos[qadr] - default, data.qvel[vadr] - default_vel, prev
        )).astype(np.float32)

    follower = driver
    for _ in range(8):
        if hasattr(follower, 'tasks') and hasattr(follower, 'k'):
            break
        nxt = getattr(follower, 'base', None) or getattr(follower, 'inner', None)
        if nxt is None or nxt is follower:
            break
        follower = nxt

    alpha = np.zeros(2, dtype=np.float32)  # [low, high]
    last_target = 'base'
    last_cmd = initial_obs[6:9].copy()
    nsteps = int(math.ceil(a.seconds / DT))
    step = 0
    fall = False
    mission_task = None
    goal_geometry_seen = False
    normal_line_crossed = False
    bonus_line_crossed = False

    def detect_target(task_k: int, x: float, y: float) -> str:
        if task_k >= 4 and abs(x) <= c.half_w + 0.35:
            if y <= c.high_hurdle_y + 1.2:
                return 'high'
            if y < min(c.low_hurdles) - 0.8:
                return 'base'
            if y <= max(c.low_hurdles) + 1.2:
                return 'low'
        return 'base'

    def should_stop() -> bool:
        if fall or step >= nsteps:
            return True
        if a.stop_at_normal_line and normal_line_crossed:
            return True
        if a.stop_at_bonus_line and bonus_line_crossed:
            return True
        return False

    def advance():
        nonlocal prev, last_cmd, step, fall, last_target
        nonlocal mission_task, goal_geometry_seen, normal_line_crossed, bonus_line_crossed
        pos, grav, yaw, bp = pose()
        state = CourseState(
            env_id=0, t=step * DT, dt=DT,
            x=float(pos[0]), y=float(pos[1]), z=float(pos[2]), yaw=yaw,
            ball_x=float(bp[0]), ball_y=float(bp[1]), lap_status='running', checkpoints=0,
        )
        cmd = np.asarray(driver.command(state), dtype=np.float32)
        task_now = int(follower.k)
        if task_now != mission_task:
            mission_task = task_now
            tname = type(follower.tasks[task_now]).__name__ if task_now < len(follower.tasks) else 'done'
            print(f'[MISSION] t={step*DT:.2f} task={task_now} name={tname} x={pos[0]:.3f} y={pos[1]:.3f}', flush=True)

        target = detect_target(task_now, float(pos[0]), float(pos[1]))
        if target != last_target:
            print(f'[SWITCH] t={step*DT:.2f} {last_target} -> {target} (x={pos[0]:.3f}, y={pos[1]:.3f})', flush=True)
            last_target = target
        for j, kind in enumerate(('low', 'high')):
            alpha[j] = min(1.0, alpha[j] + 0.125) if target == kind else max(0.0, alpha[j] - 0.125)

        before_y = float(pos[1])
        angle = 2 * math.pi * ((step * DT) % 0.6) / 0.6
        phase = (initial_obs[9:11] if step == 0 else
                 np.array([math.sin(angle), math.cos(angle)]) * (np.linalg.norm(last_cmd[:2]) + abs(last_cmd[2]) > 0.1))
        obs80 = observe(cmd, phase)

        base_raw = infer_base_raw(obs80)
        action = base_raw.copy()
        if alpha.any():
            h77 = terrain.raw(pos, yaw)
            x157 = torch.from_numpy(np.concatenate([obs80, h77]).reshape(1, 157))
            with torch.no_grad():
                if alpha[0] > 0.0:
                    spec_low = base_raw + low_net(x157).numpy().reshape(23)
                    action = action + alpha[0] * (spec_low - action)
                if alpha[1] > 0.0:
                    spec_high = base_raw + high_net(x157).numpy().reshape(23)
                    action = action + alpha[1] * (spec_high - action)
        action = np.clip(action, -act_bound, act_bound).astype(np.float32)

        data.ctrl[aids] = default + SCALE * action
        for _ in range(decimation):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

        prev = action.copy()
        last_cmd = cmd.copy()
        step += 1

        pos, grav, _, bp = pose()
        if not goal_geometry_seen and c.ball_scored(float(bp[0]), float(bp[1])):
            goal_geometry_seen = True
            print(f'[GOAL_GEOMETRY] t={step*DT:.2f} ball=({bp[0]:.3f}, {bp[1]:.3f})', flush=True)
        if (not normal_line_crossed and mission_task is not None and mission_task >= 4
                and before_y > c.lap_end_y >= float(pos[1]) and abs(float(pos[0])) <= c.half_w):
            normal_line_crossed = True
            print(f'[FINISH_LINE] t={step*DT:.2f} x={pos[0]:.3f} y={pos[1]:.3f} goal={goal_geometry_seen}', flush=True)
        if (not bonus_line_crossed and mission_task is not None and mission_task >= 4
                and before_y > c.bonus_finish_y >= float(pos[1]) and abs(float(pos[0])) <= c.half_w + 0.3):
            bonus_line_crossed = True
            print(f'[BONUS_35CM_PASSED] t={step*DT:.2f} x={pos[0]:.3f} y={pos[1]:.3f}', flush=True)

        tilt = math.degrees(math.acos(float(np.clip(-grav[2], -1, 1))))
        if tilt > 70.0 or pos[2] < 0.35:
            fall = True
        if step % 100 == 0 or fall:
            print(f'[STEP] sim={step*DT:.2f}s x={pos[0]:.3f} y={pos[1]:.3f} z={pos[2]:.3f} tilt={tilt:.1f} '
                  f'policy={last_target} alpha=({alpha[0]:.2f},{alpha[1]:.2f}) fall={fall}', flush=True)

    if a.record is not None:
        if not shutil.which('ffmpeg'):
            raise RuntimeError('ffmpeg가 설치되어 있지 않습니다. `sudo apt install -y ffmpeg` 실행 후 다시 시도하세요.')
        a.record.parent.mkdir(parents=True, exist_ok=True)
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, a.width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, a.height)
        renderer = mujoco.Renderer(model, height=a.height, width=a.width)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.distance = a.cam_distance
        cam.elevation = a.cam_elevation
        cam.azimuth = a.cam_azimuth
        stride = max(1, round((1.0 / a.fps) / DT))
        actual_fps = (1.0 / DT) / stride
        cmd_ff = [
            'ffmpeg', '-y', '-f', 'rawvideo', '-vcodec', 'rawvideo',
            '-pix_fmt', 'rgb24', '-s', f'{a.width}x{a.height}',
            '-r', f'{actual_fps:.4f}', '-i', '-',
            '-an', '-vcodec', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18',
            str(a.record),
        ]
        proc = subprocess.Popen(cmd_ff, stdin=subprocess.PIPE)
        frames = 0
        print(f'[RECORD] -> {a.record} ({a.width}x{a.height} @ {actual_fps:.1f}fps)', flush=True)
        try:
            while not should_stop():
                advance()
                if step % stride == 0 or should_stop():
                    cam.lookat[:] = data.qpos[bq:bq + 3]
                    renderer.update_scene(data, camera=cam)
                    proc.stdin.write(renderer.render().tobytes())
                    frames += 1
        finally:
            renderer.close()
            proc.stdin.close()
            proc.wait()
        print(f'[RECORD_DONE] frames={frames} sim={step*DT:.2f}s file={a.record}', flush=True)
    elif a.headless:
        while not should_stop():
            advance()
    else:
        import mujoco.viewer as mv
        with mv.launch_passive(model, data) as viewer:
            with viewer.lock():
                viewer.cam.distance = a.cam_distance
                viewer.cam.elevation = a.cam_elevation
                viewer.cam.azimuth = a.cam_azimuth
                viewer.cam.lookat[:] = data.qpos[bq:bq + 3]
            viewer.sync()
            wall_start = time.perf_counter()
            next_frame = wall_start
            while viewer.is_running() and not should_stop():
                advance()
                now = time.perf_counter()
                if now >= next_frame or should_stop():
                    with viewer.lock():
                        viewer.cam.lookat[:] = data.qpos[bq:bq + 3]
                    viewer.sync()
                    next_frame = now + 1.0 / a.fps
                remaining = wall_start + step * DT - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)

    print(f'[SUMMARY] sim={step*DT:.2f}s fall={fall} goal={goal_geometry_seen} '
          f'normal_finish={normal_line_crossed} bonus_35cm={bonus_line_crossed}', flush=True)


if __name__ == '__main__':
    main()
