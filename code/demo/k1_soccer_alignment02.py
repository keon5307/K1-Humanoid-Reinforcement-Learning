"""XP-SOCCER-02: screen a signed lateral alignment offset (course x, metres).
K1_SOCCER_OFFSET=0|-.06|.06; K1_SOCCER_TRACE=<fresh directory>.
Offset is shared by final approach and the parallel push reference line.
Keep official push speed, heading direction, stop condition, remaining tasks,
policy, course and referee. Trace six seconds after exiting PushTask.
"""
from __future__ import annotations
import atexit
import csv
import os
from pathlib import Path
import numpy as np
from k1_course.follower import CourseFollower, PoseTask, PushTask

class OffsetPose(PoseTask):
    def __init__(self, old, offset):
        super().__init__(float(old.target[0]), float(old.target[1]), old.yaw,
                         tol=old.tol, yaw_tol=old.yaw_tol, v_max=old.v_max,
                         v_min=old.v_min, timeout=old.timeout, x_from_ball=False)
        self.offset = offset
    def command(self, s):
        self.target[0] = s.ball_x + self.offset
        return super().command(s)

class OffsetPush(PushTask):
    def __init__(self, old, offset):
        super().__init__(tuple(old.target), old.y_end, old.speed)
        self.offset = offset
    def command(self, s):
        if s.y >= self.y_end:
            return None
        if self.origin is None:
            b = np.array([s.ball_x, s.ball_y], dtype=float)
            d = self.target - b
            self.dir = d / max(np.linalg.norm(d), 1e-6)
            # Translate the reference line along course x, without changing
            # the original ball-to-goal heading or forward speed.
            self.origin = b + np.array([self.offset, 0.0])
        return super().command(s)

FIELDS = ['env_id','t','task_before','task','offset_m','x','y','yaw',
          'ball_x','ball_y','goal_geometry','checkpoints','cmd_vx','cmd_vy','cmd_wz',
          'line_origin_x','line_origin_y','line_dir_x','line_dir_y','release_t']

class Driver:
    def __init__(self, c, env_id):
        self.c, self.env_id = c, env_id
        self.offset = float(os.environ.get('K1_SOCCER_OFFSET','0'))
        if not np.isfinite(self.offset) or abs(self.offset) > .10:
            raise ValueError('offset must be finite and within +/-0.10 m')
        self.inner = CourseFollower(c)
        if not isinstance(self.inner.tasks[2], PoseTask) or not isinstance(self.inner.tasks[3], PushTask):
            raise RuntimeError('Unexpected task layout')
        if self.offset != 0.0:
            self.inner.tasks[2] = OffsetPose(self.inner.tasks[2], self.offset)
            self.inner.tasks[3] = OffsetPush(self.inner.tasks[3], self.offset)
        self.push = self.inner.tasks[3]
        out = Path(os.environ['K1_SOCCER_TRACE'])
        out.mkdir(parents=True, exist_ok=True)
        self.f = (out / f'env_{env_id:03d}.csv').open('x', newline='')
        self.w = csv.writer(self.f)
        self.w.writerow(FIELDS)
        atexit.register(self.f.close)
        self.reset()
    def reset(self):
        self.inner.reset()
        self.release_t = None
        self.counter = 0
        self.last_k = None
    def on_respawn(self):
        self.inner.on_respawn()
    def command(self, s):
        before = self.inner.k
        cmd = self.inner.command(s)
        after = self.inner.k
        if before <= 3 and after >= 4 and self.release_t is None:
            self.release_t = s.t
        near_ball = s.y >= self.c.top_y0 and s.x <= self.c.ball_x+1.5
        relevant = (before in (1,2,3) or after in (1,2,3)
                    or (after == 0 and near_ball)
                    or (self.release_t is not None and 0 <= s.t-self.release_t <= 6.0))
        if relevant:
            self.counter += 1
            if self.counter % 5 == 1 or before != after or after != self.last_k:
                origin = self.push.origin
                line = (*origin, *self.push.dir) if origin is not None else ('','','','')
                self.w.writerow([self.env_id, s.t, before, after, self.offset,
                                 s.x,s.y,s.yaw,s.ball_x,s.ball_y,
                                 int(self.c.ball_scored(s.ball_x,s.ball_y)),s.checkpoints,
                                 *cmd,*line,self.release_t if self.release_t is not None else ''])
            if self.counter % 50 == 0 or before != after:
                self.f.flush()
        self.last_k = after
        return cmd

def make_driver(course, env_id):
    d = Driver(course, env_id)
    if env_id == 0:
        print(f'[SOCCER02] lateral alignment offset={d.offset:+.3f} m', flush=True)
    return d
