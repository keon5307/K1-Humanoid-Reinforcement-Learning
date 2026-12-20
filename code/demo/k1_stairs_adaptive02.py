"""XP-TERRAIN-02: platform-local speed boost with optional pose gating.
Run with k1_terrain_diag01.py and K1_SOCCER_OFFSET=0.06.
Modes: reference, platform, adaptive. Original course and PPO unchanged.
"""
from __future__ import annotations
import math
import os
from k1_soccer_alignment02 import Driver as SoccerDriver

def smooth(u):
    u = max(0.0, min(1.0, float(u)))
    return u*u*(3.0-2.0*u)

def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))

def speed_weight(c, s, mode):
    if mode == "reference":
        return 0.0
    if abs(s.x-c.L) > c.half_w or s.checkpoints != 1:
        return 0.0
    a,b = c.stairs_top_y
    # Root-position approximation; retain margins at both raised edges.
    spatial = smooth((s.y-a-0.35)/0.25)*smooth((b-0.40-s.y)/0.25)
    if mode == "platform":
        return spatial
    heading = abs(wrap(s.yaw-math.pi/2))
    lateral = abs(s.x-c.L)
    return spatial*smooth((math.radians(25)-heading)/math.radians(15))*smooth((0.25-lateral)/0.15)

class Driver(SoccerDriver):
    def __init__(self,c,env_id):
        super().__init__(c,env_id)
        self.mode = os.environ.get("K1_STAIRS_MODE","reference")
        if self.mode not in ("reference","platform","adaptive"):
            raise ValueError("Unknown K1_STAIRS_MODE")
        if env_id == 0:
            print(f"[STAIRS02] mode={self.mode} platform={c.stairs_top_y} max_vx=0.45",flush=True)
    def command(self,s):
        cmd = super().command(s)
        if self.inner.k != 0 or self.mode == "reference":
            return cmd
        vx,vy,wz = cmd
        # Do not accelerate the baseline's turn-in-place or slowed commands.
        if vx < 0.299 or vx > 0.301:
            return cmd
        w = speed_weight(self.c,s,self.mode)
        if w <= 0.0:
            return cmd
        # Preserve commanded curvature when boosting speed.
        # Cap the boost if needed rather than saturating yaw independently.
        scale = 1.0+0.5*w
        if abs(wz) > 1e-9:
            scale = min(scale,1.0/abs(wz))
        if scale <= 1.0:
            return cmd
        return float(vx*scale), float(vy), float(wz*scale)

def make_driver(course,env_id):
    return Driver(course,env_id)
