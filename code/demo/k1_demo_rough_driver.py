import os
from k1_course.policy import load_object

class RoughDriver:
    def __init__(self, course, env_id):
        self.c = course
        self.base = load_object(
            os.environ["BASE_DRIVER"] + ":make_driver"
        )(course, env_id)

        self.scale = float(os.environ["K1_ROUGH_SCALE"])

        print(
            f"[ROUGH] scale={self.scale} "
            f"target_vx={0.4*self.scale:.2f}",
            flush=True
        )

    def reset(self):
        self.base.reset()

    def on_respawn(self):
        self.base.on_respawn()

    def command(self, s):
        vx, vy, wz = self.base.command(s)

        in_rough = (
            self.base.inner.k == 0
            and abs(s.y) <= self.c.half_w
            and self.c.rough_x0 - 0.5 <= s.x
            <= self.c.rough_x1 + 0.3
        )

        if in_rough:
            vx = vx * self.scale
            wz = wz * self.scale

        return float(vx), float(vy), float(wz)

def make_driver(course, env_id):
    return RoughDriver(course, env_id)
