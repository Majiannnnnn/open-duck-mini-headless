"""Optional internal setpoint dynamics shared by training and native simulation."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ServoProfile:
    max_velocity_rad_s: float
    max_acceleration_rad_s2: float

    def __post_init__(self):
        for value in (self.max_velocity_rad_s, self.max_acceleration_rad_s2):
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError("Servo limits must be finite positive numbers in SI units")

    def advance(self, xp, angle, velocity, target, dt):
        """Advance a single physics step, carrying velocity across control ticks."""
        dv = self.max_acceleration_rad_s2 * dt
        error = target - angle
        brake = xp.sqrt(2 * self.max_acceleration_rad_s2 * xp.abs(error) + (0.5 * dv)**2) - 0.5 * dv
        desired = xp.sign(error) * xp.minimum(self.max_velocity_rad_s, brake)
        velocity = velocity + xp.clip(desired - velocity, -dv, dv)
        return angle + dt * velocity, velocity
