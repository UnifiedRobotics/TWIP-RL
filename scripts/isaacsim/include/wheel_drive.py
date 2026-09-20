# SPDX-License-Identifier: BSD-3-Clause

"""Wraps the Twip robot's two wheel joints for reading joint state and applying
policy-commanded velocity targets, using isaacsim.core.experimental.prims.Articulation.

Must only be imported after a SimulationApp has been constructed.
"""

import numpy as np
from isaacsim.core.experimental.prims import Articulation

# Order must match twip_env_cfg.py's JointVelocityActionCfg joint_names, so action indices
# line up with training.
WHEEL_JOINT_NAMES = ["left_wheel_joint", "right_wheel_joint"]


class WheelDrive:
    def __init__(
        self,
        prim_path: str,
        *,
        action_scale: float = 30.0,
        damping: float = 10.0,
        max_effort: float = 6.0,
        max_velocity: float = 30.0,
    ):
        self.action_scale = action_scale
        self.robot = Articulation(prim_path)
        self._dof_indices = self.robot.get_dof_indices(WHEEL_JOINT_NAMES)

        # Matches TWIP_CFG's ImplicitActuatorCfg (twip_articu_cfg.py): a velocity-only servo
        # (stiffness=0).
        self.robot.set_dof_gains(stiffnesses=0.0, dampings=damping, dof_indices=self._dof_indices)
        self.robot.set_dof_max_efforts(max_effort, dof_indices=self._dof_indices)
        self.robot.set_dof_max_velocities(max_velocity, dof_indices=self._dof_indices)

    def get_joint_state(self):
        """Returns (positions, velocities) as numpy arrays for [left_wheel_joint,
        right_wheel_joint], matching mdp.joint_pos/mdp.joint_vel's observation order.
        """
        positions = np.asarray(self.robot.get_dof_positions(dof_indices=self._dof_indices))
        velocities = np.asarray(self.robot.get_dof_velocities(dof_indices=self._dof_indices))
        return positions, velocities

    def apply_action(self, action) -> None:
        """action: length-2 [left_wheel, right_wheel] raw policy output, scaled by
        action_scale before being applied as velocity targets.
        """
        velocity_targets = [float(action[0]) * self.action_scale, float(action[1]) * self.action_scale]
        self.robot.set_dof_velocity_targets(velocity_targets, dof_indices=self._dof_indices)
