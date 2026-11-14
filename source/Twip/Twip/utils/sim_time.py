# SPDX-License-Identifier: BSD-3-Clause

"""Builds a ROS 2 message timestamp from Isaac Sim's own simulation clock, not wall-clock time.

The RTX lidar's PointCloud2 (via isaacsim.ros2.bridge's writer) and Isaac-Sim-side OmniGraph
nodes (isaacsim.core.nodes.IsaacReadSimulationTime, used by joint_state_bridge.py /
clock_bridge.py) both stamp messages with simulation time, which starts near 0 each run -- not
wall-clock time. A plain rclpy node's `self.get_clock().now()` returns wall-clock time by
default, so mixing the two breaks any tf2-based message filter (e.g. pointcloud_to_laserscan):
it silently drops every message as "earlier than all the data in the transform cache", since
sim time and wall time never overlap. Verified against a live run.

Primary source: subscribes to /clock (published by clock_bridge.ClockBridge in the standalone
launcher, sourced from isaacsim.core.nodes.IsaacReadSimulationTime -- the same node used to
stamp the RTX lidar's own PointCloud2) and caches the latest value, rather than querying any
Isaac Sim internal "get current simulation time" API directly -- two were tried and both proved
unreliable in the standalone bootstrap (launch_twip_isaacsim.py, no gym/Isaac Lab env-stepping):
`isaacsim.core.simulation_manager.SimulationManager.get_simulation_time()` is stuck at 0.0 for
the whole run there (it's driven by IsaacLab's own env-stepping, which that script never
invokes -- see its import-order comment for how isaaclab_physx silently replaces
SimulationManager with its own PhysxManager); `omni.timeline.get_timeline_interface().
get_current_time()` does advance, but at a genuinely different *rate* than the RTX lidar's own
Fabric-frame-time-based clock (verified empirically: the gap between the two grows roughly
linearly over a run, not a fixed offset -- no transform_tolerance value would compensate).
Reading /clock itself sidesteps needing to find the "correct" internal accessor at all:
whatever the lidar's writer actually uses, /clock (via that same IsaacReadSimulationTime node)
is verified consistent with it by construction.

Fallback: the gym-based scripts/skrl/play_*.py scripts don't publish /clock (no ClockBridge
there) but *do* run through Isaac Lab's own env-stepping, where SimulationManager.
get_simulation_time() is plausibly correctly tracked (unlike the standalone bootstrap above) --
so if no /clock message has been received yet, this falls back to that instead of reporting a
stuck 0.0 forever.

Must call `pump()` once per control-loop iteration (e.g. alongside teleop.spin()) before
relying on a fresh `stamp_now()` value in the standalone script -- it just processes the one
queued /clock subscription, non-blocking, cheap. Harmless no-op if nothing is publishing
/clock (the gym-based scripts): pump() will simply never receive anything, and stamp_now()
keeps using the fallback.
"""

from builtin_interfaces.msg import Time

_clock_node = None
# Own executor rather than rclpy.spin_once(node): the global one is shared with every other
# node in the process (e.g. teleop's /cmd_vel subscriber), and this node's constantly-ready
# /clock subscription starves them of delivery. See TWIP-ROS2 twip_isaacsim_bridge (include/teleop.py).
_clock_executor = None
_latest_sim_time = 0.0
_received_clock = False


def _ensure_clock_subscriber() -> None:
    global _clock_node, _clock_executor
    if _clock_node is not None:
        return

    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rosgraph_msgs.msg import Clock

    if not rclpy.ok():
        rclpy.init()

    def _on_clock(msg: Clock) -> None:
        global _latest_sim_time, _received_clock
        _latest_sim_time = msg.clock.sec + msg.clock.nanosec * 1e-9
        _received_clock = True

    node = Node("twip_sim_clock_reader")
    node.create_subscription(Clock, "/clock", _on_clock, 1)
    _clock_executor = SingleThreadedExecutor()
    _clock_executor.add_node(node)
    _clock_node = node


def pump() -> None:
    """Process any pending /clock messages. Call once per control step, before any bridge's
    publish()/broadcast() call that needs a fresh stamp_now() value this step. No-op (beyond
    the one-time subscriber setup) if nothing publishes /clock.
    """
    _ensure_clock_subscriber()
    _clock_executor.spin_once(timeout_sec=0.0)


def stamp_now() -> Time:
    """Returns a builtin_interfaces/Time stamp: the latest /clock value seen by pump(), or
    (if /clock has never been received) SimulationManager.get_simulation_time() as a fallback.
    """
    _ensure_clock_subscriber()

    if _received_clock:
        sim_time = _latest_sim_time
    else:
        from isaacsim.core.simulation_manager import SimulationManager

        sim_time = SimulationManager.get_simulation_time()

    sec = int(sim_time)
    nanosec = int(round((sim_time - sec) * 1e9))
    return Time(sec=sec, nanosec=nanosec)
