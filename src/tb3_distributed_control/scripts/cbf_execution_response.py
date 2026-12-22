"""Vectorized empirical differential-drive response for local feasibility tests."""
import numpy as np


def wheel_targets(controls, separation=.16):
    controls = np.asarray(controls, float)
    return controls[..., 0, None] + controls[..., 1, None] * np.array([-separation/2, separation/2])


def wheel_transition(wheels, target, duration, tau, rate):
    """Exact speed/integral for the scalar rate-limited first-order model."""
    error = target - wheels
    magnitude = np.abs(error)
    direction = np.sign(error)
    linear_time = np.minimum(duration, np.maximum(0., (magnitude-rate*tau)/rate))
    remaining = duration-linear_time
    after_linear = wheels + direction*rate*linear_time
    remaining_error = target-after_linear
    factor = -np.expm1(-remaining/tau)
    after = after_linear + remaining_error*factor
    integral = ((wheels+after_linear)*linear_time/2
                + target*remaining - remaining_error*tau*factor)
    return after, integral


def execution_step(poses, wheels, previous, commands, dt, config):
    """Integrate the two delayed target segments using mean wheel displacement.

    Wheel speed and displacement are analytic for the empirical response.
    Pose uses a constant-curvature approximation per segment, and remains
    an empirical prediction rather than a certified plant bound.
    """
    poses = np.asarray(poses,float).copy()
    wheels = np.asarray(wheels,float).copy()
    tau = config.get('execution_response_tau',.06)
    rate = config.get('execution_response_rate',.4)
    delay = min(dt,config.get('execution_response_delay',.025))
    separation = config.get('execution_wheel_separation',.16)
    for target,duration in ((wheel_targets(previous,separation),delay),
                            (wheel_targets(commands,separation),dt-delay)):
        if duration <= 0:
            continue
        wheels, displacement = wheel_transition(wheels,target,duration,tau,rate)
        distance = displacement.mean(axis=-1)
        half_turn = (displacement[...,1]-displacement[...,0])/(2*separation)
        poses[..., :2] += (distance*np.sinc(half_turn/np.pi))[...,None] * np.stack(
            (np.cos(poses[...,2]+half_turn),np.sin(poses[...,2]+half_turn)),axis=-1)
        poses[...,2] += 2*half_turn
    return poses,wheels


def execution_rollout(state, measured_velocity, previous, controls, config):
    pose = np.asarray(state,float)
    wheels = wheel_targets(measured_velocity,config.get('execution_wheel_separation',.16))
    last = np.asarray(previous,float)
    result = [pose.copy()]
    for command in np.asarray(controls,float):
        pose,wheels = execution_step(pose,wheels,last,command,config['dt'],config)
        result.append(pose.copy())
        last=command
    return np.asarray(result)
