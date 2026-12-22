"""Selective peer stopping forecasts for the encoded-footprint MPC model."""
import numpy as np


def stopping_tube(peer):
    """Contain the recorded centre polyline prefix and its enclosing disks.

    The hypothesis permits stopping anywhere along that nominal prefix. It
    uses the nominal path and does not provide a bound for arbitrary turns.
    Preserve the current ellipse exactly, including its orientation.
    """
    centers = np.asarray(peer['prediction_centers'], float)
    count = len(centers)
    axes = np.asarray(peer.get('prediction_axes', np.tile([peer['a'], peer['b']], (count, 1))), float)
    angles = np.asarray(peer.get('prediction_angles', np.full(count, peer['theta'])), float).copy()
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(centers, axis=0), axis=1))]
    mid = distance / 2
    # Arc-length interpolation gives a centre at most half the prefix length
    # from any point of that polyline (including its intermediate segments).
    result_centers = np.column_stack([np.interp(mid, distance, centers[:, k]) for k in range(2)])
    radii = np.maximum.accumulate(axes.max(axis=1)) + mid
    result_axes = np.repeat(radii[:, None], 2, axis=1)
    result_centers[0] = centers[0]
    result_axes[0] = axes[0]
    angles[1:] = 0.
    return dict(peer, prediction_centers=result_centers, prediction_axes=result_axes,
                prediction_angles=angles, peer_braking_tube=True)


def adapt_peer_predictions(state, measured_velocity, previous_control, obstacles, config, memory):
    """Use stopping-distance proximity to select the braking hypothesis.

    The constants are engineering choices derived from recorded response,
    not certified hardware braking or uncertainty bounds.
    """
    if not config.get('peer_braking_prediction', False):
        return obstacles, []
    if config.get('body_margin_encoding') != 'outer_ellipse' or config['margin'] != 0.:
        raise ValueError('Peer braking forecast requires the encoded footprint model')
    state = np.asarray(state, float)
    speeds = [float(measured_velocity[0]), float(previous_control[0])]
    if not np.isfinite(state).all() or not np.isfinite(speeds).all():
        raise ValueError('Nonfinite peer braking input')
    heading = np.array([np.cos(state[2]), np.sin(state[2])])
    decel = config.get('peer_braking_deceleration', .4)
    reaction = config.get('peer_braking_reaction', .125)
    clearance = config.get('peer_braking_clearance', .04)
    release = config.get('peer_braking_release', .03)
    if not np.isfinite([decel, reaction, clearance, release]).all() or decel <= 0 or min(reaction, clearance, release) < 0:
        raise ValueError('Invalid peer braking forecast configuration')
    results, reports, next_memory = [], [], {}
    for peer in obstacles:
        if not peer.get('peer', False):
            results.append(peer)
            continue
        if peer.get('body_margin_encoded') != config.get('body_radius'):
            raise ValueError('Peer stopping forecast requires a single encoded body margin')
        relative = np.asarray(peer['center'], float) - state[:2]
        radius = max(peer['a'], peer['b'])
        gap = float(np.linalg.norm(relative) - radius)
        centers = np.asarray(peer['prediction_centers'], float)
        peer_velocity = (centers[1] - centers[0]) / config['dt']
        old_sign = memory.get(peer['name'])
        probes = []
        for sign in (-1., 1.):
            speed = max(0., *(sign * v for v in speeds))
            forward = sign * heading
            along = float(relative @ forward)
            if speed < .03 or along <= 0.:
                continue
            # This mechanism addresses a following robot. Other encounter
            # directions continue to use their existing predictive model.
            continuing = config.get('peer_conflict_window',False) and old_sign == sign
            if not continuing and (np.linalg.norm(peer_velocity) < .02
                    or peer_velocity @ forward < .5 * np.linalg.norm(peer_velocity)):
                continue
            distance = speed * reaction + speed * speed / (2 * decel)
            separation = float(np.linalg.norm(relative - np.clip(along, 0., distance) * forward) - radius)
            probes.append((separation, sign, distance))
        closest, sign, stopping_distance = min(probes, default=(float('inf'), 0., 0.))
        held = (old_sign is not None and relative @ (old_sign * heading) > 0.
                and (closest <= clearance + release or gap <= clearance + release))
        # Keep the original recovery representation after entering h<0.
        active = gap >= 0. and (closest <= clearance or held)
        if active:
            next_memory[peer['name']] = sign if closest <= clearance else old_sign
        adapted = stopping_tube(peer) if active else peer
        if active:
            adapted['peer_braking_nominal_centers'] = centers.copy()
            adapted['peer_braking_nominal_axes'] = np.asarray(peer.get(
                'prediction_axes', np.tile([peer['a'], peer['b']], (len(centers), 1))), float).copy()
            adapted['peer_braking_source_stamp'] = peer.get('coordination_stamp')
        results.append(adapted)
        reports.append(dict(peer=peer['name'], active=bool(active), held=bool(held),
                            current_circle_gap=gap, stopping_probe_gap=None if not probes else closest,
                            stopping_distance=stopping_distance, measured_v=speeds[0], previous_v=speeds[1]))
    memory.clear()
    memory.update(next_memory)
    return results, reports
