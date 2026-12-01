import numpy as np

from config import NUM_STEPS, DEFAULT_NOISE_CFG
from simulator import generate_map, DroneSimulator
from filter import ParticleFilter
from visualizer import DroneVisualizer


def run_simulation(
    route_name: str = "straight",
    noise_cfg: dict = DEFAULT_NOISE_CFG,
    seed: int | None = None,
    visualize: bool = True,
    vis_every: int = 1,
):
    height_map = generate_map()
    sim = DroneSimulator(height_map, route_name=route_name, noise_cfg=noise_cfg, seed=seed)
    pf = ParticleFilter(height_map)
    rng = np.random.default_rng(seed)
    vis = DroneVisualizer(height_map, sim=sim) if visualize else None

    # шаг t = 0
    lidar_0, start_yaw = sim.get_initial_measurement()
    pf.initialize(start_yaw=start_yaw, rng=rng)
    pf.update_weights(lidar_0)
    est_state = pf.get_estimate()

    if vis is not None:
        vis.update(
            est_state=est_state,
            particles=pf.particles,
            step=0,
        )

    pf.resample()

    # основной цикл полёта (t = 1..NUM_STEPS)
    for step in range(1, NUM_STEPS + 1):
        lidar_ranges, measured_dist, measured_dyaw = sim.step()

        pf.predict(measured_dyaw=measured_dyaw, measured_dist=measured_dist, rng=rng)
        pf.update_weights(lidar_ranges)
        est_state = pf.get_estimate()

        if vis is not None and (step % vis_every == 0 or step == NUM_STEPS):
            vis.update(
                est_state=est_state,
                particles=pf.particles,
                step=step,
            )

        pf.resample()

    if vis is not None:
        vis.finish()

    return {
        "pos_errors": pos_errors,
        "yaw_errors_deg": yaw_errors_deg,
    }

if __name__ == "__main__":
    run_simulation()