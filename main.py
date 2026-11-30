import numpy as np

from config import NUM_STEPS, DEFAULT_NOISE_CFG
from simulator import generate_map, DroneSimulator, wrap_angle
from filter import ParticleFilter
from visualizer import DroneVisualizer

# вычисление ошибки позиции в метрах и курса в градусах
def compute_errors(true_state: np.ndarray, est_state: np.ndarray) -> tuple[float, float]:
    tx, ty, _, tyaw = true_state # ai
    ex, ey, _, eyaw = est_state # ai

    err_pos = float(np.hypot(tx - ex, ty - ey))
    err_yaw = float(np.degrees(abs(wrap_angle(tyaw - eyaw))))
    
    return err_pos, err_yaw

# выполняется шаг t = 0: стартовый замер, спавн облака частиц и делается первичную оценку
def initialize_filter(
    pf: ParticleFilter,
    sim: DroneSimulator,
    rng: np.random.Generator, # ai
) -> np.ndarray:
    lidar_0, start_yaw = sim.get_initial_measurement() # первый замер лидара, также получаем начальный курс
    pf.initialize(start_yaw=start_yaw, rng=rng)
    pf.update_weights(lidar_0)

    # оценка снимается до resample, пока веса ещё не сброшены в 1/N
    est_state = pf.get_estimate()

    pf.resample(rng=rng)
    
    return est_state

# выполняется один такт полёта (шаг симулятора и полный цикл фильтра частиц)
def step_filter(
    pf: ParticleFilter,
    sim: DroneSimulator,
    rng: np.random.Generator, # ai
) -> np.ndarray:
    lidar_ranges, measured_dist, measured_dyaw = sim.step()

    pf.predict(measured_dyaw=measured_dyaw, measured_dist=measured_dist, rng=rng)
    pf.update_weights(lidar_ranges)

    est_state = pf.get_estimate()
    pf.resample(rng=rng)
    
    return est_state

# считает метрики, печатает прогресс в консоль и обновляет визуализацию
def record_telemetry(
    step: int,
    total_steps: int,
    true_state: np.ndarray,
    est_state: np.ndarray,
    particles: np.ndarray,
    pos_errors: list[float],
    yaw_errors_deg: list[float],
    vis: DroneVisualizer | None, # ai
    vis_every: int, # ai
    log_every: int = 10, # ai
):
    err_pos, err_yaw = compute_errors(true_state, est_state)
    pos_errors.append(err_pos)
    yaw_errors_deg.append(err_yaw)

    if step > 0 and (step % log_every == 0 or step == total_steps):
        print(
            f"Шаг {step:4d}/{total_steps} | "
            f"Ошибка позиции: {err_pos:7.2f} м | "
            f"Ошибка курса: {err_yaw:5.2f} град"
        )

    if vis is not None and (step == 0 or step % vis_every == 0 or step == total_steps): # ai
        vis.update(true_state, est_state=est_state, particles=particles, step=step)


def run_simulation(
    route_name: str = "snake",
    noise_cfg: dict = DEFAULT_NOISE_CFG,
    seed: int | None = None, # ai
    visualize: bool = True, # ai
    vis_every: int = 20, # ai 
) -> dict[str, list[float]]:
    
    # инициализация окружения и модулей
    height_map = generate_map()
    sim = DroneSimulator(height_map, route_name=route_name, noise_cfg=noise_cfg, seed=seed)
    pf = ParticleFilter(height_map)
    pf_rng = np.random.default_rng(seed) # ai
    vis = DroneVisualizer(height_map) if visualize else None # ai

    pos_errors: list[float] = []
    yaw_errors_deg: list[float] = []

    # нулевой такт (t = 0)
    est_state = initialize_filter(pf, sim, pf_rng)
    record_telemetry(
        step=0,
        total_steps=NUM_STEPS,
        true_state=sim.get_true_state(),
        est_state=est_state,
        particles=pf.particles,
        pos_errors=pos_errors,
        yaw_errors_deg=yaw_errors_deg,
        vis=vis, # ai
        vis_every=vis_every, # ai
    )

    # основной цикл полёта (t = 1..NUM_STEPS)
    for step in range(1, NUM_STEPS + 1):
        est_state = step_filter(pf, sim, pf_rng)
        record_telemetry(
            step=step,
            total_steps=NUM_STEPS,
            true_state=sim.get_true_state(),
            est_state=est_state,
            particles=pf.particles,
            pos_errors=pos_errors,
            yaw_errors_deg=yaw_errors_deg,
            vis=vis, # ai
            vis_every=vis_every, # ai
        )

    if vis is not None: # ai
        vis.finish()

    return {
        "pos_errors": pos_errors,
        "yaw_errors_deg": yaw_errors_deg,
    }

if __name__ == "__main__": # ai
    run_simulation(
        route_name="snake",
        noise_cfg=DEFAULT_NOISE_CFG,
        seed=None,
        visualize=True,
        vis_every=10,
    )