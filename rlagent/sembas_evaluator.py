"""
sembas_evaluator.py — Deterministic black-box evaluator for SEMBAS.

SEMBAS sends n-dimensional scenario vectors and needs a callable that maps
each vector to a binary PASS/FAIL label, returning the same label every time
for the same input.  This module wraps CarlosGymEnv + a pre-trained SB3 PPO
policy into exactly that interface.

Determinism strategy
--------------------
CarlosGymEnv is non-deterministic by default because:
  1. __init__ places obstacles at random lateral offsets (uses random/np.random).
  2. reset() calls sim_random_reset(), which draws longitude, latitude,
     dir_angle_offset, and initial speed from random/np.random.

We achieve determinism by:
  1. Passing seed= to CarlosGymEnv.__init__ — seeds RNG before obstacle
     placement, so the same (seed, lane_width, num_obstacles) triple always
     produces the same obstacle layout.
  2. Passing seed= to env.reset() — re-seeds RNG before sim_random_reset(),
     so start position and heading are always identical.
  3. Explicitly overriding vehicle.speed_fps after reset — sim_random_reset()
     draws a random speed even with a fixed seed (its draw consumes RNG state
     that shifts with each call); pinning speed independently makes it an
     orthogonal axis of the scenario space.

Usage
-----
    evaluator = ScenarioEvaluator("checkpoints/ppo_Stage3_Hard_282272_steps")
    result = evaluator.evaluate(lane_width_ft=12, num_obstacles=6,
                                initial_speed_mph=30)  # True = PASS
    result = evaluator.evaluate_vector(np.array([0.5, 0.5, 0.3]))  # normalised
"""

import os
import numpy as np
from stable_baselines3 import PPO

from rlagent.carlos_gym_env import CarlosGymEnv


class ScenarioEvaluator:
    """
    Deterministic wrapper around CarlosGymEnv for SEMBAS boundary exploration.

    Each call to evaluate() creates a fresh env, seeds it, fixes the initial
    vehicle speed, runs one full episode with a deterministic policy, and
    returns a binary pass/fail label.  The same (scenario, seed) pair always
    returns the same label.
    """

    def __init__(self, model_path: str, seed: int = 42):
        """
        Parameters
        ----------
        model_path : str
            Path to a pre-trained SB3 PPO checkpoint (.zip).  The .zip
            extension is optional; SB3 appends it automatically if absent.
        seed : int
            Master RNG seed applied at the start of every evaluate() call.
            Changing it shifts all labels uniformly (useful for robustness
            checks) while preserving within-seed determinism.
        """
        self.seed = seed
        # Load model once; reuse across all evaluate() calls to avoid the
        # overhead of reading and deserialising the .zip on every query.
        self.model = PPO.load(model_path)

    # ──────────────────────────────────────────────────────────────────────
    def evaluate(
        self,
        lane_width_ft: float,
        num_obstacles: float,
        initial_speed_mph: float,
    ) -> bool:
        """
        Run one deterministic episode and return pass/fail.

        A fresh CarlosGymEnv is created for each call so that obstacle layout,
        start position, and speed are all controlled by the caller rather than
        carried over from a previous episode.

        Parameters
        ----------
        lane_width_ft : float
            Lane width in feet.  Rounded to the nearest integer before being
            passed to CarlosGymEnv (the env stores it as an integer).
            Nominal range: [10, 14] ft.
        num_obstacles : float
            Number of static obstacles placed in the lane.  Rounded to the
            nearest integer.  Nominal range: [4, 10].
        initial_speed_mph : float
            Vehicle speed at episode start in mph.  Overrides the random speed
            that sim_random_reset() would otherwise choose.
            Nominal range: [10, 75] mph.

        Returns
        -------
        bool
            True  = PASS: agent survived all max_steps (200) without failure.
            False = FAIL: episode ended early due to collision, lane violation,
                          or vehicle stopping.
        """
        lane_width = int(round(lane_width_ft))
        n_obs = int(round(num_obstacles))

        # Create a fresh env.  Passing seed= here ensures that the two
        # random.choice() calls inside __init__ (lateral offsets and radii for
        # obstacle placement) are seeded before they execute, making the
        # obstacle layout identical for every call with the same parameters.
        env = CarlosGymEnv(
            seed=self.seed,
            lane_width_ft=lane_width,
            num_obstacles=n_obs,
        )

        # env.reset() re-seeds random/np.random then calls sim_random_reset(),
        # which draws longitude, latitude, dir_angle_offset, and an initial
        # speed from the RNG.  Same seed → identical start pose every time.
        obs, _ = env.reset(seed=self.seed)

        # sim_random_reset() chose a random speed from [10, 75] mph.
        # Override it with the caller-specified speed so that initial_speed
        # is an independent, controllable axis of the scenario space.
        # vehicle.speed_fps is the live attribute read by update_sim_status()
        # on the very first step, so setting it here takes effect immediately.
        env.vehicle.speed_fps = env.vehicle.mph_to_fps(
            float(np.clip(initial_speed_mph, 0.1, 150.0))
        )

        # Run episode.  deterministic=True removes stochastic policy noise so
        # the action sequence is fully determined by the observation sequence,
        # which is itself deterministic given the seeded env state above.
        terminated = truncated = False
        while not (terminated or truncated):
            action, _ = self.model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)

        env.close()

        # terminated = safety event (FAIL); truncated = max_steps reached (PASS)
        return bool(truncated)

    # ──────────────────────────────────────────────────────────────────────
    def evaluate_vector(self, x: np.ndarray) -> bool:
        """
        Evaluate a normalised scenario point from the [0, 1]^3 SEMBAS space.

        SEMBAS operates in a unit hypercube; this method denormalises each
        coordinate to its physical range before calling evaluate().

        Denormalisation mapping
        -----------------------
        x[0] → lane_width_ft  = 10 + x[0] * 4        range [10, 14] ft
        x[1] → num_obstacles  = round(4 + x[1] * 6)  range [4, 10]
        x[2] → initial_speed  = 10 + x[2] * 65       range [10, 75] mph

        Parameters
        ----------
        x : np.ndarray, shape (3,)
            Normalised scenario coordinates, each in [0, 1].

        Returns
        -------
        bool
            True = PASS, False = FAIL (see evaluate()).
        """
        lane_width    = 10.0 + float(x[0]) * 4.0
        num_obstacles = 4.0  + float(x[1]) * 6.0
        speed         = 10.0 + float(x[2]) * 65.0
        return self.evaluate(lane_width, num_obstacles, speed)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Locate the PPO Stage 3 Hard checkpoint relative to this file.
    # Directory layout assumed:
    #   <project_root>/rlagent/sembas_evaluator.py   ← __file__
    #   <project_root>/checkpoints/ppo_Stage3_Hard_282272_steps.zip
    _ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODEL_PATH = os.path.join(_ROOT, "checkpoints", "ppo_Stage3_Hard_282272_steps")

    print(f"Loading model: {MODEL_PATH}")
    evaluator = ScenarioEvaluator(MODEL_PATH, seed=42)

    # 3×3×3 grid sweep over the normalised scenario space.
    # Each axis samples [0.0, 0.5, 1.0] → [min, mid, max] of each parameter:
    #   lane_width : 10 ft,  12 ft,  14 ft
    #   num_obs    :  4 obs,  7 obs, 10 obs
    #   speed      : 10 mph, 42.5 mph, 75 mph
    grid = [0.0, 0.5, 1.0]
    labels = []

    print(f"\n{'='*65}")
    print(f"{'SEMBAS Grid Sweep  —  3×3×3 normalised scenario space':^65}")
    print(f"{'='*65}")
    print(f"  {'lane_width':>10}  {'obstacles':>9}  {'speed_mph':>9}  {'result':>6}")
    print(f"  {'-'*10}  {'-'*9}  {'-'*9}  {'-'*6}")

    for xi in grid:
        for xj in grid:
            for xk in grid:
                x = np.array([xi, xj, xk])
                label = evaluator.evaluate_vector(x)

                lw = 10.0 + xi * 4.0
                no = round(4.0 + xj * 6.0)
                sp = 10.0 + xk * 65.0
                tag = "PASS" if label else "FAIL"
                labels.append(label)

                print(f"  {lw:>8.0f} ft  {no:>7} obs  {sp:>7.1f}     {tag:>6}")

    n_pass  = sum(labels)
    n_total = len(labels)
    print(f"  {'-'*10}  {'-'*9}  {'-'*9}  {'-'*6}")
    print(f"\nSummary: {n_pass}/{n_total} PASS  ({100 * n_pass / n_total:.1f}%)\n")
