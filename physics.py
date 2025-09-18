# physics.py

import numpy as np

# Try to import CuPy for GPU support. If it's not installed,
# the code will fall back to NumPy-only (CPU).
try:
    import cupy as cp

    GPU_ENABLED = True
except ImportError:
    cp = np  # If CuPy is not found, make 'cp' an alias for 'np'
    GPU_ENABLED = False


def get_array_module(x):
    """Returns the array module (numpy or cupy) for a given array."""
    if GPU_ENABLED and isinstance(x, cp.ndarray):
        return cp
    return np


# --- 1. Opacity Engine ---


# In physics.py


def create_opacity_table(num_lines=5000, num_freq_bins=2000):
    """
    Generates a more physically realistic statistical opacity table with a
    bimodal distribution of line strengths (many weak, a few strong).
    """
    freq_axis = np.linspace(0, 1, num_freq_bins)
    opacity_table = np.zeros_like(freq_axis)

    if num_lines > 0:
        # --- NEW: Bimodal Line Strength Distribution ---
        # 95% of lines will be weak
        num_weak_lines = int(0.95 * num_lines)
        weak_line_strengths = np.random.random(num_weak_lines) * 0.1  # Max strength 0.1

        # 5% of lines will be strong
        num_strong_lines = num_lines - num_weak_lines
        strong_line_strengths = (
            2.0 + np.random.random(num_strong_lines) * 3.0
        )  # Strength between 2.0 and 5.0

        line_strengths = np.concatenate([weak_line_strengths, strong_line_strengths])
        np.random.shuffle(line_strengths)  # Mix them up
        # -----------------------------------------------

        line_centers = np.random.random(num_lines)
        line_width = 0.01  # Make strong lines slightly narrower for visual peaks

        for center, strength in zip(line_centers, line_strengths):
            w = line_width / 5.0 if strength > 1.0 else line_width
            start_idx = np.searchsorted(freq_axis, center - w)
            end_idx = np.searchsorted(freq_axis, center + w)

            profile = 1 - np.abs(freq_axis[start_idx:end_idx] - center) / w
            opacity_table[start_idx:end_idx] += strength * profile

    # Add a small continuum "floor" so opacity is never zero
    return freq_axis, opacity_table + 0.01


# --- 2. Dynamics Engine ---


def get_velocities(positions, radius, v_max):
    """
    Calculates gas velocities for an array of positions using homologous expansion.
    This function is fully vectorized and works on both CPU and GPU arrays.
    """
    xp = get_array_module(positions)
    r = xp.linalg.norm(positions, axis=1, keepdims=True)

    # Avoid division by zero at the center
    r[r == 0] = 1e-9

    velocities = (v_max * r / radius) * (positions / r)
    return velocities


def doppler_shift_to_comoving(frequencies, directions, velocities, c):
    """
    Calculates the comoving frame frequency for an array of photons.
    Fully vectorized for CPU/GPU.
    """
    xp = get_array_module(frequencies)

    beta_sq = xp.sum(velocities**2, axis=1) / c**2
    # Add a small epsilon to avoid sqrt of negative number due to precision
    beta_sq[beta_sq >= 1.0] = 1.0 - 1e-9
    gamma = 1 / xp.sqrt(1 - beta_sq)

    v_dot_n_over_c = xp.sum(velocities * directions, axis=1) / c

    comoving_freq = frequencies * gamma * (1 - v_dot_n_over_c)
    return comoving_freq


# --- 3. Self-Contained Test Suite ---

if __name__ == "__main__":
    # This block only runs when you execute "python physics.py" directly
    print("--- Running Tests for physics.py ---")

    # --- Test 1: create_opacity_table ---
    print("\n[Test 1] Testing Opacity Table Generation...")
    freq_axis, opacity_table_low = create_opacity_table(num_lines=50)
    _, opacity_table_high = create_opacity_table(num_lines=5000)

    assert opacity_table_low.shape == freq_axis.shape, "Test Failed: Shape mismatch."
    assert (
        np.min(opacity_table_low) >= 0.01
    ), "Test Failed: Opacity floor not respected."
    print(" -> Opacity table sanity checks passed.")

    # Visual confirmation is best for this statistical function
    import matplotlib.pyplot as plt

    plt.figure(figsize=(10, 6))
    plt.plot(freq_axis, opacity_table_low, label="N = 50 lines")
    plt.plot(freq_axis, opacity_table_high, label="N = 5000 lines", alpha=0.8)
    plt.title("Visual Test: Statistical Opacity Table Generation")
    plt.xlabel("Frequency (arbitrary units)")
    plt.ylabel("Opacity (arbitrary units)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    # --- Test 2: get_velocities ---
    print("\n[Test 2] Testing Velocity Field...")
    RADIUS = 10.0
    V_MAX = 1000.0
    # Test cases: center, edge, and a batch of random points (using numpy for tests)
    pos_center = np.array([[0.0, 0.0, 0.0]])
    pos_edge = np.array([[RADIUS, 0.0, 0.0]])
    pos_batch = np.random.rand(5, 3) * RADIUS

    vel_center = get_velocities(pos_center, RADIUS, V_MAX)
    vel_edge = get_velocities(pos_edge, RADIUS, V_MAX)
    vel_batch = get_velocities(pos_batch, RADIUS, V_MAX)

    assert np.allclose(
        vel_center, [[0.0, 0.0, 0.0]]
    ), "Test Failed: Velocity at center is not zero."
    assert np.isclose(
        np.linalg.norm(vel_edge), V_MAX
    ), "Test Failed: Velocity at edge is not V_MAX."
    assert (
        vel_batch.shape == pos_batch.shape
    ), "Test Failed: Batch velocity shape mismatch."
    print(" -> Velocity field tests passed.")

    # --- Test 3: doppler_shift_to_comoving ---
    print("\n[Test 3] Testing Doppler Shift...")
    C = 3e8
    freq = 1.0
    # Case 1: Receding (photon chasing gas) -> redshift
    direction = np.array([[1.0, 0.0, 0.0]])
    velocity_receding = np.array([[0.1 * C, 0.0, 0.0]])
    # Case 2: Head-on (photon and gas colliding) -> blueshift
    velocity_approaching = np.array([[-0.1 * C, 0.0, 0.0]])
    # Case 3: Perpendicular -> transverse doppler (gamma effect > 1)
    velocity_transverse = np.array([[0.0, 0.1 * C, 0.0]])

    shifted_red = doppler_shift_to_comoving(
        np.array([freq]), direction, velocity_receding, C
    )
    shifted_blue = doppler_shift_to_comoving(
        np.array([freq]), direction, velocity_approaching, C
    )
    shifted_transverse = doppler_shift_to_comoving(
        np.array([freq]), direction, velocity_transverse, C
    )

    assert shifted_red < freq, "Test Failed: Receding case should be redshifted."
    assert shifted_blue > freq, "Test Failed: Head-on case should be blueshifted."
    assert (
        shifted_transverse > freq
    ), "Test Failed: Transverse case should be blueshifted by gamma."
    print(" -> Doppler shift tests passed.")

    print("\n--- All physics.py tests completed successfully! ---")
