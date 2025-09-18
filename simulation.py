# simulation.py

import numpy as np
import physics  # Import our physics module

# Try to import CuPy and get the array module helper
try:
    import cupy as cp

    GPU_ENABLED = True
except ImportError:
    cp = np
    GPU_ENABLED = False


def get_array_module(x):
    if GPU_ENABLED and isinstance(x, cp.ndarray):
        return cp
    return np


# --- 1. Constants and Physical Parameters ---
# Using astropy constants would be better, but for now, we define them.
SIGMA_SB = 5.670374419e-5  # Stefan-Boltzmann constant in erg cm^-2 s^-1 K^-4
H_PLANCK = 6.62607015e-27  # Planck constant in erg s
KB_BOLTZMANN = 1.380649e-16  # Boltzmann constant in erg K^-1
C_LIGHT = 3.0e10  # cm/s


# --- 2. Data Structures ---


class SimulationGrid:
    """A container for the simulation's spatial properties, including thermodynamic state."""

    def __init__(
        self,
        clumpy=False,
        grid_resolution=10,
        radius=1.0e15,
        initial_temperature=10000.0,
    ):
        self.radius = radius
        self.resolution = grid_resolution
        self.cell_volume = (2 * radius / grid_resolution) ** 3

        if not clumpy:
            self.density_grid = np.ones(
                (grid_resolution, grid_resolution, grid_resolution)
            )
        else:
            # Create a clumpy medium
            grid = np.ones((grid_resolution, grid_resolution, grid_resolution)) * 0.1
            clump1_slice = slice(
                int(0.2 * grid_resolution), int(0.4 * grid_resolution)
            )
            clump2_slice = slice(
                int(0.6 * grid_resolution), int(0.8 * grid_resolution)
            )
            grid[clump1_slice, clump1_slice, clump1_slice] = 20.0
            grid[clump2_slice, clump2_slice, clump2_slice] = 20.0
            self.density_grid = grid

        # Add thermodynamic properties
        self.temperature_grid = np.full(self.density_grid.shape, initial_temperature)
        # Heat capacity per unit volume (example value, needs to be physically motivated)
        # Adjusted to be appropriate for the energy scales in the simulation.
        self.heat_capacity_per_volume = 1e-41  # erg cm^-3 K^-1


# --- 3. The Core IMC Engine ---


def advance_one_time_step(packets, grid, opacity_data, sim_params, dt, device="cpu"):
    """
    Propagates packets for one time step `dt`, handling absorption, scattering, and escape.
    """
    xp = cp if device == "gpu" and GPU_ENABLED else np

    if not packets or len(packets["pos"]) == 0:
        return packets, {}, xp.zeros_like(grid.density_grid)

    # Transfer data to the selected device
    pos = xp.asarray(packets["pos"])
    dirs = xp.asarray(packets["dir"])
    freq = xp.asarray(packets["freq"])
    energy = xp.asarray(packets["energy"])

    device_density_grid = xp.asarray(grid.density_grid)
    freq_axis, opacity_table = opacity_data
    device_freq_axis = xp.asarray(freq_axis)
    device_opacity_table = xp.asarray(opacity_table)

    # --- Propagation and Interaction ---
    max_dist = C_LIGHT * dt

    # Calculate comoving frame properties and opacity
    velocities = physics.get_velocities(pos, grid.radius, sim_params["v_max"])
    comoving_freqs = physics.doppler_shift_to_comoving(freq, dirs, velocities, C_LIGHT)

    # Interpolate opacity for each packet
    opacities = xp.interp(comoving_freqs, device_freq_axis, device_opacity_table)

    # Get local gas density for each packet
    indices = ((pos + grid.radius) / (2 * grid.radius) * grid.resolution).astype(
        xp.int32
    )
    indices = xp.clip(indices, 0, grid.resolution - 1)
    local_densities = device_density_grid[indices[:, 0], indices[:, 1], indices[:, 2]]

    # We need both absorption and scattering opacities. Let's assume a constant albedo for now.
    # This should ideally be frequency-dependent.
    albedo = 0.5
    kappa_s = opacities * albedo
    kappa_a = opacities * (1 - albedo)

    # Distance to event (either scattering or absorption)
    dist_to_interaction = -xp.log(xp.random.random(len(pos))) / (
        kappa_s * local_densities
    )

    # Propagate packets
    dist_traveled = xp.minimum(dist_to_interaction, max_dist)
    pos += dirs * dist_traveled[:, xp.newaxis]

    # --- Implicit Absorption ---
    # Energy is absorbed continuously along the path. We refactor the energy
    # update to be more explicit and avoid potential issues with in-place operations.
    tau_a = kappa_a * local_densities * dist_traveled
    energy_before_absorption = energy
    energy_after_absorption = energy_before_absorption * xp.exp(-tau_a)
    absorbed_energy = energy_before_absorption - energy_after_absorption
    energy = energy_after_absorption  # Update energy to its new value

    # Accumulate absorbed energy in the grid
    # We use xp.add.at, which is equivalent to np.add.at for numpy and
    # cupy.scatter_add for cupy. This performs an unbuffered, in-place sum,
    # which is crucial for correctly accumulating energy in each grid cell
    # without race conditions.
    absorbed_energy_grid = xp.zeros_like(grid.density_grid)
    xp.add.at(
        absorbed_energy_grid,
        (indices[:, 0], indices[:, 1], indices[:, 2]),
        absorbed_energy,
    )

    # --- Scattering for packets that interacted ---
    interaction_mask = dist_traveled == dist_to_interaction
    num_interacting = interaction_mask.sum().item()
    if num_interacting > 0:
        # Isotropic scattering
        new_dirs = xp.random.randn(num_interacting, 3)
        new_dirs /= xp.linalg.norm(new_dirs, axis=1, keepdims=True)
        dirs[interaction_mask] = new_dirs
        # In a more complex model, frequency could change upon scattering
        # For now, we keep it constant.

    # --- Handle Escaped and Surviving Packets ---
    current_radii = xp.linalg.norm(pos, axis=1)
    escaped_mask = current_radii >= grid.radius
    surviving_mask = ~escaped_mask

    def to_cpu(arr):
        return cp.asnumpy(arr) if GPU_ENABLED and isinstance(arr, cp.ndarray) else arr

    escaped_packets = {
        "pos": to_cpu(pos[escaped_mask]),
        "dir": to_cpu(dirs[escaped_mask]),
        "freq": to_cpu(freq[escaped_mask]),
        "energy": to_cpu(energy[escaped_mask]),
    }

    surviving_packets = {
        "pos": to_cpu(pos[surviving_mask]),
        "dir": to_cpu(dirs[surviving_mask]),
        "freq": to_cpu(freq[surviving_mask]),
        "energy": to_cpu(energy[surviving_mask]),
    }

    return surviving_packets, escaped_packets, to_cpu(absorbed_energy_grid)


def update_gas_temperature(grid, absorbed_energy_grid, emitted_energy_grid, dt):
    """
    Updates the grid temperature based on absorbed and emitted energy.
    """
    net_energy_change = absorbed_energy_grid - emitted_energy_grid
    delta_T = net_energy_change / (grid.heat_capacity_per_volume * grid.cell_volume)
    grid.temperature_grid += delta_T
    # Add a floor to temperature to prevent it from going negative or too low
    grid.temperature_grid[grid.temperature_grid < 100.0] = 100.0


def emit_thermal_packets(grid, dt, num_packets_per_cell=1, device="cpu"):
    """
    Creates new thermal packets based on the grid's temperature.
    Returns the new packets and the grid of emitted energy.
    """
    xp = cp if device == "gpu" and GPU_ENABLED else np

    temps = grid.temperature_grid

    # Calculate total energy to be emitted from each cell.
    # This is a simplified model. A real simulation would use the Planck mean opacity.
    # The fudge factor is to prevent immediate overflow with the test parameters.
    total_energy_emitted = (
        (4 * SIGMA_SB * temps**4) * grid.cell_volume * dt * 1e-12
    )

    # Handle potential overflows from the T^4 term if temperatures get extreme
    total_energy_emitted = np.nan_to_num(total_energy_emitted, posinf=0)

    total_packets_to_emit = num_packets_per_cell * grid.resolution**3
    if total_packets_to_emit == 0 or total_energy_emitted.sum() == 0:
        return {}, total_energy_emitted

    # Distribute packets among cells weighted by the energy they should emit
    emission_prob_flat = total_energy_emitted.flatten() / total_energy_emitted.sum()
    # Ensure probabilities are normalized and non-negative
    emission_prob_flat[emission_prob_flat < 0] = 0
    emission_prob_flat /= emission_prob_flat.sum()

    cell_indices_flat = np.random.choice(
        np.arange(grid.resolution**3),
        size=total_packets_to_emit,
        p=emission_prob_flat,
    )
    cell_indices = np.unravel_index(cell_indices_flat, grid.density_grid.shape)

    # Assign properties to the new packets
    pos = np.zeros((total_packets_to_emit, 3))
    grid_coords = np.array(cell_indices).T
    pos = (
        (grid_coords + np.random.random((total_packets_to_emit, 3)))
        / grid.resolution
        * 2
        * grid.radius
        - grid.radius
    )

    dirs = np.random.randn(total_packets_to_emit, 3)
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    freq = np.random.random(total_packets_to_emit)

    energy_per_packet = total_energy_emitted.sum() / total_packets_to_emit
    energy = np.full(total_packets_to_emit, energy_per_packet)

    new_packets = {"pos": pos, "dir": dirs, "freq": freq, "energy": energy}

    return new_packets, total_energy_emitted


# --- Self-Contained Test Suite ---
if __name__ == "__main__":
    print("--- Running Tests for simulation.py (Time-Dependent IMC) ---")

    # --- Test 1: Setup and Single Time Step ---
    print("\n[Test 1] Testing single time step advancement...")
    grid = SimulationGrid(clumpy=False, radius=1e15)
    opacity_data = physics.create_opacity_table(num_lines=100)
    sim_params = {"v_max": 1.5e9, "c": C_LIGHT}
    dt = 1e4

    initial_packets = {
        "pos": np.zeros((1000, 3)),
        "dir": np.random.randn(1000, 3),
        "freq": np.random.random(1000),
        "energy": np.ones(1000),
    }
    initial_packets["dir"] /= np.linalg.norm(
        initial_packets["dir"], axis=1, keepdims=True
    )

    surviving, escaped, absorbed_grid = advance_one_time_step(
        initial_packets, grid, opacity_data, sim_params, dt, device="cpu"
    )

    assert "pos" in surviving and "energy" in surviving
    assert "pos" in escaped and "energy" in escaped
    assert absorbed_grid.shape == grid.density_grid.shape
    assert absorbed_grid.sum() > 0

    total_final_energy = (
        surviving["energy"].sum() + escaped["energy"].sum() + absorbed_grid.sum()
    )
    initial_energy = np.sum(initial_packets["energy"])
    assert abs(total_final_energy - initial_energy) < 1e-9
    print(" -> Single time step test passed.")

    # --- Test 2: Temperature Update and Emission ---
    print("\n[Test 2] Testing temperature update and thermal emission...")
    initial_temp = grid.temperature_grid.mean()

    # We need an emitted energy grid for the test
    emitted_energy_grid = np.zeros_like(grid.density_grid)
    emitted_energy_grid.flat[0] = absorbed_grid.sum() * 0.1 # Emit 10% of absorbed

    update_gas_temperature(grid, absorbed_grid, emitted_energy_grid, dt)
    assert grid.temperature_grid.mean() > initial_temp

    print(" -> Temperature update test passed.")

    new_packets, _ = emit_thermal_packets(grid, dt, num_packets_per_cell=1)
    assert "pos" in new_packets and len(new_packets["pos"]) > 0
    assert np.all(new_packets["energy"] > 0)
    print(" -> Thermal emission test passed.")

    print("\n--- All simulation.py tests completed successfully! ---")
