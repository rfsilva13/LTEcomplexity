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


# --- 1. Data Structures ---


class SimulationGrid:
    """A container for the simulation's spatial properties."""

    def __init__(self, clumpy=False, grid_resolution=10, radius=10.0):
        self.radius = radius
        self.resolution = grid_resolution

        if not clumpy:
            self.density_grid = np.ones(
                (grid_resolution, grid_resolution, grid_resolution)
            )
        else:
            # Create a clumpy medium
            grid = np.ones((grid_resolution, grid_resolution, grid_resolution)) * 0.1
            # Add a few high-density clumps
            clump1_slice = slice(2, 4)
            clump2_slice = slice(6, 8)
            grid[clump1_slice, clump1_slice, clump1_slice] = 20.0
            grid[clump2_slice, clump2_slice, clump2_slice] = 20.0
            self.density_grid = grid
            self.weights = 1.0  # <-- ADD THIS


# --- 2. The Core Monte Carlo Engine ---


def propagate_packets(num_packets, grid, opacity_data, sim_params, device="cpu"):
    """
    Propagates a batch of photon packets from creation to escape.
    This function is fully vectorized.
    """
    # --- Setup device and initial data ---
    xp = cp if device == "gpu" and GPU_ENABLED else np

    # Unpack parameters
    radius = grid.radius
    v_max = sim_params["v_max"]
    c = sim_params["c"]
    freq_axis, opacity_table = opacity_data

    # Transfer data to the selected device
    positions = xp.zeros((num_packets, 3))
    directions = xp.random.randn(num_packets, 3)
    directions /= xp.linalg.norm(directions, axis=1, keepdims=True)
    frequencies = xp.random.random(num_packets)  # Start with random frequencies

    # Transfer grid data to device
    device_density_grid = xp.asarray(grid.density_grid)
    device_freq_axis = xp.asarray(freq_axis)
    device_opacity_table = xp.asarray(opacity_table)

    # --- Main Loop ---
    escaped_mask = xp.zeros(num_packets, dtype=bool)
    escaped_packets_data = []
    loop_counter = 0  # <-- ADD THIS
    MAX_LOOPS = 50000  # <-- ADD A SAFETY BREAK

    while not xp.all(escaped_mask):
        # --- ADD THESE DEBUGGING LINES ---
        if loop_counter > MAX_LOOPS:
            print("!!! ERROR: Maximum loops reached. Simulation is likely stuck.")
            print(
                f"Number of packets still active: {np.sum(~cp.asnumpy(escaped_mask))}"
            )
            # Print the position of the first stuck packet
            stuck_positions = cp.asnumpy(positions[~escaped_mask])
            print(f"Position of a stuck packet: {stuck_positions[0]}")
            break
        loop_counter += 1
        # --- END DEBUGGING LINES --
        active_mask = ~escaped_mask

        indices = (
            (positions[active_mask] + radius) / (2 * radius) * grid.resolution
        ).astype(xp.int32)
        indices = xp.clip(indices, 0, grid.resolution - 1)
        local_densities = device_density_grid[
            indices[:, 0], indices[:, 1], indices[:, 2]
        ]

        velocities = physics.get_velocities(positions[active_mask], radius, v_max)
        comoving_freqs = physics.doppler_shift_to_comoving(
            frequencies[active_mask], directions[active_mask], velocities, c
        )

        opacities = xp.interp(comoving_freqs, device_freq_axis, device_opacity_table)
        total_opacities = opacities * local_densities
        total_opacities[total_opacities <= 0] = 1e-9

        taus = -xp.log(xp.random.random(size=total_opacities.shape[0]))
        distances = taus / total_opacities

        positions[active_mask] += directions[active_mask] * distances[:, xp.newaxis]

        # --- Handle Escaped Packets ---
        current_radii = xp.linalg.norm(positions, axis=1)
        newly_escaped_mask = (current_radii >= radius) & active_mask

        if xp.any(newly_escaped_mask):
            escaped_data = {
                "pos": (
                    cp.asnumpy(positions[newly_escaped_mask])
                    if GPU_ENABLED
                    else positions[newly_escaped_mask]
                ),
                "dir": (
                    cp.asnumpy(directions[newly_escaped_mask])
                    if GPU_ENABLED
                    else directions[newly_escaped_mask]
                ),
                "freq": (
                    cp.asnumpy(frequencies[newly_escaped_mask])
                    if GPU_ENABLED
                    else frequencies[newly_escaped_mask]
                ),
            }
            escaped_packets_data.append(escaped_data)
            escaped_mask[newly_escaped_mask] = True

        # --- Interaction Step for remaining packets ---
        interaction_mask = ~escaped_mask
        if not xp.any(interaction_mask):
            break

        # --- OLD WAY ---
        # num_interacting = interaction_mask.sum().item()
        # new_dirs = xp.random.randn(num_interacting, 3)
        # new_dirs /= xp.linalg.norm(new_dirs, axis=1, keepdims=True)
        # directions[interaction_mask] = new_dirs

        # --- NEW WAY: FORCED SCATTERING ---
        active_positions = positions[interaction_mask]
        active_directions = directions[interaction_mask]

        # Generate new random directions isotropically first
        num_interacting = interaction_mask.sum().item()
        new_random_dirs = xp.random.randn(num_interacting, 3)
        new_random_dirs /= xp.linalg.norm(new_random_dirs, axis=1, keepdims=True)

        # Define the "outward" direction for each packet
        outward_dirs = active_positions / xp.linalg.norm(
            active_positions, axis=1, keepdims=True
        )

        # Check if the new random direction is in the outward hemisphere
        # The dot product will be > 0 if it is
        dot_products = xp.sum(new_random_dirs * outward_dirs, axis=1)

        # Flip any vectors that are pointing inwards
        new_random_dirs[dot_products < 0] *= -1.0

        # All directions are now pointing outwards, so update them
        directions[interaction_mask] = new_random_dirs

        # Multiply the weight of all interacting packets by 2 to compensate
        # (since the probability of scattering outward was 1/2)
        # We need to add a 'weights' array to our simulation
        weights[interaction_mask] *= 2.0
        # Note: You would need to create and manage a `weights` array alongside
        # `positions`, `directions`, etc., initialized to 1.0 for all packets.
        # The final histogram would then be a sum of the weights of escaped packets.

        frequencies[interaction_mask] = xp.random.random(num_interacting)

    # Combine all escaped packet data
    final_data = {}
    if escaped_packets_data:
        for key in escaped_packets_data[0].keys():
            final_data[key] = np.concatenate([d[key] for d in escaped_packets_data])

    return final_data


# --- 3. Self-Contained Test Suite ---
if __name__ == "__main__":
    print("--- Running Tests for simulation.py ---")

    # --- Test 1: Setup and Propagation ---
    print("\n[Test 1] Testing basic simulation run...")
    grid = SimulationGrid(clumpy=False)
    opacity_data = physics.create_opacity_table(num_lines=100)
    sim_params = {"v_max": 10000e3, "c": 3e8}

    # Test on CPU
    print(" -> Running on CPU...")
    escaped_cpu = propagate_packets(1000, grid, opacity_data, sim_params, device="cpu")
    assert (
        len(escaped_cpu["freq"]) == 1000
    ), "Test Failed: Not all packets escaped on CPU."
    print(" -> CPU test finished.")

    # Test on GPU if available
    if GPU_ENABLED:
        print(" -> Running on GPU...")
        escaped_gpu = propagate_packets(
            1000, grid, opacity_data, sim_params, device="gpu"
        )
        assert (
            len(escaped_gpu["freq"]) == 1000
        ), "Test Failed: Not all packets escaped on GPU."
        print(" -> GPU test finished.")

    print(" -> Basic propagation tests passed.")
    print("\n--- All simulation.py tests completed successfully! ---")
