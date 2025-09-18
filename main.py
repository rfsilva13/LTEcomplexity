# main.py

import numpy as np
import matplotlib.pyplot as plt
import time
from tqdm import tqdm

# Import our custom modules
import physics
import simulation

# --- 1. Define Simulation Parameters ---

# High-level simulation controls
# Note: For a real run, NUM_PACKETS should be > 1,000,000
NUM_PACKETS = 100000
DEVICE = "gpu"  # Can be 'cpu' or 'gpu'
BATCH_SIZE = 10000  # Number of packets to process in parallel

# Physical parameters of the ejecta
SIM_PARAMS = {
    "radius": 1.0e15,  # cm
    "v_max": 1.5e9,  # cm/s (15,000 km/s)
    "c": 3.0e10,  # cm/s
}

# --- 2. Define the Experiments to Run ---

# We will run simulations for different numbers of lines and gas distributions
experiments = {
    "100 Lines (Non-Thermal)": {"num_lines": 100, "clumpy": False},
    "10000 Lines (Thermalized)": {"num_lines": 10000, "clumpy": False},
    "10000 Lines (Clumpy)": {"num_lines": 10000, "clumpy": True},
}

results = {}

# --- 3. Execute the Simulations ---

for name, params in experiments.items():
    print(f"--- Running Experiment: {name} ---")
    start_time = time.time()

    # a. Create the opacity table for this experiment using our final, more realistic model
    opacity_data = physics.create_opacity_table(num_lines=params["num_lines"])

    # b. Create the density grid
    grid = simulation.SimulationGrid(
        clumpy=params["clumpy"], radius=SIM_PARAMS["radius"]
    )

    # c. Process packets in batches to show progress
    num_batches = (NUM_PACKETS + BATCH_SIZE - 1) // BATCH_SIZE

    all_escaped_packets = []

    # Use tqdm with a manually set total to track progress by photon, not by batch
    with tqdm(total=NUM_PACKETS, desc=f"Simulating {name}") as pbar:
        for _ in range(num_batches):
            # For the last batch, only simulate the remaining packets
            packets_in_this_batch = min(BATCH_SIZE, NUM_PACKETS - pbar.n)
            if packets_in_this_batch <= 0:
                break

            escaped_batch = simulation.propagate_packets(
                num_packets=packets_in_this_batch,
                grid=grid,
                opacity_data=opacity_data,
                sim_params=SIM_PARAMS,
                device=DEVICE,
            )
            if escaped_batch:
                all_escaped_packets.append(escaped_batch)

            # Manually update the progress bar by the number of packets processed
            pbar.update(packets_in_this_batch)

    # Combine results from all batches
    final_data = {}
    if all_escaped_packets:
        for key in all_escaped_packets[0].keys():
            final_data[key] = np.concatenate([d[key] for d in all_escaped_packets])

    results[name] = final_data

    end_time = time.time()
    print(f" -> Finished in {end_time - start_time:.2f} seconds.")

# --- 4. Plot the Results ---

print("\n--- Plotting Emergent Spectra ---")
plt.figure(figsize=(12, 8))
bins = np.linspace(0, 1, 100)

for name, data in results.items():
    if data and len(data.get("freq", [])) > 0:  # Check that some packets escaped
        plt.hist(
            data["freq"], bins=bins, histtype="step", lw=2, label=name, density=True
        )


# Add a theoretical blackbody curve for comparison
def planck_shape(freq, T):
    """Returns the shape of the Planck distribution."""
    # We use freq**2 instead of freq**3 because we are plotting energy per unit frequency interval
    # and the number of photons in d(nu) is proportional to E(nu)/h*nu
    return (freq**2) / (
        np.expm1(freq / T)
    )  # np.expm1(x) is exp(x) - 1 for better precision


freq_axis = np.linspace(0.01, 1, 200)
planck_curve = planck_shape(freq_axis, T=0.22)
# Normalize planck curve to have the same area as the histograms
planck_curve /= np.trapz(planck_curve, freq_axis)

plt.plot(freq_axis, planck_curve, "r--", lw=2, label="Theoretical Blackbody Shape")

plt.title(f"Emergent Spectrum vs. Atomic Complexity ({NUM_PACKETS} packets)")
plt.xlabel("Frequency (arbitrary units)")
plt.ylabel("Normalized Number of Packets (Probability Density)")
plt.legend()
plt.grid(True, alpha=0.4)
plt.ylim(bottom=0)
plt.show()
