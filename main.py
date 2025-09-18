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
DEVICE = "cpu"  # Can be 'cpu' or 'gpu'
NUM_INITIAL_PACKETS = 50000
TOTAL_SIM_TIME = 5e4  # seconds
NUM_TIME_STEPS = 100

# Physical parameters of the ejecta
SIM_PARAMS = {
    "radius": 1.0e15,  # cm
    "v_max": 1.5e9,  # cm/s (15,000 km/s)
    "c": simulation.C_LIGHT,
    "num_lines": 1000,
    "clumpy": False,
    "initial_temperature": 10000.0,  # K
}

# --- 2. Setup the Simulation Environment ---

print("--- Setting up simulation environment ---")
start_time = time.time()

# a. Create the opacity table
opacity_data = physics.create_opacity_table(num_lines=SIM_PARAMS["num_lines"])

# b. Create the simulation grid
grid = simulation.SimulationGrid(
    clumpy=SIM_PARAMS["clumpy"],
    radius=SIM_PARAMS["radius"],
    initial_temperature=SIM_PARAMS["initial_temperature"],
)

# c. Create the initial burst of photon packets
print(f"-> Creating {NUM_INITIAL_PACKETS} initial packets...")
initial_packets = {
    "pos": np.zeros((NUM_INITIAL_PACKETS, 3)),
    "dir": np.random.randn(NUM_INITIAL_PACKETS, 3),
    "freq": np.random.random(NUM_INITIAL_PACKETS),
    "energy": np.ones(NUM_INITIAL_PACKETS)
    * (1.0 / NUM_INITIAL_PACKETS),  # Normalized total energy
}
initial_packets["dir"] /= np.linalg.norm(
    initial_packets["dir"], axis=1, keepdims=True
)

active_packets = initial_packets
all_escaped_packets = []

setup_time = time.time()
print(f"-> Setup complete in {setup_time - start_time:.2f} seconds.")

# --- 3. Execute the Time-Dependent Simulation ---

print("\n--- Running Time-Dependent IMC Simulation ---")
time_steps = np.linspace(0, TOTAL_SIM_TIME, NUM_TIME_STEPS)
dt = time_steps[1] - time_steps[0]

for t in tqdm(time_steps, desc="Simulating"):
    if not active_packets or len(active_packets["pos"]) == 0:
        print("\nNo active packets left. Ending simulation early.")
        break

    # a. Advance all active packets for one time step
    (
        surviving_packets,
        escaped_this_step,
        absorbed_energy_grid,
    ) = simulation.advance_one_time_step(
        active_packets, grid, opacity_data, SIM_PARAMS, dt, device=DEVICE
    )

    # b. Store the packets that escaped in this step
    if escaped_this_step and len(escaped_this_step["pos"]) > 0:
        all_escaped_packets.append(escaped_this_step)

    # c. Emit new thermal packets from the grid to prepare for cooling
    num_new_packets = NUM_INITIAL_PACKETS - len(surviving_packets.get("pos", []))
    num_packets_per_cell = max(1, int(num_new_packets / grid.resolution**3))
    thermal_packets, emitted_energy_grid = simulation.emit_thermal_packets(
        grid, dt, num_packets_per_cell=num_packets_per_cell, device=DEVICE
    )

    # d. Update the gas temperature based on the net energy change
    simulation.update_gas_temperature(
        grid, absorbed_energy_grid, emitted_energy_grid, dt
    )

    # e. Combine surviving and new thermal packets for the next time step
    if not thermal_packets or len(thermal_packets.get("pos", [])) == 0:
        active_packets = surviving_packets
    else:
        active_packets = {
            key: np.concatenate([surviving_packets[key], thermal_packets[key]])
            for key in surviving_packets
        }

end_time = time.time()
print(f"-> Simulation finished in {end_time - setup_time:.2f} seconds.")


# --- 4. Plot the Results ---

print("\n--- Plotting Emergent Spectrum ---")
plt.figure(figsize=(12, 8))

# Combine results from all time steps
if all_escaped_packets:
    final_escaped_data = {
        key: np.concatenate([d[key] for d in all_escaped_packets])
        for key in all_escaped_packets[0]
    }

    # Plot the energy-weighted histogram of escaped packet frequencies
    bins = np.linspace(0, 1, 100)
    plt.hist(
        final_escaped_data["freq"],
        bins=bins,
        histtype="step",
        lw=2,
        label="IMC Simulation Result",
        density=True,
        weights=final_escaped_data["energy"],  # Use energy as weights
    )

# Add a theoretical blackbody curve for comparison
def planck_shape(freq, T):
    return freq**2 / (np.expm1(freq / T))


freq_axis = np.linspace(0.01, 1, 200)
# Use a temperature characteristic of the simulation
planck_curve = planck_shape(freq_axis, T=0.22)
planck_curve /= np.trapezoid(planck_curve, freq_axis)

plt.plot(
    freq_axis, planck_curve, "r--", lw=2, label="Theoretical Blackbody Shape (T=0.22)"
)

plt.title(f"Emergent Spectrum from Time-Dependent IMC Simulation")
plt.xlabel("Frequency (arbitrary units)")
plt.ylabel("Normalized Energy Density")
plt.legend()
plt.grid(True, alpha=0.4)
plt.ylim(bottom=0)
plt.show()
