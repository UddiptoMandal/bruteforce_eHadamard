import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load the dataset
file_name = 'results_t2.csv'
try:
    df = pd.read_csv(file_name)
except FileNotFoundError:
    print(f"Error: Could not find {file_name}. Make sure it is in the same directory as this script.")
    exit()

# Sort by 'k' to ensure the lines plot correctly from left to right
df = df.sort_values(by='k')

# 2. Extract variables
k = df['k']
eps_os = df['eps_os']
upper_bound = df['upper_bound']

# 3. Calculate reference curves
# Using np.sqrt(k) to calculate the root of each dimension
ref_half = 0.5 / np.sqrt(k)
ref_one = 1.0 / np.sqrt(k)
ref_two = 2.0 / np.sqrt(k)
ref_four = 4.0 / np.sqrt(k)

# 4. Create the plot
plt.figure(figsize=(12, 8))

# Plot actual data from CSV
plt.plot(k, eps_os, label='Best Epsilon (eps_os)', color='blue', marker='o', linewidth=2)
plt.plot(k, upper_bound, label='Upper Bound', color='red', marker='s', linewidth=2)

# Plot reference curves with dashed lines to distinguish them from your data
plt.plot(k, ref_half, label=r'$1 / (2\sqrt{k})$', color='purple', linestyle='--')
plt.plot(k, ref_one, label=r'$1 / \sqrt{k}$', color='green', linestyle='--')
plt.plot(k, ref_two, label=r'$2 / \sqrt{k}$', color='orange', linestyle='--')
plt.plot(k, ref_four, label=r'$4 / \sqrt{k}$', color='brown', linestyle='--')

# 5. Formatting the plot
plt.title('Epsilon and Upper Bound vs Dimension (k), t = 1 with Reference Curves', fontsize=14)
plt.xlabel('Dimension (k)', fontsize=12)
plt.ylabel('Value', fontsize=12)
plt.grid(True, linestyle=':', alpha=0.7)
plt.legend(fontsize=11)

# Ensure layout is tight and display the plot
plt.tight_layout()
plt.show()