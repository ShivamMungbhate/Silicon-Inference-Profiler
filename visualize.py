import pandas as pd
import matplotlib.pyplot as plt
import os
ts
os.makedirs('reports', exist_ok=True)


df = pd.read_csv('data/benchmark_log.csv')


plt.figure(figsize=(10, 6))
plt.plot(df.index, df['Throughput_tps'], marker='o', linestyle='-', color='b', label='CPU Throughput')


plt.title('Inference Performance Stability (CPU)', fontsize=14)
plt.xlabel('Run Number', fontsize=12)
plt.ylabel('Throughput (Tokens/sec)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend()


plt.savefig('reports/cpu_performance.png')
print("✅ Chart successfully saved to reports/cpu_performance.png")
plt.show()