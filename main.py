from engine import EdgeProfiler
import os

def run_full_suite():
    
    models_to_test = ["sshleifer/tiny-gpt2"] 
    prompts = [
        "The future of AI is",
        "Explain photosynthesis in simple terms",
        "Write a hello world program in C++"
    ]
    
    profiler = EdgeProfiler(models_to_test[0])
    
    print(f"🏁 Starting Full Benchmark Suite on {len(prompts)} prompts...")

    for i, p in enumerate(prompts):
        print(f"\n[Test {i+1}/{len(prompts)}] Processing: '{p[:30]}...'")
        
        
        results = profiler.run_inference(p)
        
       
        print(f"Done! Throughput: {results['throughput']:.2f} tps")

    print("\n✅ Suite Complete. All data logged to CSV via Engine.")

if __name__ == "__main__":
    run_full_suite()