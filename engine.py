import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import psutil
import os
import pandas as pd
from datetime import datetime

class EdgeProfiler:
    def __init__(self, model_id="tiny-random-gpt2"):
        print(f"📦 Loading model: {model_id}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id)
        
    def run_inference(self, prompt, device="cpu"):
        self.model.to(device)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(device)
        
     
        mem_before = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        
       
        start_time = time.perf_counter()
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=30, do_sample=True)
        end_time = time.perf_counter()
        
        
        mem_after = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        
        
        total_time = end_time - start_time
        tokens_generated = len(output[0]) - len(inputs[0])
        tokens_per_sec = tokens_generated / total_time
        
        return {
            "device": device,
            "latency_ms": total_time * 1000,
            "throughput": tokens_per_sec,
            "mem_delta_mb": mem_after - mem_before,
            "output": self.tokenizer.decode(output[0], skip_special_tokens=True)
        }

if __name__ == "__main__":
    
    profiler = EdgeProfiler("sshleifer/tiny-gpt2")
    test_prompt = "Software engineering is about"
    results = profiler.run_inference(test_prompt)

    
    from datetime import datetime
    log_entry = {
        "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Device": results['device'],
        "Latency_ms": results['latency_ms'],
        "Throughput_tps": results['throughput'],
        "Mem_Delta_mb": results['mem_delta_mb']
    }

    
    os.makedirs('data', exist_ok=True)
    file_path = 'data/benchmark_log.csv'

 
    df = pd.DataFrame([log_entry])
    df.to_csv(file_path, mode='a', header=not os.path.exists(file_path), index=False)

    #
    print("-" * 30)
    print(f"  DEVICE: {results['device'].upper()}")
    print(f"  LATENCY: {results['latency_ms']:.2f} ms")
    print(f" THROUGHPUT: {results['throughput']:.2f} tokens/sec")
    print(f" MEMORY USAGE: {results['mem_delta_mb']:.2f} MB")
    print("-" * 30)
    print(f" GENERATED TEXT: {results['output']}")
    print(f" Results appended to {file_path}")