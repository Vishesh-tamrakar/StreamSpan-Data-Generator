"""
StreamSpan Unified Dataset Generator Entrypoint
------------------------------------------------
Provides a single CLI interface to execute any generator version (v1, v2, v3, or all)
with configurable throughput, duration, random seed, and dataset type (A, X, or all).
"""
import argparse
import subprocess
import os
import sys

def main():
    parser = argparse.ArgumentParser(description="Unified Dataset Generator for StreamSpan")
    
    # Version selection: v1 (baseline), v2 (production benchmark winner), v3 (right-tail experiment)
    parser.add_argument("--version", type=str, choices=["v1", "v2", "v3", "all"], required=True, 
                        help="Generator version to run (v1, v2, v3, or all)")
                        
    # Throughput in signals/second (e.g. 10, 100, 1000, 1000000)
    parser.add_argument("--throughput", type=int, default=10, 
                        help="Throughput in signals per second")
                        
    # Simulation duration in seconds (e.g. 300s, 14400s)
    parser.add_argument("--duration", type=int, default=14400, 
                        help="Simulation duration in seconds")
                        
    # Random seed for reproducibility across runs
    parser.add_argument("--seed", type=int, default=42, 
                        help="Random seed for reproducibility")
                        
    # Output directory path
    parser.add_argument("--output_dir", type=str, default="", 
                        help="Custom output directory. If empty, saves to datasets/{version}_t{throughput}/seed_{seed}")
    
    # Dataset profile selection: A (Stable), X (Unstable), or all (both A and X)
    parser.add_argument("--type", type=str, choices=["all", "A", "X"], default="all",
                        help="Dataset type to generate (A, X, or all)")
    
    args = parser.parse_args()

    # Determine which versions to run
    versions_to_run = ["v1", "v2", "v3"] if args.version == "all" else [args.version]

    for current_version in versions_to_run:
        if current_version == "v1":
            script_name = "data_generator.py"
        else:
            script_name = f"data_generator_{current_version}.py"
            
        script_path = os.path.join(os.path.dirname(__file__), "generators", script_name)
        
        if not os.path.exists(script_path):
            print(f"Error: Generator script {script_path} not found.")
            sys.exit(1)

        # Determine dynamic output directory if none provided
        out_dir = args.output_dir
        if not out_dir:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            out_dir = os.path.join(base_dir, "datasets", f"{current_version}_t{args.throughput}", f"seed_{args.seed}")
            
        print(f"==================================================")
        print(f" STREAMSPAN GENERATOR ({current_version.upper()}) [Type: {args.type}]")
        print(f"==================================================")
        print(f" Throughput : {args.throughput} signals/sec")
        print(f" Duration   : {args.duration} seconds")
        print(f" Seed       : {args.seed}")
        print(f" Output Dir : {out_dir}")
        print(f"==================================================\n")

        # Determine python executable (prefer local venv if available)
        base_dir = os.path.dirname(os.path.abspath(__file__))
        venv_python = os.path.join(base_dir, "venv", "bin", "python3")
        python_exec = venv_python if os.path.exists(venv_python) else sys.executable

        cmd = [
            python_exec, script_path,
            "--throughput", str(args.throughput),
            "--duration", str(args.duration),
            "--seed", str(args.seed),
            "--output_dir", out_dir,
            "--dataset_type", args.type
        ]
        
        # Run the generator
        subprocess.run(cmd, check=True)
        
        print(f"\n✅ {current_version.upper()} Generation Complete! Dataset A and Dataset X saved to {out_dir}\n")


if __name__ == "__main__":
    main()
