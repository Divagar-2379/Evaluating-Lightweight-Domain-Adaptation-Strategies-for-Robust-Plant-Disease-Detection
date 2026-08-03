import argparse
import subprocess
import os
import sys

def main():
    parser = argparse.ArgumentParser(description="Run multiple experiments sequentially")
    parser.add_argument("--start", type=int, default=1, choices=[1,2,3,4,5,6])
    parser.add_argument("--end", type=int, default=6, choices=[1,2,3,4,5,6])
    parser.add_argument("--epochs", type=int, default=15)
    
    args = parser.parse_args()
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.abspath(os.path.join(script_dir, ".."))
    venv_python = os.path.join(project_dir, "..", ".venv", "bin", "python")
    
    for exp in range(args.start, args.end + 1):
        print(f"\n" + "="*80)
        print(f"Starting Domain Adaptation Experiment {exp}...")
        print(f"="*80 + "\n")
        
        cmd = [
            venv_python,
            os.path.join(script_dir, "experiments.py"),
            "--exp", str(exp),
            "--epochs", str(args.epochs)
        ]
        
        # Run process
        result = subprocess.run(cmd, cwd=project_dir)
        if result.returncode != 0:
            print(f"ERROR: Experiment {exp} failed with exit code {result.returncode}")
            sys.exit(result.returncode)
            
    print("\nAll requested experiments completed successfully!")

if __name__ == "__main__":
    main()
