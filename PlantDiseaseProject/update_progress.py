#!/usr/bin/env python3
"""
update_progress.py - Automates status updates in README.md and records logs in logs/
Part of the Evaluating Lightweight Domain Adaptation Strategies study.
Usage:
  python3 update_progress.py --phase <1-8> --status <pending|in_progress|completed>
"""

import argparse
import datetime
import os
import re

# Log locations mapped to phases relative to the script's directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PHASE_LOGS = {
    1: os.path.join(SCRIPT_DIR, "logs/phase1_initialization.log"),
    2: os.path.join(SCRIPT_DIR, "logs/phase2_data_prep.log"),
    3: os.path.join(SCRIPT_DIR, "logs/phase3_baseline_train.log"),
    4: os.path.join(SCRIPT_DIR, "logs/phase4_domain_shift.log"),
    5: os.path.join(SCRIPT_DIR, "logs/phase5_experiments.log"),
    6: os.path.join(SCRIPT_DIR, "logs/phase6_testing.log"),
    7: os.path.join(SCRIPT_DIR, "logs/phase7_stats_validation.log"),
    8: os.path.join(SCRIPT_DIR, "logs/phase8_compilation.log")
}

def get_current_timestamp():
    """
    Returns current local ISO 8601 formatted timestamp with timezone offset.
    """
    # Using python's datetime with local timezone info
    return datetime.datetime.now().astimezone().strftime("%Y-%m-%dT%H:%M:%S%z")

def update_readme(phase_num, status):
    """
    Parses README.md and updates the status of the specified phase.
    """
    readme_path = os.path.join(SCRIPT_DIR, "../README.md")
    if not os.path.exists(readme_path):
        print(f"Error: {readme_path} not found.")
        return False
        
    with open(readme_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    # Regex to find the phase header and capture the block until the next phase header or EOF.
    # Structure in README:
    # ### Phase X: <Name>
    # - **Status**: `[STATUS]`
    # - **Updated At**: <Timestamp>
    
    phase_pattern = rf"(### Phase {phase_num}:[^\n]+)\n-\s+\*\*Status\*\*:\s+`\[[^\]]+\]`\n-\s+\*\*Updated At\*\*:\s+[^\n]+"
    
    # Check if we can find the pattern
    if not re.search(phase_pattern, content):
        print(f"Error: Phase {phase_num} block not found in README.md or formatting is incorrect.")
        return False
        
    timestamp = get_current_timestamp()
    status_str = status.upper()
    
    replacement = rf"\1\n- **Status**: `[{status_str}]`\n- **Updated At**: {timestamp}"
    
    new_content = re.sub(phase_pattern, replacement, content)
    
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(new_content)
        
    print(f"README.md updated for Phase {phase_num} (Status: {status_str}, Updated At: {timestamp})")
    return True

def write_log(phase_num, status):
    """
    Writes a status transition log to the corresponding log file.
    """
    log_file = PHASE_LOGS.get(phase_num)
    if not log_file:
        print(f"Error: Invalid phase number {phase_num}.")
        return False
        
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    timestamp = get_current_timestamp()
    log_entry = f"[{timestamp}] STATUS UPDATE: Phase {phase_num} updated to {status.upper()}\n"
    
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(log_entry)
        
    print(f"Logged transition to {log_file}")
    return True

def main():
    parser = argparse.ArgumentParser(description="Update progress tracker in README.md and append execution logs.")
    parser.add_argument("--phase", type=int, required=True, choices=range(1, 9), help="Phase number (1-8)")
    parser.add_argument("--status", type=str, required=True, choices=["pending", "in_progress", "completed"], help="Current status of the phase")
    
    args = parser.parse_args()
    
    if update_readme(args.phase, args.status):
        write_log(args.phase, args.status)
        print("Progress successfully updated and logged.")
    else:
        print("Failed to update progress.")

if __name__ == "__main__":
    main()
