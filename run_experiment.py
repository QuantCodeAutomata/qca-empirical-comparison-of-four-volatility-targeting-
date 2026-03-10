#!/usr/bin/env python
"""
Main script to run all experiments.

Usage:
    python run_experiment.py
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from src.experiment import run_all_experiments


def main():
    """Run all experiments and generate all outputs."""
    print("="*80)
    print("EMPIRICAL COMPARISON OF FOUR VOLATILITY-TARGETING STRATEGIES")
    print("="*80)
    print()
    
    # Set output directory
    output_dir = Path("results")
    
    # Run all experiments
    try:
        run_all_experiments(output_dir)
        
        print("\n" + "="*80)
        print("SUCCESS: All experiments completed")
        print("="*80)
        print()
        print("Results saved to:")
        print(f"  - Metrics table: {output_dir / 'RESULTS.md'}")
        print(f"  - Figure 1: {output_dir / 'figure1_cumulative_returns.png'}")
        print(f"  - Figure 2: {output_dir / 'figure2_running_volatility.png'}")
        print(f"  - Additional plots: {output_dir / 'figure*.png'}")
        print()
        
        return 0
        
    except Exception as e:
        print("\n" + "="*80)
        print("ERROR: Experiment failed")
        print("="*80)
        print()
        print(f"Error message: {e}")
        import traceback
        traceback.print_exc()
        print()
        
        return 1


if __name__ == "__main__":
    sys.exit(main())
