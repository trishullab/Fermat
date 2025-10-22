#!/usr/bin/env python3
"""
Script to aggregate results from multiple FunSearch experiments.

This script parses the funsearch.log files from multiple experiment directories
and computes statistics across all experiments.

Usage:
    python scripts/aggregate_funsearch_results.py <experiment_dir1> <experiment_dir2> ...
    python scripts/aggregate_funsearch_results.py outputs/funsearch_runs/2025-01-15/*/
"""

import os
import sys
import re
import json
import argparse
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
from datetime import datetime

def parse_funsearch_log(log_file_path: str) -> Dict:
    """Parse a single FunSearch log file and extract reward information."""
    
    if not os.path.exists(log_file_path):
        print(f"Warning: Log file not found: {log_file_path}")
        return None
    
    results = {
        'experiment_dir': os.path.dirname(log_file_path),
        'iteration_rewards': [],
        'final_best_reward': None,
        'island_progress': [],
        'abstractions_summary': None,
        'total_iterations': 0,
        'experiment_completed': False
    }
    
    try:
        with open(log_file_path, 'r') as f:
            content = f.read()
            
        # Extract iteration rewards from the summary
        iteration_rewards_match = re.search(
            r'Summary list of rewards per iteration:\s*\[(.*?)\]', 
            content, re.DOTALL
        )
        
        if iteration_rewards_match:
            rewards_str = iteration_rewards_match.group(1)
            # Parse the rewards list
            rewards = []
            for match in re.finditer(r'(\d+\.?\d*)', rewards_str):
                try:
                    reward = float(match.group(1))
                    rewards.append(reward)
                except ValueError:
                    continue
            
            results['iteration_rewards'] = rewards
            results['total_iterations'] = len(rewards)
            if rewards:
                results['final_best_reward'] = max(rewards)
        
        # Extract individual iteration rewards
        individual_rewards = []
        for match in re.finditer(r'Iteration (\d+): Best Reward = ([\d\.\-]+)', content):
            iteration = int(match.group(1))
            reward = float(match.group(2))
            individual_rewards.append((iteration, reward))
        
        if individual_rewards:
            results['individual_iteration_rewards'] = individual_rewards
        
        # Check if experiment completed successfully
        if "FunSearch process completed" in content:
            results['experiment_completed'] = True
        
        # Extract abstraction summary
        abstraction_match = re.search(
            r'Total abstractions found across all islands: (\d+)', 
            content
        )
        if abstraction_match:
            results['abstractions_summary'] = int(abstraction_match.group(1))
        
        print(f"Parsed {log_file_path}: {len(rewards)} iterations, final reward: {results['final_best_reward']}")
        
    except Exception as e:
        print(f"Error parsing {log_file_path}: {e}")
        return None
    
    return results

def aggregate_experiments(experiment_dirs: List[str]) -> Dict:
    """Aggregate results from multiple experiment directories."""
    
    all_results = []
    valid_experiments = 0
    
    for exp_dir in experiment_dirs:
        log_file = os.path.join(exp_dir, "funsearch.log")
        result = parse_funsearch_log(log_file)
        
        if result is not None:
            all_results.append(result)
            valid_experiments += 1
        else:
            print(f"Skipping invalid experiment: {exp_dir}")
    
    if valid_experiments == 0:
        print("No valid experiments found!")
        return None
    
    print(f"\nSuccessfully parsed {valid_experiments} experiments")
    
    # Aggregate statistics
    final_rewards = [r['final_best_reward'] for r in all_results if r['final_best_reward'] is not None]
    completed_experiments = [r for r in all_results if r['experiment_completed']]
    
    # Calculate statistics
    stats = {
        'total_experiments': valid_experiments,
        'completed_experiments': len(completed_experiments),
        'final_rewards': final_rewards,
        'mean_final_reward': np.mean(final_rewards) if final_rewards else None,
        'std_final_reward': np.std(final_rewards) if final_rewards else None,
        'min_final_reward': np.min(final_rewards) if final_rewards else None,
        'max_final_reward': np.max(final_rewards) if final_rewards else None,
        'median_final_reward': np.median(final_rewards) if final_rewards else None,
        'all_results': all_results
    }
    
    return stats

def plot_convergence_curves(stats: Dict, output_dir: str):
    """Plot convergence curves showing average best reward by iteration."""
    
    plt.figure(figsize=(12, 8))
    
    # Plot individual experiment curves (faded)
    for i, result in enumerate(stats['all_results']):
        if 'individual_iteration_rewards' in result:
            iterations, rewards = zip(*result['individual_iteration_rewards'])
            plt.plot(iterations, rewards, alpha=0.2, linewidth=0.5, color='lightblue')
    
    # Calculate and plot mean curve with error bars
    max_iterations = max(len(r['iteration_rewards']) for r in stats['all_results'] if r['iteration_rewards'])
    
    if max_iterations > 0:
        mean_rewards = []
        std_rewards = []
        sem_rewards = []  # Standard error of the mean
        iteration_counts = []
        
        for iteration in range(1, max_iterations + 1):
            iteration_rewards = []
            for result in stats['all_results']:
                if len(result['iteration_rewards']) >= iteration:
                    iteration_rewards.append(result['iteration_rewards'][iteration - 1])
            
            if iteration_rewards:
                mean_rewards.append(np.mean(iteration_rewards))
                std_rewards.append(np.std(iteration_rewards))
                sem_rewards.append(np.std(iteration_rewards) / np.sqrt(len(iteration_rewards)))
                iteration_counts.append(len(iteration_rewards))
            else:
                mean_rewards.append(np.nan)
                std_rewards.append(np.nan)
                sem_rewards.append(np.nan)
                iteration_counts.append(0)
        
        iterations = range(1, len(mean_rewards) + 1)
        
        # Plot mean curve
        plt.plot(iterations, mean_rewards, 'b-', linewidth=3, label=f'Mean ({stats["total_experiments"]} experiments)')
        
        # Plot confidence intervals (95% CI using SEM)
        plt.fill_between(iterations, 
                        np.array(mean_rewards) - 1.96 * np.array(sem_rewards),
                        np.array(mean_rewards) + 1.96 * np.array(sem_rewards),
                        alpha=0.3, color='blue', label='95% CI')
        
        # Add iteration count annotations
        for i, count in enumerate(iteration_counts):
            if count < stats['total_experiments']:
                plt.annotate(f'n={count}', 
                           xy=(i+1, mean_rewards[i]), 
                           xytext=(5, 5), textcoords='offset points',
                           fontsize=8, alpha=0.7)
    
    plt.xlabel('Iteration')
    plt.ylabel('Average Best Reward')
    plt.title(f'FunSearch Convergence: Average Best Reward by Iteration\n({stats["total_experiments"]} experiments, 16 rollouts each)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save plot
    plot_file = os.path.join(output_dir, 'convergence_curves.png')
    plt.savefig(plot_file, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Convergence plot saved to: {plot_file}")
    
    # Also save the iteration-by-iteration data
    data_file = os.path.join(output_dir, 'iteration_data.csv')
    with open(data_file, 'w') as f:
        f.write("iteration,mean_reward,std_reward,sem_reward,n_experiments\n")
        for i in range(len(mean_rewards)):
            f.write(f"{i+1},{mean_rewards[i]:.4f},{std_rewards[i]:.4f},{sem_rewards[i]:.4f},{iteration_counts[i]}\n")
    
    print(f"Iteration data saved to: {data_file}")

def generate_summary_report(stats: Dict, output_dir: str):
    """Generate a comprehensive summary report."""
    
    report_file = os.path.join(output_dir, 'aggregation_summary.txt')
    
    with open(report_file, 'w') as f:
        f.write("FunSearch Experiment Aggregation Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Total experiments: {stats['total_experiments']}\n")
        f.write(f"Completed experiments: {stats['completed_experiments']}\n\n")
        
        if stats['final_rewards']:
            f.write("Final Reward Statistics:\n")
            f.write(f"  Mean: {stats['mean_final_reward']:.4f}\n")
            f.write(f"  Std Dev: {stats['std_final_reward']:.4f}\n")
            f.write(f"  Min: {stats['min_final_reward']:.4f}\n")
            f.write(f"  Max: {stats['max_final_reward']:.4f}\n")
            f.write(f"  Median: {stats['median_final_reward']:.4f}\n\n")
            
            # Confidence interval (95%)
            if len(stats['final_rewards']) > 1:
                confidence_interval = 1.96 * stats['std_final_reward'] / np.sqrt(len(stats['final_rewards']))
                f.write(f"95% Confidence Interval: ±{confidence_interval:.4f}\n")
                f.write(f"95% CI Range: [{stats['mean_final_reward'] - confidence_interval:.4f}, {stats['mean_final_reward'] + confidence_interval:.4f}]\n\n")
        
        f.write("Individual Experiment Results:\n")
        f.write("-" * 30 + "\n")
        for i, result in enumerate(stats['all_results']):
            f.write(f"Experiment {i+1}: {os.path.basename(result['experiment_dir'])}\n")
            f.write(f"  Final reward: {result['final_best_reward']:.4f}\n")
            f.write(f"  Iterations: {result['total_iterations']}\n")
            f.write(f"  Completed: {result['experiment_completed']}\n")
            if result['abstractions_summary'] is not None:
                f.write(f"  Abstractions: {result['abstractions_summary']}\n")
            f.write("\n")
    
    print(f"Summary report saved to: {report_file}")

def main():
    parser = argparse.ArgumentParser(description='Aggregate FunSearch experiment results')
    parser.add_argument('experiment_dirs', nargs='+', help='Experiment directories to aggregate')
    parser.add_argument('--output-dir', '-o', default='.', help='Output directory for aggregated results')
    parser.add_argument('--plot', action='store_true', help='Generate convergence plots')
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Aggregate experiments
    stats = aggregate_experiments(args.experiment_dirs)
    
    if stats is None:
        sys.exit(1)
    
    # Print summary to console
    print("\n" + "="*50)
    print("AGGREGATION SUMMARY")
    print("="*50)
    print(f"Total experiments: {stats['total_experiments']}")
    print(f"Completed experiments: {stats['completed_experiments']}")
    
    if stats['final_rewards']:
        print(f"\nFinal Reward Statistics:")
        print(f"  Mean: {stats['mean_final_reward']:.4f}")
        print(f"  Std Dev: {stats['std_final_reward']:.4f}")
        print(f"  Min: {stats['min_final_reward']:.4f}")
        print(f"  Max: {stats['max_final_reward']:.4f}")
        print(f"  Median: {stats['median_final_reward']:.4f}")
        
        if len(stats['final_rewards']) > 1:
            confidence_interval = 1.96 * stats['std_final_reward'] / np.sqrt(len(stats['final_rewards']))
            print(f"  95% Confidence Interval: ±{confidence_interval:.4f}")
    
    # Generate outputs
    generate_summary_report(stats, args.output_dir)
    
    if args.plot:
        plot_convergence_curves(stats, args.output_dir)
    
    print(f"\nResults saved to: {args.output_dir}")

if __name__ == "__main__":
    main()
