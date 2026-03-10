"""
Visualization module for volatility-targeting experiments.

Creates:
- Figure 1: Cumulative return curves for all strategies
- Figure 2: Running volatility with Monte Carlo confidence bands
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Optional
from pathlib import Path


# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 7)
plt.rcParams['font.size'] = 10


def plot_cumulative_returns(
    dates: pd.DatetimeIndex,
    results_dict: Dict[str, Dict],
    output_path: Optional[Path] = None,
    show: bool = False
) -> plt.Figure:
    """
    Plot cumulative return curves for all strategies (Figure 1).
    
    Parameters
    ----------
    dates : pd.DatetimeIndex
        Trading day dates
    results_dict : Dict[str, Dict]
        Dictionary mapping strategy names to results
    output_path : Optional[Path]
        Path to save figure (if None, does not save)
    show : bool
        Whether to display the figure
        
    Returns
    -------
    plt.Figure
        Figure object
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Define colors and line styles
    colors = {
        'IVV': '#1f77b4',
        'Open-loop': '#ff7f0e',
        'Vol control': '#2ca02c',
        'Lev control': '#d62728'
    }
    
    line_styles = {
        'IVV': '-',
        'Open-loop': '--',
        'Vol control': '-.',
        'Lev control': ':'
    }
    
    line_widths = {
        'IVV': 2.0,
        'Open-loop': 2.0,
        'Vol control': 2.5,
        'Lev control': 2.5
    }
    
    # Plot each strategy
    for strategy_name, results in results_dict.items():
        R_ind = results['R_ind']
        
        ax.plot(
            dates,
            R_ind[1:],  # Skip initial value of 1.0
            label=strategy_name,
            color=colors.get(strategy_name, 'black'),
            linestyle=line_styles.get(strategy_name, '-'),
            linewidth=line_widths.get(strategy_name, 2.0),
            alpha=0.9
        )
    
    # Formatting
    ax.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax.set_ylabel('Cumulative Return (Index Value)', fontsize=12, fontweight='bold')
    ax.set_title('Figure 1: Cumulative Returns of Four Volatility-Targeting Strategies on IVV (2000-2025)',
                 fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper left', fontsize=11, framealpha=0.95)
    ax.grid(True, alpha=0.3)
    
    # Format y-axis as currency
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'${y:.1f}'))
    
    # Add recession shading (optional - major recessions)
    recession_periods = [
        ('2001-03-01', '2001-11-30'),  # Dot-com crash
        ('2007-12-01', '2009-06-30'),  # Financial crisis
        ('2020-02-01', '2020-04-30'),  # COVID-19
    ]
    
    for start, end in recession_periods:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), alpha=0.1, color='gray', zorder=0)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Figure 1 saved to {output_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_running_volatility(
    dates: pd.DatetimeIndex,
    results_dict: Dict[str, Dict],
    mc_bands: Optional[tuple] = None,
    sigma_tar_annual: float = 0.15,
    output_path: Optional[Path] = None,
    show: bool = False
) -> plt.Figure:
    """
    Plot running volatility estimates with Monte Carlo confidence bands (Figure 2).
    
    Parameters
    ----------
    dates : pd.DatetimeIndex
        Trading day dates
    results_dict : Dict[str, Dict]
        Dictionary mapping strategy names to results
    mc_bands : Optional[tuple]
        Tuple of (median_band, lower_band, upper_band) from Monte Carlo simulation
    sigma_tar_annual : float
        Annualized target volatility (default: 0.15)
    output_path : Optional[Path]
        Path to save figure
    show : bool
        Whether to display the figure
        
    Returns
    -------
    plt.Figure
        Figure object
    """
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Plot Monte Carlo confidence bands if provided
    if mc_bands is not None:
        median_band, lower_band, upper_band = mc_bands
        
        # Shaded region for 10th-90th percentile
        ax.fill_between(
            dates,
            lower_band * 100,
            upper_band * 100,
            alpha=0.2,
            color='gray',
            label='MC 10th-90th percentile'
        )
        
        # Median line
        ax.plot(
            dates,
            median_band * 100,
            color='gray',
            linestyle='-',
            linewidth=1.0,
            alpha=0.5,
            label='MC median'
        )
    
    # Plot target volatility
    ax.axhline(
        sigma_tar_annual * 100,
        color='black',
        linestyle='--',
        linewidth=2.0,
        label='Target (15%)',
        zorder=10
    )
    
    # Define colors for strategies
    colors = {
        'IVV': '#1f77b4',
        'Open-loop': '#ff7f0e',
        'Vol control': '#2ca02c',
        'Lev control': '#d62728'
    }
    
    line_styles = {
        'IVV': '-',
        'Open-loop': '--',
        'Vol control': '-.',
        'Lev control': ':'
    }
    
    # Plot running volatility for each strategy
    for strategy_name, results in results_dict.items():
        sigma_hat_ind = results['sigma_hat_ind']
        sigma_hat_annual = sigma_hat_ind * np.sqrt(252)
        
        ax.plot(
            dates,
            sigma_hat_annual * 100,
            label=strategy_name,
            color=colors.get(strategy_name, 'black'),
            linestyle=line_styles.get(strategy_name, '-'),
            linewidth=2.0,
            alpha=0.8
        )
    
    # Formatting
    ax.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax.set_ylabel('Annualized Volatility (%)', fontsize=12, fontweight='bold')
    ax.set_title('Figure 2: Running EWMA Volatility Estimates with Monte Carlo Confidence Bands',
                 fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', fontsize=10, framealpha=0.95, ncol=2)
    ax.grid(True, alpha=0.3)
    
    # Set y-axis limits
    ax.set_ylim(0, 100)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Figure 2 saved to {output_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_weights_over_time(
    dates: pd.DatetimeIndex,
    results_dict: Dict[str, Dict],
    output_path: Optional[Path] = None,
    show: bool = False
) -> plt.Figure:
    """
    Plot portfolio weights over time for all strategies.
    
    Parameters
    ----------
    dates : pd.DatetimeIndex
        Trading day dates
    results_dict : Dict[str, Dict]
        Dictionary mapping strategy names to results
    output_path : Optional[Path]
        Path to save figure
    show : bool
        Whether to display the figure
        
    Returns
    -------
    plt.Figure
        Figure object
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    
    colors = {
        'IVV': '#1f77b4',
        'Open-loop': '#ff7f0e',
        'Vol control': '#2ca02c',
        'Lev control': '#d62728'
    }
    
    for idx, (strategy_name, results) in enumerate(results_dict.items()):
        ax = axes[idx]
        w = results['w']
        
        ax.plot(dates, w[1:], color=colors.get(strategy_name, 'black'), linewidth=1.5)
        ax.axhline(1.0, color='black', linestyle='--', linewidth=1.0, alpha=0.5)
        ax.axhline(1.5, color='red', linestyle='--', linewidth=1.0, alpha=0.5, label='Leverage limit')
        
        ax.set_xlabel('Date', fontsize=10)
        ax.set_ylabel('Risky Weight', fontsize=10)
        ax.set_title(f'{strategy_name} - Portfolio Weights', fontsize=11, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.6)
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Weights plot saved to {output_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig


def plot_drawdowns(
    dates: pd.DatetimeIndex,
    results_dict: Dict[str, Dict],
    output_path: Optional[Path] = None,
    show: bool = False
) -> plt.Figure:
    """
    Plot drawdown curves for all strategies.
    
    Parameters
    ----------
    dates : pd.DatetimeIndex
        Trading day dates
    results_dict : Dict[str, Dict]
        Dictionary mapping strategy names to results
    output_path : Optional[Path]
        Path to save figure
    show : bool
        Whether to display the figure
        
    Returns
    -------
    plt.Figure
        Figure object
    """
    fig, ax = plt.subplots(figsize=(14, 7))
    
    colors = {
        'IVV': '#1f77b4',
        'Open-loop': '#ff7f0e',
        'Vol control': '#2ca02c',
        'Lev control': '#d62728'
    }
    
    for strategy_name, results in results_dict.items():
        R_ind = results['R_ind']
        
        # Compute drawdown
        running_max = np.maximum.accumulate(R_ind)
        drawdown = (1.0 - R_ind / running_max) * 100
        
        ax.plot(
            dates,
            drawdown[1:],
            label=strategy_name,
            color=colors.get(strategy_name, 'black'),
            linewidth=2.0,
            alpha=0.8
        )
    
    ax.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax.set_ylabel('Drawdown (%)', fontsize=12, fontweight='bold')
    ax.set_title('Drawdown Comparison Across Strategies', fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper left', fontsize=11, framealpha=0.95)
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()
    
    plt.tight_layout()
    
    if output_path:
        fig.savefig(output_path, dpi=300, bbox_inches='tight')
        print(f"Drawdown plot saved to {output_path}")
    
    if show:
        plt.show()
    else:
        plt.close(fig)
    
    return fig
