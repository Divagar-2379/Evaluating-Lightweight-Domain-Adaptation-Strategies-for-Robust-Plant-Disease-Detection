"""
utils.py - Configuration management, logging helpers, and statistical analysis scripts (paired t-tests).
"""

import logging
import os
from scipy import stats

def setup_logger(name, log_file, level=logging.INFO):
    """
    Configures a logger to output to both console and log_file.
    """
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    
    # Create directory if it does not exist
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    handler = logging.FileHandler(log_file)
    handler.setFormatter(formatter)
    
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.addHandler(handler)
    logger.addHandler(console_handler)
    
    return logger

def perform_paired_ttest(baseline_scores, adapted_scores):
    """
    Performs a paired sample t-test to check if performance improvements are statistically significant.
    """
    t_stat, p_val = stats.ttest_rel(baseline_scores, adapted_scores)
    print(f"Paired T-Test Results:")
    print(f"T-statistic: {t_stat:.4f}")
    print(f"p-value: {p_val:.4f}")
    print(f"Statistically significant (p < 0.05)? {'Yes' if p_val < 0.05 else 'No'}")
    return t_stat, p_val
