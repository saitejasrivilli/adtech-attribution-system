import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass
from datetime import datetime


@dataclass
class ABTestConfig:
    test_name: str
    control_model: str
    variant_model: str
    sample_size: int = 1000
    confidence_level: float = 0.95


@dataclass
class ABTestMetrics:
    control_mean: float
    variant_mean: float
    control_std: float
    variant_std: float
    p_value: float
    effect_size: float
    statistically_significant: bool
    winner: str


class ABTestFramework:
    def __init__(self):
        self.tests = {}
        self.results = []
    
    def create_test(self, config: ABTestConfig) -> str:
        test_id = f"test_{len(self.tests) + 1}"
        self.tests[test_id] = {
            "config": config,
            "control_results": [],
            "variant_results": [],
            "created_at": datetime.utcnow(),
            "status": "running"
        }
        return test_id
    
    def record_journey(self, test_id: str, model_used: str, attribution_accuracy: float, roi_impact: float):
        """Record a journey result in A/B test"""
        if test_id not in self.tests:
            raise ValueError(f"Test {test_id} not found")
        
        test = self.tests[test_id]
        config = test["config"]
        
        if model_used == config.control_model:
            test["control_results"].append({
                "accuracy": attribution_accuracy,
                "roi": roi_impact
            })
        elif model_used == config.variant_model:
            test["variant_results"].append({
                "accuracy": attribution_accuracy,
                "roi": roi_impact
            })
        else:
            raise ValueError(f"Invalid model {model_used}")
    
    def analyze_test(self, test_id: str, metric: str = "accuracy") -> ABTestMetrics:
        """Analyze A/B test results"""
        if test_id not in self.tests:
            raise ValueError(f"Test {test_id} not found")
        
        test = self.tests[test_id]
        control_data = np.array([r[metric] for r in test["control_results"]])
        variant_data = np.array([r[metric] for r in test["variant_results"]])
        
        if len(control_data) == 0 or len(variant_data) == 0:
            raise ValueError("Not enough data to analyze test")
        
        # T-test
        from scipy import stats
        t_stat, p_value = stats.ttest_ind(control_data, variant_data)
        
        control_mean = np.mean(control_data)
        variant_mean = np.mean(variant_data)
        control_std = np.std(control_data)
        variant_std = np.std(variant_data)
        
        # Cohen's d
        pooled_std = np.sqrt(((len(control_data) - 1) * control_std**2 + 
                             (len(variant_data) - 1) * variant_std**2) / 
                             (len(control_data) + len(variant_data) - 2))
        effect_size = abs(variant_mean - control_mean) / pooled_std if pooled_std > 0 else 0
        
        significance_level = 1 - test["config"].confidence_level
        is_significant = p_value < significance_level
        
        winner = test["config"].variant_model if variant_mean > control_mean else test["config"].control_model
        if not is_significant:
            winner = "No significant difference"
        
        return ABTestMetrics(
            control_mean=float(control_mean),
            variant_mean=float(variant_mean),
            control_std=float(control_std),
            variant_std=float(variant_std),
            p_value=float(p_value),
            effect_size=float(effect_size),
            statistically_significant=bool(is_significant),
            winner=winner
        )
    
    def get_sample_size_recommendation(self, baseline_mean: float, desired_lift: float, 
                                     baseline_std: float, alpha: float = 0.05, beta: float = 0.2) -> int:
        """Calculate required sample size for statistical significance"""
        from scipy import stats
        
        # Using t-test sample size calculation
        z_alpha = stats.norm.ppf(1 - alpha/2)
        z_beta = stats.norm.ppf(1 - beta)
        
        effect_size = (desired_lift * baseline_mean) / baseline_std
        n = (2 * ((z_alpha + z_beta) ** 2) * (baseline_std ** 2)) / (effect_size ** 2)
        
        return int(np.ceil(n))
    
    def recommend_winner(self, test_id: str, metric: str = "accuracy") -> Dict:
        """Get winner recommendation with confidence"""
        metrics = self.analyze_test(test_id, metric)
        
        recommendation = {
            "test_id": test_id,
            "metric": metric,
            "control_model": self.tests[test_id]["config"].control_model,
            "variant_model": self.tests[test_id]["config"].variant_model,
            "winner": metrics.winner,
            "control_performance": {
                "mean": metrics.control_mean,
                "std": metrics.control_std
            },
            "variant_performance": {
                "mean": metrics.variant_mean,
                "std": metrics.variant_std
            },
            "effect_size": metrics.effect_size,
            "p_value": metrics.p_value,
            "statistically_significant": metrics.statistically_significant,
            "lift": round((metrics.variant_mean - metrics.control_mean) / metrics.control_mean * 100, 2)
        }
        
        return recommendation
    
    def get_test_status(self, test_id: str) -> Dict:
        """Get current test status"""
        if test_id not in self.tests:
            raise ValueError(f"Test {test_id} not found")
        
        test = self.tests[test_id]
        config = test["config"]
        
        control_count = len(test["control_results"])
        variant_count = len(test["variant_results"])
        progress = (control_count + variant_count) / (2 * config.sample_size) * 100
        
        return {
            "test_id": test_id,
            "status": test["status"],
            "control_model": config.control_model,
            "variant_model": config.variant_model,
            "control_count": control_count,
            "variant_count": variant_count,
            "sample_size": config.sample_size,
            "progress_percent": round(progress, 2),
            "created_at": test["created_at"].isoformat()
        }
    
    def stop_test(self, test_id: str) -> Dict:
        """Stop test and get final results"""
        if test_id not in self.tests:
            raise ValueError(f"Test {test_id} not found")
        
        test = self.tests[test_id]
        test["status"] = "stopped"
        
        metrics = self.analyze_test(test_id)
        return {
            "test_id": test_id,
            "status": "stopped",
            "results": {
                "control_mean": metrics.control_mean,
                "variant_mean": metrics.variant_mean,
                "effect_size": metrics.effect_size,
                "p_value": metrics.p_value,
                "statistically_significant": metrics.statistically_significant,
                "winner": metrics.winner
            }
        }
