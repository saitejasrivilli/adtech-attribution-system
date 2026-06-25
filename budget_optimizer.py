import numpy as np
from typing import Dict, List, Tuple
from dataclasses import dataclass


@dataclass
class ChannelBudget:
    channel: str
    current_budget: float
    current_roi: float
    conversions: int
    avg_order_value: float
    channel_cost: float


class BudgetOptimizer:
    def __init__(self):
        self.recommendations = []
    
    def analyze_channel_performance(self, channels: Dict[str, Dict]) -> List[ChannelBudget]:
        """Analyze performance of each channel"""
        channel_budgets = []
        
        for channel_name, data in channels.items():
            budget = data.get("budget", 0)
            revenue = data.get("revenue", 0)
            conversions = data.get("conversions", 0)
            avg_cost = data.get("avg_cost", 0)
            
            roi = (revenue - (conversions * avg_cost)) / (conversions * avg_cost) * 100 if conversions > 0 else 0
            
            channel_budgets.append(
                ChannelBudget(
                    channel=channel_name,
                    current_budget=budget,
                    current_roi=roi,
                    conversions=conversions,
                    avg_order_value=revenue / conversions if conversions > 0 else 0,
                    channel_cost=avg_cost
                )
            )
        
        return channel_budgets
    
    def calculate_optimal_allocation(self, channel_budgets: List[ChannelBudget], 
                                    total_budget: float, method: str = "roi") -> Dict:
        """Calculate optimal budget allocation"""
        
        if method == "roi":
            return self._roi_based_allocation(channel_budgets, total_budget)
        elif method == "roas":
            return self._roas_based_allocation(channel_budgets, total_budget)
        elif method == "proportional":
            return self._proportional_allocation(channel_budgets, total_budget)
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def _roi_based_allocation(self, channel_budgets: List[ChannelBudget], 
                            total_budget: float) -> Dict:
        """Allocate budget based on ROI (higher ROI gets more budget)"""
        
        # Sort by ROI
        sorted_channels = sorted(channel_budgets, key=lambda x: x.current_roi, reverse=True)
        
        # Calculate weights based on ROI
        roi_values = np.array([max(c.current_roi, 0) for c in sorted_channels])
        weights = roi_values / roi_values.sum() if roi_values.sum() > 0 else np.ones(len(roi_values)) / len(roi_values)
        
        allocation = {}
        for i, channel in enumerate(sorted_channels):
            allocated = total_budget * weights[i]
            current = channel.current_budget
            change = allocated - current
            change_pct = (change / current * 100) if current > 0 else 0
            
            allocation[channel.channel] = {
                "current_budget": current,
                "recommended_budget": round(allocated, 2),
                "change": round(change, 2),
                "change_percent": round(change_pct, 2),
                "current_roi": round(channel.current_roi, 2),
                "projected_roi": round(channel.current_roi, 2)  # Stays same if budget changes
            }
        
        return allocation
    
    def _roas_based_allocation(self, channel_budgets: List[ChannelBudget], 
                             total_budget: float) -> Dict:
        """Allocate based on ROAS (revenue per dollar spent)"""
        
        roas_values = np.array([c.avg_order_value for c in channel_budgets])
        weights = roas_values / roas_values.sum() if roas_values.sum() > 0 else np.ones(len(roas_values)) / len(roas_values)
        
        allocation = {}
        for i, channel in enumerate(channel_budgets):
            allocated = total_budget * weights[i]
            current = channel.current_budget
            change = allocated - current
            change_pct = (change / current * 100) if current > 0 else 0
            
            allocation[channel.channel] = {
                "current_budget": current,
                "recommended_budget": round(allocated, 2),
                "change": round(change, 2),
                "change_percent": round(change_pct, 2),
                "current_roas": round(channel.avg_order_value, 2),
                "projected_revenue": round(allocated * channel.avg_order_value, 2)
            }
        
        return allocation
    
    def _proportional_allocation(self, channel_budgets: List[ChannelBudget], 
                               total_budget: float) -> Dict:
        """Allocate proportionally to current conversions"""
        
        total_conversions = sum(c.conversions for c in channel_budgets)
        
        allocation = {}
        for channel in channel_budgets:
            proportion = channel.conversions / total_conversions if total_conversions > 0 else 0
            allocated = total_budget * proportion
            current = channel.current_budget
            change = allocated - current
            change_pct = (change / current * 100) if current > 0 else 0
            
            allocation[channel.channel] = {
                "current_budget": current,
                "recommended_budget": round(allocated, 2),
                "change": round(change, 2),
                "change_percent": round(change_pct, 2),
                "conversions": channel.conversions,
                "proportion": round(proportion * 100, 2)
            }
        
        return allocation
    
    def get_reallocation_impact(self, current_allocation: Dict[str, float],
                               recommended_allocation: Dict[str, float],
                               channel_metrics: Dict[str, Dict]) -> Dict:
        """Estimate impact of budget reallocation"""
        
        current_revenue = 0
        recommended_revenue = 0
        
        for channel, current_budget in current_allocation.items():
            metrics = channel_metrics.get(channel, {})
            roas = metrics.get("roas", 0)
            
            current_revenue += current_budget * roas
            recommended_budget = recommended_allocation.get(channel, current_budget)
            recommended_revenue += recommended_budget * roas
        
        additional_revenue = recommended_revenue - current_revenue
        revenue_lift_pct = (additional_revenue / current_revenue * 100) if current_revenue > 0 else 0
        
        return {
            "current_total_revenue": round(current_revenue, 2),
            "recommended_total_revenue": round(recommended_revenue, 2),
            "additional_revenue": round(additional_revenue, 2),
            "revenue_lift_percent": round(revenue_lift_pct, 2),
            "recommendation": "Approve reallocation" if additional_revenue > 0 else "No improvement expected"
        }
    
    def get_channel_recommendations(self, channel_budgets: List[ChannelBudget]) -> List[Dict]:
        """Get specific recommendations for each channel"""
        
        recommendations = []
        
        # Find high ROI channels that should get more budget
        high_performers = [c for c in channel_budgets if c.current_roi > np.mean([x.current_roi for x in channel_budgets])]
        low_performers = [c for c in channel_budgets if c.current_roi < np.mean([x.current_roi for x in channel_budgets])]
        
        for channel in high_performers:
            recommendations.append({
                "channel": channel.channel,
                "action": "INCREASE",
                "reason": f"High ROI ({channel.current_roi:.1f}%)",
                "target_increase_percent": 20,
                "risk_level": "low"
            })
        
        for channel in low_performers:
            recommendations.append({
                "channel": channel.channel,
                "action": "DECREASE" if channel.current_roi < 0 else "MONITOR",
                "reason": f"Low ROI ({channel.current_roi:.1f}%)" if channel.current_roi < 0 else "Underperforming",
                "target_decrease_percent": 10 if channel.current_roi < 0 else 0,
                "risk_level": "high" if channel.current_roi < 0 else "medium"
            })
        
        return recommendations
