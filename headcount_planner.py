"""
Headcount Planning Module
Converts call volume predictions into staffing requirements
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


class HeadcountPlanner:
    """Plan call center headcount based on predicted call volume"""
    
    def __init__(self, call_volume_forecast, service_level_target=0.8, 
                 avg_call_duration_min=5, agent_utilization=0.85, 
                 operating_hours_per_day=24):
        """
        Initialize headcount planner
        
        Parameters:
        -----------
        call_volume_forecast : pd.Series or array
            Predicted call volumes (calls per day)
        service_level_target : float
            Target service level (e.g., 0.8 = 80% of calls answered within threshold)
        avg_call_duration_min : float
            Average call duration in minutes
        agent_utilization : float
            Agent utilization rate (time on calls / total available time)
        operating_hours_per_day : int
            Operating hours per day (24 for 24/7, 16 for 8am-midnight, etc.)
        """
        self.call_volume_forecast = pd.Series(call_volume_forecast) if not isinstance(call_volume_forecast, pd.Series) else call_volume_forecast
        self.service_level_target = service_level_target
        self.avg_call_duration_min = avg_call_duration_min
        self.agent_utilization = agent_utilization
        self.operating_hours_per_day = operating_hours_per_day
        
    def calculate_headcount_erlang_c(self, calls_per_hour, target_answer_time_sec=20):
        """
        Calculate required headcount using Erlang C formula approximation
        This is a simplified version - for production, use proper Erlang C library
        """
        if calls_per_hour <= 0:
            return 1
        
        # Convert call duration to hours
        avg_call_duration_hr = self.avg_call_duration_min / 60
        
        # Offered load (Erlangs)
        offered_load = calls_per_hour * avg_call_duration_hr
        
        # Simple approximation: offered_load * service_level_multiplier
        # In practice, use proper Erlang C calculation
        service_level_multiplier = 1.2 if self.service_level_target >= 0.8 else 1.1
        
        # Base agents needed
        base_agents = offered_load * service_level_multiplier
        
        # Adjust for utilization
        agents_needed = base_agents / self.agent_utilization
        
        # Minimum 1 agent, round up
        return max(1, int(np.ceil(agents_needed)))
    
    def calculate_headcount_simple(self, calls_per_day):
        """
        Simplified headcount calculation for presentation
        Based on average calls per agent per day capacity
        """
        if calls_per_day <= 0:
            return 1
        
        # Minutes available per agent per day
        minutes_per_agent_per_day = (self.operating_hours_per_day * 60) * self.agent_utilization
        
        # Calls per agent per day (capacity)
        calls_per_agent_per_day = minutes_per_agent_per_day / self.avg_call_duration_min
        
        # Agents needed
        agents_needed = calls_per_day / calls_per_agent_per_day
        
        # Add buffer for service level (20% buffer for 80% service level)
        buffer_multiplier = 1 / self.service_level_target
        agents_needed = agents_needed * buffer_multiplier
        
        return max(1, int(np.ceil(agents_needed)))
    
    def plan_headcount(self, method='simple'):
        """
        Generate headcount plan based on call volume forecast
        
        Parameters:
        -----------
        method : str
            'simple' or 'erlang' - method for calculating headcount
        """
        if method == 'simple':
            headcount = self.call_volume_forecast.apply(self.calculate_headcount_simple)
        else:
            # Convert daily to hourly for Erlang C
            calls_per_hour = self.call_volume_forecast / self.operating_hours_per_day
            headcount = calls_per_hour.apply(self.calculate_headcount_erlang_c)
        
        plan_df = pd.DataFrame({
            'date': headcount.index if hasattr(headcount, 'index') else range(len(headcount)),
            'predicted_calls': self.call_volume_forecast.values,
            'required_agents': headcount.values
        })
        
        self.headcount_plan = plan_df
        return plan_df
    
    def calculate_cost(self, avg_agent_cost_per_day=150):
        """
        Calculate staffing cost based on headcount plan
        
        Parameters:
        -----------
        avg_agent_cost_per_day : float
            Average cost per agent per day (salary + benefits + overhead)
        """
        if not hasattr(self, 'headcount_plan'):
            self.plan_headcount()
        
        plan_df = self.headcount_plan.copy()
        plan_df['daily_cost'] = plan_df['required_agents'] * avg_agent_cost_per_day
        
        return plan_df
    
    def visualize_headcount_plan(self, figsize=(14, 8)):
        """Visualize headcount plan"""
        if not hasattr(self, 'headcount_plan'):
            self.plan_headcount()
        
        fig, axes = plt.subplots(3, 1, figsize=figsize, sharex=True)
        
        # Convert date index if needed
        dates = self.headcount_plan['date']
        if not isinstance(dates.iloc[0], pd.Timestamp):
            try:
                dates = pd.to_datetime(dates)
            except:
                dates = range(len(dates))
        
        # Plot 1: Call Volume
        axes[0].plot(dates, self.headcount_plan['predicted_calls'], 
                    linewidth=2, color='blue', label='Predicted Calls')
        axes[0].set_ylabel('Calls per Day', fontsize=12)
        axes[0].set_title('Call Volume Forecast and Headcount Planning', fontsize=14, fontweight='bold')
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()
        
        # Plot 2: Required Agents
        axes[1].plot(dates, self.headcount_plan['required_agents'], 
                    linewidth=2, color='green', label='Required Agents')
        axes[1].fill_between(dates, 0, self.headcount_plan['required_agents'], 
                            alpha=0.3, color='green')
        axes[1].set_ylabel('Number of Agents', fontsize=12)
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()
        
        # Plot 3: Daily Cost (if calculated)
        if 'daily_cost' in self.headcount_plan.columns:
            axes[2].plot(dates, self.headcount_plan['daily_cost'], 
                        linewidth=2, color='red', label='Daily Staffing Cost')
            axes[2].fill_between(dates, 0, self.headcount_plan['daily_cost'], 
                                alpha=0.3, color='red')
            axes[2].set_ylabel('Daily Cost (£)', fontsize=12)
            axes[2].set_xlabel('Date', fontsize=12)
            axes[2].grid(True, alpha=0.3)
            axes[2].legend()
        
        plt.tight_layout()
        plt.savefig('headcount_planning.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return fig
    
    def get_summary_statistics(self):
        """Get summary statistics for headcount planning"""
        if not hasattr(self, 'headcount_plan'):
            self.plan_headcount()
        
        summary = {
            'avg_calls_per_day': self.headcount_plan['predicted_calls'].mean(),
            'max_calls_per_day': self.headcount_plan['predicted_calls'].max(),
            'min_calls_per_day': self.headcount_plan['predicted_calls'].min(),
            'avg_agents_needed': self.headcount_plan['required_agents'].mean(),
            'max_agents_needed': self.headcount_plan['required_agents'].max(),
            'min_agents_needed': self.headcount_plan['required_agents'].min(),
        }
        
        if 'daily_cost' in self.headcount_plan.columns:
            summary['avg_daily_cost'] = self.headcount_plan['daily_cost'].mean()
            summary['total_forecast_cost'] = self.headcount_plan['daily_cost'].sum()
        
        return summary

