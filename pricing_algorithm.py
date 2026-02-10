import numpy as np
from scipy.optimize import minimize

class DynamicPricingAlgorithm:
    def __init__(self, base_price, price_sensitivity=0.5, demand_elasticity=1.2):
        """
        Initialize dynamic pricing algorithm.

        This class provides dynamic pricing optimization based on demand forecasts
        and current conditions, optimized for Pentium processors with efficient calculations.

        Args:
            base_price (float): Base price for the product/service
            price_sensitivity (float): Price sensitivity factor (default: 0.5)
            demand_elasticity (float): Demand elasticity factor (default: 1.2)
        """
        self.base_price = base_price
        self.price_sensitivity = price_sensitivity
        self.demand_elasticity = demand_elasticity
        self.current_price = base_price

    def calculate_optimal_price(self, forecasted_demand, current_demand, capacity):
        """
        Calculate optimal price based on demand forecast and current conditions.

        Uses optimization to maximize profit while considering capacity constraints
        and demand elasticity. The objective function balances revenue and cost
        with penalties for exceeding capacity.

        Args:
            forecasted_demand (float): Forecasted demand for the period
            current_demand (float): Current demand level
            capacity (int): Maximum capacity available

        Returns:
            float: Optimal price recommendation
        """
        # Define objective function: maximize revenue - cost
        def objective(price):
            # Price-demand relationship
            demand = forecasted_demand * (self.base_price / price) ** self.demand_elasticity

            # Revenue
            revenue = price * demand

            # Cost (simplified - could include operational costs)
            cost = 0.3 * demand  # Example: $0.3 per unit cost (more realistic)

            # Profit
            profit = revenue - cost

            # Penalty for exceeding capacity
            if demand > capacity:
                profit -= 100 * (demand - capacity)  # More reasonable penalty

            return -profit  # Minimize negative profit

        # Price bounds
        price_bounds = (self.base_price * 0.5, self.base_price * 2.0)

        # Initial guess
        initial_price = self.current_price

        # Optimize price
        result = minimize(
            objective,
            initial_price,
            bounds=[price_bounds],
            method='L-BFGS-B',
            options={'maxiter': 50}  # Limited iterations for Pentium
        )

        optimal_price = result.x[0]
        self.current_price = optimal_price

        return optimal_price

    def adjust_price_for_time(self, hour, day_of_week):
        """
        Adjust price based on time-based demand patterns.

        Applies time-based multipliers to the current price based on typical
        demand patterns throughout the day and week.

        Args:
            hour (int): Current hour (0-23)
            day_of_week (int): Current day of week (0-6, where 0 is Monday)

        Returns:
            float: Time-adjusted price
        """
        # Time-based multipliers
        time_multipliers = {
            'morning_peak': 1.2,  # 7-9 AM
            'evening_peak': 1.3,  # 5-8 PM
            'weekend': 1.1,
            'weekday': 1.0
        }

        multiplier = 1.0

        # Morning peak
        if 7 <= hour <= 9:
            multiplier = time_multipliers['morning_peak']
        # Evening peak
        elif 17 <= hour <= 20:
            multiplier = time_multipliers['evening_peak']
        # Weekend
        elif day_of_week >= 5:
            multiplier = time_multipliers['weekend']
        else:
            multiplier = time_multipliers['weekday']

        return self.current_price * multiplier

    def get_price_recommendations(self, forecasted_demand, current_demand, capacity, hour, day_of_week):
        """
        Get comprehensive price recommendations.

        Combines optimal price calculation with time-based adjustments to provide
        a comprehensive set of price recommendations for decision making.

        Args:
            forecasted_demand (float): Forecasted demand for the period
            current_demand (float): Current demand level
            capacity (int): Maximum capacity available
            hour (int): Current hour (0-23)
            day_of_week (int): Current day of week (0-6, where 0 is Monday)

        Returns:
            dict: Dictionary containing optimal_price, time_adjusted_price,
                  recommended_price, price_sensitivity, and demand_elasticity
        """
        optimal_price = self.calculate_optimal_price(forecasted_demand, current_demand, capacity)
        time_adjusted_price = self.adjust_price_for_time(hour, day_of_week)

        return {
            'optimal_price': optimal_price,
            'time_adjusted_price': time_adjusted_price,
            'recommended_price': (optimal_price + time_adjusted_price) / 2,
            'price_sensitivity': self.price_sensitivity,
            'demand_elasticity': self.demand_elasticity
        }