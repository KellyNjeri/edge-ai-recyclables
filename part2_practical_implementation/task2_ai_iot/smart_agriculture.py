# part2_practical_implementation/task2_ai_iot/smart_agriculture.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from datetime import datetime, timedelta
import json

class SmartAgricultureSystem:
    def __init__(self):
        self.sensors = {
            'soil_moisture': [],
            'temperature': [],
            'humidity': [],
            'npk_levels': {'N': [], 'P': [], 'K': []},
            'ph_level': []
        }
        self.crop_data = {}
        self.weather_data = {}
        
    def simulate_sensor_data(self, days=30):
        """Simulate sensor data for demonstration"""
        base_date = datetime.now()
        
        for day in range(days):
            date = base_date - timedelta(days=days-day)
            
            # Simulate realistic sensor readings
            self.sensors['soil_moisture'].append({
                'date': date,
                'value': np.random.normal(45, 10)  # percentage
            })
            
            self.sensors['temperature'].append({
                'date': date,
                'value': np.random.normal(25, 5)  # celsius
            })
            
            self.sensors['humidity'].append({
                'date': date,
                'value': np.random.normal(60, 15)  # percentage
            })
            
            self.sensors['npk_levels']['N'].append({
                'date': date,
                'value': np.random.normal(150, 30)  # ppm
            })
            
            self.sensors['ph_level'].append({
                'date': date,
                'value': np.random.normal(6.5, 0.5)  # pH
            })
    
    def create_yield_prediction_model(self):
        """Create AI model for crop yield prediction"""
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.model_selection import train_test_split
        
        # Prepare features from sensor data
        features = []
        targets = []
        
        for i in range(len(self.sensors['soil_moisture'])-7):
            # Use past week data to predict next week's growth
            feature_vector = [
                self.sensors['soil_moisture'][i]['value'],
                self.sensors['temperature'][i]['value'],
                self.sensors['humidity'][i]['value'],
                self.sensors['npk_levels']['N'][i]['value'],
                self.sensors['ph_level'][i]['value']
            ]
            
            # Simulate yield target (in reality, this would be actual yield data)
            target = (feature_vector[0] * 0.3 +  # soil moisture impact
                     feature_vector[1] * 0.2 +   # temperature impact  
                     feature_vector[3] * 0.4 +   # nitrogen impact
                     np.random.normal(50, 10))   # random variation
            
            features.append(feature_vector)
            targets.append(target)
        
        X_train, X_test, y_train, y_test = train_test_split(
            features, targets, test_size=0.2, random_state=42
        )
        
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Evaluate model
        train_score = model.score(X_train, y_train)
        test_score = model.score(X_test, y_test)
        
        return model, train_score, test_score
    
    def generate_data_flow_diagram(self):
        """Generate data flow diagram for the AI-IoT system"""
        plt.figure(figsize=(12, 8))
        
        # Create directed graph
        G = nx.DiGraph()
        
        # Add nodes
        nodes = [
            'Field Sensors', 'IoT Gateway', 'Edge AI Processor',
            'Yield Prediction Model', 'Farm Management Dashboard',
            'Weather API', 'Cloud Analytics', 'Mobile Alerts'
        ]
        
        for node in nodes:
            G.add_node(node)
        
        # Add edges
        edges = [
            ('Field Sensors', 'IoT Gateway'),
            ('IoT Gateway', 'Edge AI Processor'),
            ('Edge AI Processor', 'Yield Prediction Model'),
            ('Yield Prediction Model', 'Farm Management Dashboard'),
            ('Weather API', 'Cloud Analytics'),
            ('Cloud Analytics', 'Yield Prediction Model'),
            ('Farm Management Dashboard', 'Mobile Alerts')
        ]
        
        for edge in edges:
            G.add_edge(edge[0], edge[1])
        
        # Define positions
        pos = {
            'Field Sensors': (0, 0),
            'IoT Gateway': (2, 0),
            'Edge AI Processor': (4, 0),
            'Yield Prediction Model': (6, 0),
            'Farm Management Dashboard': (8, 0),
            'Weather API': (4, 2),
            'Cloud Analytics': (6, 2),
            'Mobile Alerts': (8, -1)
        }
        
        # Draw the graph
        nx.draw(G, pos, with_labels=True, node_color='lightblue', 
                node_size=3000, arrowsize=20, font_size=8,
                font_weight='bold', edge_color='gray')
        
        plt.title('AI-IoT Smart Agriculture Data Flow Diagram', size=14)
        plt.savefig('results/agriculture_data_flow.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_insights(self):
        """Generate actionable insights from sensor data"""
        insights = []
        
        # Analyze soil moisture
        moisture_values = [s['value'] for s in self.sensors['soil_moisture']]
        avg_moisture = np.mean(moisture_values)
        
        if avg_moisture < 30:
            insights.append("⚠️ Low soil moisture detected. Consider irrigation.")
        elif avg_moisture > 70:
            insights.append("⚠️ High soil moisture detected. Risk of overwatering.")
        
        # Analyze NPK levels
        nitrogen_values = [s['value'] for s in self.sensors['npk_levels']['N']]
        avg_nitrogen = np.mean(nitrogen_values)
        
        if avg_nitrogen < 100:
            insights.append("🔶 Low nitrogen levels. Consider fertilization.")
        elif avg_nitrogen > 200:
            insights.append("🔶 High nitrogen levels. Adjust fertilizer application.")
        
        # Temperature analysis
        temp_values = [s['value'] for s in self.sensors['temperature']]
        avg_temp = np.mean(temp_values)
        
        if avg_temp < 15:
            insights.append("🌡️ Low temperature alert. Consider crop protection.")
        elif avg_temp > 35:
            insights.append("🌡️ High temperature alert. Risk of heat stress.")
        
        return insights

def main():
    # Initialize smart agriculture system
    ag_system = SmartAgricultureSystem()
    
    # Simulate 30 days of sensor data
    print("Simulating sensor data...")
    ag_system.simulate_sensor_data(days=30)
    
    # Create yield prediction model
    print("Training yield prediction model...")
    model, train_score, test_score = ag_system.create_yield_prediction_model()
    
    print(f"Model Training R² Score: {train_score:.4f}")
    print(f"Model Test R² Score: {test_score:.4f}")
    
    # Generate data flow diagram
    print("Generating data flow diagram...")
    ag_system.generate_data_flow_diagram()
    
    # Generate insights
    insights = ag_system.generate_insights()
    print("\n=== Agricultural Insights ===")
    for insight in insights:
        print(f"- {insight}")
    
    # Save system configuration
    config = {
        'sensors_used': [
            'soil_moisture', 'temperature', 'humidity', 
            'npk_sensor', 'ph_sensor'
        ],
        'ai_model': 'RandomForestRegressor',
        'prediction_target': 'crop_yield',
        'model_performance': {
            'training_score': float(train_score),
            'test_score': float(test_score)
        },
        'generated_insights': insights
    }
    
    with open('results/agriculture_system_config.json', 'w') as f:
        json.dump(config, f, indent=2)

if __name__ == "__main__":
    main()