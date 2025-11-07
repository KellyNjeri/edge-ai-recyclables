import matplotlib.pyplot as plt
import networkx as nx
import matplotlib.patches as patches

def create_smart_agriculture_data_flow():
    """Create detailed data flow diagram for AI-IoT agriculture system"""
    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    
    # Define nodes with positions and types
    nodes = {
        'Field Sensors': {'pos': (1, 8), 'type': 'sensor', 'color': '#4CAF50'},
        'Weather Station': {'pos': (1, 6), 'type': 'sensor', 'color': '#2196F3'},
        'Drone Imaging': {'pos': (1, 4), 'type': 'sensor', 'color': '#FF9800'},
        'IoT Gateway': {'pos': (4, 7), 'type': 'gateway', 'color': '#9C27B0'},
        'Edge AI Processor': {'pos': (7, 7), 'type': 'processor', 'color': '#F44336'},
        'Yield Prediction AI': {'pos': (10, 8), 'type': 'ai', 'color': '#E91E63'},
        'Disease Detection AI': {'pos': (10, 6), 'type': 'ai', 'color': '#E91E63'},
        'Irrigation Control AI': {'pos': (10, 4), 'type': 'ai', 'color': '#E91E63'},
        'Farm Management Dashboard': {'pos': (13, 7), 'type': 'dashboard', 'color': '#607D8B'},
        'Mobile Alerts': {'pos': (13, 5), 'type': 'output', 'color': '#FF5722'},
        'Automated Irrigation': {'pos': (13, 3), 'type': 'actuator', 'color': '#009688'}
    }
    
    # Define data flows
    data_flows = [
        ('Field Sensors', 'IoT Gateway', 'Sensor Data'),
        ('Weather Station', 'IoT Gateway', 'Weather Data'),
        ('Drone Imaging', 'IoT Gateway', 'Aerial Imagery'),
        ('IoT Gateway', 'Edge AI Processor', 'Aggregated Data'),
        ('Edge AI Processor', 'Yield Prediction AI', 'Processed Features'),
        ('Edge AI Processor', 'Disease Detection AI', 'Image Features'),
        ('Edge AI Processor', 'Irrigation Control AI', 'Soil Metrics'),
        ('Yield Prediction AI', 'Farm Management Dashboard', 'Yield Forecast'),
        ('Disease Detection AI', 'Farm Management Dashboard', 'Health Alerts'),
        ('Irrigation Control AI', 'Farm Management Dashboard', 'Watering Schedule'),
        ('Farm Management Dashboard', 'Mobile Alerts', 'Notifications'),
        ('Farm Management Dashboard', 'Automated Irrigation', 'Control Signals')
    ]
    
    # Draw nodes
    for node, info in nodes.items():
        color = info['color']
        pos = info['pos']
        
        # Different shapes for different node types
        if info['type'] == 'sensor':
            circle = plt.Circle(pos, 0.4, color=color, alpha=0.8, ec='black', lw=2)
            ax.add_patch(circle)
            ax.text(pos[0], pos[1], node, ha='center', va='center', 
                   fontsize=9, fontweight='bold', color='white')
        elif info['type'] == 'gateway':
            rect = patches.Rectangle((pos[0]-0.5, pos[1]-0.3), 1.0, 0.6,
                                   linewidth=2, edgecolor='black', 
                                   facecolor=color, alpha=0.8)
            ax.add_patch(rect)
            ax.text(pos[0], pos[1], node, ha='center', va='center', 
                   fontsize=8, fontweight='bold', color='white')
        else:
            circle = plt.Circle(pos, 0.5, color=color, alpha=0.8, ec='black', lw=2)
            ax.add_patch(circle)
            ax.text(pos[0], pos[1], node, ha='center', va='center', 
                   fontsize=8, fontweight='bold', color='white')
    
    # Draw data flows with arrows
    for source, target, label in data_flows:
        start_pos = nodes[source]['pos']
        end_pos = nodes[target]['pos']
        
        # Adjust start and end points to avoid overlapping node boundaries
        dx = end_pos[0] - start_pos[0]
        dy = end_pos[1] - start_pos[1]
        distance = (dx**2 + dy**2)**0.5
        
        # Normalize and adjust
        start_adj = (start_pos[0] + 0.5*dx/distance, start_pos[1] + 0.5*dy/distance)
        end_adj = (end_pos[0] - 0.5*dx/distance, end_pos[1] - 0.5*dy/distance)
        
        # Draw arrow
        ax.annotate('', xy=end_adj, xytext=start_adj,
                   arrowprops=dict(arrowstyle='->', lw=2, color='blue', alpha=0.7))
        
        # Add data type label
        mid_x = (start_pos[0] + end_pos[0]) / 2
        mid_y = (start_pos[1] + end_pos[1]) / 2
        
        # Offset label slightly
        offset_x = -dy / distance * 0.3
        offset_y = dx / distance * 0.3
        
        ax.text(mid_x + offset_x, mid_y + offset_y, label, 
               fontsize=7, ha='center', va='center',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    
    # Add legend
    legend_elements = [
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#4CAF50', 
                  markersize=10, label='Sensors'),
        plt.Line2D([0], [0], marker='s', color='w', markerfacecolor='#9C27B0', 
                  markersize=10, label='Gateway'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#F44336', 
                  markersize=10, label='Processor'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#E91E63', 
                  markersize=10, label='AI Models'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#607D8B', 
                  markersize=10, label='Dashboard'),
        plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='#009688', 
                  markersize=10, label='Actuators')
    ]
    
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(0, 1))
    
    # Set limits and title
    ax.set_xlim(0, 15)
    ax.set_ylim(2, 10)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('AI-IoT Smart Agriculture System Data Flow', 
                fontsize=16, fontweight='bold', pad=20)
    
    # Add process description
    description = """
    Data Flow Process:
    1. Sensors collect field data (soil, weather, images)
    2. IoT Gateway aggregates and preprocesses data
    3. Edge AI Processor performs initial analysis
    4. Specialized AI models make predictions
    5. Farm Dashboard displays insights and recommendations
    6. Automated systems execute actions
    """
    
    ax.text(0.5, 1.5, description, fontsize=10, 
           bbox=dict(boxstyle="round,pad=1", facecolor="lightblue", alpha=0.5),
           verticalalignment='top')
    
    plt.tight_layout()
    plt.savefig('results/agriculture_data_flow_detailed.png', 
                dpi=300, bbox_inches='tight')
    plt.show()

def create_system_architecture_diagram():
    """Create system architecture diagram"""
    fig, ax = plt.subplots(1, 1, figsize=(14, 8))
    
    # Define layers
    layers = {
        'Sensing Layer': {'y': 7, 'components': [
            'Soil Moisture Sensors', 'Temperature Sensors', 
            'NPK Sensors', 'Drone Cameras', 'Weather Stations'
        ]},
        'Network Layer': {'y': 5, 'components': [
            'IoT Gateways', 'LoRaWAN', '5G/WiFi', 'Edge Nodes'
        ]},
        'Processing Layer': {'y': 3, 'components': [
            'Edge AI Models', 'Cloud AI Services', 
            'Data Analytics', 'Model Training'
        ]},
        'Application Layer': {'y': 1, 'components': [
            'Farm Dashboard', 'Mobile App', 
            'Automated Controls', 'Alert System'
        ]}
    }
    
    # Draw layers
    for layer_name, layer_info in layers.items():
        y = layer_info['y']
        
        # Draw layer rectangle
        rect = patches.Rectangle((0.5, y-0.8), 13, 1.6,
                               linewidth=2, edgecolor='black', 
                               facecolor='lightgray', alpha=0.3)
        ax.add_patch(rect)
        
        # Layer title
        ax.text(0.8, y, layer_name, fontsize=12, fontweight='bold',
               ha='left', va='center')
        
        # Components
        components = layer_info['components']
        for i, component in enumerate(components):
            x = 3 + i * 2.5
            if i >= 3:  # Wrap to next row if too many components
                x = 3 + (i-3) * 2.5
                y_component = y - 0.3
            else:
                y_component = y + 0.3
            
            circle = plt.Circle((x, y_component), 0.4, 
                              color='skyblue', alpha=0.7, ec='black')
            ax.add_patch(circle)
            ax.text(x, y_component, component, fontsize=7, 
                   ha='center', va='center', fontweight='bold')
    
    # Add data flow arrows between layers
    for i in range(len(layers)-1):
        current_layer = list(layers.keys())[i]
        next_layer = list(layers.keys())[i+1]
        
        start_y = layers[current_layer]['y'] - 0.8
        end_y = layers[next_layer]['y'] + 0.8
        
        for x in [4, 7, 10]:
            ax.annotate('', xy=(x, end_y), xytext=(x, start_y),
                       arrowprops=dict(arrowstyle='->', lw=2, color='red', alpha=0.6))
    
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 8)
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title('Smart Agriculture System Architecture', 
                fontsize=16, fontweight='bold', pad=20)
    
    plt.tight_layout()
    plt.savefig('results/system_architecture.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    create_smart_agriculture_data_flow()
    create_system_architecture_diagram()