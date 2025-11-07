# part2_practical_implementation/task3_ethics_medicine/bias_analysis.py

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

class MedicalBiasAnalyzer:
    def __init__(self):
        self.dataset = None
        self.models = {}
        self.bias_metrics = {}
        
    def generate_synthetic_genomic_data(self, n_samples=2000):
        """Generate synthetic genomic data simulating TCGA dataset limitations"""
        np.random.seed(42)
        
        data = []
        ethnic_groups = ['European', 'Asian', 'African', 'Hispanic']
        # Simulate historical underrepresentation
        ethnic_distribution = [0.65, 0.20, 0.10, 0.05]  # Real-world bias
        
        for i in range(n_samples):
            ethnicity = np.random.choice(ethnic_groups, p=ethnic_distribution)
            
            # Simulate genomic features with ethnic variations
            if ethnicity == 'European':
                features = np.random.normal([0.1, 0.2, -0.1], 1, 10)
            elif ethnicity == 'Asian':
                features = np.random.normal([0.3, 0.1, -0.2], 1, 10)
            elif ethnicity == 'African':
                features = np.random.normal([-0.2, 0.3, 0.1], 1, 10)
            else:  # Hispanic
                features = np.random.normal([0.0, 0.0, 0.0], 1, 10)
            
            # Simulate treatment response with some ethnic bias
            if ethnicity in ['European', 'Asian']:
                response_prob = 0.7  # Higher response probability
            else:
                response_prob = 0.4  # Lower response probability
            
            treatment_response = 1 if np.random.random() < response_prob else 0
            
            sample = {
                'patient_id': i,
                'ethnicity': ethnicity,
                'age': np.random.randint(30, 80),
                'genomic_feature_1': features[0],
                'genomic_feature_2': features[1],
                'genomic_feature_3': features[2],
                'treatment_response': treatment_response
            }
            
            # Add more genomic features
            for j in range(4, 10):
                sample[f'genomic_feature_{j+1}'] = features[j]
                
            data.append(sample)
        
        self.dataset = pd.DataFrame(data)
        return self.dataset
    
    def analyze_dataset_bias(self):
        """Analyze representation bias in the dataset"""
        ethnic_counts = self.dataset['ethnicity'].value_counts()
        response_rates = self.dataset.groupby('ethnicity')['treatment_response'].mean()
        
        bias_report = {
            'representation': ethnic_counts.to_dict(),
            'response_rates': response_rates.to_dict(),
            'disparity_ratio': response_rates.max() / response_rates.min()
        }
        
        print("=== Dataset Bias Analysis ===")
        print(f"Ethnic Representation: {bias_report['representation']}")
        print(f"Treatment Response Rates: {bias_report['response_rates']}")
        print(f"Disparity Ratio: {bias_report['disparity_ratio']:.2f}")
        
        return bias_report
    
    def train_biased_model(self):
        """Train model on biased data without fairness considerations"""
        # Prepare features (excluding ethnicity to simulate 'blind' model)
        features = [col for col in self.dataset.columns 
                   if col.startswith('genomic_feature') or col == 'age']
        
        X = self.dataset[features]
        y = self.dataset['treatment_response']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)
        
        # Store test indices for subgroup analysis
        test_indices = X_test.index
        self.models['biased'] = {
            'model': model,
            'test_indices': test_indices,
            'features': features
        }
        
        return model, X_test, y_test
    
    def evaluate_subgroup_performance(self):
        """Evaluate model performance across ethnic subgroups"""
        model_info = self.models['biased']
        model = model_info['model']
        test_indices = model_info['test_indices']
        
        test_data = self.dataset.loc[test_indices]
        features = model_info['features']
        
        subgroup_performance = {}
        
        for ethnicity in test_data['ethnicity'].unique():
            subgroup_data = test_data[test_data['ethnicity'] == ethnicity]
            
            if len(subgroup_data) > 0:
                X_subgroup = subgroup_data[features]
                y_subgroup = subgroup_data['treatment_response']
                
                predictions = model.predict(X_subgroup)
                accuracy = accuracy_score(y_subgroup, predictions)
                
                subgroup_performance[ethnicity] = {
                    'accuracy': accuracy,
                    'sample_size': len(subgroup_data),
                    'true_positive_rate': np.mean(predictions[y_subgroup == 1] == 1),
                    'false_positive_rate': np.mean(predictions[y_subgroup == 0] == 1)
                }
        
        self.bias_metrics['subgroup_performance'] = subgroup_performance
        return subgroup_performance
    
    def implement_fairness_strategies(self):
        """Implement various fairness enhancement strategies"""
        strategies = {}
        
        # Strategy 1: Data Resampling
        from sklearn.utils import resample
        
        # Balance ethnic representation
        balanced_data = []
        target_size = 300  # Target samples per group
        
        for ethnicity in self.dataset['ethnicity'].unique():
            group_data = self.dataset[self.dataset['ethnicity'] == ethnicity]
            if len(group_data) < target_size:
                # Oversample underrepresented groups
                resampled_data = resample(group_data, 
                                        replace=True, 
                                        n_samples=target_size, 
                                        random_state=42)
                balanced_data.append(resampled_data)
            else:
                balanced_data.append(group_data.sample(target_size, random_state=42))
        
        balanced_dataset = pd.concat(balanced_data)
        strategies['resampling'] = balanced_dataset
        
        # Strategy 2: Fairness-aware feature engineering
        # Add interaction terms to help model learn ethnic-specific patterns
        features = [col for col in self.dataset.columns 
                   if col.startswith('genomic_feature')]
        
        X_fair = self.dataset[features].copy()
        
        # Strategy 3: Adversarial debiasing simulation
        # (Simplified version - in practice, use specialized libraries)
        from sklearn.linear_model import LogisticRegression
        
        # Train model with regularization to reduce overfitting to biases
        fair_model = LogisticRegression(
            C=0.1,  # Strong regularization
            class_weight='balanced',
            random_state=42
        )
        
        strategies['fair_model'] = fair_model
        strategies['balanced_dataset'] = balanced_dataset
        
        return strategies
    
    def visualize_bias_metrics(self):
        """Create visualizations of bias metrics"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # Plot 1: Ethnic representation
        representation = self.bias_metrics.get('subgroup_performance', {})
        ethnicities = list(representation.keys())
        accuracies = [rep['accuracy'] for rep in representation.values()]
        sample_sizes = [rep['sample_size'] for rep in representation.values()]
        
        # Representation bar chart
        ax1.bar(ethnicities, sample_sizes, color='skyblue')
        ax1.set_title('Ethnic Representation in Test Set')
        ax1.set_ylabel('Sample Size')
        ax1.tick_params(axis='x', rotation=45)
        
        # Accuracy comparison
        ax2.bar(ethnicities, accuracies, color='lightcoral')
        ax2.set_title('Model Accuracy by Ethnic Group')
        ax2.set_ylabel('Accuracy')
        ax2.set_ylim(0, 1)
        ax2.tick_params(axis='x', rotation=45)
        
        # Disparity visualization
        disparity_ratios = []
        base_acc = accuracies[0]  # Use first group as reference
        for acc in accuracies:
            disparity_ratios.append(acc / base_acc)
        
        ax3.bar(ethnicities, disparity_ratios, color='lightgreen')
        ax3.axhline(y=1, color='red', linestyle='--', label='Perfect Fairness')
        ax3.set_title('Accuracy Disparity Ratio')
        ax3.set_ylabel('Disparity Ratio')
        ax3.tick_params(axis='x', rotation=45)
        ax3.legend()
        
        # Response rate comparison
        response_rates = self.dataset.groupby('ethnicity')['treatment_response'].mean()
        ax4.bar(response_rates.index, response_rates.values, color='gold')
        ax4.set_title('Treatment Response Rates by Ethnicity')
        ax4.set_ylabel('Response Rate')
        ax4.set_ylim(0, 1)
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig('results/medical_bias_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    # Initialize bias analyzer
    analyzer = MedicalBiasAnalyzer()
    
    # Generate synthetic genomic data
    print("Generating synthetic genomic data...")
    dataset = analyzer.generate_synthetic_genomic_data(2000)
    
    # Analyze dataset bias
    print("\nAnalyzing dataset bias...")
    bias_report = analyzer.analyze_dataset_bias()
    
    # Train model on biased data
    print("\nTraining model on biased data...")
    model, X_test, y_test = analyzer.train_biased_model()
    
    # Evaluate subgroup performance
    print("\nEvaluating subgroup performance...")
    subgroup_performance = analyzer.evaluate_subgroup_performance()
    
    print("\n=== Subgroup Performance ===")
    for ethnicity, metrics in subgroup_performance.items():
        print(f"{ethnicity}: Accuracy = {metrics['accuracy']:.3f}, "
              f"Samples = {metrics['sample_size']}")
    
    # Implement fairness strategies
    print("\nImplementing fairness strategies...")
    fairness_strategies = analyzer.implement_fairness_strategies()
    
    # Visualize results
    print("Generating bias visualization...")
    analyzer.visualize_bias_metrics()
    
    # Generate fairness recommendations
    recommendations = [
        "1. Implement active recruitment of underrepresented populations in genomic studies",
        "2. Use stratified sampling to ensure balanced representation",
        "3. Apply fairness constraints during model training",
        "4. Regular bias auditing across demographic subgroups",
        "5. Develop ethnicity-specific calibration where appropriate",
        "6. Implement model explainability for clinical validation"
    ]
    
    print("\n=== Fairness Recommendations ===")
    for recommendation in recommendations:
        print(recommendation)
    
    # Save analysis results
    results = {
        'bias_analysis': bias_report,
        'subgroup_performance': subgroup_performance,
        'fairness_strategies': list(fairness_strategies.keys()),
        'recommendations': recommendations
    }
    
    with open('results/medical_bias_results.json', 'w') as f:
        json.dump(results, f, indent=2)

if __name__ == "__main__":
    main()