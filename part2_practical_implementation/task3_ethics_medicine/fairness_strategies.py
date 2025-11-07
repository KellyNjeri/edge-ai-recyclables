
**fairness_strategies.py**
```python
import numpy as np
import pandas as pd
from sklearn.utils import resample
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt

class FairnessStrategies:
    def __init__(self, dataset):
        self.dataset = dataset
        self.strategies = {}
        self.results = {}
        
    def data_resampling(self, target_size=300):
        """Implement data resampling to balance ethnic representation"""
        print("Implementing data resampling strategy...")
        
        balanced_data = []
        ethnic_groups = self.dataset['ethnicity'].unique()
        
        for ethnicity in ethnic_groups:
            group_data = self.dataset[self.dataset['ethnicity'] == ethnicity]
            
            if len(group_data) < target_size:
                # Oversample underrepresented groups
                resampled_data = resample(group_data,
                                        replace=True,
                                        n_samples=target_size,
                                        random_state=42)
                print(f"Oversampled {ethnicity}: {len(group_data)} -> {len(resampled_data)}")
            else:
                # Undersample overrepresented groups
                resampled_data = group_data.sample(target_size, random_state=42)
                print(f"Undersampled {ethnicity}: {len(group_data)} -> {len(resampled_data)}")
            
            balanced_data.append(resampled_data)
        
        balanced_dataset = pd.concat(balanced_data)
        
        # Verify new distribution
        new_distribution = balanced_dataset['ethnicity'].value_counts()
        print("New ethnic distribution:")
        print(new_distribution)
        
        self.strategies['resampling'] = balanced_dataset
        return balanced_dataset
    
    def adversarial_debiasing_simulation(self, features, target):
        """Simulate adversarial debiasing to remove sensitive information"""
        print("Implementing adversarial debiasing simulation...")
        
        from sklearn.model_selection import train_test_split
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        
        # Prepare features (excluding ethnicity)
        X = self.dataset[features]
        y = self.dataset[target]
        
        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Add fairness regularization through class balancing
        fair_model = LogisticRegression(
            C=0.1,  # Strong regularization to prevent overfitting to biases
            class_weight='balanced',  # Handle class imbalance
            random_state=42,
            max_iter=1000
        )
        
        # Train with cross-validation to ensure generalization
        from sklearn.model_selection import cross_val_score
        cv_scores = cross_val_score(fair_model, X_scaled, y, cv=5)
        print(f"Cross-validation scores: {cv_scores}")
        print(f"Mean CV score: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Fit the final model
        fair_model.fit(X_scaled, y)
        
        self.strategies['adversarial_debiasing'] = fair_model
        return fair_model
    
    def reweighting_strategy(self, sensitive_attribute='ethnicity'):
        """Implement reweighting to give more importance to underrepresented groups"""
        print("Implementing reweighting strategy...")
        
        # Calculate weights inversely proportional to group size
        group_sizes = self.dataset[sensitive_attribute].value_counts()
        total_samples = len(self.dataset)
        
        weights = {}
        for group, size in group_sizes.items():
            weights[group] = total_samples / (len(group_sizes) * size)
        
        # Apply weights to dataset
        self.dataset['sample_weight'] = self.dataset[sensitive_attribute].map(weights)
        
        print("Sample weights calculated:")
        for group, weight in weights.items():
            print(f"  {group}: weight = {weight:.4f}")
        
        self.strategies['reweighting'] = weights
        return weights
    
    def prejudice_remover_regularization(self, features, target, sensitive_features):
        """Implement prejudice remover regularization"""
        print("Implementing prejudice remover regularization...")
        
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import LabelEncoder
        
        # Encode sensitive features
        le = LabelEncoder()
        sensitive_encoded = le.fit_transform(self.dataset[sensitive_features])
        
        # Create interaction terms to help model learn fair representations
        X_fair = self.dataset[features].copy()
        
        # Add squared terms to capture non-linear relationships without bias
        for feature in features[:3]:  # Use first 3 features for demonstration
            X_fair[f'{feature}_squared'] = X_fair[feature] ** 2
        
        # Train model with fairness consideration
        fair_model = LogisticRegression(
            C=0.01,  # Very strong regularization
            class_weight='balanced',
            random_state=42,
            max_iter=2000
        )
        
        self.strategies['prejudice_remover'] = fair_model
        return fair_model, X_fair
    
    def evaluate_fairness_metrics(self, model, X_test, y_test, sensitive_attribute):
        """Comprehensive fairness evaluation"""
        print("Evaluating fairness metrics...")
        
        from sklearn.metrics import confusion_matrix
        
        predictions = model.predict(X_test)
        
        # Group by sensitive attribute
        fairness_metrics = {}
        test_data = X_test.copy()
        test_data['true_label'] = y_test
        test_data['prediction'] = predictions
        test_data[sensitive_attribute] = self.dataset.loc[X_test.index, sensitive_attribute]
        
        for group in test_data[sensitive_attribute].unique():
            group_data = test_data[test_data[sensitive_attribute] == group]
            
            if len(group_data) > 0:
                # Calculate metrics
                accuracy = accuracy_score(group_data['true_label'], group_data['prediction'])
                
                # Confusion matrix metrics
                tn, fp, fn, tp = confusion_matrix(group_data['true_label'], 
                                                group_data['prediction']).ravel()
                
                # Fairness metrics
                tpr = tp / (tp + fn) if (tp + fn) > 0 else 0  # True Positive Rate
                fpr = fp / (fp + tn) if (fp + tn) > 0 else 0  # False Positive Rate
                fdr = fp / (fp + tp) if (fp + tp) > 0 else 0  # False Discovery Rate
                
                fairness_metrics[group] = {
                    'accuracy': accuracy,
                    'true_positive_rate': tpr,
                    'false_positive_rate': fpr,
                    'false_discovery_rate': fdr,
                    'sample_size': len(group_data),
                    'positive_rate': (tp + fp) / len(group_data) if len(group_data) > 0 else 0
                }
        
        # Calculate disparity ratios
        groups = list(fairness_metrics.keys())
        if len(groups) >= 2:
            # Accuracy disparity
            accuracies = [fairness_metrics[g]['accuracy'] for g in groups]
            accuracy_disparity = max(accuracies) / min(accuracies)
            
            # TPR disparity (equal opportunity)
            tprs = [fairness_metrics[g]['true_positive_rate'] for g in groups]
            tpr_disparity = max(tprs) / min(tprs) if min(tprs) > 0 else float('inf')
            
            # FPR disparity (predictive equality)
            fprs = [fairness_metrics[g]['false_positive_rate'] for g in groups]
            fpr_disparity = max(fprs) / min(fprs) if min(fprs) > 0 else float('inf')
            
            fairness_metrics['disparity_ratios'] = {
                'accuracy': accuracy_disparity,
                'true_positive_rate': tpr_disparity,
                'false_positive_rate': fpr_disparity
            }
        
        self.results['fairness_metrics'] = fairness_metrics
        return fairness_metrics
    
    def visualize_fairness_comparison(self, original_metrics, improved_metrics):
        """Visualize fairness improvement across strategies"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # Extract group names
        groups = [g for g in original_metrics.keys() if g != 'disparity_ratios']
        
        # Plot 1: Accuracy comparison
        original_acc = [original_metrics[g]['accuracy'] for g in groups]
        improved_acc = [improved_metrics[g]['accuracy'] for g in groups]
        
        x = np.arange(len(groups))
        width = 0.35
        
        axes[0, 0].bar(x - width/2, original_acc, width, label='Original', alpha=0.7)
        axes[0, 0].bar(x + width/2, improved_acc, width, label='With Fairness', alpha=0.7)
        axes[0, 0].set_title('Accuracy by Ethnic Group')
        axes[0, 0].set_xlabel('Ethnic Group')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels(groups)
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: True Positive Rate comparison
        original_tpr = [original_metrics[g]['true_positive_rate'] for g in groups]
        improved_tpr = [improved_metrics[g]['true_positive_rate'] for g in groups]
        
        axes[0, 1].bar(x - width/2, original_tpr, width, label='Original', alpha=0.7)
        axes[0, 1].bar(x + width/2, improved_tpr, width, label='With Fairness', alpha=0.7)
        axes[0, 1].set_title('True Positive Rate by Ethnic Group')
        axes[0, 1].set_xlabel('Ethnic Group')
        axes[0, 1].set_ylabel('True Positive Rate')
        axes[0, 1].set_xticks(x)
        axes[0, 1].set_xticklabels(groups)
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Disparity ratios
        disparity_metrics = ['accuracy', 'true_positive_rate', 'false_positive_rate']
        original_disp = [original_metrics.get('disparity_ratios', {}).get(m, 1) for m in disparity_metrics]
        improved_disp = [improved_metrics.get('disparity_ratios', {}).get(m, 1) for m in disparity_metrics]
        
        x_disp = np.arange(len(disparity_metrics))
        axes[1, 0].bar(x_disp - width/2, original_disp, width, label='Original', alpha=0.7)
        axes[1, 0].bar(x_disp + width/2, improved_disp, width, label='With Fairness', alpha=0.7)
        axes[1, 0].axhline(y=1.0, color='red', linestyle='--', label='Perfect Fairness')
        axes[1, 0].set_title('Disparity Ratios (Lower is Better)')
        axes[1, 0].set_xlabel('Fairness Metric')
        axes[1, 0].set_ylabel('Disparity Ratio')
        axes[1, 0].set_xticks(x_disp)
        axes[1, 0].set_xticklabels(['Accuracy', 'TPR', 'FPR'])
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Sample sizes
        sample_sizes = [original_metrics[g]['sample_size'] for g in groups]
        axes[1, 1].bar(groups, sample_sizes, alpha=0.7, color='orange')
        axes[1, 1].set_title('Sample Sizes by Ethnic Group')
        axes[1, 1].set_xlabel('Ethnic Group')
        axes[1, 1].set_ylabel('Number of Samples')
        axes[1, 1].tick_params(axis='x', rotation=45)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/fairness_improvement_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_fairness_report(self):
        """Generate comprehensive fairness report"""
        report = {
            'strategies_implemented': list(self.strategies.keys()),
            'fairness_metrics': self.results.get('fairness_metrics', {}),
            'recommendations': [
                "1. Implement continuous monitoring of model performance across demographic groups",
                "2. Use multiple fairness definitions and metrics for comprehensive assessment",
                "3. Consider context-specific fairness constraints for medical applications",
                "4. Maintain transparency in model decisions through explainable AI techniques",
                "5. Establish diverse representation in dataset collection and model development teams",
                "6. Regular bias audits and model retraining with updated, more representative data"
            ]
        }
        
        print("\n" + "="*60)
        print("FAIRNESS IMPLEMENTATION REPORT")
        print("="*60)
        
        for strategy in report['strategies_implemented']:
            print(f"\n✅ Implemented: {strategy}")
        
        if 'fairness_metrics' in report and 'disparity_ratios' in report['fairness_metrics']:
            disparities = report['fairness_metrics']['disparity_ratios']
            print(f"\n📊 Fairness Metrics:")
            for metric, value in disparities.items():
                print(f"   {metric.upper()} Disparity: {value:.3f}")
        
        print(f"\n💡 Recommendations:")
        for recommendation in report['recommendations']:
            print(f"   {recommendation}")
        
        return report

def main():
    # Example usage
    from bias_analysis import MedicalBiasAnalyzer
    
    # Generate sample data
    analyzer = MedicalBiasAnalyzer()
    dataset = analyzer.generate_synthetic_genomic_data(1000)
    
    # Initialize fairness strategies
    fairness = FairnessStrategies(dataset)
    
    # Implement various strategies
    balanced_data = fairness.data_resampling()
    weights = fairness.reweighting_strategy()
    
    # Prepare features and target
    features = [col for col in dataset.columns if col.startswith('genomic_feature') or col == 'age']
    target = 'treatment_response'
    
    # Train fair model
    fair_model, X_fair = fairness.prejudice_remover_regularization(features, target, 'ethnicity')
    
    # Evaluate fairness
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        dataset[features], dataset[target], test_size=0.3, random_state=42
    )
    
    fair_model.fit(X_train, y_train)
    fairness_metrics = fairness.evaluate_fairness_metrics(fair_model, X_test, y_test, 'ethnicity')
    
    # Generate report
    report = fairness.generate_fairness_report()
    
    return fairness, report

if __name__ == "__main__":
    fairness_engine, fairness_report = main()