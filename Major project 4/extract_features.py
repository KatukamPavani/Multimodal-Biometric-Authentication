# extract_features.py - Standalone Feature Extraction Script
# Run this after adding persons to extract and store biometric features

from setupp import SimpleImageMatcher
import sys
import os

def main():
    """Extract and store biometric features from dataset"""
    print("=" * 70)
    print("BIOMETRIC FEATURE EXTRACTION UTILITY")
    print("=" * 70)
    print("\nThis script will extract biometric features from all images")
    print("in the dataset and store them in the database for fast matching.\n")
    
    # Check if dataset exists
    if not os.path.exists('dataset'):
        print("ERROR: Dataset directory not found!")
        print("Please create the dataset directory and add person data first.")
        sys.exit(1)
    
    # Check if there are any person directories
    person_dirs = [d for d in os.listdir('dataset') 
                   if os.path.isdir(os.path.join('dataset', d)) and d.startswith('person_')]
    
    if not person_dirs:
        print("ERROR: No person directories found in dataset!")
        print("Please add persons using the web interface first.")
        sys.exit(1)
    
    print(f"Found {len(person_dirs)} person(s) in dataset:")
    for pdir in sorted(person_dirs):
        person_id = pdir.split('_')[1]
        print(f"  - Person {person_id}")
    
    print("\nInitializing biometric recognition system...")
    
    try:
        # Initialize matcher
        matcher = SimpleImageMatcher()
        
        # Extract and store features
        print("\nExtracting features... This may take a few minutes.\n")
        matcher.extract_and_store_features()
        
        # Show statistics
        stats = matcher.feature_db.get_statistics()
        
        print("\n" + "=" * 70)
        print("FEATURE EXTRACTION COMPLETE!")
        print("=" * 70)
        print(f"\nDatabase Statistics:")
        print(f"  Total Feature Templates: {stats['total_features']}")
        print(f"  Total Persons: {stats['total_persons']}")
        print(f"  Features by Modality:")
        for modality, count in stats['modality_counts'].items():
            print(f"    - {modality.capitalize()}: {count} templates")
        
        print("\n✓ Your biometric authentication system is now ready!")
        print("✓ You can start the web application with: python app.py")
        print("\nNote: Re-run this script whenever you add new persons to the system.")
        print("=" * 70)
        
    except Exception as e:
        print(f"\nERROR during feature extraction: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()