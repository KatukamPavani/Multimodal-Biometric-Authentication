# force_reextract.py - Force complete feature re-extraction

import sqlite3
import os

def force_reextract():
    """Force complete re-extraction of all features"""
    print("=" * 80)
    print("FORCE FEATURE RE-EXTRACTION")
    print("=" * 80)
    print("\nThis will delete ALL existing features and re-extract them")
    print("using the CURRENT version of biometric_models.py")
    print("=" * 80)
    
    # Step 1: Backup database
    print("\n[Step 1] Backing up database...")
    if os.path.exists('biometric_system.db'):
        import shutil
        backup_name = 'biometric_system_backup.db'
        shutil.copy2('biometric_system.db', backup_name)
        print(f"✓ Backup created: {backup_name}")
    
    # Step 2: Clear old features
    print("\n[Step 2] Clearing old features from database...")
    
    conn = sqlite3.connect('biometric_system.db')
    cursor = conn.cursor()
    
    cursor.execute("SELECT COUNT(*) FROM biometric_features")
    old_count = cursor.fetchone()[0]
    
    print(f"  Old feature templates: {old_count}")
    
    cursor.execute("DELETE FROM biometric_features")
    conn.commit()
    
    cursor.execute("SELECT COUNT(*) FROM biometric_features")
    new_count = cursor.fetchone()[0]
    
    print(f"  ✓ Deleted {old_count} old templates")
    print(f"  Current templates: {new_count}")
    
    conn.close()
    
    # Step 3: Re-extract features
    print("\n[Step 3] Extracting features with CURRENT models...")
    print("This may take a few minutes...\n")
    
    try:
        from setupp import SimpleImageMatcher
        
        # Initialize matcher with current models
        matcher = SimpleImageMatcher()
        
        print("Models initialized:")
        print(f"  Face threshold: {matcher.face_threshold}")
        print(f"  Fingerprint threshold: {matcher.fingerprint_threshold}")
        print(f"  Iris threshold: {matcher.iris_threshold}")
        print()
        
        # Extract and store features
        matcher.extract_and_store_features()
        
        # Verify
        conn = sqlite3.connect('biometric_system.db')
        cursor = conn.cursor()
        
        cursor.execute("SELECT COUNT(*) FROM biometric_features")
        final_count = cursor.fetchone()[0]
        
        cursor.execute("""
            SELECT modality, COUNT(*) 
            FROM biometric_features 
            GROUP BY modality
        """)
        modality_counts = dict(cursor.fetchall())
        
        cursor.execute("SELECT COUNT(DISTINCT person_id) FROM biometric_features")
        person_count = cursor.fetchone()[0]
        
        conn.close()
        
        print("\n" + "=" * 80)
        print("RE-EXTRACTION COMPLETE!")
        print("=" * 80)
        print(f"  Total feature templates: {final_count}")
        print(f"  Persons with features: {person_count}")
        print(f"  Features by modality:")
        for modality in ['face', 'fingerprint', 'iris']:
            count = modality_counts.get(modality, 0)
            print(f"    - {modality.capitalize()}: {count}")
        
        if final_count > 0:
            print("\n✓ SUCCESS! Features re-extracted with current models")
            print("\nNext steps:")
            print("1. Restart your Flask application")
            print("2. Try authentication again")
            print("3. It should work now!")
            return True
        else:
            print("\n❌ ERROR: No features were extracted!")
            print("Check if dataset directory has valid images")
            return False
        
    except Exception as e:
        print(f"\n❌ Error during re-extraction: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_after_reextraction():
    """Test authentication after re-extraction"""
    print("\n" + "=" * 80)
    print("TESTING AUTHENTICATION")
    print("=" * 80)
    
    try:
        from setupp import SimpleImageMatcher
        import os
        
        matcher = SimpleImageMatcher()
        
        # Find first person's images
        dataset_path = 'dataset'
        person_dir = os.path.join(dataset_path, 'person_1')
        
        face_dir = os.path.join(person_dir, 'face')
        fp_dir = os.path.join(person_dir, 'fingerprint')
        iris_dir = os.path.join(person_dir, 'iris')
        
        face_files = [f for f in os.listdir(face_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        fp_files = [f for f in os.listdir(fp_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        iris_files = [f for f in os.listdir(iris_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        if face_files and fp_files and iris_files:
            face_path = os.path.join(face_dir, face_files[0])
            fp_path = os.path.join(fp_dir, fp_files[0])
            iris_path = os.path.join(iris_dir, iris_files[0])
            
            print(f"\nTesting with Person 1's images:")
            print(f"  Face: {os.path.basename(face_path)}")
            print(f"  Fingerprint: {os.path.basename(fp_path)}")
            print(f"  Iris: {os.path.basename(iris_path)}")
            print()
            
            result = matcher.strict_authenticate(face_path, fp_path, iris_path)
            
            print("\n" + "=" * 80)
            print("TEST RESULT:")
            print("=" * 80)
            print(f"Authenticated: {result['authenticated']}")
            print(f"Person ID: {result['person_id']}")
            print(f"Confidence: {result['confidence']:.3f}")
            print(f"\nIndividual Confidences:")
            for modality, conf in result['individual_confidences'].items():
                status = "✓" if conf > 0.5 else "❌"
                print(f"  {status} {modality.capitalize()}: {conf:.3f}")
            
            if result['authenticated']:
                print("\n✓✓✓ AUTHENTICATION WORKING! ✓✓✓")
                print("Your system is now fully operational!")
            else:
                print("\n❌ Still not working. Individual confidences above show the issue.")
        
    except Exception as e:
        print(f"Error during test: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    print("\n⚠  WARNING: This will delete all existing feature templates!")
    print("   They will be re-extracted with the current biometric models.")
    
    response = input("\nContinue? (yes/no): ").strip().lower()
    
    if response == 'yes':
        success = force_reextract()
        
        if success:
            test_after_reextraction()
        else:
            print("\n❌ Re-extraction failed!")
    else:
        print("\nAborted.")