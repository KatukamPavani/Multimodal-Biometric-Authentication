# feature_database.py - Biometric Feature Storage and Management
import sqlite3
import pickle
import numpy as np
import os
from datetime import datetime

class FeatureDatabase:
    """Manage biometric feature templates in database"""
    
    def __init__(self, db_path='biometric_system.db'):
        self.db_path = db_path
        self.init_feature_tables()
    
    def init_feature_tables(self):
        """Initialize feature storage tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Biometric features table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS biometric_features (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                modality TEXT NOT NULL,
                features BLOB NOT NULL,
                source_image_path TEXT,
                extraction_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                feature_version TEXT DEFAULT '2.0',
                FOREIGN KEY (person_id) REFERENCES users (person_id)
            )
        ''')
        
        # Create index for faster lookups
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_person_modality 
            ON biometric_features (person_id, modality)
        ''')
        
        conn.commit()
        conn.close()
    
    def store_features(self, person_id, modality, features, source_image_path):
        """Store extracted biometric features"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            # Serialize features
            features_blob = pickle.dumps(features)
            
            cursor.execute('''
                INSERT INTO biometric_features (person_id, modality, features, source_image_path)
                VALUES (?, ?, ?, ?)
            ''', (person_id, modality, features_blob, source_image_path))
            
            conn.commit()
            feature_id = cursor.lastrowid
            
            print(f"Stored {modality} features for person {person_id} (ID: {feature_id})")
            return feature_id
            
        except Exception as e:
            print(f"Error storing features: {e}")
            conn.rollback()
            return None
        finally:
            conn.close()
    
    def get_person_features(self, person_id, modality):
        """Retrieve all feature templates for a person and modality"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, features, source_image_path, extraction_date
            FROM biometric_features
            WHERE person_id = ? AND modality = ?
            ORDER BY extraction_date DESC
        ''', (person_id, modality))
        
        results = cursor.fetchall()
        conn.close()
        
        features_list = []
        for row in results:
            feature_id, features_blob, source_path, extraction_date = row
            features = pickle.loads(features_blob)
            features_list.append({
                'id': feature_id,
                'features': features,
                'source_path': source_path,
                'extraction_date': extraction_date
            })
        
        return features_list
    
    def get_all_persons_features(self, modality):
        """Get features for all persons for a specific modality"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT DISTINCT person_id
            FROM biometric_features
            WHERE modality = ?
        ''', (modality,))
        
        person_ids = [row[0] for row in cursor.fetchall()]
        conn.close()
        
        all_features = {}
        for person_id in person_ids:
            all_features[person_id] = self.get_person_features(person_id, modality)
        
        return all_features
    
    def delete_person_features(self, person_id, modality=None):
        """Delete features for a person (optionally for specific modality)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            if modality:
                cursor.execute('''
                    DELETE FROM biometric_features
                    WHERE person_id = ? AND modality = ?
                ''', (person_id, modality))
            else:
                cursor.execute('''
                    DELETE FROM biometric_features
                    WHERE person_id = ?
                ''', (person_id,))
            
            conn.commit()
            print(f"Deleted features for person {person_id}" + (f" ({modality})" if modality else ""))
            
        except Exception as e:
            print(f"Error deleting features: {e}")
            conn.rollback()
        finally:
            conn.close()
    
    def update_all_features(self, dataset_path, face_recognizer, fingerprint_recognizer, iris_recognizer):
        """Extract and update features for all persons in dataset"""
        print("=" * 60)
        print("EXTRACTING BIOMETRIC FEATURES FROM DATASET")
        print("=" * 60)
        
        if not os.path.exists(dataset_path):
            print(f"Dataset path not found: {dataset_path}")
            return
        
        # Get all person directories
        person_dirs = [d for d in os.listdir(dataset_path) 
                      if os.path.isdir(os.path.join(dataset_path, d)) and d.startswith('person_')]
        
        total_features = 0
        
        for person_dir in person_dirs:
            person_id = int(person_dir.split('_')[1])
            print(f"\nProcessing Person {person_id}...")
            
            person_path = os.path.join(dataset_path, person_dir)
            
            # Process each modality
            modalities = {
                'face': face_recognizer,
                'fingerprint': fingerprint_recognizer,
                'iris': iris_recognizer
            }
            
            for modality, recognizer in modalities.items():
                modality_path = os.path.join(person_path, modality)
                
                if not os.path.exists(modality_path):
                    print(f"  - {modality}: No directory found")
                    continue
                
                # Get all images
                image_files = [f for f in os.listdir(modality_path) 
                             if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
                
                if not image_files:
                    print(f"  - {modality}: No images found")
                    continue
                
                # Delete old features for this person/modality
                self.delete_person_features(person_id, modality)
                
                # Extract features from each image
                feature_count = 0
                for img_file in image_files:
                    img_path = os.path.join(modality_path, img_file)
                    
                    try:
                        # Extract features based on modality
                        if modality == 'face':
                            features = face_recognizer.extract_face_features(img_path)
                        elif modality == 'fingerprint':
                            features = fingerprint_recognizer.extract_fingerprint_features(img_path)
                        elif modality == 'iris':
                            features = iris_recognizer.extract_iris_features(img_path)
                        
                        if features is not None:
                            self.store_features(person_id, modality, features, img_path)
                            feature_count += 1
                            total_features += 1
                    
                    except Exception as e:
                        print(f"    Error processing {img_file}: {e}")
                
                print(f"  - {modality}: Extracted {feature_count} feature templates")
        
        print("\n" + "=" * 60)
        print(f"FEATURE EXTRACTION COMPLETE: {total_features} templates stored")
        print("=" * 60)
    
    def get_statistics(self):
        """Get feature database statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Total features
        cursor.execute('SELECT COUNT(*) FROM biometric_features')
        total_features = cursor.fetchone()[0]
        
        # Features by modality
        cursor.execute('''
            SELECT modality, COUNT(*) as count
            FROM biometric_features
            GROUP BY modality
        ''')
        modality_counts = dict(cursor.fetchall())
        
        # Total persons
        cursor.execute('SELECT COUNT(DISTINCT person_id) FROM biometric_features')
        total_persons = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            'total_features': total_features,
            'modality_counts': modality_counts,
            'total_persons': total_persons
        }


# Save this file as feature_database.py