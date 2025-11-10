# setupp.py - Advanced Biometric Matcher with Feature Recognition
# REPLACE THE ENTIRE CONTENT OF YOUR EXISTING setupp.py WITH THIS FILE

from biometric_models import FaceRecognition, FingerprintRecognition, IrisRecognition
from feature_database import FeatureDatabase
import numpy as np

class SimpleImageMatcher:
    """Advanced Image Matcher using biometric feature recognition"""
    
    def __init__(self, dataset_path='dataset'):
        self.dataset_path = dataset_path
        
        # Initialize recognizers
        self.face_recognizer = FaceRecognition()
        self.fingerprint_recognizer = FingerprintRecognition()
        self.iris_recognizer = IrisRecognition()
        
        # Initialize feature database
        self.feature_db = FeatureDatabase()
        
        # Thresholds for authentication
        self.face_threshold = self.face_recognizer.face_threshold
        self.fingerprint_threshold = self.fingerprint_recognizer.fingerprint_threshold
        self.iris_threshold = self.iris_recognizer.iris_threshold
        
        # Overall similarity threshold (average of all three)
        self.similarity_threshold = (self.face_threshold + self.fingerprint_threshold + self.iris_threshold) / 3
        
        print("Advanced Biometric Matcher Initialized")
        print(f"Face threshold: {self.face_threshold}")
        print(f"Fingerprint threshold: {self.fingerprint_threshold}")
        print(f"Iris threshold: {self.iris_threshold}")
    
    def extract_and_store_features(self):
        """Extract features from all images in dataset and store in database"""
        print("\nExtracting features from dataset...")
        self.feature_db.update_all_features(
            self.dataset_path,
            self.face_recognizer,
            self.fingerprint_recognizer,
            self.iris_recognizer
        )
        
        stats = self.feature_db.get_statistics()
        print(f"\nFeature Database Statistics:")
        print(f"  Total Features: {stats['total_features']}")
        print(f"  Total Persons: {stats['total_persons']}")
        print(f"  By Modality: {stats['modality_counts']}")
    
    def identify_person_for_biometric(self, uploaded_image_path, modality):
        """
        Identify which person this biometric belongs to using advanced feature matching
        Returns: (person_id, confidence, best_match_details)
        """
        print(f"\n--- Identifying {modality} ---")
        
        # Extract features from uploaded image
        try:
            if modality == 'face':
                uploaded_features = self.face_recognizer.extract_face_features(uploaded_image_path)
                recognizer = self.face_recognizer
                threshold = self.face_threshold
            elif modality == 'fingerprint':
                uploaded_features = self.fingerprint_recognizer.extract_fingerprint_features(uploaded_image_path)
                recognizer = self.fingerprint_recognizer
                threshold = self.fingerprint_threshold
            elif modality == 'iris':
                uploaded_features = self.iris_recognizer.extract_iris_features(uploaded_image_path)
                recognizer = self.iris_recognizer
                threshold = self.iris_threshold
            else:
                return None, 0.0, None
            
            if uploaded_features is None:
                print(f"Failed to extract {modality} features from uploaded image")
                return None, 0.0, None
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None, 0.0, None
        
        # Get all stored features for this modality
        all_features = self.feature_db.get_all_persons_features(modality)
        
        if not all_features:
            print(f"No {modality} features found in database")
            return None, 0.0, None
        
        best_person_id = None
        best_similarity = 0.0
        best_match_details = None
        
        # Compare with each person's stored features
        for person_id, feature_templates in all_features.items():
            if not feature_templates:
                continue
            
            # Compare with all templates for this person and get best match
            person_best_similarity = 0.0
            person_best_template = None
            
            for template in feature_templates:
                stored_features = template['features']
                
                # Compare features based on modality
                if modality == 'face':
                    similarity = recognizer.compare_faces(uploaded_features, stored_features)
                elif modality == 'fingerprint':
                    similarity = recognizer.compare_fingerprints(uploaded_features, stored_features)
                elif modality == 'iris':
                    similarity = recognizer.compare_iris(uploaded_features, stored_features)
                
                if similarity > person_best_similarity:
                    person_best_similarity = similarity
                    person_best_template = template
            
            # Check if this person is the best match overall
            if person_best_similarity > best_similarity and person_best_similarity > threshold:
                best_similarity = person_best_similarity
                best_person_id = person_id
                best_match_details = person_best_template
        
        if best_person_id:
            print(f"{modality.capitalize()} identified as Person {best_person_id} "
                  f"(similarity: {best_similarity:.3f}, threshold: {threshold})")
        else:
            print(f"{modality.capitalize()} could not be identified "
                  f"(best similarity: {best_similarity:.3f}, threshold: {threshold})")
        
        return best_person_id, best_similarity, best_match_details
    
    def strict_authenticate(self, face_path, fingerprint_path, iris_path):
        """
        Authenticate only if ALL THREE biometrics belong to the SAME person
        Uses advanced feature matching to recognize same person with different images
        """
        print("\n" + "=" * 70)
        print("ADVANCED BIOMETRIC AUTHENTICATION - PERSON IDENTIFICATION")
        print("=" * 70)
        
        # Identify person for each biometric using advanced feature matching
        face_person, face_confidence, face_match = self.identify_person_for_biometric(face_path, 'face')
        fingerprint_person, fp_confidence, fp_match = self.identify_person_for_biometric(fingerprint_path, 'fingerprint')
        iris_person, iris_confidence, iris_match = self.identify_person_for_biometric(iris_path, 'iris')
        
        print("\n" + "-" * 70)
        print("IDENTIFICATION RESULTS:")
        print(f"  Face:        Person {face_person if face_person else 'UNKNOWN'} "
              f"(confidence: {face_confidence:.3f})")
        print(f"  Fingerprint: Person {fingerprint_person if fingerprint_person else 'UNKNOWN'} "
              f"(confidence: {fp_confidence:.3f})")
        print(f"  Iris:        Person {iris_person if iris_person else 'UNKNOWN'} "
              f"(confidence: {iris_confidence:.3f})")
        print("-" * 70)
        
        # Authentication logic: ALL THREE must belong to SAME person
        if face_person is not None and fingerprint_person is not None and iris_person is not None:
            if face_person == fingerprint_person == iris_person:
                # SUCCESS: All three belong to same person
                avg_confidence = (face_confidence + fp_confidence + iris_confidence) / 3
                
                details = (f"✓ AUTHENTICATION SUCCESS: All three biometrics identified as Person {face_person}. "
                          f"Face: {face_confidence:.3f}, Fingerprint: {fp_confidence:.3f}, Iris: {iris_confidence:.3f}. "
                          f"Average confidence: {avg_confidence:.3f}")
                
                print(f"\n✓ RESULT: AUTHENTICATED as Person {face_person}")
                print(f"  Average Confidence: {avg_confidence:.3f}")
                print("=" * 70 + "\n")
                
                return {
                    'authenticated': True,
                    'person_id': face_person,
                    'confidence': avg_confidence,
                    'details': details,
                    'individual_confidences': {
                        'face': face_confidence,
                        'fingerprint': fp_confidence,
                        'iris': iris_confidence
                    }
                }
            else:
                # FAILURE: Mixed biometrics from different people
                details = (f"✗ MIXED BIOMETRICS DETECTED: Face identified as Person {face_person}, "
                          f"Fingerprint identified as Person {fingerprint_person}, "
                          f"Iris identified as Person {iris_person}. "
                          f"All three biometrics must belong to the SAME person. Authentication DENIED.")
                
                print(f"\n✗ RESULT: AUTHENTICATION FAILED - Mixed Biometrics")
                print(f"  Face: Person {face_person}")
                print(f"  Fingerprint: Person {fingerprint_person}")
                print(f"  Iris: Person {iris_person}")
                print("=" * 70 + "\n")
                
                return {
                    'authenticated': False,
                    'person_id': None,
                    'confidence': 0.0,
                    'details': details,
                    'individual_confidences': {
                        'face': face_confidence,
                        'fingerprint': fp_confidence,
                        'iris': iris_confidence
                    }
                }
        else:
            # FAILURE: One or more biometrics couldn't be identified
            unidentified = []
            if face_person is None:
                unidentified.append(f"Face (confidence: {face_confidence:.3f}, threshold: {self.face_threshold})")
            if fingerprint_person is None:
                unidentified.append(f"Fingerprint (confidence: {fp_confidence:.3f}, threshold: {self.fingerprint_threshold})")
            if iris_person is None:
                unidentified.append(f"Iris (confidence: {iris_confidence:.3f}, threshold: {self.iris_threshold})")
            
            details = (f"✗ UNIDENTIFIED BIOMETRICS: {', '.join(unidentified)}. "
                      f"All biometrics must be identified and belong to the same registered person. "
                      f"Authentication DENIED.")
            
            print(f"\n✗ RESULT: AUTHENTICATION FAILED - Unidentified Biometrics")
            for item in unidentified:
                print(f"  - {item}")
            print("=" * 70 + "\n")
            
            return {
                'authenticated': False,
                'person_id': None,
                'confidence': max(face_confidence, fp_confidence, iris_confidence),
                'details': details,
                'individual_confidences': {
                    'face': face_confidence,
                    'fingerprint': fp_confidence,
                    'iris': iris_confidence
                }
            }
    
    def find_best_match(self, uploaded_image_path, person_id, modality):
        """
        Find best matching feature for a specific person and modality
        Used for compatibility with existing code
        """
        person, confidence, match_details = self.identify_person_for_biometric(uploaded_image_path, modality)
        
        if person == person_id and match_details:
            return confidence, match_details.get('source_path')
        else:
            return 0.0, None


# Test function
def test_advanced_matcher():
    """Test the advanced biometric matcher"""
    import os
    
    print("=" * 70)
    print("TESTING ADVANCED BIOMETRIC AUTHENTICATION SYSTEM")
    print("=" * 70)
    
    matcher = SimpleImageMatcher()
    
    # First, extract and store features from dataset
    if os.path.exists('dataset'):
        print("\nStep 1: Extracting features from dataset...")
        matcher.extract_and_store_features()
    else:
        print("\nWarning: Dataset directory not found. Please add training data first.")
        return
    
    # Test authentication with sample images
    print("\n\nStep 2: Testing authentication...")
    
    face_path = "test_face.jpg"
    fingerprint_path = "test_fingerprint.jpg"
    iris_path = "test_iris.jpg"
    
    if all(os.path.exists(p) for p in [face_path, fingerprint_path, iris_path]):
        result = matcher.strict_authenticate(face_path, fingerprint_path, iris_path)
        
        print("\nFINAL AUTHENTICATION RESULT:")
        print("=" * 70)
        print(f"Authenticated: {result['authenticated']}")
        print(f"Person ID: {result['person_id']}")
        print(f"Overall Confidence: {result['confidence']:.3f}")
        print(f"\nIndividual Confidences:")
        for modality, conf in result['individual_confidences'].items():
            print(f"  {modality.capitalize()}: {conf:.3f}")
        print(f"\nDetails: {result['details']}")
        print("=" * 70)
    else:
        print("\nTest images not found. Please provide test images to test authentication.")
    
    print("\n\nAdvanced biometric system ready for use!")


if __name__ == "__main__":
    test_advanced_matcher()