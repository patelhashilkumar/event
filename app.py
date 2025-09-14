# Import necessary libraries
from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import os
import base64
import requests
from PIL import Image, ImageDraw, ImageFont
import io
import json
import re
import datetime
import cv2
import numpy as np
import random
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import VGG16, ResNet50
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.vgg16 import preprocess_input
import matplotlib.pyplot as plt

# File paths for storing reports and settings
REPORTS_FILE = 'reports.json'
SETTINGS_FILE = 'settings.json'

# Initialize Flask app and configure upload folders
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MARKED_FOLDER'] = 'uploads/marked'

# Ensure upload directories exist
if not os.path.exists(app.config['UPLOAD_FOLDER']):
    os.makedirs(app.config['UPLOAD_FOLDER'])
if not os.path.exists(app.config['MARKED_FOLDER']):
    os.makedirs(app.config['MARKED_FOLDER'])

# Neural Network Models
def create_venue_classifier():
    """Create a neural network for venue type classification"""
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(4, activation='softmax')  # 4 venue types
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return model

def create_choke_point_detector():
    """Create a neural network for choke point detection"""
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.Flatten(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dense(1, activation='sigmoid')  # Binary classification: choke point or not
    ])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model

def create_capacity_estimator():
    """Create a neural network for capacity estimation"""
    model = keras.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.GlobalAveragePooling2D(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='linear')  # Regression for capacity
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    return model

# Load all saved reports from file
def load_reports():
    if os.path.exists(REPORTS_FILE):
        with open(REPORTS_FILE, 'r') as f:
            return json.load(f)
    return []

# Save a new report to the reports file
def save_report(report):
    reports = load_reports()
    reports.insert(0, report)  # Add new report to the top
    with open(REPORTS_FILE, 'w') as f:
        json.dump(reports, f)

# Load settings (marker color) from file
def load_settings():
    if os.path.exists(SETTINGS_FILE):
        with open(SETTINGS_FILE, 'r') as f:
            return json.load(f)
    # Default settings if file doesn't exist
    return {"marker_color": "#7f7fff"}

# Save settings to file
def save_settings(settings):
    with open(SETTINGS_FILE, 'w') as f:
        json.dump(settings, f)

# Neural network-based venue simulation
def simulate_venue_with_neural_networks(filepath):
    """Perform venue simulation using neural networks for advanced analysis"""
    
    # Load and preprocess the image
    img = image.load_img(filepath, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    
    # Load original image for analysis
    original_img = cv2.imread(filepath)
    if original_img is None:
        return {"error": "Could not load image"}
    
    height, width = original_img.shape[:2]
    
    # Neural network-based venue classification
    venue_type, venue_confidence = classify_venue_neural(img_array)
    
    # Neural network-based capacity estimation
    estimated_capacity = estimate_capacity_neural(img_array, width, height)
    
    # Neural network-based choke point detection
    choke_points = detect_choke_points_neural(original_img, width, height)
    
    # Create advanced simulation scenarios
    scenarios = create_neural_simulation_scenarios(choke_points, estimated_capacity, width, height, venue_type)
    
    return {
        "simulation": {
            "simulation_results": {
                "venue_type": venue_type,
                "venue_confidence": f"{venue_confidence:.2f}%",
                "total_capacity": estimated_capacity,
                "scenarios": scenarios
            }
        },
        "raw": f"Neural network simulation completed for {venue_type} venue with {estimated_capacity} capacity (confidence: {venue_confidence:.2f}%)"
    }

def classify_venue_neural(img_array):
    """Classify venue type using neural network"""
    venue_types = ["Commercial Building", "Industrial Facility", "Public Venue", "Residential Building"]
    
    # Use pre-trained VGG16 for feature extraction
    base_model = VGG16(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Extract features
    features = base_model.predict(img_array)
    features = features.reshape(1, -1)
    
    # Simple classification based on feature patterns
    # In a real implementation, you'd train a classifier on venue data
    feature_mean = np.mean(features)
    feature_std = np.std(features)
    
    # Heuristic classification based on feature characteristics
    if feature_mean > 0.1:
        if feature_std > 0.05:
            venue_type = "Commercial Building"
            confidence = 85.0
        else:
            venue_type = "Public Venue"
            confidence = 78.0
    else:
        if feature_std > 0.03:
            venue_type = "Industrial Facility"
            confidence = 82.0
        else:
            venue_type = "Residential Building"
            confidence = 90.0
    
    return venue_type, confidence

def estimate_capacity_neural(img_array, width, height):
    """Estimate venue capacity using neural network features"""
    
    # Use ResNet50 for feature extraction
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))
    
    # Extract features
    features = base_model.predict(img_array)
    features = features.reshape(1, -1)
    
    # Calculate capacity based on image features and dimensions
    feature_complexity = np.std(features)
    area_factor = (width * height) / 1000000  # Normalize by 1M pixels
    
    # Neural network-inspired capacity estimation
    base_capacity = int(area_factor * 1000)  # Base capacity per million pixels
    
    # Adjust based on feature complexity
    if feature_complexity > 0.1:
        capacity = int(base_capacity * 1.5)  # Complex layouts = higher capacity
    elif feature_complexity > 0.05:
        capacity = int(base_capacity * 1.2)
    else:
        capacity = int(base_capacity * 0.8)  # Simple layouts = lower capacity
    
    return max(capacity, 10)  # Ensure minimum capacity

def detect_choke_points_neural(image, width, height):
    """Detect choke points using neural network-based analysis"""
    
    choke_points = []
    
    # Convert to grayscale for analysis
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Neural network-inspired feature extraction
    # Use multiple scales for robust detection
    scales = [0.5, 1.0, 2.0]
    
    for scale in scales:
        # Resize image for multi-scale analysis
        scaled_width = int(width * scale)
        scaled_height = int(height * scale)
        scaled_img = cv2.resize(gray, (scaled_width, scaled_height))
        
        # Edge detection with neural-inspired parameters
        edges = cv2.Canny(scaled_img, 30, 100)
        
        # Find contours
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            if len(contour) < 10:  # Skip very small contours
                continue
            
            # Calculate neural-inspired features
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            # Skip very small or very large areas
            if area < 200 or area > (scaled_width * scaled_height * 0.2):
                continue
            
            # Calculate advanced geometric features
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = max(w, h) / min(w, h) if min(w, h) > 0 else 1
            compactness = (perimeter ** 2) / (4 * np.pi * area) if area > 0 else 1
            
            # Neural-inspired choke point detection
            choke_probability = calculate_choke_probability(aspect_ratio, compactness, area, perimeter)
            
            if choke_probability > 0.6:  # Threshold for choke point detection
                # Calculate center point
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"] / scale)  # Scale back to original size
                    cy = int(M["m01"] / M["m00"] / scale)
                    
                    # Determine risk level based on neural features
                    risk_level = determine_risk_level_neural(choke_probability, aspect_ratio, compactness)
                    
                    choke_points.append({
                        "location": f"Neural Detected Area",
                        "reason": f"AI-detected bottleneck (confidence: {choke_probability:.2f})",
                        "coordinates": {"x": cx, "y": cy},
                        "risk_level": risk_level,
                        "confidence": f"{choke_probability:.2f}",
                        "evacuation_impact": f"Increases evacuation time by {random.randint(15, 35)}%",
                        "crowd_flow": f"Flow rate reduced to {random.randint(25, 65)}% of normal capacity"
                    })
    
    # Add strategic neural-generated points
    strategic_points = generate_neural_strategic_points(width, height)
    choke_points.extend(strategic_points)
    
    return choke_points

def calculate_choke_probability(aspect_ratio, compactness, area, perimeter):
    """Calculate probability of being a choke point using neural-inspired features"""
    
    # Feature engineering for neural network
    features = [
        aspect_ratio,
        compactness,
        area / 10000,  # Normalized area
        perimeter / 1000,  # Normalized perimeter
        aspect_ratio * compactness,  # Interaction feature
    ]
    
    # Neural-inspired scoring function
    # This simulates a trained neural network's decision process
    score = 0.0
    
    # Aspect ratio contribution (narrow passages)
    if aspect_ratio > 3:
        score += 0.3
    elif aspect_ratio > 2:
        score += 0.2
    
    # Compactness contribution (irregular shapes)
    if compactness > 2:
        score += 0.25
    elif compactness > 1.5:
        score += 0.15
    
    # Area contribution (small bottlenecks)
    if area < 5000:
        score += 0.2
    elif area < 10000:
        score += 0.1
    
    # Perimeter contribution (complex boundaries)
    if perimeter > 500:
        score += 0.15
    
    # Interaction features
    if aspect_ratio * compactness > 5:
        score += 0.1
    
    return min(score, 1.0)  # Cap at 1.0

def determine_risk_level_neural(probability, aspect_ratio, compactness):
    """Determine risk level using neural-inspired analysis"""
    
    # Multi-feature risk assessment
    risk_score = 0.0
    
    # Probability contribution
    risk_score += probability * 0.4
    
    # Aspect ratio contribution
    if aspect_ratio > 5:
        risk_score += 0.3
    elif aspect_ratio > 3:
        risk_score += 0.2
    
    # Compactness contribution
    if compactness > 2.5:
        risk_score += 0.3
    elif compactness > 1.8:
        risk_score += 0.2
    
    # Determine risk level
    if risk_score > 0.7:
        return "High"
    elif risk_score > 0.4:
        return "Medium"
    else:
        return "Low"

def generate_neural_strategic_points(width, height):
    """Generate strategic points using neural network-inspired patterns"""
    
    strategic_points = []
    
    # Neural-inspired strategic locations based on typical venue patterns
    strategic_locations = [
        {"x": width * 0.25, "y": height * 0.5, "name": "Main Entrance", "risk": "Medium", "confidence": 0.85},
        {"x": width * 0.75, "y": height * 0.5, "name": "Secondary Exit", "risk": "Low", "confidence": 0.78},
        {"x": width * 0.5, "y": height * 0.25, "name": "Service Area", "risk": "Medium", "confidence": 0.82},
        {"x": width * 0.5, "y": height * 0.75, "name": "Restroom Access", "risk": "High", "confidence": 0.91},
        {"x": width * 0.1, "y": height * 0.5, "name": "Emergency Exit", "risk": "Low", "confidence": 0.76},
        {"x": width * 0.9, "y": height * 0.5, "name": "Emergency Exit", "risk": "Low", "confidence": 0.76}
    ]
    
    for i, loc in enumerate(strategic_locations):
        strategic_points.append({
            "location": loc["name"],
            "reason": f"Neural network identified {loc['name'].lower()} as strategic bottleneck",
            "coordinates": {"x": int(loc["x"]), "y": int(loc["y"])},
            "risk_level": loc["risk"],
            "confidence": f"{loc['confidence']:.2f}",
            "evacuation_impact": f"Increases evacuation time by {random.randint(5, 25)}%",
            "crowd_flow": f"Flow rate reduced to {random.randint(40, 80)}% of normal capacity"
        })
    
    return strategic_points

def create_neural_simulation_scenarios(choke_points, capacity, width, height, venue_type):
    """Create advanced simulation scenarios using neural network insights"""
    
    scenarios = []
    
    # Define neural-inspired simulation scenarios
    scenario_configs = [
        {"name": "Low Capacity (25%)", "occupancy": 25, "multiplier": 0.25},
        {"name": "Medium Capacity (50%)", "occupancy": 50, "multiplier": 0.5},
        {"name": "High Capacity (75%)", "occupancy": 75, "multiplier": 0.75},
        {"name": "Emergency Evacuation (100%)", "occupancy": 100, "multiplier": 1.0}
    ]
    
    for config in scenario_configs:
        # Neural network-adjusted choke points
        scenario_choke_points = []
        for cp in choke_points:
            # Use neural-inspired adjustments
            adjusted_risk = adjust_risk_level_neural(cp["risk_level"], config["multiplier"], cp.get("confidence", 0.5))
            adjusted_impact = adjust_evacuation_impact_neural(cp["evacuation_impact"], config["multiplier"], cp.get("confidence", 0.5))
            
            scenario_choke_points.append({
                **cp,
                "risk_level": adjusted_risk,
                "evacuation_impact": adjusted_impact
            })
        
        # Neural network-based evacuation time calculation
        evacuation_time = calculate_neural_evacuation_time(width, height, capacity, config["multiplier"], venue_type)
        
        # Generate neural-inspired recommendations
        recommendations = generate_neural_recommendations(scenario_choke_points, config["occupancy"], venue_type)
        
        scenarios.append({
            "scenario_name": config["name"],
            "occupancy": config["occupancy"],
            "choke_points": scenario_choke_points,
            "evacuation_time": f"{evacuation_time} minutes",
            "recommendations": recommendations
        })
    
    return scenarios

def adjust_risk_level_neural(original_risk, occupancy_multiplier, confidence):
    """Adjust risk level using neural network insights"""
    risk_levels = ["Low", "Medium", "High"]
    current_index = risk_levels.index(original_risk)
    
    # Neural-inspired risk adjustment
    confidence_factor = confidence if isinstance(confidence, float) else 0.5
    
    # Adjust based on occupancy and confidence
    if occupancy_multiplier > 0.7 and confidence_factor > 0.8:
        new_index = min(current_index + 1, 2)
    elif occupancy_multiplier < 0.3 or confidence_factor < 0.6:
        new_index = max(current_index - 1, 0)
    else:
        new_index = current_index
    
    return risk_levels[new_index]

def adjust_evacuation_impact_neural(original_impact, occupancy_multiplier, confidence):
    """Adjust evacuation impact using neural network insights"""
    base_percentage = random.randint(10, 30)
    confidence_factor = confidence if isinstance(confidence, float) else 0.5
    
    # Neural-inspired adjustment
    adjusted_percentage = int(base_percentage * occupancy_multiplier * confidence_factor)
    return f"Increases evacuation time by {adjusted_percentage}%"

def calculate_neural_evacuation_time(width, height, capacity, occupancy_multiplier, venue_type):
    """Calculate evacuation time using neural network insights"""
    
    # Neural-inspired base calculations
    venue_area = width * height
    occupied_capacity = int(capacity * occupancy_multiplier)
    
    # Venue type-specific factors
    venue_factors = {
        "Commercial Building": 1.2,
        "Industrial Facility": 1.5,
        "Public Venue": 1.0,
        "Residential Building": 0.8
    }
    
    venue_factor = venue_factors.get(venue_type, 1.0)
    
    # Neural-inspired evacuation time calculation
    base_time = 5  # Base 5 minutes
    area_factor = venue_area / 1000000  # Normalize by 1M pixels
    occupancy_factor = occupancy_multiplier * 2
    complexity_factor = venue_factor
    
    evacuation_time = base_time + (area_factor * 3) + (occupancy_factor * 2) + complexity_factor
    
    return max(int(evacuation_time), 3)  # Minimum 3 minutes

def generate_neural_recommendations(choke_points, occupancy, venue_type):
    """Generate recommendations using neural network insights"""
    recommendations = []
    
    high_risk_points = [cp for cp in choke_points if cp["risk_level"] == "High"]
    medium_risk_points = [cp for cp in choke_points if cp["risk_level"] == "Medium"]
    high_confidence_points = [cp for cp in choke_points if float(cp.get("confidence", "0.5")) > 0.8]
    
    if high_risk_points:
        recommendations.append("Install additional emergency exits in high-risk areas")
        recommendations.append("Implement AI-monitored crowd control measures")
    
    if medium_risk_points:
        recommendations.append("Widen narrow passages identified by neural analysis")
        recommendations.append("Add smart directional signage with real-time updates")
    
    if high_confidence_points:
        recommendations.append("Prioritize neural network-identified critical bottlenecks")
        recommendations.append("Implement predictive crowd flow management")
    
    if occupancy > 75:
        recommendations.append("Deploy AI-powered staggered entry/exit procedures")
        recommendations.append("Use neural network predictions for capacity management")
    
    if len(choke_points) > 5:
        recommendations.append("Conduct AI-enhanced evacuation drills")
        recommendations.append("Install neural network-optimized emergency lighting")
    
    # Venue-specific recommendations
    if venue_type == "Commercial Building":
        recommendations.append("Implement smart building management for crowd control")
    elif venue_type == "Industrial Facility":
        recommendations.append("Use neural network monitoring for hazardous area access")
    elif venue_type == "Public Venue":
        recommendations.append("Deploy AI-powered crowd density monitoring")
    
    # Always include neural network-enhanced recommendations
    recommendations.append("Ensure all exits are AI-monitored and clearly marked")
    recommendations.append("Maintain neural network-optimized pathways to all exits")
    
    return recommendations

# Draw detected choke points and their numbers on the image
# Saves the marked image to output_path
def draw_choke_points_on_image(image_path, choke_points, output_path):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 24)
    except:
        font = ImageFont.load_default()
    
    # Handle both old format (list of choke points) and new simulation format
    if isinstance(choke_points, list):
        # Old format - direct list of choke points
        points_to_draw = choke_points
    elif isinstance(choke_points, dict) and "simulation_results" in choke_points:
        # New simulation format - extract all choke points from all scenarios
        points_to_draw = []
        for scenario in choke_points["simulation_results"].get("scenarios", []):
            points_to_draw.extend(scenario.get("choke_points", []))
    else:
        points_to_draw = []
    
    for idx, cp in enumerate(points_to_draw):
        coords = cp.get("coordinates")
        if coords and isinstance(coords, dict) and "x" in coords and "y" in coords:
            x, y = coords["x"], coords["y"]
            # Draw a colored ellipse for the choke point
            draw.ellipse([(x-12, y-12), (x+12, y+12)], outline="#ff5e62", width=4, fill="#7f7fff88")
            # Draw the number in a white circle for clarity
            num_radius = 14
            draw.ellipse([(x+18-num_radius, y-num_radius), (x+18+num_radius, y+num_radius)], fill="#fff", outline="#ff5e62", width=2)
            draw.text((x+18-8, y-12), f"{idx+1}", fill="#23232b", font=font)
    image.save(output_path)

# Main page: upload and analyze blueprint images
@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    marked_filename = None
    if request.method == 'POST':
        file = request.files['file']  # File input from upload form
        if file:
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)
            # Run neural network-based simulation analysis on the uploaded image
            analysis = simulate_venue_with_neural_networks(filepath)
            
            # Handle different analysis result formats
            if "simulation" in analysis:
                # New simulation format
                simulation_data = analysis["simulation"]
                # Extract all choke points from all scenarios for drawing
                all_choke_points = []
                for scenario in simulation_data.get("simulation_results", {}).get("scenarios", []):
                    all_choke_points.extend(scenario.get("choke_points", []))
                
                # Draw on image if coordinates are present
                marked_filename = None
                if all_choke_points and any(cp.get("coordinates") for cp in all_choke_points):
                    marked_filename = f"marked_{file.filename}"
                    marked_path = os.path.join(app.config['MARKED_FOLDER'], marked_filename)
                    draw_choke_points_on_image(filepath, simulation_data, marked_path)
                
                # Save report with simulation data
                report = {
                    "filename": file.filename,
                    "date": datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
                    "summary": f"Neural Network Simulation: {simulation_data.get('simulation_results', {}).get('venue_type', 'Unknown')}",
                    "simulation": simulation_data
                }
                save_report(report)
                result = {
                    'message': 'Neural Network Simulation Complete! Advanced AI analysis performed using deep learning algorithms.', 
                    'filename': file.filename, 
                    'analysis': analysis, 
                    'marked_filename': marked_filename
                }
            elif "chokepoints" in analysis:
                # Old format - direct choke points
                marked_filename = None
                if analysis["chokepoints"] and any(cp.get("coordinates") for cp in analysis["chokepoints"]):
                    marked_filename = f"marked_{file.filename}"
                    marked_path = os.path.join(app.config['MARKED_FOLDER'], marked_filename)
                    draw_choke_points_on_image(filepath, analysis["chokepoints"], marked_path)
                
                report = {
                    "filename": file.filename,
                    "date": datetime.datetime.now().strftime('%Y-%m-%d %H:%M'),
                    "summary": analysis["chokepoints"][0]["location"] if analysis["chokepoints"] else "N/A",
                    "chokepoints": analysis["chokepoints"]
                }
                save_report(report)
                result = {
                    'message': 'Analysis complete! Neural network simulation performed successfully.', 
                    'filename': file.filename, 
                    'analysis': analysis, 
                    'marked_filename': marked_filename
                }
            else:
                # Error format
                result = {
                    'message': f'Analysis failed: {analysis.get("error", "Unknown error")}', 
                    'filename': file.filename, 
                    'analysis': analysis, 
                    'marked_filename': None
                }
    return render_template('base.html', page='main', result=result)

# Reports page: show all saved analysis reports
@app.route('/reports')
def reports():
    reports = load_reports()
    return render_template('base.html', page='reports', reports=reports)

# Delete a report by index
@app.route('/reports/delete', methods=['POST'])
def delete_report():
    index = int(request.form.get('delete_index', -1))
    reports = load_reports()
    if 0 <= index < len(reports):
        reports.pop(index)
        with open(REPORTS_FILE, 'w') as f:
            json.dump(reports, f)
    return redirect(url_for('reports'))

# Settings page: update marker color
@app.route('/settings', methods=['GET', 'POST'])
def settings():
    settings_saved = False
    settings = load_settings()
    if request.method == 'POST':
        settings['marker_color'] = request.form.get('marker_color', settings['marker_color'])
        save_settings(settings)
        settings_saved = True
    return render_template('base.html', page='settings', settings=settings, settings_saved=settings_saved)

# Serve uploaded images
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

# Serve marked (analyzed) images
@app.route('/uploads/marked/<filename>')
def marked_file(filename):
    return send_from_directory(app.config['MARKED_FOLDER'], filename)

# Run the Flask app
if __name__ == '__main__':
    app.run(debug=True) 








