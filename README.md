# Blueprint Choke Point Analysis System

A sophisticated Flask-based web application that uses neural networks and computer vision to analyze architectural blueprints and floor plans for crowd safety and evacuation planning. The system performs advanced AI-powered simulations to identify potential bottlenecks, estimate capacity, and provide recommendations for venue safety improvements.

## 🚀 Features

### Neural Network-Powered Analysis
- **Venue Classification**: Automatically categorizes venues (Commercial, Industrial, Public, Residential)
- **Capacity Estimation**: AI-driven crowd capacity calculations
- **Choke Point Detection**: Advanced computer vision algorithms to identify potential bottlenecks
- **Risk Assessment**: Multi-level risk analysis (Low, Medium, High)

### Advanced Simulation Capabilities
- **Multi-Scenario Analysis**: 
  - Low Capacity (25% occupancy)
  - Medium Capacity (50% occupancy) 
  - High Capacity (75% occupancy)
  - Emergency Evacuation (100% occupancy)
- **Evacuation Time Estimation**: AI-calculated evacuation times for different scenarios
- **Crowd Flow Analysis**: Detailed movement pattern simulations
- **Strategic Point Detection**: Identifies critical areas like entrances, exits, and service areas

### User Interface
- **Modern Web Interface**: Clean, responsive design with dark theme
- **Interactive Reports**: Detailed analysis results with visual markers
- **Image Marking**: Automatic annotation of detected choke points on uploaded images
- **Report Management**: Save, view, and manage analysis reports
- **Settings Configuration**: Customizable marker colors and preferences

## 🛠️ Technology Stack

- **Backend**: Flask (Python web framework)
- **AI/ML**: TensorFlow, Keras, OpenCV, scikit-learn
- **Computer Vision**: PIL (Pillow), OpenCV for image processing
- **Frontend**: HTML5, CSS3, JavaScript
- **Data Processing**: NumPy, Matplotlib for data visualization

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- Git (for version control)

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/blueprint-choke-point-analysis.git
cd blueprint-choke-point-analysis
```

### 2. Create Virtual Environment
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Application
```bash
python app.py
```

The application will be available at `http://localhost:5000`

## 📖 Usage

### 1. Upload Blueprint
- Navigate to the home page
- Click "Choose File" and select your blueprint/floor plan image
- Click "Analyze" to start the neural network analysis

### 2. View Results
- The system will automatically analyze the image using AI algorithms
- View detailed simulation results for different occupancy scenarios
- Examine detected choke points with risk assessments
- Review AI-generated recommendations for safety improvements

### 3. Manage Reports
- Access the "Reports" page to view all previous analyses
- Click on any report to see detailed information
- Delete reports as needed

### 4. Configure Settings
- Visit the "Settings" page to customize marker colors
- Adjust preferences for better visualization

## 🔧 Configuration

### Settings File
Create a `settings.json` file in the project root with the following structure:
```json
{
    "marker_color": "#7f7fff",
    "api_key": "your_api_key_here"
}
```

### Environment Variables
For production deployment, consider using environment variables for sensitive data:
```bash
export FLASK_ENV=production
export API_KEY=your_api_key_here
```

## 📁 Project Structure

```
blueprint-choke-point-analysis/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── settings.json         # Configuration settings
├── .gitignore           # Git ignore rules
├── README.md            # Project documentation
├── static/
│   └── style.css        # CSS styles
├── templates/
│   └── base.html        # HTML templates
├── uploads/             # Uploaded images (excluded from git)
├── dataset/             # Training data (excluded from git)
└── reports.json         # Analysis reports (excluded from git)
```

## 🤖 AI Features Explained

### Neural Network Models
- **Venue Classifier**: Uses VGG16 pre-trained model for venue type classification
- **Capacity Estimator**: ResNet50-based feature extraction for capacity estimation
- **Choke Point Detector**: Custom CNN architecture for bottleneck identification

### Computer Vision Pipeline
1. **Image Preprocessing**: Resize and normalize input images
2. **Feature Extraction**: Multi-scale analysis using OpenCV
3. **Contour Detection**: Advanced edge detection and shape analysis
4. **Risk Assessment**: Machine learning-based risk level determination

### Simulation Engine
- **Multi-Scenario Modeling**: Different occupancy levels and event types
- **Flow Dynamics**: Crowd movement pattern simulation
- **Evacuation Planning**: Time-based evacuation calculations
- **Recommendation Engine**: AI-generated safety improvement suggestions

## 🚨 Safety Considerations

This tool is designed for preliminary analysis and planning purposes. For actual safety implementations:

- Consult with professional safety engineers
- Conduct real-world testing and validation
- Follow local building codes and regulations
- Consider specific venue requirements and constraints

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- TensorFlow and Keras teams for the machine learning frameworks
- OpenCV community for computer vision tools
- Flask team for the web framework
- All contributors and users of this project

## 📞 Support

For support, questions, or feature requests, please open an issue on GitHub or contact the development team.

---

**Note**: This application is for educational and planning purposes. Always consult with qualified professionals for actual safety implementations.
