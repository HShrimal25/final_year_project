# Breast Cancer Detection Using Deep Learning

An early detection system for breast cancer using deep learning, designed to act as a clinical decision support tool for healthcare professionals.

## 📋 Project Overview

This project develops a sophisticated deep learning system for early and accurate detection of breast cancer. The system analyzes medical data to provide predictions that can assist healthcare professionals in their diagnostic process.

### 🎯 Key Features

- **Deep Learning Model**: Advanced neural network for breast cancer classification
- **REST API**: Flask-based backend for model inference
- **Web Interface**: React.js frontend for user interaction
- **Real-time Predictions**: Instant analysis of medical data
- **Comprehensive Evaluation**: Multiple metrics and visualizations
- **Deployment Ready**: Docker containerization for easy deployment

## 🏗️ Project Structure

```
Breast_Cancer_Project/
├── backend/                 # Flask API backend
│   ├── app.py             # Main API application
│   ├── config.py          # Configuration settings
│   ├── inference.py       # Model inference utilities
│   ├── requirements.txt   # Python dependencies
│   └── uploads/          # File upload directory
├── frontend/              # React.js frontend
│   ├── src/
│   │   ├── App.jsx       # Main application component
│   │   ├── components/   # React components
│   │   │   ├── Dashboard.jsx
│   │   │   ├── Results.jsx
│   │   │   └── Upload.jsx
│   │   └── index.jsx    # Entry point
│   ├── public/           # Static assets
│   ├── package.json      # Node.js dependencies
│   └── tailwind.config.js # Tailwind CSS config
├── model/                # Machine learning components
│   ├── src/
│   │   ├── train.py             # Model training script
│   │   ├── model_architecture.py # Model definitions
│   │   ├── data_preprocessing.py # Data preprocessing
│   │   └── evaluate.py          # Model evaluation
│   ├── notebooks/
│   │   └── breast_cancer_training.ipynb # Training notebook
│   ├── saved_models/      # Trained models and artifacts
│   └── requirements.txt   # Python dependencies
├── data/                 # Dataset files
│   └── sample_images/    # Sample medical images
├── docker-compose.yml    # Docker configuration
├── .gitignore           # Git ignore rules
└── README.md            # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- Node.js 14+
- Docker (optional)
- Git

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/Breast_Cancer_Project.git
   cd Breast_Cancer_Project
   ```

2. **Set up the backend**
   ```bash
   cd backend
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   cd ..
   ```

3. **Set up the frontend**
   ```bash
   cd frontend
   npm install
   cd ..
   ```

4. **Set up the model environment**
   ```bash
   cd model
   pip install -r requirements.txt
   cd ..
   ```

### Running the Application

#### Option 1: Local Development

1. **Start the backend server**
   ```bash
   cd backend
   python app.py
   ```
   The API will be available at `http://localhost:5000`

2. **Start the frontend development server**
   ```bash
   cd frontend
   npm start
   ```
   The web application will be available at `http://localhost:3000`

#### Option 2: Using Docker

```bash
# Build and start all services
docker-compose up --build

# To run in background
docker-compose up -d

# To stop all services
docker-compose down
```

## 📊 Model Training

### Training the Model

1. **Download the dataset**
   - Wisconsin Breast Cancer Dataset from UCI Machine Learning Repository
   - Place the dataset file in the `data/` directory

2. **Run the training notebook**
   ```bash
   cd model/notebooks
   jupyter notebook breast_cancer_training.ipynb
   ```
   Follow the instructions in the notebook to train the model.

3. **Alternative: Train using script**
   ```bash
   cd model/src
   python train.py
   ```

### Model Performance

The trained model achieves the following performance metrics:

| Metric | Score |
|--------|-------|
| Accuracy | ~96-98% |
| Precision | ~95-97% |
| Recall | ~96-98% |
| F1-Score | ~95-97% |
| ROC AUC | ~0.98-0.99 |

## 🔧 API Documentation

### Base URL
- Local: `http://localhost:5000`
- Production: `https://your-domain.com`

### Endpoints

#### Health Check
```http
GET /health
```

#### Predict Breast Cancer
```http
POST /predict
Content-Type: application/json

{
  "features": [
    13.54, 14.36, 87.46, 566.3, 0.09779, 0.08129, 0.06664, 0.04781, 
    0.1885, 0.05766, 0.2699, 0.7886, 2.058, 23.56, 0.008462, 0.0146, 
    0.02387, 0.01315, 0.0198, 0.0023, 15.11, 19.26, 99.7, 711.2, 0.144, 
    0.1773, 0.239, 0.1288, 0.2977, 0.07259
  ]
}
```

#### Upload Data File
```http
POST /upload
Content-Type: multipart/form-data

file: [CSV file with patient data]
```

#### Batch Prediction
```http
POST /batch-predict
Content-Type: application/json

{
  "data": [
    [13.54, 14.36, 87.46, 566.3, ...],
    [17.99, 10.38, 122.8, 1001.0, ...]
  ]
}
```

### Response Format

```json
{
  "prediction": "malignant",
  "confidence": 0.874,
  "probabilities": {
    "benign": 0.126,
    "malignant": 0.874
  },
  "model_info": {
    "version": "1.0.0",
    "accuracy": 0.9649
  }
}
```

## 💻 Frontend Usage

### Features

1. **Data Upload**: Upload CSV files containing patient data
2. **Manual Input**: Enter feature values manually
3. **Results Display**: View predictions with confidence scores
4. **Visualization**: Interactive charts and metrics
5. **History**: Track previous predictions

### Sample Data Format

For CSV uploads, use the following format:

```csv
radius_mean,texture_mean,perimeter_mean,area_mean,smoothness_mean,compactness_mean,concavity_mean,concave points_mean,symmetry_mean,fractal_dimension_mean,radius_se,texture_se,perimeter_se,area_se,smoothness_se,compactness_se,concavity_se,concave points_se,symmetry_se,fractal_dimension_se,radius_worst,texture_worst,perimeter_worst,area_worst,smoothness_worst,compactness_worst,concavity_worst,concave points_worst,symmetry_worst,fractal_dimension_worst
13.54,14.36,87.46,566.3,0.09779,0.08129,0.06664,0.04781,0.1885,0.05766,0.2699,0.7886,2.058,23.56,0.008462,0.0146,0.02387,0.01315,0.0198,0.0023,15.11,19.26,99.7,711.2,0.144,0.1773,0.239,0.1288,0.2977,0.07259
```

## 🚀 Deployment

### Frontend Deployment (Vercel/Netlify)

1. **Build the frontend**
   ```bash
   cd frontend
   npm run build
   ```

2. **Deploy to Vercel**
   ```bash
   npm install -g vercel
   vercel
   ```

3. **Or deploy to Netlify**
   - Connect your GitHub repository to Netlify
   - Set build command: `cd frontend && npm run build`
   - Set publish directory: `frontend/build`

### Backend Deployment (Render/Hugging Face Spaces)

1. **Deploy to Render**
   - Create a new Web Service on Render
   - Connect your GitHub repository
   - Set build command: `pip install -r requirements.txt`
   - Set start command: `python app.py`
   - Add environment variables as needed

2. **Deploy to Hugging Face Spaces**
   - Create a new Space
   - Choose Docker as the SDK
   - Upload your Dockerfile and application code

### Using Docker

```bash
# Build the image
docker build -t breast-cancer-detection .

# Run the container
docker run -p 5000:5000 breast-cancer-detection

# Or use docker-compose
docker-compose up
```

## 🧪 Testing

### Backend Tests

```bash
cd backend
python -m pytest tests/
```

### Frontend Tests

```bash
cd frontend
npm test
```

### Integration Tests

```bash
# Test API endpoints
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [13.54, 14.36, 87.46, 566.3, 0.09779, 0.08129, 0.06664, 0.04781, 0.1885, 0.05766, 0.2699, 0.7886, 2.058, 23.56, 0.008462, 0.0146, 0.02387, 0.01315, 0.0198, 0.0023, 15.11, 19.26, 99.7, 711.2, 0.144, 0.1773, 0.239, 0.1288, 0.2977, 0.07259]}'
```

## 📈 Monitoring and Logging

### Application Monitoring

- **Health Check**: `/health` endpoint for application status
- **Metrics**: Track prediction accuracy, response times, and error rates
- **Logging**: Comprehensive logging for debugging and auditing

### Model Monitoring

- **Performance Tracking**: Monitor model accuracy over time
- **Data Drift Detection**: Detect changes in input data distribution
- **Prediction Analysis**: Track prediction distributions and confidence scores

## 🔧 Configuration

### Environment Variables

Create a `.env` file in the backend directory:

```env
# Flask Configuration
FLASK_HOST=0.0.0.0
FLASK_PORT=5000
FLASK_DEBUG=False
SECRET_KEY=your-secret-key-here

# Model Configuration
MODEL_PATH=../model/saved_models/breast_cancer_model.h5
SCALER_PATH=../model/saved_models/scaler.pkl

# Database Configuration (if using)
DATABASE_URL=sqlite:///breast_cancer.db

# Logging Configuration
LOG_LEVEL=INFO
```

### Model Configuration

Model parameters can be adjusted in `model/src/model_architecture.py`:

```python
# Model architecture
dropout_rate = 0.3
l2_reg = 0.001
learning_rate = 0.001
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add some amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Development Guidelines

- Follow PEP 8 for Python code
- Use ESLint for JavaScript/React code
- Write tests for new features
- Update documentation as needed
- Use meaningful commit messages

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Dataset**: Wisconsin Diagnostic Breast Cancer Dataset (UCI Machine Learning Repository)
- **Libraries**: TensorFlow, scikit-learn, Flask, React.js
- **Inspiration**: Healthcare AI applications and early cancer detection research

## 📞 Support

For questions, issues, or contributions:

- **GitHub Issues**: [Create an issue](https://github.com/your-username/Breast_Cancer_Project/issues)
- **Email**: support@breastcancer-detection.com
- **Documentation**: [Wiki](https://github.com/your-username/Breast_Cancer_Project/wiki)

## 🚨 Important Notice

**This tool is intended for research and educational purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare providers for medical decisions.**

## 📊 Performance Metrics

### Model Architecture
- **Type**: Deep Neural Network (DNN)
- **Layers**: 4 hidden layers with batch normalization and dropout
- **Input Features**: 30 (from Wisconsin dataset)
- **Output**: Binary classification (Benign/Malignant)

### Training Details
- **Dataset**: Breast Cancer Wisconsin (Diagnostic) Dataset
- **Samples**: 569
- **Training/Test Split**: 80/20
- **Data Augmentation**: Applied to handle class imbalance
- **Optimization**: Adam optimizer with learning rate scheduling

### Evaluation Results
```
Accuracy: 0.9649
Precision: 0.9634
Recall: 0.9634
F1-Score: 0.9634
ROC AUC: 0.9946
```

## 🔮 Future Enhancements

- **Multi-modal Data**: Integration of imaging data (mammograms, ultrasounds)
- **Explainable AI**: Feature importance and prediction explanations
- **Mobile Application**: iOS and Android apps for on-the-go analysis
- **Real-time Monitoring**: Continuous model performance monitoring
- **Clinical Integration**: EHR system integration
- **Multi-language Support**: Support for different languages
- **Advanced Analytics**: Population health insights and trends

---

**Made with ❤️ for early cancer detection and better healthcare outcomes.**
