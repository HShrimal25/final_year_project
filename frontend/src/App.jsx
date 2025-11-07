import React, { useState, useEffect } from 'react';
import { Activity, Upload, AlertCircle, CheckCircle, TrendingUp, Brain, FileText, BarChart3 } from 'lucide-react';

const API_URL = 'http://localhost:5000/api';

function App() {
  const [activeTab, setActiveTab] = useState('predict');
  const [features, setFeatures] = useState(Array(30).fill(''));
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [featureNames, setFeatureNames] = useState([]);

  useEffect(() => {
    fetchModelInfo();
    fetchFeatureNames();
  }, []);

  const fetchModelInfo = async () => {
    try {
      const response = await fetch(`${API_URL}/model-info`);
      const data = await response.json();
      setModelInfo(data);
    } catch (err) {
      console.error('Failed to fetch model info:', err);
    }
  };

  const fetchFeatureNames = async () => {
    try {
      const response = await fetch(`${API_URL}/features`);
      const data = await response.json();
      setFeatureNames(data.feature_names || []);
    } catch (err) {
      console.error('Failed to fetch feature names:', err);
    }
  };

  const loadSampleData = async (type) => {
    try {
      const response = await fetch(`${API_URL}/sample-data`);
      const data = await response.json();
      const sampleFeatures = type === 'benign' 
        ? data.benign_sample.features 
        : data.malignant_sample.features;
      setFeatures(sampleFeatures.map(String));
      setError(null);
    } catch (err) {
      setError('Failed to load sample data');
    }
  };

  const handleFeatureChange = (index, value) => {
    const newFeatures = [...features];
    newFeatures[index] = value;
    setFeatures(newFeatures);
  };

  const handlePredict = async () => {
    setLoading(true);
    setError(null);
    setPrediction(null);

    try {
      const featureValues = features.map(f => parseFloat(f));
      
      if (featureValues.some(isNaN)) {
        throw new Error('All features must be valid numbers');
      }

      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ features: featureValues }),
      });

      const data = await response.json();

      if (data.status === 'error') {
        throw new Error(data.error);
      }

      setPrediction(data.data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  const clearForm = () => {
    setFeatures(Array(30).fill(''));
    setPrediction(null);
    setError(null);
  };

  return (
    <div className="min-h-screen bg-gradient-to-br from-blue-50 via-white to-purple-50">
      {/* Header */}
      <header className="bg-white shadow-sm border-b border-gray-200">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
          <div className="flex items-center justify-between">
            <div className="flex items-center space-x-3">
              <div className="bg-gradient-to-br from-blue-500 to-purple-600 p-2 rounded-lg">
                <Activity className="w-8 h-8 text-white" />
              </div>
              <div>
                <h1 className="text-2xl font-bold text-gray-900">
                  Breast Cancer Detection
                </h1>
                <p className="text-sm text-gray-500">AI-Powered Early Detection System</p>
              </div>
            </div>
            <div className="flex items-center space-x-2 bg-green-50 px-4 py-2 rounded-lg border border-green-200">
              <div className="w-2 h-2 bg-green-500 rounded-full animate-pulse"></div>
              <span className="text-sm font-medium text-green-700">System Online</span>
            </div>
          </div>
        </div>
      </header>

      {/* Navigation Tabs */}
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-6">
        <div className="flex space-x-1 bg-white p-1 rounded-lg shadow-sm border border-gray-200">
          {[
            { id: 'predict', icon: Brain, label: 'Predict' },
            { id: 'info', icon: FileText, label: 'Model Info' },
            { id: 'about', icon: AlertCircle, label: 'About' }
          ].map(tab => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`flex-1 flex items-center justify-center space-x-2 px-4 py-3 rounded-md transition-all ${
                activeTab === tab.id
                  ? 'bg-gradient-to-r from-blue-500 to-purple-600 text-white shadow-md'
                  : 'text-gray-600 hover:bg-gray-50'
              }`}
            >
              <tab.icon className="w-5 h-5" />
              <span className="font-medium">{tab.label}</span>
            </button>
          ))}
        </div>
      </div>

      {/* Main Content */}
      <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
        {activeTab === 'predict' && (
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            {/* Input Section */}
            <div className="lg:col-span-2 bg-white rounded-xl shadow-lg p-6 border border-gray-200">
              <div className="flex items-center justify-between mb-6">
                <h2 className="text-xl font-bold text-gray-900 flex items-center space-x-2">
                  <Upload className="w-6 h-6 text-blue-500" />
                  <span>Patient Data Input</span>
                </h2>
                <div className="flex space-x-2">
                  <button
                    onClick={() => loadSampleData('benign')}
                    className="px-3 py-1 text-sm bg-green-100 text-green-700 rounded-md hover:bg-green-200 transition-colors"
                  >
                    Load Benign Sample
                  </button>
                  <button
                    onClick={() => loadSampleData('malignant')}
                    className="px-3 py-1 text-sm bg-red-100 text-red-700 rounded-md hover:bg-red-200 transition-colors"
                  >
                    Load Malignant Sample
                  </button>
                  <button
                    onClick={clearForm}
                    className="px-3 py-1 text-sm bg-gray-100 text-gray-700 rounded-md hover:bg-gray-200 transition-colors"
                  >
                    Clear
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-2 md:grid-cols-3 gap-4 max-h-96 overflow-y-auto pr-2">
                {features.map((feature, index) => (
                  <div key={index} className="space-y-1">
                    <label className="text-xs font-medium text-gray-600 truncate block">
                      {featureNames[index] || `Feature ${index + 1}`}
                    </label>
                    <input
                      type="number"
                      step="any"
                      value={feature}
                      onChange={(e) => handleFeatureChange(index, e.target.value)}
                      className="w-full px-3 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500 focus:border-transparent text-sm"
                      placeholder="0.00"
                    />
                  </div>
                ))}
              </div>

              <button
                onClick={handlePredict}
                disabled={loading}
                className="mt-6 w-full bg-gradient-to-r from-blue-500 to-purple-600 text-white py-3 px-6 rounded-lg font-semibold hover:from-blue-600 hover:to-purple-700 transition-all shadow-md hover:shadow-lg disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center space-x-2"
              >
                {loading ? (
                  <>
                    <div className="w-5 h-5 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
                    <span>Analyzing...</span>
                  </>
                ) : (
                  <>
                    <Brain className="w-5 h-5" />
                    <span>Analyze & Predict</span>
                  </>
                )}
              </button>

              {error && (
                <div className="mt-4 p-4 bg-red-50 border border-red-200 rounded-lg flex items-start space-x-3">
                  <AlertCircle className="w-5 h-5 text-red-500 flex-shrink-0 mt-0.5" />
                  <div className="flex-1">
                    <h3 className="text-sm font-semibold text-red-800">Error</h3>
                    <p className="text-sm text-red-700 mt-1">{error}</p>
                  </div>
                </div>
              )}
            </div>

            {/* Results Section */}
            <div className="lg:col-span-1">
              {prediction ? (
                <div className="bg-white rounded-xl shadow-lg p-6 border border-gray-200">
                  <h2 className="text-xl font-bold text-gray-900 mb-4 flex items-center space-x-2">
                    <BarChart3 className="w-6 h-6 text-purple-500" />
                    <span>Prediction Results</span>
                  </h2>

                  <div className={`p-6 rounded-lg mb-4 ${
                    prediction.prediction === 'benign' 
                      ? 'bg-green-50 border-2 border-green-200' 
                      : 'bg-red-50 border-2 border-red-200'
                  }`}>
                    <div className="flex items-center justify-center space-x-3 mb-2">
                      {prediction.prediction === 'benign' ? (
                        <CheckCircle className="w-8 h-8 text-green-600" />
                      ) : (
                        <AlertCircle className="w-8 h-8 text-red-600" />
                      )}
                      <h3 className={`text-2xl font-bold ${
                        prediction.prediction === 'benign' ? 'text-green-800' : 'text-red-800'
                      }`}>
                        {prediction.prediction.toUpperCase()}
                      </h3>
                    </div>
                    <p className="text-center text-sm text-gray-600">
                      Confidence: {prediction.confidence}%
                    </p>
                  </div>

                  <div className="space-y-3">
                    <div>
                      <div className="flex justify-between text-sm mb-1">
                        <span className="text-gray-600">Benign Probability</span>
                        <span className="font-semibold text-green-600">
                          {prediction.probabilities.benign}%
                        </span>
                      </div>
                      <div className="w-full bg-gray-200 rounded-full h-2">
                        <div
                          className="bg-green-500 h-2 rounded-full transition-all"
                          style={{ width: `${prediction.probabilities.benign}%` }}
                        ></div>
                      </div>
                    </div>

                    <div>
                      <div className="flex justify-between text-sm mb-1">
                        <span className="text-gray-600">Malignant Probability</span>
                        <span className="font-semibold text-red-600">
                          {prediction.probabilities.malignant}%
                        </span>
                      </div>
                      <div className="w-full bg-gray-200 rounded-full h-2">
                        <div
                          className="bg-red-500 h-2 rounded-full transition-all"
                          style={{ width: `${prediction.probabilities.malignant}%` }}
                        ></div>
                      </div>
                    </div>
                  </div>

                  <div className="mt-6 p-4 bg-blue-50 rounded-lg border border-blue-200">
                    <p className="text-xs text-blue-800">
                      <strong>Note:</strong> This prediction is for research purposes only. 
                      Always consult healthcare professionals for medical decisions.
                    </p>
                  </div>
                </div>
              ) : (
                <div className="bg-white rounded-xl shadow-lg p-6 border border-gray-200 flex items-center justify-center h-full min-h-[300px]">
                  <div className="text-center text-gray-400">
                    <TrendingUp className="w-16 h-16 mx-auto mb-4 opacity-50" />
                    <p className="text-lg font-medium">No Results Yet</p>
                    <p className="text-sm mt-2">Enter patient data and click "Analyze & Predict"</p>
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        {activeTab === 'info' && modelInfo && (
          <div className="bg-white rounded-xl shadow-lg p-8 border border-gray-200">
            <h2 className="text-2xl font-bold text-gray-900 mb-6 flex items-center space-x-2">
              <FileText className="w-7 h-7 text-purple-500" />
              <span>Model Information</span>
            </h2>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              <div className="space-y-4">
                <div className="p-4 bg-gradient-to-br from-blue-50 to-purple-50 rounded-lg border border-blue-200">
                  <h3 className="text-sm font-semibold text-gray-600 mb-2">Model Name</h3>
                  <p className="text-lg font-bold text-gray-900">{modelInfo.model_name}</p>
                </div>

                <div className="p-4 bg-gradient-to-br from-green-50 to-teal-50 rounded-lg border border-green-200">
                  <h3 className="text-sm font-semibold text-gray-600 mb-2">Framework</h3>
                  <p className="text-lg font-bold text-gray-900">{modelInfo.framework}</p>
                </div>

                <div className="p-4 bg-gradient-to-br from-orange-50 to-red-50 rounded-lg border border-orange-200">
                  <h3 className="text-sm font-semibold text-gray-600 mb-2">Model Type</h3>
                  <p className="text-lg font-bold text-gray-900">{modelInfo.model_type}</p>
                </div>
              </div>

              <div className="space-y-4">
                <div className="p-4 bg-gradient-to-br from-purple-50 to-pink-50 rounded-lg border border-purple-200">
                  <h3 className="text-sm font-semibold text-gray-600 mb-2">Input Features</h3>
                  <p className="text-lg font-bold text-gray-900">{modelInfo.n_features} features</p>
                </div>

                <div className="p-4 bg-gradient-to-br from-yellow-50 to-orange-50 rounded-lg border border-yellow-200">
                  <h3 className="text-sm font-semibold text-gray-600 mb-2">Parameters</h3>
                  <p className="text-lg font-bold text-gray-900">{modelInfo.n_parameters.toLocaleString()}</p>
                </div>

                <div className="p-4 bg-gradient-to-br from-teal-50 to-cyan-50 rounded-lg border border-teal-200">
                  <h3 className="text-sm font-semibold text-gray-600 mb-2">Target Classes</h3>
                  <p className="text-lg font-bold text-gray-900">
                    {modelInfo.target_names.join(' / ')}
                  </p>
                </div>
              </div>
            </div>
          </div>
        )}

        {activeTab === 'about' && (
          <div className="bg-white rounded-xl shadow-lg p-8 border border-gray-200">
            <h2 className="text-2xl font-bold text-gray-900 mb-6">About This System</h2>
            
            <div className="space-y-6 text-gray-700">
              <div>
                <h3 className="text-lg font-semibold text-gray-900 mb-2">Overview</h3>
                <p>
                  This AI-powered system uses deep learning to assist in the early detection of breast cancer. 
                  It analyzes 30 numerical features computed from digitized images of fine needle aspirate (FNA) 
                  of breast masses to predict whether a tumor is benign or malignant.
                </p>
              </div>

              <div>
                <h3 className="text-lg font-semibold text-gray-900 mb-2">Key Features</h3>
                <ul className="list-disc list-inside space-y-1">
                  <li>High accuracy prediction (96%+)</li>
                  <li>Real-time analysis with confidence scores</li>
                  <li>Based on validated medical dataset</li>
                  <li>User-friendly interface for healthcare professionals</li>
                </ul>
              </div>

              <div>
                <h3 className="text-lg font-semibold text-gray-900 mb-2">Dataset</h3>
                <p>
                  The model is trained on the Breast Cancer Wisconsin (Diagnostic) Dataset from the 
                  UCI Machine Learning Repository, containing 569 samples with 30 features each.
                </p>
              </div>

              <div className="p-4 bg-yellow-50 border-l-4 border-yellow-400">
                <h3 className="text-lg font-semibold text-yellow-900 mb-2">⚠️ Important Disclaimer</h3>
                <p className="text-yellow-800">
                  This system is designed for research and educational purposes only. It is NOT intended 
                  for clinical diagnosis or medical decision-making. Always consult qualified healthcare 
                  professionals for proper medical evaluation and treatment.
                </p>
              </div>
            </div>
          </div>
        )}
      </main>

      {/* Footer */}
      <footer className="bg-white border-t border-gray-200 mt-12">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
          <p className="text-center text-sm text-gray-500">
            © 2025 Breast Cancer Detection System. For research and educational purposes only.
          </p>
        </div>
      </footer>
    </div>
  );
}

export default App;
// import React, { useState, useEffect } from 'react';
// import { Activity, Upload, AlertCircle, CheckCircle, TrendingUp, Brain, FileText, BarChart3 } from 'lucide-react';

// const API_URL = 'http://localhost:5000/api';

// function App() {
//   const [activeTab, setActiveTab] = useState('predict');
//   const [features, setFeatures] = useState(Array(30).fill(''));
//   const [prediction, setPrediction] = useState(null);
//   const [loading, setLoading] = useState(false);
//   const [error, setError] = useState(null);
//   const [modelInfo, setModelInfo] = useState(null);
//   const [featureNames, setFeatureNames] = useState([]);

//   useEffect(() => {
//     fetchModelInfo();
//     fetchFeatureNames();
//   }, []);

//   const fetchModelInfo = async () => {
//     try {
//       const response = await fetch(`${API_URL}/model-info`);
//       const data = await response.json();
//       setModelInfo(data);
//     } catch (err) {
//       console.error('Failed to fetch model info:', err);
//     }
//   };

//   const fetchFeatureNames = async () => {
//     try {
//       const response = await fetch(`${API_URL}/features`);
//       const data = await response.json();
//       setFeatureNames(data.feature_names || []);
//     } catch (err) {
//       console.error('Failed to fetch feature names:', err);
//     }
//   };

//   const loadSampleData = async (type) => {
//     try {
//       const response = await fetch(`${API_URL}/sample-data`);
//       const data = await response.json();
//       const sampleFeatures = type === 'benign' 
//         ? data.benign_sample.features 
//         : data.malignant_sample.features;
//       setFeatures(sampleFeatures.map(String));
//       setError(null);
//     } catch (err) {
//       setError('Failed to load sample data');
//     }
//   };

//   const handleFeatureChange = (index, value) => {
//     const newFeatures = [...features];
//     newFeatures[index] = value;
//     setFeatures(newFeatures);
//   };

//   const handlePredict = async () => {
//     setLoading(true);
//     setError(null);
//     setPrediction(null);

//     try {
//       const featureValues = features.map(f => parseFloat(f));
      
//       if (featureValues.some(isNaN)) {
//         throw new Error('All features must be valid numbers');
//       }

//       const response = await fetch(`${API_URL}/predict`, {
//         method: 'POST',
//         headers: {
//           'Content-Type': 'application/json',
//         },
//         body: JSON.stringify({ features: featureValues }),
//       });

//       const data = await response.json();

//       if (data.status === 'error') {
//         throw new Error(data.error);
//       }

//       setPrediction(data.data);
//     } catch (err) {
//       setError(err.message);
//     } finally {
//       setLoading(false);
//     }
//   };

//   const clearForm = () => {
//     setFeatures(Array(30).fill(''));
//     setPrediction(null);
//     setError(null);
//   };

//   return (
//     <div className="min-h-screen bg-gradient-to-br from-blue-50 via-white to-purple-50">
//       {/* Header */}
//       <header className="bg-white shadow-sm border-b border-gray-200">
//         <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-4">
//           <div className="flex items-center justify-between">
//             <div className="flex items-center space-x-3">
//               <div className="bg-gradient-to-br from-blue-500 to-purple-600 p-2 rounded-lg">
//                 <Activity className="w-8 h-8 text-white" />
//               </div>
//               <div>
//                 <h1 className="text-2xl font-bold text-gray-900">
//                   Breast Cancer Detection
//                 </h1>
//                 <p className="text-sm text-gray-500">AI-Powered Early Detection System</p>
//               </div>
//             </div>
//             <div className="flex items-center space-x-2 bg-green-50 px-4 py-2 rounded-lg border border-green-200">
//               <div className="w-2 h-2 bg-green-500 rounded-full animate-pulse"></div>
//               <span className="text-sm font-medium text-green-700">System Online</span>
//             </div>
//           </div>
//         </div>
//       </header>

//       {/* Navigation Tabs */}
//       <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 mt-6">
//         <div className="flex space-x-1 bg-white p-1 rounded-lg shadow-sm border border-gray-200">
//           {[
//             { id: 'predict', icon: Brain, label: 'Predict' },
//             { id: 'info', icon: FileText, label: 'Model Info' },
//             { id: 'about', icon: AlertCircle, label: 'About' }
//           ].map(tab => (
//             <button
//               key={tab.id}
//               onClick={() => setActiveTab(tab.id)}
//               className={`flex-1 flex items-center justify-center space-x-2 px-4 py-3 rounded-md transition-all ${
//                 activeTab === tab.id
//                   ? 'bg-gradient-to-r from-blue-500 to-purple-600 text-white shadow-md'
//                   : 'text-gray-600 hover:bg-gray-50'
//               }`}
//             >
//               <tab.icon className="w-5 h-5" />
//               <span className="font-medium">{tab.label}</span>
//             </button>
//           ))}
//         </div>
//       </div>

//       {/* Main Content */}
//       <main className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-8">
//         {activeTab === 'predict' && (
//           <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
//             {/* Input Section */}
//             <div className="lg:col-span-2 bg-white rounded-xl shadow-lg p-6 border border-gray-200">
//               <div className="flex items-center justify-between mb-6">
//                 <h2 className="text-xl font-bold text-gray-900 flex items-center space-x-2">
//                   <Upload className="w-6 h-6 text-blue-500" />
//                   <span>Patient Data Input</span>
//                 </h2>
//                 <div className="flex space-x-2">
//                   <button
//                     onClick={() => loadSampleData('benign')}
//                     className="px-3 py-1 text-sm bg-green-100 text-green-700 rounded-md hover:bg-green-200 transition-colors"
//                   >
//                     Load Benign Sample
//                   </button>
//                   <button
//                     onClick={() => loadSampleData('malignant')}
//                     className="px-3 py-1 text-sm bg-red-100 text-red-700 rounded-md hover:bg-red-200 transition-colors"
//                   >
//                     Load Malignant Sample
//                   </button>
//                   <button
//                     onClick={clearForm}
//                     className="px-3 py-1 text-sm bg-gray-100 text-gray-700 rounded-md hover:bg-gray-200 transition-colors"
//                   >
//                     Clear
//                   </button>
//                 </div>
//               </div>

//               <div className="grid grid-cols-2 md:grid-cols-3 gap-4 max-h-96 overflow-y-auto pr-2">
//                 {features.map((feature, index) => (
//                   <div key={index} className="space-y-1">
//                     <label className="text-xs font-medium text-gray-600 truncate block">
//                       {featureNames[index] || `Feature ${index + 1}`}
//                     </label>
//                     <input
//                       type="number"
//                       step="any"
//                       value={feature}
//                       onChange={(e) => handleFeatureChange(index, e.target.value)}
//                       className="w-full px-3 py-2 border border-gray-300 rounded-md focus:ring-2 focus:ring-blue-500 focus:border-transparent text-sm"
//                       placeholder="0.00"
//                     />
//                   </div>
//                 ))}
//               </div>

//               <button
//                 onClick={handlePredict}
//                 disabled={loading}
//                 className="mt-6 w-full bg-gradient-to-r from-blue-500 to-purple-600 text-white py-3 px-6 rounded-lg font-semibold hover:from-blue-600 hover:to-purple-700 transition-all shadow-md hover:shadow-lg disabled:opacity-50 disabled:cursor-not-allowed flex items-center justify-center space-x-2"
//               >
//                 {loading ? (
//                   <>
//                     <div className="w-5 h-5 border-2 border-white border-t-transparent rounded-full animate-spin"></div>
//                     <span>Analyzing...</span>
//                   </>
//                 ) : (
//                   <>
//                     <Brain className="w-5 h-5" />
//                     <span>Analyze & Predict</span>
//                   </>
//                 )}
//               </button>

//               {error && (
//                 <div className="mt-4 p-4 bg-red-50 border border-red-200 rounded-lg flex items-start space-x-3">
//                   <AlertCircle className="w-5 h-5 text-red-500 flex-shrink-0 mt-0.5" />
//                   <div className="flex-1">
//                     <h3 className="text-sm font-semibold text-red-800">Error</h3>
//                     <p className="text-sm text-red-700 mt-1">{error}</p>
//                   </div>
//                 </div>
//               )}
//             </div>

//             {/* Results Section */}
//             <div className="lg:col-span-1">
//               {prediction ? (
//                 <div className="bg-white rounded-xl shadow-lg p-6 border border-gray-200">
//                   <h2 className="text-xl font-bold text-gray-900 mb-4 flex items-center space-x-2">
//                     <BarChart3 className="w-6 h-6 text-purple-500" />
//                     <span>Prediction Results</span>
//                   </h2>

//                   <div className={`p-6 rounded-lg mb-4 ${
//                     prediction.prediction === 'benign' 
//                       ? 'bg-green-50 border-2 border-green-200' 
//                       : 'bg-red-50 border-2 border-red-200'
//                   }`}>
//                     <div className="flex items-center justify-center space-x-3 mb-2">
//                       {prediction.prediction === 'benign' ? (
//                         <CheckCircle className="w-8 h-8 text-green-600" />
//                       ) : (
//                         <AlertCircle className="w-8 h-8 text-red-600" />
//                       )}
//                       <h3 className={`text-2xl font-bold ${
//                         prediction.prediction === 'benign' ? 'text-green-800' : 'text-red-800'
//                       }`}>
//                         {prediction.prediction.toUpperCase()}
//                       </h3>
//                     </div>
//                     <p className="text-center text-sm text-gray-600">
//                       Confidence: {prediction.confidence}%
//                     </p>
//                   </div>

//                   <div className="space-y-3">
//                     <div>
//                       <div className="flex justify-between text-sm mb-1">
//                         <span className="text-gray-600">Benign Probability</span>
//                         <span className="font-semibold text-green-600">
//                           {prediction.probabilities.benign}%
//                         </span>
//                       </div>
//                       <div className="w-full bg-gray-200 rounded-full h-2">
//                         <div
//                           className="bg-green-500 h-2 rounded-full transition-all"
//                           style={{ width: `${prediction.probabilities.benign}%` }}
//                         ></div>
//                       </div>
//                     </div>

//                     <div>
//                       <div className="flex justify-between text-sm mb-1">
//                         <span className="text-gray-600">Malignant Probability</span>
//                         <span className="font-semibold text-red-600">
//                           {prediction.probabilities.malignant}%
//                         </span>
//                       </div>
//                       <div className="w-full bg-gray-200 rounded-full h-2">
//                         <div
//                           className="bg-red-500 h-2 rounded-full transition-all"
//                           style={{ width: `${prediction.probabilities.malignant}%` }}
//                         ></div>
//                       </div>
//                     </div>
//                   </div>

//                   <div className="mt-6 p-4 bg-blue-50 rounded-lg border border-blue-200">
//                     <p className="text-xs text-blue-800">
//                       <strong>Note:</strong> This prediction is for research purposes only. 
//                       Always consult healthcare professionals for medical decisions.
//                     </p>
//                   </div>
//                 </div>
//               ) : (
//                 <div className="bg-white rounded-xl shadow-lg p-6 border border-gray-200 flex items-center justify-center h-full min-h-[300px]">
//                   <div className="text-center text-gray-400">
//                     <TrendingUp className="w-16 h-16 mx-auto mb-4 opacity-50" />
//                     <p className="text-lg font-medium">No Results Yet</p>
//                     <p className="text-sm mt-2">Enter patient data and click "Analyze & Predict"</p>
//                   </div>
//                 </div>
//               )}
//             </div>
//           </div>
//         )}

//         {activeTab === 'info' && modelInfo && (
//           <div className="bg-white rounded-xl shadow-lg p-8 border border-gray-200">
//             <h2 className="text-2xl font-bold text-gray-900 mb-6 flex items-center space-x-2">
//               <FileText className="w-7 h-7 text-purple-500" />
//               <span>Model Information</span>
//             </h2>

//             <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
//               <div className="space-y-4">
//                 <div className="p-4 bg-gradient-to-br from-blue-50 to-purple-50 rounded-lg border border-blue-200">
//                   <h3 className="text-sm font-semibold text-gray-600 mb-2">Model Name</h3>
//                   <p className="text-lg font-bold text-gray-900">{modelInfo.model_name}</p>
//                 </div>

//                 <div className="p-4 bg-gradient-to-br from-green-50 to-teal-50 rounded-lg border border-green-200">
//                   <h3 className="text-sm font-semibold text-gray-600 mb-2">Framework</h3>
//                   <p className="text-lg font-bold text-gray-900">{modelInfo.framework}</p>
//                 </div>

//                 <div className="p-4 bg-gradient-to-br from-orange-50 to-red-50 rounded-lg border border-orange-200">
//                   <h3 className="text-sm font-semibold text-gray-600 mb-2">Model Type</h3>
//                   <p className="text-lg font-bold text-gray-900">{modelInfo.model_type}</p>
//                 </div>
//               </div>

//               <div className="space-y-4">
//                 <div className="p-4 bg-gradient-to-br from-purple-50 to-pink-50 rounded-lg border border-purple-200">
//                   <h3 className="text-sm font-semibold text-gray-600 mb-2">Input Features</h3>
//                   <p className="text-lg font-bold text-gray-900">{modelInfo.n_features} features</p>
//                 </div>

//                 <div className="p-4 bg-gradient-to-br from-yellow-50 to-orange-50 rounded-lg border border-yellow-200">
//                   <h3 className="text-sm font-semibold text-gray-600 mb-2">Parameters</h3>
//                   <p className="text-lg font-bold text-gray-900">{modelInfo.n_parameters.toLocaleString()}</p>
//                 </div>

//                 <div className="p-4 bg-gradient-to-br from-teal-50 to-cyan-50 rounded-lg border border-teal-200">
//                   <h3 className="text-sm font-semibold text-gray-600 mb-2">Target Classes</h3>
//                   <p className="text-lg font-bold text-gray-900">
//                     {modelInfo.target_names.join(' / ')}
//                   </p>
//                 </div>
//               </div>
//             </div>
//           </div>
//         )}

//         {activeTab === 'about' && (
//           <div className="bg-white rounded-xl shadow-lg p-8 border border-gray-200">
//             <h2 className="text-2xl font-bold text-gray-900 mb-6">About This System</h2>
            
//             <div className="space-y-6 text-gray-700">
//               <div>
//                 <h3 className="text-lg font-semibold text-gray-900 mb-2">Overview</h3>
//                 <p>
//                   This AI-powered system uses deep learning to assist in the early detection of breast cancer. 
//                   It analyzes 30 numerical features computed from digitized images of fine needle aspirate (FNA) 
//                   of breast masses to predict whether a tumor is benign or malignant.
//                 </p>
//               </div>

//               <div>
//                 <h3 className="text-lg font-semibold text-gray-900 mb-2">Key Features</h3>
//                 <ul className="list-disc list-inside space-y-1">
//                   <li>High accuracy prediction (96%+)</li>
//                   <li>Real-time analysis with confidence scores</li>
//                   <li>Based on validated medical dataset</li>
//                   <li>User-friendly interface for healthcare professionals</li>
//                 </ul>
//               </div>

//               <div>
//                 <h3 className="text-lg font-semibold text-gray-900 mb-2">Dataset</h3>
//                 <p>
//                   The model is trained on the Breast Cancer Wisconsin (Diagnostic) Dataset from the 
//                   UCI Machine Learning Repository, containing 569 samples with 30 features each.
//                 </p>
//               </div>

//               <div className="p-4 bg-yellow-50 border-l-4 border-yellow-400">
//                 <h3 className="text-lg font-semibold text-yellow-900 mb-2">⚠️ Important Disclaimer</h3>
//                 <p className="text-yellow-800">
//                   This system is designed for research and educational purposes only. It is NOT intended 
//                   for clinical diagnosis or medical decision-making. Always consult qualified healthcare 
//                   professionals for proper medical evaluation and treatment.
//                 </p>
//               </div>
//             </div>
//           </div>
//         )}
//       </main>

//       {/* Footer */}
//       <footer className="bg-white border-t border-gray-200 mt-12">
//         <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 py-6">
//           <p className="text-center text-sm text-gray-500">
//             © 2025 Breast Cancer Detection System. For research and educational purposes only.
//           </p>
//         </div>
//       </footer>
//     </div>
//   );
// }

// export default App;