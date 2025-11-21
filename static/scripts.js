// Global state
const state = {
    csvFile: null,
    columns: [],
    selectedInputFeatures: [],
    selectedTarget: null,
    mainOperation: null,
    secondaryOperation: null,
    logs: [],
    modelTrained: false,
    trainingInProgress: false
};

// Secondary operation options
const secondaryOperations = {
    prediction: [
        { value: 'linear_regression', text: 'Linear Regression' },
        { value: 'logistic_regression', text: 'Logistic Regression' },
        { value: 'decision_tree', text: 'Decision Tree' },
        { value: 'random_forest', text: 'Random Forest' },
        { value: 'svm', text: 'Support Vector Machine' }
    ],
    clustering: [
        { value: 'kmeans', text: 'K-Means' },
        { value: 'dbscan', text: 'DBSCAN' },
        { value: 'hierarchical', text: 'Hierarchical Clustering' },
        { value: 'gaussian_mixture', text: 'Gaussian Mixture' }
    ],
    fptree: [
        { value: 'frequent_itemsets', text: 'Frequent Itemsets' },
        { value: 'association_rules', text: 'Association Rules' },
        { value: 'apriori', text: 'Apriori Algorithm' }
    ]
};

// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const csvFileInput = document.getElementById('csv_file');
const uploadText = document.getElementById('uploadText');
const fileName = document.getElementById('fileName');
const mainOperationSelect = document.getElementById('mainOperation');
const secondaryOperationSelect = document.getElementById('secondaryOperation');
const inputFeaturesDiv = document.getElementById('inputFeatures');
const targetVariableDiv = document.getElementById('targetVariable');
const logPanel = document.getElementById('logPanel');
const selectAllBtn = document.getElementById('selectAll');
const deselectAllBtn = document.getElementById('deselectAll');
const clearLogsBtn = document.getElementById('clearLogs');
const visualizeBtn = document.getElementById('visualizeBtn');
const visualizationArea = document.getElementById('visualizationArea');
const visualizationContent = document.getElementById('visualizationContent');
const closeVizBtn = document.getElementById('closeViz');
const analysisBtn = document.getElementById('analysisBtn');
const analysisContent = document.getElementById('analysisContent');
const clusteringAnalysisPanel = document.getElementById('clusteringAnalysisPanel');
const predictionInputPanel = document.getElementById('predictionInputPanel');
const analysisButtonContainer = document.getElementById('analysisButtonContainer');
const inputParametersContent = document.getElementById('inputParametersContent');

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
    addLog('Ready', 'System initialized. Upload a CSV to begin.', 'info');
});

function setupEventListeners() {
    // Upload area events
    uploadArea.addEventListener('click', () => csvFileInput.click());
    csvFileInput.addEventListener('change', handleFileSelect);
    
    // Drag and drop
    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });
    
    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });
    
    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0 && files[0].name.endsWith('.csv')) {
            csvFileInput.files = files;
            handleFileSelect();
        } else {
            addLog('Error', 'Please drop a valid CSV file', 'error');
        }
    });
    
    // Operation selectors
    mainOperationSelect.addEventListener('change', handleMainOperationChange);
    secondaryOperationSelect.addEventListener('change', handleSecondaryOperationChange);
    
    // Attribute selection buttons
    selectAllBtn.addEventListener('click', selectAllAttributes);
    deselectAllBtn.addEventListener('click', deselectAllAttributes);
    clearLogsBtn.addEventListener('click', clearLogs);
    
    // Bottom action buttons
    visualizeBtn.addEventListener('click', handleVisualize);
    
    // Analysis button (for clustering)
    analysisBtn.addEventListener('click', handleAnalysis);
    
    // Visualization close
    closeVizBtn.addEventListener('click', () => {
        visualizationArea.style.display = 'none';
        // Clear analysis when closing
        analysisContent.innerHTML = `
            <div class="analysis-placeholder">
                <p>Click "Analysis" button to generate AI-powered insights about your visualization.</p>
            </div>
        `;
        // Clear input parameters
        inputParametersContent.innerHTML = `
            <div class="input-params-placeholder">
                <p>Select features and visualize to see input controls</p>
            </div>
        `;
    });
}

function handleFileSelect() {
    const file = csvFileInput.files[0];
    if (file) {
        state.csvFile = file;
        fileName.textContent = file.name;
        fileName.classList.add('active');
        uploadText.style.display = 'none';
        
        addLog('Success', `File "${file.name}" uploaded successfully`, 'success');
        
        // Parse CSV to get columns (client-side preview)
        parseCSVPreview(file);
    }
}

function parseCSVPreview(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        const text = e.target.result;
        const lines = text.split('\n');
        if (lines.length > 0) {
            const headers = lines[0].split(',').map(h => h.trim());
            state.columns = headers;
            
            addLog('Info', `Detected ${headers.length} columns: ${headers.join(', ')}`, 'info');
            renderAttributes();
            updateVisualizeButton();
        }
    };
    reader.readAsText(file);
}

function renderAttributes() {
    // Render input features
    inputFeaturesDiv.innerHTML = '';
    state.columns.forEach((col, index) => {
        const item = createAttributeItem(col, index, 'input');
        inputFeaturesDiv.appendChild(item);
    });
    
    // Render target variables
    targetVariableDiv.innerHTML = '';
    state.columns.forEach((col, index) => {
        const item = createAttributeItem(col, index, 'target');
        targetVariableDiv.appendChild(item);
    });
}

function createAttributeItem(colName, index, type) {
    const div = document.createElement('div');
    div.className = 'attribute-item';
    
    const checkbox = document.createElement('input');
    checkbox.type = type === 'target' ? 'radio' : 'checkbox';
    checkbox.name = type === 'target' ? 'target' : `input_${index}`;
    checkbox.className = 'attribute-checkbox';
    checkbox.id = `${type}_${index}`;
    checkbox.dataset.colName = colName;
    
    checkbox.addEventListener('change', () => {
        if (type === 'input') {
            // For Clustering: enforce 2-attribute limit
            if (state.mainOperation === 'clustering') {
                if (checkbox.checked) {
                    if (state.selectedInputFeatures.length >= 2) {
                        // Prevent selection of more than 2
                        checkbox.checked = false;
                        showToast('⚠️ Clustering requires exactly 2 attributes', 'warning');
                        addLog('Warning', 'Clustering limited to 2 attributes only', 'warning');
                        return;
                    }
                    state.selectedInputFeatures.push(colName);
                    div.classList.add('selected');
                    
                    // If now 2 selected, disable all others
                    if (state.selectedInputFeatures.length === 2) {
                        disableUnselectedAttributes();
                        addLog('Info', 'Exactly 2 attributes selected for clustering', 'success');
                    }
                } else {
                    state.selectedInputFeatures = state.selectedInputFeatures.filter(c => c !== colName);
                    div.classList.remove('selected');
                    
                    // Re-enable all checkboxes when going below 2
                    enableAllAttributes();
                }
            } else if (state.mainOperation === 'prediction') {
                // For Prediction: max 3 attributes
                if (checkbox.checked) {
                    if (state.selectedInputFeatures.length >= 3) {
                        // Prevent selection of more than 3
                        checkbox.checked = false;
                        showToast('⚠️ Prediction allows maximum 3 input attributes', 'warning');
                        addLog('Warning', 'Prediction limited to 3 input attributes', 'warning');
                        return;
                    }
                    state.selectedInputFeatures.push(colName);
                    div.classList.add('selected');
                    
                    // If now 3 selected, disable all others
                    if (state.selectedInputFeatures.length === 3) {
                        disableUnselectedAttributes();
                        addLog('Info', 'Maximum 3 attributes selected for prediction', 'success');
                    }
                } else {
                    state.selectedInputFeatures = state.selectedInputFeatures.filter(c => c !== colName);
                    div.classList.remove('selected');
                    
                    // Re-enable all checkboxes when going below 3
                    enableAllAttributes();
                }
            } else {
                // For FP-Tree: no limit
            if (checkbox.checked) {
                state.selectedInputFeatures.push(colName);
                div.classList.add('selected');
            } else {
                state.selectedInputFeatures = state.selectedInputFeatures.filter(c => c !== colName);
                div.classList.remove('selected');
                }
            }
            addLog('Info', `${checkbox.checked ? 'Selected' : 'Deselected'} input feature: ${colName}`, 'info');
        } else {
            state.selectedTarget = colName;
            div.classList.add('selected');
            addLog('Info', `Selected target variable: ${colName}`, 'info');
        }
        updateVisualizeButton();
    });
    
    const label = document.createElement('label');
    label.className = 'attribute-name';
    label.htmlFor = checkbox.id;
    label.textContent = colName;
    label.style.cursor = 'pointer';
    
    const typeSpan = document.createElement('span');
    typeSpan.className = 'attribute-type';
    typeSpan.textContent = 'auto';
    
    div.appendChild(checkbox);
    div.appendChild(label);
    div.appendChild(typeSpan);
    
    return div;
}

function selectAllAttributes() {
    const checkboxes = inputFeaturesDiv.querySelectorAll('.attribute-checkbox');
    checkboxes.forEach(cb => {
        cb.checked = true;
        cb.dispatchEvent(new Event('change'));
    });
}

function deselectAllAttributes() {
    const checkboxes = inputFeaturesDiv.querySelectorAll('.attribute-checkbox');
    checkboxes.forEach(cb => {
        cb.checked = false;
        const parent = cb.closest('.attribute-item');
        if (parent) parent.classList.remove('selected');
    });
    
    // Also clear target variable
    const targetCheckboxes = targetVariableDiv.querySelectorAll('.attribute-checkbox');
    targetCheckboxes.forEach(cb => {
        cb.checked = false;
        const parent = cb.closest('.attribute-item');
        if (parent) parent.classList.remove('selected');
    });
    
    state.selectedInputFeatures = [];
    state.selectedTarget = null;
    enableAllAttributes();
    updateVisualizeButton();
}

function disableUnselectedAttributes() {
    const checkboxes = inputFeaturesDiv.querySelectorAll('.attribute-checkbox');
    checkboxes.forEach(cb => {
        if (!cb.checked) {
            cb.disabled = true;
            const parent = cb.closest('.attribute-item');
            if (parent) {
                parent.style.opacity = '0.5';
                parent.style.cursor = 'not-allowed';
            }
        }
    });
}

function enableAllAttributes() {
    const checkboxes = inputFeaturesDiv.querySelectorAll('.attribute-checkbox');
    checkboxes.forEach(cb => {
        cb.disabled = false;
        const parent = cb.closest('.attribute-item');
        if (parent) {
            parent.style.opacity = '1';
            parent.style.cursor = 'pointer';
        }
    });
}

function showToast(message, type = 'info') {
    // Remove existing toasts
    const existingToast = document.querySelector('.toast-notification');
    if (existingToast) {
        existingToast.remove();
    }
    
    // Create toast element
    const toast = document.createElement('div');
    toast.className = `toast-notification toast-${type}`;
    toast.textContent = message;
    
    document.body.appendChild(toast);
    
    // Trigger animation
    setTimeout(() => toast.classList.add('show'), 10);
    
    // Remove after 3 seconds
    setTimeout(() => {
        toast.classList.remove('show');
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

function handleMainOperationChange(e) {
    const value = e.target.value;
    const previousOperation = state.mainOperation;
    state.mainOperation = value;
    
    // Reset to original state when operation changes
    if (value) {
        // Close visualization area if open
        visualizationArea.style.display = 'none';
        
        // Clear visualization content
        visualizationContent.innerHTML = '';
        
        // Reset analysis panel
        analysisContent.innerHTML = `
            <div class="analysis-placeholder">
                <p>Click "Analysis" button to generate AI-powered insights about your visualization.</p>
            </div>
        `;
        
        // Reset input parameters panel
        inputParametersContent.innerHTML = `
            <div class="input-params-placeholder">
                <p>Select features and visualize to see input controls</p>
            </div>
        `;
        
        // Reset training state
        state.modelTrained = false;
        state.trainingInProgress = false;
        
        // Reset panel visibility
        setupClusteringAnalysisPanel();
        
        // Clear all selections
        deselectAllAttributes();
        
        // Reset secondary operation
        state.secondaryOperation = null;
        
        addLog('Info', `Selected operation: ${value.toUpperCase()}`, 'info');
        
        // Show/Hide Target Variable section based on operation
        const targetSection = document.querySelector('.attribute-section:last-child');
        if (value === 'clustering' || value === 'fptree') {
            // Hide target variable for unsupervised methods
            targetSection.style.display = 'none';
            state.selectedTarget = null;
            if (value === 'clustering') {
                addLog('Info', '📌 Clustering Rule: Select exactly 2 attributes for 2D visualization', 'warning');
                addLog('Info', 'Clustering is unsupervised - no target variable needed', 'info');
                showToast('📌 Clustering: Select exactly 2 attributes', 'info');
            }
        } else {
            // Show target variable for supervised methods (prediction)
            targetSection.style.display = 'block';
            addLog('Info', 'Select up to 3 input features and 1 target variable for prediction', 'info');
            showToast('📌 Prediction: Select up to 3 input attributes + 1 target', 'info');
        }
        
        // Populate secondary operations
        secondaryOperationSelect.disabled = false;
        secondaryOperationSelect.innerHTML = '<option value="">Select method</option>';
        
        if (secondaryOperations[value]) {
            secondaryOperations[value].forEach(op => {
                const option = document.createElement('option');
                option.value = op.value;
                option.textContent = op.text;
                secondaryOperationSelect.appendChild(option);
            });
        }
    } else {
        secondaryOperationSelect.disabled = true;
        secondaryOperationSelect.innerHTML = '<option value="">Select main operation first</option>';
        enableAllAttributes();
        // Show target section by default
        const targetSection = document.querySelector('.attribute-section:last-child');
        targetSection.style.display = 'block';
    }
    
    updateVisualizeButton();
}

function handleSecondaryOperationChange(e) {
    const value = e.target.value;
    state.secondaryOperation = value;
    
    if (value) {
        const selectedText = e.target.options[e.target.selectedIndex].text;
        addLog('Info', `Selected method: ${selectedText}`, 'info');
    }
    
    updateVisualizeButton();
}

function updateVisualizeButton() {
    const hasFile = state.csvFile !== null;
    const hasOperation = state.mainOperation !== null && state.secondaryOperation !== null;
    
    let hasValidFeatures = false;
    
    if (state.mainOperation === 'clustering') {
        // Clustering: exactly 2 attributes, no target needed (unsupervised)
        hasValidFeatures = state.selectedInputFeatures.length === 2;
    } else if (state.mainOperation === 'prediction') {
        // Prediction: 1-3 input features + target variable (supervised)
        hasValidFeatures = state.selectedInputFeatures.length >= 1 && 
                          state.selectedInputFeatures.length <= 3 && 
                          state.selectedTarget !== null;
    } else if (state.mainOperation === 'fptree') {
        // FP-Tree: at least 1 attribute, no target needed
        hasValidFeatures = state.selectedInputFeatures.length > 0;
    } else {
        hasValidFeatures = state.selectedInputFeatures.length > 0;
    }
    
    visualizeBtn.disabled = !(hasFile && hasOperation && hasValidFeatures);
    
    // Update button appearance based on state
    if (!visualizeBtn.disabled) {
        visualizeBtn.style.opacity = '1';
    } else {
        visualizeBtn.style.opacity = '0.5';
    }
}

function addLog(time, message, type = 'info') {
    const entry = document.createElement('div');
    entry.className = `log-entry ${type}`;
    
    const timeSpan = document.createElement('span');
    timeSpan.className = 'log-time';
    timeSpan.textContent = `[${time}]`;
    
    const messageSpan = document.createElement('span');
    messageSpan.className = 'log-message';
    messageSpan.textContent = message;
    
    entry.appendChild(timeSpan);
    entry.appendChild(messageSpan);
    
    logPanel.appendChild(entry);
    logPanel.scrollTop = logPanel.scrollHeight;
    
    state.logs.push({ time, message, type });
}

function clearLogs() {
    logPanel.innerHTML = '';
    state.logs = [];
    addLog('Ready', 'Logs cleared', 'info');
}

function handleAnalysis() {
    addLog('Info', 'Requesting AI analysis...', 'info');
    
    // Show loading state
    analysisContent.innerHTML = `
        <div class="analysis-loading">
            <p style="font-size: 16px; margin-bottom: 15px;">🤖 Generating AI Analysis</p>
            <p>Analyzing your ${state.mainOperation} results</p>
        </div>
    `;
    
    // Prepare analysis request data
    const analysisData = {
        operation: state.mainOperation,
        method: state.secondaryOperation,
        features: state.selectedInputFeatures,
        target: state.selectedTarget,
        dataInfo: {
            filename: state.csvFile ? state.csvFile.name : 'unknown',
            numRows: state.columns.length > 0 ? 'loaded' : 'unknown'
        }
    };
    
    // TODO: Replace with actual API call
    // For now, show placeholder analysis after 2 seconds
    setTimeout(() => {
        displayPlaceholderAnalysis();
        addLog('Success', 'AI analysis generated', 'success');
    }, 2000);
    
    // Future API call structure:
    /*
    fetch('/analyze', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(analysisData)
    })
    .then(res => res.json())
    .then(data => {
        displayAnalysis(data.analysis);
        addLog('Success', 'AI analysis generated', 'success');
    })
    .catch(err => {
        console.error(err);
        addLog('Error', 'Failed to generate analysis', 'error');
        analysisContent.innerHTML = `
            <div class="analysis-placeholder">
                <p style="color: #e74c3c;">❌ Failed to generate analysis. Please try again.</p>
            </div>
        `;
    });
    */
}

function displayPlaceholderAnalysis() {
    const operationName = state.mainOperation.charAt(0).toUpperCase() + state.mainOperation.slice(1);
    const methodName = state.secondaryOperation ? state.secondaryOperation.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase()) : 'Method';
    
    let analysisHTML = `
        <div class="analysis-result">
            <h4>📊 ${operationName} Analysis</h4>
            <p><strong>Method:</strong> ${methodName}</p>
            <p><strong>Features Used:</strong> ${state.selectedInputFeatures.join(', ')}</p>
    `;
    
    if (state.mainOperation === 'clustering') {
        analysisHTML += `
            <p style="margin-top: 15px;"><strong>Key Insights:</strong></p>
            <ul style="margin: 10px 0; padding-left: 25px;">
                <li>The visualization shows data points distributed across 2D space using ${state.selectedInputFeatures[0]} and ${state.selectedInputFeatures[1]}</li>
                <li>Clusters are identified based on similarity patterns in the selected features</li>
                <li>The ${methodName} algorithm groups similar data points together</li>
                <li>Consider examining cluster centroids and silhouette scores for quality assessment</li>
            </ul>
            <p style="margin-top: 15px;"><strong>Recommendations:</strong></p>
            <ul style="margin: 10px 0; padding-left: 25px;">
                <li>Try different feature combinations to discover alternative patterns</li>
                <li>Compare with other clustering methods (K-Means, DBSCAN, etc.)</li>
                <li>Scale features if they have different ranges</li>
            </ul>
        `;
    } else if (state.mainOperation === 'prediction') {
        const numFeatures = state.selectedInputFeatures.length;
        let vizDescription = '';
        if (numFeatures === 1) {
            vizDescription = '1D regression plot showing the relationship between the single feature and target variable (using actual CSV data)';
        } else if (numFeatures === 2) {
            vizDescription = '2D scatter plot with color-coded target values, showing how both features relate to the target (using actual CSV data)';
        } else if (numFeatures === 3) {
            vizDescription = '3D scatter plot visualizing the relationship between all three features and the target (using actual CSV data)';
        }
        
        analysisHTML += `
            ${state.selectedTarget ? `<p><strong>Target Variable:</strong> ${state.selectedTarget}</p>` : ''}
            <p><strong>Features Used:</strong> ${numFeatures} feature(s)</p>
            <p style="margin-top: 15px;"><strong>Visualization Strategy:</strong></p>
            <p style="color: #666; font-size: 13px; margin-left: 10px;">${vizDescription}</p>
            <p style="margin-top: 15px;"><strong>Key Insights:</strong></p>
            <ul style="margin: 10px 0; padding-left: 25px;">
                <li>The model uses ${numFeatures} feature(s) for prediction</li>
                <li>${methodName} is suitable for ${numFeatures > 1 ? 'multi-feature' : 'single-feature'} prediction tasks</li>
                <li>Model performance should be evaluated using appropriate metrics (R², MAE, MSE)</li>
                ${numFeatures > 1 ? '<li>Feature importance analysis helps identify which features contribute most</li>' : ''}
                <li>Consider feature engineering and model interpretability</li>
            </ul>
            <p style="margin-top: 15px;"><strong>Recommendations:</strong></p>
            <ul style="margin: 10px 0; padding-left: 25px;">
                <li>Check for overfitting using cross-validation</li>
                ${numFeatures > 3 ? '<li>For high-dimensional data, consider dimensionality reduction techniques</li>' : ''}
                <li>Try feature engineering to improve performance</li>
                <li>Compare with alternative algorithms</li>
            </ul>
        `;
    } else if (state.mainOperation === 'fptree') {
        analysisHTML += `
            <p style="margin-top: 15px;"><strong>Key Insights:</strong></p>
            <ul style="margin: 10px 0; padding-left: 25px;">
                <li>FP-Tree analysis reveals frequent patterns in the data</li>
                <li>Association rules show relationships between items</li>
                <li>${methodName} helps discover interesting patterns</li>
                <li>Consider adjusting minimum support and confidence thresholds</li>
            </ul>
            <p style="margin-top: 15px;"><strong>Recommendations:</strong></p>
            <ul style="margin: 10px 0; padding-left: 25px;">
                <li>Review top association rules for actionable insights</li>
                <li>Filter rules by lift to find meaningful associations</li>
                <li>Apply domain knowledge to interpret results</li>
            </ul>
        `;
    }
    
    analysisHTML += `
        </div>
        <div class="analysis-result" style="background: #fff9e6; border-color: #f39c12;">
            <h4 style="color: #f39c12;">💡 Note</h4>
            <p>This is a placeholder analysis. The actual AI-powered analysis will be implemented when the backend API is connected.</p>
        </div>
    `;
    
    analysisContent.innerHTML = analysisHTML;
}

function setupPredictionInputPanel() {
    // Show prediction input panel, hide clustering analysis
    clusteringAnalysisPanel.style.display = 'none';
    predictionInputPanel.style.display = 'block';
    analysisButtonContainer.style.display = 'none';
    
    // Reset training state
    state.modelTrained = false;
    state.trainingInProgress = false;
    
    // Show Train button inside the panel
    inputParametersContent.innerHTML = `
        <div class="prediction-workflow">
            <div class="workflow-message">
                <p style="font-size: 15px; color: #667eea; font-weight: 600; margin-bottom: 8px;">🎓 Step 1: Train Model</p>
                <p style="color: #666; font-size: 14px;">Train the model on your uploaded data to enable predictions.</p>
            </div>
            <button class="btn-train-inline" id="trainBtnInline">
                <span>🎓 Train Model</span>
            </button>
        </div>
    `;
    
    // Reattach event listener for the new train button
    const trainBtnInline = document.getElementById('trainBtnInline');
    if (trainBtnInline) {
        trainBtnInline.addEventListener('click', handleTrain);
    }
}

function showInputFieldsAfterTraining() {
    // Generate input fields based on number of features (only after training)
    const numFeatures = state.selectedInputFeatures.length;
    let inputHTML = `
        <div class="prediction-workflow">
            <div class="training-status" style="margin-bottom: 20px;">
                <p style="color: #22c55e; font-weight: 600; font-size: 14px;">✅ Model trained successfully!</p>
            </div>
            
            <div class="workflow-message" style="margin-bottom: 15px;">
                <p style="font-size: 15px; color: #667eea; font-weight: 600; margin-bottom: 8px;">🔮 Step 2: Make Prediction</p>
                <p style="color: #666; font-size: 14px;">Enter values for the input features below.</p>
            </div>
            
            <div class="input-param-group">
    `;
    
    state.selectedInputFeatures.forEach((feature, index) => {
        inputHTML += `
            <label class="input-param-label">${feature}</label>
            <input type="number" 
                   class="input-param-field" 
                   id="inputParam_${index}" 
                   placeholder="Enter value for ${feature}"
                   step="any">
        `;
    });
    
    inputHTML += `
            </div>
            
            <button class="btn-train-inline" id="predictBtnInline" style="margin-top: 15px;">
                <span>🔮 Predict</span>
            </button>
            
            <div class="prediction-result" id="predictionResult" style="display: none; margin-top: 20px;">
                <h4 style="font-size: 14px; color: #667eea; margin-bottom: 8px;">Predicted ${state.selectedTarget}:</h4>
                <div class="prediction-value" id="predictionValue" style="font-size: 24px; font-weight: 700; color: #22c55e;">-</div>
            </div>
        </div>
    `;
    
    inputParametersContent.innerHTML = inputHTML;
    
    // Reattach event listener for the new predict button
    const predictBtnInline = document.getElementById('predictBtnInline');
    if (predictBtnInline) {
        predictBtnInline.addEventListener('click', handlePredict);
    }
}

function showPredictionResult(predictionValue) {
    const numFeatures = state.selectedInputFeatures.length;
    let inputHTML = `
        <div class="prediction-workflow">
            <div class="training-status" style="margin-bottom: 20px;">
                <p style="color: #22c55e; font-weight: 600; font-size: 14px;">✅ Model trained successfully!</p>
            </div>
            
            <div class="workflow-message" style="margin-bottom: 15px;">
                <p style="font-size: 15px; color: #667eea; font-weight: 600; margin-bottom: 8px;">🔮 Make Another Prediction</p>
                <p style="color: #666; font-size: 14px;">Enter new values to make another prediction.</p>
            </div>
            
            <div class="input-param-group">
    `;
    
    state.selectedInputFeatures.forEach((feature, index) => {
        inputHTML += `
            <label class="input-param-label">${feature}</label>
            <input type="number" 
                   class="input-param-field" 
                   id="inputParam_${index}" 
                   placeholder="Enter value for ${feature}"
                   step="any">
        `;
    });
    
    inputHTML += `
            </div>
            
            <button class="btn-train-inline" id="predictBtnInline" style="margin-top: 15px;">
                <span>🔮 Predict</span>
            </button>
            
            <div class="prediction-result" style="margin-top: 20px; padding: 15px; background: #f0fdf4; border-radius: 8px; border: 2px solid #22c55e;">
                <h4 style="font-size: 14px; color: #667eea; margin-bottom: 8px;">Predicted ${state.selectedTarget}:</h4>
                <div class="prediction-value" style="font-size: 28px; font-weight: 700; color: #22c55e;">${predictionValue.toFixed(2)}</div>
                <p style="font-size: 12px; color: #666; margin-top: 8px;">✅ Prediction shown as red circle on the plot</p>
            </div>
        </div>
    `;
    
    inputParametersContent.innerHTML = inputHTML;
    
    // Reattach event listener for the new predict button
    const predictBtnInline = document.getElementById('predictBtnInline');
    if (predictBtnInline) {
        predictBtnInline.addEventListener('click', handlePredict);
    }
}

function showPredictionProgress() {
    const progressHTML = `
        <div class="prediction-workflow">
            <div class="workflow-message" style="margin-bottom: 15px;">
                <p style="font-size: 15px; color: #667eea; font-weight: 600; margin-bottom: 8px;">🔮 Making Prediction...</p>
                <p style="color: #666; font-size: 14px;">Please wait while we process your prediction.</p>
            </div>
            <div class="prediction-loading">
                <div class="spinner"></div>
                <p style="margin-top: 15px; color: #667eea; font-weight: 600;">Processing...</p>
            </div>
        </div>
    `;
    
    inputParametersContent.innerHTML = progressHTML;
}

function setupClusteringAnalysisPanel() {
    // Show clustering analysis panel, hide prediction input
    clusteringAnalysisPanel.style.display = 'block';
    predictionInputPanel.style.display = 'none';
    analysisButtonContainer.style.display = 'block';
}

async function handleTrain() {
    if (state.trainingInProgress || state.modelTrained) {
        return;
    }
    
    addLog('Info', 'Starting model training...', 'info');
    state.trainingInProgress = true;
    
    // Show loading state in the panel
    showTrainingProgress();
    
    try {
        // Prepare training request
        const formData = new FormData();
        formData.append('csv_file', state.csvFile);
        formData.append('operation', 'prediction');
        formData.append('method', state.secondaryOperation);
        formData.append('input_features', JSON.stringify(state.selectedInputFeatures));
        formData.append('target', state.selectedTarget);
        
        // Send to backend for training
        const response = await fetch('/train', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.status === 'success') {
            state.modelTrained = true;
            
            // Show input fields now that training is done
            showInputFieldsAfterTraining();
            
            addLog('Success', 'Model trained successfully! Ready for prediction.', 'success');
            showToast('✅ Model trained successfully!', 'success');
        } else {
            addLog('Error', data.message || 'Training failed', 'error');
            showToast('❌ Training failed', 'error');
            
            // Reset to train button on error
            setupPredictionInputPanel();
        }
    } catch (err) {
        console.error(err);
        addLog('Error', 'Backend training API not available', 'error');
        showToast('⚠️ Backend not connected', 'warning');
        
        // Reset to train button on error
        setupPredictionInputPanel();
    } finally {
        state.trainingInProgress = false;
    }
}

function showTrainingProgress() {
    const progressHTML = `
        <div class="prediction-workflow">
            <div class="workflow-message" style="margin-bottom: 15px;">
                <p style="font-size: 15px; color: #667eea; font-weight: 600; margin-bottom: 8px;">🎓 Training Model...</p>
                <p style="color: #666; font-size: 14px;">Please wait while the model trains on your data.</p>
            </div>
            <div class="prediction-loading">
                <div class="progress-container">
                    <div class="progress-bar">
                        <div class="progress-fill" id="trainingProgressFill"></div>
                    </div>
                    <div class="progress-text" id="trainingProgressText">0%</div>
                </div>
                <div class="progress-steps" id="trainingProgressSteps">
                    <div class="progress-step" id="step1">⏳ Loading CSV data...</div>
                    <div class="progress-step" id="step2">⏳ Preprocessing data...</div>
                    <div class="progress-step" id="step3">⏳ Training model...</div>
                    <div class="progress-step" id="step4">⏳ Saving model...</div>
                </div>
            </div>
        </div>
    `;
    
    inputParametersContent.innerHTML = progressHTML;
    
    // Simulate progress
    let progress = 0;
    const steps = ['step1', 'step2', 'step3', 'step4'];
    const interval = setInterval(() => {
        progress += 25;
        const progressFill = document.getElementById('trainingProgressFill');
        const progressText = document.getElementById('trainingProgressText');
        
        if (progressFill && progressText) {
            progressFill.style.width = progress + '%';
            progressText.textContent = progress + '%';
        }
        
        // Update step status
        const stepIndex = Math.floor(progress / 25) - 1;
        if (stepIndex >= 0 && stepIndex < steps.length) {
            const stepElement = document.getElementById(steps[stepIndex]);
            if (stepElement) {
                stepElement.innerHTML = stepElement.innerHTML.replace('⏳', '✅');
                stepElement.style.color = '#22c55e';
            }
        }
        
        if (progress >= 100) {
            clearInterval(interval);
        }
    }, 500);
}

function hideTrainingProgress() {
    // Clear any running progress animation
    if (window.trainingProgressInterval) {
        clearInterval(window.trainingProgressInterval);
        window.trainingProgressInterval = null;
    }
}

async function handlePredict() {
    // Check if model is trained
    if (!state.modelTrained) {
        showToast('⚠️ Please train the model first', 'warning');
        addLog('Warning', 'Model must be trained before prediction', 'warning');
        return;
    }
    
    // Get input values
    const inputValues = [];
    let hasError = false;
    
    state.selectedInputFeatures.forEach((feature, index) => {
        const inputElement = document.getElementById(`inputParam_${index}`);
        if (inputElement) {
            const value = parseFloat(inputElement.value);
            if (isNaN(value) || inputElement.value.trim() === '') {
                showToast(`Please enter a valid number for ${feature}`, 'error');
                hasError = true;
                return;
            }
            inputValues.push(value);
        }
    });
    
    if (hasError || inputValues.length !== state.selectedInputFeatures.length) {
        return;
    }
    
    addLog('Info', `Predicting with inputs: ${state.selectedInputFeatures.map((f, i) => `${f}=${inputValues[i]}`).join(', ')}`, 'info');
    
    // Show loading in the panel
    showPredictionProgress();
    
    try {
        // Prepare prediction request
        const formData = new FormData();
        formData.append('csv_file', state.csvFile);
        formData.append('operation', 'prediction');
        formData.append('method', state.secondaryOperation);
        formData.append('input_features', JSON.stringify(state.selectedInputFeatures));
        formData.append('target', state.selectedTarget);
        formData.append('input_values', JSON.stringify(inputValues));
        
        // Send to backend for prediction
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.status === 'success' && data.prediction !== undefined) {
            // Show result in the panel
            showPredictionResult(data.prediction);
            
            // Update visualization with prediction point
            if (data.plot_path) {
                const vizContent = document.getElementById('visualizationContent');
                if (vizContent) {
                    vizContent.innerHTML = `<img src="${data.plot_path}?t=${Date.now()}" alt="Prediction Visualization" class="viz-img">`;
                }
            }
            
            addLog('Success', `Prediction: ${data.prediction.toFixed(2)}`, 'success');
            showToast('✅ Prediction complete!', 'success');
        } else {
            addLog('Error', data.message || 'Prediction failed', 'error');
            showToast('❌ Prediction failed', 'error');
            
            // Show input fields again on error
            showInputFieldsAfterTraining();
        }
    } catch (error) {
        console.error('Error making prediction:', error);
        addLog('Error', 'Failed to make prediction. Please try again.', 'error');
        showToast('❌ Prediction failed. Please try again.', 'error');
        
        // Show input fields again on error
        showInputFieldsAfterTraining();
    }
}

function showPredictionLoading() {
    const resultDiv = document.getElementById('predictionResult');
    if (resultDiv) {
        resultDiv.style.display = 'block';
        resultDiv.innerHTML = `
            <div class="prediction-loading">
                <div class="spinner"></div>
                <p style="margin-top: 15px; color: #667eea; font-weight: 600;" id="loadingStatus">Loading data...</p>
                <p style="font-size: 12px; color: #999; margin-top: 5px;" id="loadingSubStatus">Preparing dataset</p>
                <div class="progress-bar-container">
                    <div class="progress-bar" id="progressBar" style="width: 0%"></div>
                </div>
                <p style="margin-top: 10px; font-size: 14px; color: #667eea; font-weight: 600;" id="progressPercent">0%</p>
                <div class="training-steps" id="trainingSteps">
                    <div class="step-item" id="step1">
                        <span class="step-icon">⏳</span>
                        <span class="step-text">Loading CSV data</span>
                    </div>
                    <div class="step-item" id="step2">
                        <span class="step-icon">⏳</span>
                        <span class="step-text">Preprocessing data</span>
                    </div>
                    <div class="step-item" id="step3">
                        <span class="step-icon">⏳</span>
                        <span class="step-text">Training model</span>
                    </div>
                    <div class="step-item" id="step4">
                        <span class="step-icon">⏳</span>
                        <span class="step-text">Making prediction</span>
                    </div>
                </div>
            </div>
        `;
        
        // Animate progress through steps
        animateTrainingProgress();
    }
}

function animateTrainingProgress() {
    const steps = ['step1', 'step2', 'step3', 'step4'];
    const stepTexts = [
        'Loading CSV data',
        'Preprocessing data',
        'Training model',
        'Making prediction'
    ];
    const statusTexts = [
        'Reading your CSV file...',
        'Cleaning and preparing data...',
        'Training model on your dataset...',
        'Calculating prediction...'
    ];
    
    let currentStep = 0;
    let progress = 0;
    
    const progressBar = document.getElementById('progressBar');
    const progressPercent = document.getElementById('progressPercent');
    const loadingStatus = document.getElementById('loadingStatus');
    const loadingSubStatus = document.getElementById('loadingSubStatus');
    
    const interval = setInterval(() => {
        if (currentStep < steps.length) {
            // Mark current step as active
            steps.forEach((stepId, idx) => {
                const stepEl = document.getElementById(stepId);
                if (stepEl) {
                    if (idx < currentStep) {
                        stepEl.className = 'step-item completed';
                        stepEl.querySelector('.step-icon').textContent = '✅';
                    } else if (idx === currentStep) {
                        stepEl.className = 'step-item active';
                        stepEl.querySelector('.step-icon').textContent = '⏳';
                    } else {
                        stepEl.className = 'step-item';
                        stepEl.querySelector('.step-icon').textContent = '⏳';
                    }
                }
            });
            
            // Update progress
            const stepProgress = (currentStep + 1) * 25; // Each step is 25%
            progress = Math.min(stepProgress, 100);
            
            if (progressBar) progressBar.style.width = progress + '%';
            if (progressPercent) progressPercent.textContent = Math.round(progress) + '%';
            if (loadingStatus) loadingStatus.textContent = statusTexts[currentStep];
            if (loadingSubStatus) loadingSubStatus.textContent = stepTexts[currentStep];
            
            currentStep++;
        } else {
            clearInterval(interval);
        }
    }, 500); // Update every 500ms
    
    // Store interval ID so we can clear it if needed
    window.trainingProgressInterval = interval;
}

function hidePredictionLoading() {
    // Clear any running progress animation
    if (window.trainingProgressInterval) {
        clearInterval(window.trainingProgressInterval);
        window.trainingProgressInterval = null;
    }
    // Loading will be replaced by actual result in handlePredict
}

function handleVisualize() {
    // Final validation for clustering
    if (state.mainOperation === 'clustering' && state.selectedInputFeatures.length !== 2) {
        addLog('Error', 'Clustering requires exactly 2 attributes', 'error');
        showToast('❌ Select exactly 2 attributes for clustering', 'error');
        return;
    }
    
    // Final validation for prediction
    if (state.mainOperation === 'prediction') {
        if (state.selectedInputFeatures.length === 0 || state.selectedInputFeatures.length > 3) {
            addLog('Error', 'Prediction requires 1-3 input attributes', 'error');
            showToast('❌ Select 1-3 input attributes for prediction', 'error');
            return;
        }
        if (!state.selectedTarget) {
            addLog('Error', 'Prediction requires a target variable', 'error');
            showToast('❌ Select a target variable for prediction', 'error');
            return;
        }
    }
    
    addLog('Info', 'Starting visualization process...', 'info');
    addLog('Info', `Operation: ${state.mainOperation} - ${state.secondaryOperation}`, 'info');
    addLog('Info', `Input features: ${state.selectedInputFeatures.join(', ')}`, 'info');
    if (state.selectedTarget) {
        addLog('Info', `Target variable: ${state.selectedTarget}`, 'info');
    }
    
    // Log visualization type for prediction
    if (state.mainOperation === 'prediction') {
        const numFeatures = state.selectedInputFeatures.length;
        if (numFeatures === 1) {
            addLog('Info', '📊 Visualization: 1D regression plot (Feature vs Target) using actual CSV data', 'info');
        } else if (numFeatures === 2) {
            addLog('Info', '📊 Visualization: 3D scatter plot (2 Features vs Target) using actual CSV data', 'info');
        } else if (numFeatures === 3) {
            addLog('Info', '📊 Visualization: 3D scatter plot (3 Features) using actual CSV data', 'info');
        }
    }
    
    // Prepare form data
    const formData = new FormData();
    formData.append('csv_file', state.csvFile);
    formData.append('operation', state.mainOperation);
    formData.append('method', state.secondaryOperation);
    formData.append('input_features', JSON.stringify(state.selectedInputFeatures));
    formData.append('target', state.selectedTarget || '');
    
    // Send to backend
    fetch('/upload', {
        method: 'POST',
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        if (data.status === 'success') {
            addLog('Success', data.message, 'success');
            
            // Show visualization with explanation
            const numFeatures = state.selectedInputFeatures.length;
            let explanation = '';
            
            if (numFeatures === 1) {
                explanation = `<strong>Graph Type:</strong> 2D Plot<br>
                    <strong>X-axis:</strong> ${state.selectedInputFeatures[0]}<br>
                    <strong>Y-axis:</strong> ${state.selectedTarget}<br>
                    <strong>Blue points:</strong> Actual data | <strong>Red circle:</strong> Prediction`;
        } else if (numFeatures === 2) {
            explanation = `<strong>Graph Type:</strong> 3D Plot<br>
                    <strong>X-axis:</strong> ${state.selectedInputFeatures[0]}<br>
                    <strong>Y-axis:</strong> ${state.selectedInputFeatures[1]}<br>
                    <strong>Z-axis:</strong> ${state.selectedTarget} (Output)<br>
                    <strong>Blue points:</strong> Actual data | <strong>Red circle:</strong> Prediction<br>
                    <strong>Note:</strong> You can rotate the 3D plot to see different angles`;
            } else if (numFeatures === 3) {
                explanation = `<strong>Graph Type:</strong> 2D Plot (3 inputs → 2D projection)<br>
                    <strong>X-axis:</strong> ${state.selectedInputFeatures[0]}<br>
                    <strong>Y-axis:</strong> ${state.selectedTarget} (Output)<br>
                    <strong>Color:</strong> ${state.selectedInputFeatures[1]} (2nd input)<br>
                    <strong>Note:</strong> ${state.selectedInputFeatures[2]} (3rd input) is used in prediction model but not shown on graph<br>
                    <strong>Blue points:</strong> Actual data | <strong>Red circle:</strong> Prediction`;
            }
            
            visualizationContent.innerHTML = `
                <h3>Results</h3>
                <img src="${data.plot}" alt="Visualization" id="predictionPlot">
                <div style="margin-top: 20px; padding: 15px; background: #f8f9fc; border-radius: 8px; border-left: 4px solid #667eea;">
                    <p style="margin: 0; color: #2c3e50; font-size: 14px; line-height: 1.8;">
                        ${explanation}
                    </p>
                </div>
            `;
            visualizationArea.style.display = 'block';
            
            // Setup right panel based on operation
            if (state.mainOperation === 'prediction') {
                setupPredictionInputPanel();
            } else if (state.mainOperation === 'clustering') {
                setupClusteringAnalysisPanel();
            } else {
                // Default: show clustering panel
                setupClusteringAnalysisPanel();
            }
            
            visualizationArea.scrollIntoView({ behavior: 'smooth' });
        } else {
            addLog('Error', data.message, 'error');
        }
    })
    .catch(err => {
        console.error(err);
        addLog('Error', 'Failed to process request. Backend may not be running.', 'error');
        
        // Show placeholder visualization anyway
        visualizationContent.innerHTML = `
            <h3>Frontend Preview (Backend Not Connected)</h3>
            <div style="padding: 40px; background: #f8f9fc; border-radius: 8px; text-align: center;">
                <p style="font-size: 18px; color: #667eea; margin-bottom: 20px;">
                    🎯 ${state.mainOperation.toUpperCase()} - ${state.secondaryOperation}
                </p>
                <p style="color: #666;">
                    Selected Features: ${state.selectedInputFeatures.join(', ')}
                </p>
                ${state.selectedTarget ? `<p style="color: #666;">Target: ${state.selectedTarget}</p>` : ''}
                <p style="margin-top: 30px; color: #999; font-size: 14px;">
                    Connect to Flask backend to see actual results
                </p>
            </div>
        `;
        visualizationArea.style.display = 'block';
        visualizationArea.scrollIntoView({ behavior: 'smooth' });
    });
}
