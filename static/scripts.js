// Global state
const createInitialState = () => ({
    csvFile: null,
    columns: [],
    selectedInputFeatures: [],
    selectedTarget: null,
    mainOperation: null,
    secondaryOperation: null,
    logs: [],
    modelTrained: false,
    trainingInProgress: false,
    lastSummary: null,
    lastPrediction: undefined,
    trainedModelMetrics: null
});

const state = createInitialState();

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
        { value: 'hierarchical', text: 'Hierarchical Clustering' }
    ],
    fptree: [
        { value: 'frequent_itemsets', text: 'Frequent Itemsets' },
        { value: 'association_rules', text: 'Association Rules' },
        { value: 'apriori', text: 'Apriori Algorithm' }
    ],
    apriori: [
	    { value: 'apriori', text: 'Apriori'}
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
const selectAllBtn = document.getElementById('selectAll');
const deselectAllBtn = document.getElementById('deselectAll');
const outputFeaturesList = document.getElementById('outputFeaturesList');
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
const resetWorkflowBtn = document.getElementById('resetWorkflowBtn');

// Initialize
document.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
    updateFeaturesDisplay();
    // Render attributes if columns already exist (e.g., after page refresh with state)
    if (state.columns && state.columns.length > 0) {
        renderAttributes();
    }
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
    // Tab switching removed - now using separate panels
    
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

    if (resetWorkflowBtn) {
        resetWorkflowBtn.addEventListener('click', resetDashboard);
    }
}

function handleFileSelect() {
    const file = csvFileInput.files[0];
    if (file) {
        state.csvFile = file;
        fileName.textContent = file.name;
        fileName.classList.add('active');
        uploadText.style.display = 'none';
        
        addLog('Success', `File "${file.name}" uploaded successfully`, 'success');
        
        // Close visualization when new file is uploaded
        closeVisualization();
        
        // Clear output features display
        updateFeaturesDisplay();
        
        // Parse CSV to get columns (client-side preview)
        parseCSVPreview(file);
    }
}

function parseCSVPreview(file) {
    const reader = new FileReader();
    reader.onload = (e) => {
        try {
            const text = e.target.result;
            const lines = text.split('\n').filter(line => line.trim().length > 0);
            if (lines.length > 0) {
                const headers = lines[0].split(',').map(h => h.trim().replace(/^"|"$/g, ''));
                state.columns = headers.filter(h => h.length > 0);
                
                console.log('Parsed columns:', state.columns);
                addLog('Info', `Detected ${state.columns.length} columns: ${state.columns.join(', ')}`, 'info');
                renderAttributes();
                updateVisualizeButton();
            } else {
                console.error('CSV file appears to be empty');
                addLog('Error', 'CSV file appears to be empty', 'error');
            }
        } catch (error) {
            console.error('Error parsing CSV:', error);
            addLog('Error', `Failed to parse CSV: ${error.message}`, 'error');
        }
    };
    reader.onerror = (error) => {
        console.error('FileReader error:', error);
        addLog('Error', 'Failed to read CSV file', 'error');
    };
    reader.readAsText(file);
}

function renderAttributes() {
    // Render input features
    inputFeaturesDiv.innerHTML = '';
    
    if (!state.columns || state.columns.length === 0) {
        inputFeaturesDiv.innerHTML = '<div class="empty-state">Upload a CSV file to see attributes</div>';
    } else {
        state.columns.forEach((col, index) => {
            const item = createAttributeItem(col, index, 'input');
            inputFeaturesDiv.appendChild(item);
        });
    }
    
    // Render target variables
    targetVariableDiv.innerHTML = '';
    
    if (!state.columns || state.columns.length === 0) {
        targetVariableDiv.innerHTML = '<div class="empty-state">Upload a CSV file to see attributes</div>';
    } else {
        state.columns.forEach((col, index) => {
            const item = createAttributeItem(col, index, 'target');
            targetVariableDiv.appendChild(item);
        });
    }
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
        // Close visualization when attributes change
        closeVisualization();
        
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
                    updateFeaturesDisplay();
                } else {
                    state.selectedInputFeatures = state.selectedInputFeatures.filter(c => c !== colName);
                    div.classList.remove('selected');
                    
                    // Re-enable all checkboxes when going below 2
                    enableAllAttributes();
                    updateFeaturesDisplay();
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
                    updateFeaturesDisplay();
                } else {
                    state.selectedInputFeatures = state.selectedInputFeatures.filter(c => c !== colName);
                    div.classList.remove('selected');
                    
                    // Re-enable all checkboxes when going below 3
                    enableAllAttributes();
                    updateFeaturesDisplay();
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
                updateFeaturesDisplay();
            }
            addLog('Info', `${checkbox.checked ? 'Selected' : 'Deselected'} input feature: ${colName}`, 'info');
        } else {
            state.selectedTarget = colName;
            div.classList.add('selected');
            addLog('Info', `Selected target variable: ${colName}`, 'info');
            updateFeaturesDisplay();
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
    // Close visualization when changing selection
    closeVisualization();
    
    const checkboxes = inputFeaturesDiv.querySelectorAll('.attribute-checkbox');
    checkboxes.forEach(cb => {
        cb.checked = true;
        cb.dispatchEvent(new Event('change'));
    });
    updateFeaturesDisplay();
}

function deselectAllAttributes() {
    // Close visualization when deselecting all
    closeVisualization();
    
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
    
    // Update output features display to clear it
    updateFeaturesDisplay();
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
        // Close visualization area
        closeVisualization();
        
        // Clear all selections
        deselectAllAttributes();
        
        // Reset secondary operation
        state.secondaryOperation = null;
        
        addLog('Info', `Selected operation: ${value.toUpperCase()}`, 'info');
        
        // Show/Hide Target Variable section based on operation
        const targetSection = document.querySelector('#targetVariable') 
            ? document.querySelector('#targetVariable').closest('.attribute-section') 
            : null;
        if (value === 'clustering' || value === 'fptree') {
            // Hide target variable for unsupervised methods
            targetSection.style.display = 'none';
            state.selectedTarget = null;
            if (value === 'clustering') {
                addLog('Info', '📌 Clustering Rule: Select exactly 2 attributes for 2D visualization', 'warning');
                addLog('Info', 'Clustering is unsupervised - no target variable needed', 'info');
                showToast('📌 Clustering: Select exactly 2 attributes', 'info');
            }
        } else if (targetSection) {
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
        const targetSection = document.querySelector('#targetVariable') 
            ? document.querySelector('#targetVariable').closest('.attribute-section') 
            : null;
        if (targetSection) {
            targetSection.style.display = 'block';
        }
    }
    
    updateVisualizeButton();
}

function handleSecondaryOperationChange(e) {
    const value = e.target.value;
    state.secondaryOperation = value;
    
    // Close visualization when method changes
    closeVisualization();
    
    // Clear output features display
    updateFeaturesDisplay();
    
    if (value) {
        const selectedText = e.target.options[e.target.selectedIndex].text;
        addLog('Info', `Selected method: ${selectedText}`, 'info');
    }
    
    updateVisualizeButton();
}

function updateVisualizeButton() {
    const hasFile = state.csvFile !== null;
    const hasOperation = Boolean(state.mainOperation) && Boolean(state.secondaryOperation);
    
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

// Update features display in right panel
function updateFeaturesDisplay() {
    outputFeaturesList.innerHTML = '';
    
    // Show ONLY currently selected input features (strict display)
    if (state.selectedInputFeatures && state.selectedInputFeatures.length > 0) {
        state.selectedInputFeatures.forEach((feature, index) => {
            const featureItem = document.createElement('div');
            featureItem.className = 'feature-item input-feature';
            featureItem.innerHTML = `
                <span class="feature-name">${feature}</span>
                <span class="feature-type">Input ${index + 1}</span>
            `;
            outputFeaturesList.appendChild(featureItem);
        });
    }
    
    // Show ONLY currently selected target variable
    if (state.selectedTarget) {
        const targetItem = document.createElement('div');
        targetItem.className = 'feature-item output-feature';
        targetItem.innerHTML = `
            <span class="feature-name">${state.selectedTarget}</span>
            <span class="feature-type">Target Variable</span>
        `;
        outputFeaturesList.appendChild(targetItem);
    }
    
    // Empty state message if nothing selected
    if (outputFeaturesList.children.length === 0) {
        outputFeaturesList.innerHTML = '<p style="color: #999; padding: 20px; text-align: center; font-size: 13px;">Select features to see them here</p>';
    }
}

// Keep addLog for console/debugging but don't display in UI
function addLog(time, message, type = 'info') {
    // Just log to console for debugging
    console.log(`[${time}] ${message}`);
    if (state.logs) {
        state.logs.push({ time, message, type });
    }
}

async function handleAnalysis() {
    if (!state.secondaryOperation) {
        showToast('❌ Select a clustering method before analysis', 'error');
        addLog('Error', 'Analysis requires a clustering method', 'error');
        return;
    }
    
    addLog('Info', 'Requesting clustering analysis...', 'info');
    
    // Disable analysis button during processing and show loading state
    analysisBtn.disabled = true;
    analysisBtn.style.opacity = '0.6';
    const originalAnalysisBtnContent = analysisBtn.innerHTML;
    analysisBtn.innerHTML = '<span>⏳ Analyzing...</span>';
    
    // Show loading state with spinner
    analysisContent.innerHTML = `
        <div class="analysis-loading">
            <div class="spinner"></div>
            <p style="font-size: 16px; margin: 20px 0 10px 0; font-weight: 600; color: #667eea;">
                🤖 Analyzing Clusters
            </p>
            <p style="color: #666; font-size: 14px;">Computing clustering metrics and insights...</p>
            <div class="loading-steps-vertical">
                <div class="loading-step-item">
                    <span class="step-icon-small">⏳</span>
                    <span class="step-text-small">Calculating Silhouette Score...</span>
                </div>
                <div class="loading-step-item">
                    <span class="step-icon-small">⏳</span>
                    <span class="step-text-small">Computing Davies-Bouldin Index...</span>
                </div>
                <div class="loading-step-item">
                    <span class="step-icon-small">⏳</span>
                    <span class="step-text-small">Generating cluster summaries...</span>
                </div>
                <div class="loading-step-item">
                    <span class="step-icon-small">⏳</span>
                    <span class="step-text-small">Preparing insights...</span>
                </div>
            </div>
        </div>
    `;
    
    try {
        // Prepare form data
        const formData = new FormData();
        formData.append('csv_file', state.csvFile);
        formData.append('method', state.secondaryOperation);
        formData.append('input_features', JSON.stringify(state.selectedInputFeatures));
        
        // Send to backend for analysis
        const response = await fetch('/analyze', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.status === 'success') {
            displayClusteringAnalysis(data);
            addLog('Success', 'Clustering analysis generated', 'success');
        } else {
            addLog('Error', data.message || 'Analysis failed', 'error');
            analysisContent.innerHTML = `
                <div class="analysis-placeholder">
                    <p style="color: #e74c3c;">❌ ${data.message || 'Failed to generate analysis'}</p>
                </div>
            `;
        }
    } catch (err) {
        console.error(err);
        addLog('Error', 'Failed to generate analysis', 'error');
        analysisContent.innerHTML = `
            <div class="analysis-placeholder">
                <p style="color: #e74c3c;">❌ Failed to connect to backend. Make sure the server is running.</p>
            </div>
        `;
    } finally {
        // Re-enable analysis button and restore content
        analysisBtn.disabled = false;
        analysisBtn.style.opacity = '1';
        analysisBtn.innerHTML = '<span>🤖 Analysis</span>';
    }
}

function displayClusteringAnalysis(data) {
    const methodName = data.method.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
    const metrics = data.metrics;
    const summary = data.summary;
    
    let analysisHTML = `
        <div class="analysis-result">
            <h4>📊 ${methodName} Clustering Analysis</h4>
            <p><strong>Features:</strong> ${data.features.join(', ')}</p>
            <p><strong>Total Samples:</strong> ${data.n_samples}</p>
            <p><strong>Clusters Found:</strong> ${data.n_clusters}</p>
    `;
    
    // Add metrics if available
    if (metrics) {
        analysisHTML += `<hr style="margin: 15px 0; border: none; border-top: 1px solid #e0e7ff;">`;
        analysisHTML += `<p style="margin-top: 15px;"><strong>📈 Quality Metrics:</strong></p>`;
        analysisHTML += `<ul style="margin: 10px 0; padding-left: 25px; font-size: 13px;">`;
        
        if (metrics.silhouette_score !== null && metrics.silhouette_score !== undefined) {
            const silScore = metrics.silhouette_score;
            const silQuality = silScore > 0.5 ? '✅ Good' : silScore > 0.25 ? '⚠️ Fair' : '❌ Poor';
            analysisHTML += `<li><strong>Silhouette Score:</strong> ${silScore.toFixed(3)} ${silQuality}</li>`;
        }
        
        if (metrics.davies_bouldin_score !== null && metrics.davies_bouldin_score !== undefined) {
            const dbScore = metrics.davies_bouldin_score;
            const dbQuality = dbScore < 1.0 ? '✅ Good' : dbScore < 2.0 ? '⚠️ Fair' : '❌ Poor';
            analysisHTML += `<li><strong>Davies-Bouldin Index:</strong> ${dbScore.toFixed(3)} ${dbQuality}</li>`;
        }
        
        if (metrics.calinski_harabasz_score !== null && metrics.calinski_harabasz_score !== undefined) {
            analysisHTML += `<li><strong>Calinski-Harabasz Index:</strong> ${metrics.calinski_harabasz_score.toFixed(2)}</li>`;
        }
        
        if (metrics.n_noise && metrics.n_noise > 0) {
            analysisHTML += `<li><strong>Noise Points:</strong> ${metrics.n_noise}</li>`;
        }
        
        analysisHTML += `</ul>`;
    }
    
    // Add AI-powered analysis from Gemini
    if (data.ai_analysis) {
        analysisHTML += `<hr style="margin: 15px 0; border: none; border-top: 1px solid #e0e7ff;">`;
        analysisHTML += `<div style="margin-top: 15px;">`;
        analysisHTML += `<h4 style="color: #667eea; margin-bottom: 10px;">🤖 AI-Powered Insights</h4>`;
        analysisHTML += `<div style="background: #f8f9fc; padding: 15px; border-radius: 8px; border-left: 4px solid #667eea;">`;
        analysisHTML += data.ai_analysis;
        analysisHTML += `</div></div>`;
    }
    
    analysisHTML += `</div>`;
    
    analysisContent.innerHTML = analysisHTML;
    
    // Don't store summary - output features should only show current selections
    // state.lastSummary = summary;
    // updateFeaturesDisplay();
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

function showInputFieldsAfterTraining(metrics) {
    // Generate input fields based on number of features (only after training)
    const numFeatures = state.selectedInputFeatures.length;
    let inputHTML = `
        <div class="prediction-workflow">
            <div class="training-status" style="margin-bottom: 20px;">
                <p style="color: #22c55e; font-weight: 600; font-size: 14px;">✅ Model trained successfully!</p>
            </div>
    `;
    
    // Add model performance metrics
    if (metrics) {
        inputHTML += `
            <div class="model-metrics" style="margin-bottom: 20px; padding: 15px; background: #f0f9ff; border-radius: 8px; border-left: 4px solid #667eea;">
                <h4 style="font-size: 14px; color: #667eea; margin-bottom: 12px; font-weight: 600;">📊 Model Performance Metrics</h4>
        `;
        
        // Display metrics based on model type
        if (metrics.type === 'regression') {
            inputHTML += `
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-size: 13px;">
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">R² Score (Test)</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${(metrics.test_r2 * 100).toFixed(1)}%</p>
                    </div>
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">RMSE</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${metrics.test_rmse.toFixed(2)}</p>
                    </div>
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">MAE</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${metrics.test_mae.toFixed(2)}</p>
                    </div>
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">Train Size</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${metrics.train_size}</p>
                    </div>
                </div>
            `;
        } else if (metrics.type === 'classification') {
            inputHTML += `
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-size: 13px;">
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">Accuracy</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${(metrics.test_accuracy * 100).toFixed(1)}%</p>
                    </div>
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">Precision</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${(metrics.test_precision * 100).toFixed(1)}%</p>
                    </div>
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">Recall</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${(metrics.test_recall * 100).toFixed(1)}%</p>
                    </div>
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">F1-Score</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${(metrics.test_f1 * 100).toFixed(1)}%</p>
                    </div>
                </div>
            `;
        }
        
        inputHTML += `</div>`;
    }
    
    inputHTML += `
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

function showPredictionResult(predictionValue, metrics) {
    const numFeatures = state.selectedInputFeatures.length;
    let inputHTML = `
        <div class="prediction-workflow">
            <div class="training-status" style="margin-bottom: 20px;">
                <p style="color: #22c55e; font-weight: 600; font-size: 14px;">✅ Model trained successfully!</p>
            </div>
    `;
    
    // Keep showing metrics after prediction
    if (metrics) {
        inputHTML += `
            <div class="model-metrics" style="margin-bottom: 20px; padding: 15px; background: #f0f9ff; border-radius: 8px; border-left: 4px solid #667eea;">
                <h4 style="font-size: 14px; color: #667eea; margin-bottom: 12px; font-weight: 600;">📊 Model Performance Metrics</h4>
        `;
        
        if (metrics.type === 'regression') {
            inputHTML += `
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-size: 13px;">
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">R² Score (Test)</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${(metrics.test_r2 * 100).toFixed(1)}%</p>
                    </div>
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">RMSE</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${metrics.test_rmse.toFixed(2)}</p>
                    </div>
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">MAE</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${metrics.test_mae.toFixed(2)}</p>
                    </div>
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">Train Size</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${metrics.train_size}</p>
                    </div>
                </div>
            `;
        } else if (metrics.type === 'classification') {
            inputHTML += `
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; font-size: 13px;">
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">Accuracy</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${(metrics.test_accuracy * 100).toFixed(1)}%</p>
                    </div>
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">Precision</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${(metrics.test_precision * 100).toFixed(1)}%</p>
                    </div>
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">Recall</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${(metrics.test_recall * 100).toFixed(1)}%</p>
                    </div>
                    <div style="padding: 8px; background: white; border-radius: 6px;">
                        <p style="color: #666; margin: 0 0 4px 0;">F1-Score</p>
                        <p style="font-weight: 700; color: #667eea; margin: 0; font-size: 16px;">${(metrics.test_f1 * 100).toFixed(1)}%</p>
                    </div>
                </div>
            `;
        }
        
        inputHTML += `</div>`;
    }
    
    inputHTML += `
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

function closeVisualization() {
    // Hide visualization area
    visualizationArea.style.display = 'none';
    if (resetWorkflowBtn) {
        resetWorkflowBtn.style.display = 'none';
    }
    
    // Clear visualization content
    visualizationContent.innerHTML = '';
    
    // Clear prediction and clustering results from state
    state.lastPrediction = undefined;
    state.lastSummary = null;
    state.modelTrained = false;
    state.trainedModelMetrics = null;
    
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
}

function resetDashboard() {
    Object.assign(state, createInitialState());
    
    // Reset file input
    csvFileInput.value = '';
    fileName.textContent = '';
    fileName.classList.remove('active');
    uploadText.style.display = 'block';
    
    // Reset selects
    mainOperationSelect.value = '';
    secondaryOperationSelect.disabled = true;
    secondaryOperationSelect.innerHTML = '<option value="">Select main operation first</option>';
    
    // Reset feature panels
    inputFeaturesDiv.innerHTML = '<div class="empty-state">Upload a CSV file to see attributes</div>';
    targetVariableDiv.innerHTML = '<div class="empty-state">Select target column for prediction</div>';
    const targetSection = document.querySelector('#targetVariable')
        ? document.querySelector('#targetVariable').closest('.attribute-section')
        : null;
    if (targetSection) {
        targetSection.style.display = 'block';
    }
    
    // Hide visualization + reset states
    closeVisualization();
    analysisButtonContainer.style.display = 'none';
    predictionInputPanel.style.display = 'none';
    clusteringAnalysisPanel.style.display = 'block';
    
    updateFeaturesDisplay();
    updateVisualizeButton();
    
    showToast('🔄 Workspace cleared. Upload a CSV to start again.', 'info');
    addLog('Info', 'Dashboard reset', 'info');
}

function showVisualizationLoading() {
    // Show visualization area with loading state
    visualizationArea.style.display = 'block';
    if (resetWorkflowBtn) {
        resetWorkflowBtn.style.display = 'none';
    }
    
    const operationName = state.mainOperation ? state.mainOperation.charAt(0).toUpperCase() + state.mainOperation.slice(1) : 'Processing';
    const methodName = state.secondaryOperation ? state.secondaryOperation.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase()) : '';
    
    visualizationContent.innerHTML = `
        <div class="visualization-loading">
            <div class="loading-spinner-large"></div>
            <h3 style="margin-top: 30px; color: #667eea; font-size: 22px; font-weight: 600;">
                Processing ${operationName}...
            </h3>
            <p style="margin-top: 15px; color: #666; font-size: 15px;">
                ${methodName ? `Running ${methodName} algorithm` : 'Analyzing your data'}
            </p>
            <div class="loading-steps">
                <div class="loading-step">
                    <div class="step-dot active"></div>
                    <div class="step-label">Loading data</div>
                </div>
                <div class="loading-step">
                    <div class="step-dot active"></div>
                    <div class="step-label">Preprocessing</div>
                </div>
                <div class="loading-step">
                    <div class="step-dot active"></div>
                    <div class="step-label">Computing</div>
                </div>
                <div class="loading-step">
                    <div class="step-dot"></div>
                    <div class="step-label">Generating plot</div>
                </div>
            </div>
            <p style="margin-top: 25px; color: #999; font-size: 13px;">
                This may take a few seconds...
            </p>
        </div>
    `;
    
    // Scroll to visualization area
    visualizationArea.scrollIntoView({ behavior: 'smooth' });
}

async function handleTrain() {
    if (state.trainingInProgress || state.modelTrained) {
        return;
    }
    
    addLog('Info', 'Starting model training...', 'info');
    addLog('Info', '🔄 Preprocessing training data...', 'info');
    addLog('Info', '🔄 Training model...', 'info');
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
            state.trainedModelMetrics = data.metrics; // Store metrics for later use
            
            // Show input fields now that training is done with metrics
            showInputFieldsAfterTraining(data.metrics);
            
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
            // Store prediction for output features tab
            state.lastPrediction = data.prediction;
            
            // Show result in the panel with stored metrics
            showPredictionResult(data.prediction, state.trainedModelMetrics);
            
            // Update visualization with prediction point
            if (data.plot_path) {
                const vizContent = document.getElementById('visualizationContent');
                if (vizContent) {
                    vizContent.innerHTML = `<img src="${data.plot_path}?t=${Date.now()}" alt="Prediction Visualization" class="viz-img">`;
                }
            }
            
            addLog('Success', `Prediction: ${data.prediction.toFixed(2)}`, 'success');
            showToast('✅ Prediction complete!', 'success');
            // Don't update features display - keep it showing only current selections
            // updateFeaturesDisplay();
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
    if (!state.secondaryOperation) {
        addLog('Error', 'Please select a method before visualizing', 'error');
        showToast('❌ Please select a method first', 'error');
        return;
    }
    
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
    
    // Show loading state
    showVisualizationLoading();
    
    // Disable visualize button during processing and show loading state
    visualizeBtn.disabled = true;
    visualizeBtn.style.opacity = '0.6';
    const originalBtnContent = visualizeBtn.innerHTML;
    visualizeBtn.innerHTML = '<span>⏳ Processing...</span>';
    
    // Prepare form data
    const formData = new FormData();
    formData.append('csv_file', state.csvFile);
    formData.append('operation', state.mainOperation);
    formData.append('method', state.secondaryOperation);
    formData.append('input_features', JSON.stringify(state.selectedInputFeatures));
    formData.append('target', state.selectedTarget || '');
    
    // Debug log to verify method is being sent correctly
    console.log('📤 Sending to backend:', {
        operation: state.mainOperation,
        method: state.secondaryOperation,
        features: state.selectedInputFeatures
    });
    
    // Add loading log
    if (state.mainOperation === 'clustering') {
        addLog('Info', '🔄 Preprocessing data (scaling, removing NaN)...', 'info');
        addLog('Info', `🔄 Running ${state.secondaryOperation.toUpperCase()} algorithm...`, 'info');
        addLog('Info', '🔄 Calculating quality metrics...', 'info');
        addLog('Info', '🔄 Generating visualization...', 'info');
    }
    
    // Send to backend
    fetch('/upload', {
        method: 'POST',
        body: formData
    })
    .then(res => res.json())
    .then(data => {
        // Re-enable button and restore content
        visualizeBtn.disabled = false;
        visualizeBtn.style.opacity = '1';
        visualizeBtn.innerHTML = '<span>📈 Visualize</span>';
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
            
            // Add cache-busting timestamp to force browser to reload the image
            const cacheBuster = `?t=${new Date().getTime()}`;
            visualizationContent.innerHTML = `
                <h3>Results</h3>
                <img src="${data.plot}${cacheBuster}" alt="Visualization" id="predictionPlot">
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
            if (resetWorkflowBtn) {
                resetWorkflowBtn.style.display = 'inline-flex';
            }
        } else {
            addLog('Error', data.message, 'error');
        }
    })
    .catch(err => {
        console.error(err);
        addLog('Error', 'Failed to process request. Backend may not be running.', 'error');
        
        // Re-enable button and restore content
        visualizeBtn.disabled = false;
        visualizeBtn.style.opacity = '1';
        visualizeBtn.innerHTML = '<span>📈 Visualize</span>';
        
        // Show error visualization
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
        if (resetWorkflowBtn) {
            resetWorkflowBtn.style.display = 'inline-flex';
        }
    });
}
