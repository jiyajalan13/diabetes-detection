// Diabetes Prediction Web Interface JavaScript

// Sample data presets
function fillSampleData() {
    const samples = [
        {
            name: "Low Risk Patient",
            pregnancies: 1,
            glucose: 85,
            bloodPressure: 66,
            skinThickness: 29,
            insulin: 0,
            bmi: 26.6,
            diabetesPedigree: 0.351,
            age: 31
        },
        {
            name: "High Risk Patient",
            pregnancies: 8,
            glucose: 183,
            bloodPressure: 64,
            skinThickness: 0,
            insulin: 0,
            bmi: 23.3,
            diabetesPedigree: 0.672,
            age: 32
        },
        {
            name: "Medium Risk Patient",
            pregnancies: 3,
            glucose: 130,
            bloodPressure: 78,
            skinThickness: 25,
            insulin: 100,
            bmi: 30.5,
            diabetesPedigree: 0.421,
            age: 45
        }
    ];

    // Pick a random sample
    const sample = samples[Math.floor(Math.random() * samples.length)];
    
    // Fill form
    document.getElementById('pregnancies').value = sample.pregnancies;
    document.getElementById('glucose').value = sample.glucose;
    document.getElementById('bloodPressure').value = sample.bloodPressure;
    document.getElementById('skinThickness').value = sample.skinThickness;
    document.getElementById('insulin').value = sample.insulin;
    document.getElementById('bmi').value = sample.bmi;
    document.getElementById('diabetesPedigree').value = sample.diabetesPedigree;
    document.getElementById('age').value = sample.age;
    
    // Show notification
    showNotification(sample.name + " data loaded!", "info");
}

// Form submission
document.getElementById('predictionForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    
    // Get form data
    const formData = {
        pregnancies: document.getElementById('pregnancies').value,
        glucose: document.getElementById('glucose').value,
        bloodPressure: document.getElementById('bloodPressure').value,
        skinThickness: document.getElementById('skinThickness').value,
        insulin: document.getElementById('insulin').value,
        bmi: document.getElementById('bmi').value,
        diabetesPedigree: document.getElementById('diabetesPedigree').value,
        age: document.getElementById('age').value
    };
    
    // Show loading state
    const submitBtn = e.target.querySelector('.btn-primary');
    const originalText = submitBtn.innerHTML;
    submitBtn.innerHTML = '<span class="btn-icon">⏳</span> Analyzing...';
    submitBtn.disabled = true;
    
    try {
        // Make prediction request
        const response = await fetch('/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(formData)
        });
        
        const result = await response.json();
        
        if (result.success) {
            displayResults(result);
            showNotification("Prediction complete!", "success");
        } else {
            showNotification("Error: " + result.error, "error");
        }
        
    } catch (error) {
        showNotification("Connection error. Please try again.", "error");
        console.error('Error:', error);
    } finally {
        // Reset button
        submitBtn.innerHTML = originalText;
        submitBtn.disabled = false;
    }
});

// Display prediction results
function displayResults(result) {
    // Hide placeholder, show results
    document.querySelector('.placeholder').style.display = 'none';
    document.getElementById('resultsContent').style.display = 'flex';
    
    // Prediction badge
    const predictionBadge = document.getElementById('predictionBadge');
    predictionBadge.textContent = result.prediction;
    predictionBadge.style.background = result.prediction === 'DIABETIC' 
        ? 'linear-gradient(135deg, #ef4444 0%, #dc2626 100%)'
        : 'linear-gradient(135deg, #10b981 0%, #059669 100%)';
    
    // Risk level
    const riskLevel = document.getElementById('riskLevel');
    riskLevel.textContent = result.risk_level + ' RISK';
    riskLevel.className = 'risk-level ' + result.risk_class;
    
    // Probability bars
    document.getElementById('diabetesProb').textContent = result.diabetes_probability + '%';
    document.getElementById('healthyProb').textContent = result.healthy_probability + '%';
    
    document.getElementById('diabetesBar').style.width = result.diabetes_probability + '%';
    document.getElementById('healthyBar').style.width = result.healthy_probability + '%';
    
    // Recommendation
    const recommendationText = document.getElementById('recommendationText');
    if (result.risk_level === 'HIGH') {
        recommendationText.innerHTML = '⚠️ <strong>High risk detected.</strong> We strongly recommend consulting a healthcare professional immediately for comprehensive diabetes screening and lifestyle assessment.';
    } else if (result.risk_level === 'MEDIUM') {
        recommendationText.innerHTML = '⚡ <strong>Moderate risk identified.</strong> Monitor glucose levels regularly, maintain a healthy diet, exercise routine, and schedule regular check-ups with your doctor.';
    } else {
        recommendationText.innerHTML = '✅ <strong>Low risk.</strong> Continue maintaining healthy lifestyle habits including balanced diet, regular physical activity, and annual health screenings.';
    }
    
    // Feature importance chart
    displayFeatureImportance(result.feature_importance);
    
    // Scroll to results
    document.getElementById('resultsPanel').scrollIntoView({ behavior: 'smooth', block: 'start' });
}

// Display feature importance chart
function displayFeatureImportance(importance) {
    const chartContainer = document.getElementById('featureChart');
    chartContainer.innerHTML = '';
    
    // Create bars for each feature
    importance.names.forEach((name, index) => {
        const value = importance.values[index];
        
        const barDiv = document.createElement('div');
        barDiv.className = 'feature-bar';
        
        barDiv.innerHTML = `
            <div class="feature-name">${name}</div>
            <div class="feature-progress">
                <div class="feature-fill" style="width: ${value}%"></div>
            </div>
            <div class="feature-value">${value}%</div>
        `;
        
        chartContainer.appendChild(barDiv);
    });
}

// Notification system
function showNotification(message, type) {
    // Create notification element
    const notification = document.createElement('div');
    notification.className = `notification notification-${type}`;
    notification.textContent = message;
    
    // Style
    notification.style.cssText = `
        position: fixed;
        top: 20px;
        right: 20px;
        padding: 15px 25px;
        border-radius: 8px;
        background: ${type === 'success' ? '#10b981' : type === 'error' ? '#ef4444' : '#6366f1'};
        color: white;
        font-weight: 600;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        z-index: 1000;
        animation: slideIn 0.3s ease;
    `;
    
    document.body.appendChild(notification);
    
    // Remove after 3 seconds
    setTimeout(() => {
        notification.style.animation = 'slideOut 0.3s ease';
        setTimeout(() => notification.remove(), 300);
    }, 3000);
}

// Add CSS animations
const style = document.createElement('style');
style.textContent = `
    @keyframes slideIn {
        from {
            opacity: 0;
            transform: translateX(100px);
        }
        to {
            opacity: 1;
            transform: translateX(0);
        }
    }
    
    @keyframes slideOut {
        from {
            opacity: 1;
            transform: translateX(0);
        }
        to {
            opacity: 0;
            transform: translateX(100px);
        }
    }
`;
document.head.appendChild(style);
