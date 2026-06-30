Write-Host "Setting up DAAF Environment..." -ForegroundColor Cyan

# Install Python dependencies
Write-Host "Installing dependencies from requirements.txt..." -ForegroundColor Yellow
pip install -r requirements.txt

# Download spaCy model
Write-Host "Downloading spaCy English model (en_core_web_sm)..." -ForegroundColor Yellow
python -m spacy download en_core_web_sm

Write-Host "Setup Complete!" -ForegroundColor Green
