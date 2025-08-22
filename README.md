# Insurance Chatbot with Damage Detection

This is an AI-powered insurance chatbot that can:
- Calculate insurance premiums based on vehicle details
- Analyze damage from uploaded images
- Estimate claim amounts
- Store chat history and claims in a database

## Features

- Modern chat interface with image upload capability
- AI-powered damage detection using PyTorch
- Premium calculation based on vehicle type and age
- SQLite database for storing chat history and claims
- RESTful API backend using Flask

## Setup

1. Install Python dependencies:
```bash
pip install -r requirements.txt
```

2. Create necessary directories:
```bash
mkdir -p static/uploads
```

3. Run the Flask application:
```bash
python app.py
```

4. Open your browser and navigate to:
```
http://localhost:5000
```

## Usage

1. **Calculating Insurance Premium**
   - Type a message like "I want to insure my car from 2020"
   - The bot will calculate and display the estimated premium

2. **Damage Assessment**
   - Click "Upload Image" to select a damage photo
   - The bot will analyze the image and provide an estimated claim amount

## Project Structure

```
insurance-bot/
├── app.py              # Flask backend
├── model.py            # PyTorch damage detection model
├── requirements.txt    # Python dependencies
├── static/
│   └── uploads/       # Uploaded images
├── templates/
│   └── index.html     # Frontend interface
└── insurance.db       # SQLite database
```

## Technical Details

- Frontend: HTML + TailwindCSS
- Backend: Flask (Python)
- Database: SQLite
- ML Model: PyTorch (ResNet18)
- Image Processing: Pillow

## Notes

- The damage detection model is currently using a pre-trained ResNet18 model
- For production use, you should:
  - Train the model on a dataset of damaged vehicles
  - Implement proper error handling
  - Add user authentication
  - Use a production-grade database
  - Add proper logging and monitoring 