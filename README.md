# EduPredict AI - Student Performance Detection System
AI components (written from scratch with NumPy): Softmax Regression + Neural Network, combined by soft voting.
```
pip install -r requirements.txt
python -m streamlit run app.py
```
- `model.py`: data, Softmax Regression, Neural Network, ensemble, evaluation, record saving
- `app.py`: user interface
- `student_records.csv`: 50 pre-saved students (new predictions are added automatically)
- `training_data.csv`: 5000 sample students (school & college factors) used for training/testing
