import gradio_script
try:
    text, img = gradio_script.predict_churn(600, 'France', 'Male', 35, 5, 0.0, 1, 'Yes', 'Yes', 50000.0)
    print("SUCCESS")
except Exception as e:
    import traceback
    traceback.print_exc()
