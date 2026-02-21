"""
AI-SafeNet Starter - Flask app for Real vs AI Face & Text Detection
"""
import os
import sys
import warnings
warnings.filterwarnings("ignore", category=FutureWarning, module=".*np\\.object.*")
import random
from flask import Flask, jsonify, render_template, request, redirect, url_for, send_from_directory

# Ensure project root is on path so "utils" and "models" resolve when run from any directory
_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload
app.config['UPLOAD_FOLDER'] = os.path.join(_PROJECT_ROOT, 'static', 'uploads')
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

DATASET_DIR = os.path.join(_PROJECT_ROOT, 'dataset')
REAL_DIR = os.path.join(DATASET_DIR, 'real_faces')
AI_DIR = os.path.join(DATASET_DIR, 'ai_faces')
MODEL_PATH = os.path.join(_PROJECT_ROOT, 'models', 'ai_face_detector.keras')


def get_detector():
    """Lazy-load the image detector (returns None if model not trained)."""
    if not os.path.exists(MODEL_PATH):
        return None
    try:
        from utils.image_detector import get_detector as _get_detector
        return _get_detector(model_path=MODEL_PATH)
    except Exception as e:
        print(f"[AI-SafeNet] Image model failed to load: {e}", file=sys.stderr)
        return None


def get_sample_images():
    """Get one sample image filename from real and one from AI folder."""
    real_sample = None
    ai_sample = None
    if os.path.isdir(REAL_DIR):
        files = [f for f in os.listdir(REAL_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if files:
            real_sample = random.choice(files)
    if os.path.isdir(AI_DIR):
        files = [f for f in os.listdir(AI_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if files:
            ai_sample = random.choice(files)
    return real_sample, ai_sample


@app.route('/')
def index():
    detector = get_detector()
    real_sample, ai_sample = get_sample_images()
    return render_template(
        'index.html',
        model_ready=detector is not None,
        sample_real=real_sample,
        sample_ai=ai_sample,
    )


@app.route('/dataset/<subdir>/<path:filename>')
def serve_dataset(subdir, filename):
    """Serve images from dataset folder (real_faces or ai_faces)."""
    if subdir not in ('real_faces', 'ai_faces'):
        return "Not found", 404
    folder = os.path.join(DATASET_DIR, subdir)
    if not os.path.isfile(os.path.join(folder, filename)):
        return "Not found", 404
    return send_from_directory(folder, filename)


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    detector = get_detector()
    if detector is None:
        return render_template(
            'result.html',
            error='Model not trained yet. Run: python train_model.py',
            model_ready=False,
        )

    # GET with sample=real or sample=ai
    if request.method == 'GET':
        sample = request.args.get('sample')
        if sample == 'real':
            real_sample, _ = get_sample_images()
            if not real_sample:
                return render_template('result.html', error='No real sample image found.', model_ready=True)
            image_path = os.path.join(REAL_DIR, real_sample)
            image_url = url_for('serve_dataset', subdir='real_faces', filename=real_sample)
        elif sample == 'ai':
            _, ai_sample = get_sample_images()
            if not ai_sample:
                return render_template('result.html', error='No AI sample image found.', model_ready=True)
            image_path = os.path.join(AI_DIR, ai_sample)
            image_url = url_for('serve_dataset', subdir='ai_faces', filename=ai_sample)
        else:
            return redirect(url_for('index'))
        try:
            result = detector.predict(image_path=image_path)
            return render_template(
                'result.html',
                result=result,
                image_url=image_url,
                model_ready=True,
            )
        except Exception as e:
            return render_template('result.html', error=str(e), model_ready=True)

    # POST: file upload
    if 'image' not in request.files:
        return redirect(request.referrer or url_for('index'))
    file = request.files['image']
    if file.filename == '':
        return redirect(request.referrer or url_for('index'))
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        return render_template('result.html', error='Please upload a PNG or JPG image.', model_ready=True)

    try:
        image_bytes = file.read()
        result = detector.predict(image_bytes=image_bytes)
        # Save upload to show on result page
        safe_name = f"upload_{os.urandom(8).hex()}{os.path.splitext(file.filename)[1]}"
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], safe_name)
        with open(save_path, 'wb') as f:
            f.write(image_bytes)
        image_url = url_for('serve_upload', filename=safe_name)
        return render_template(
            'result.html',
            result=result,
            image_url=image_url,
            model_ready=True,
        )
    except Exception as e:
        return render_template('result.html', error=str(e), model_ready=True)


@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    """JSON API for image analysis (for Next.js webapp or other clients)."""
    detector = get_detector()
    if detector is None:
        return jsonify({'error': 'Model not trained yet'}), 503
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400
    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'No image selected'}), 400
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        return jsonify({'error': 'Please upload a PNG or JPG image'}), 400
    try:
        image_bytes = file.read()
        result = detector.predict(image_bytes=image_bytes)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

    # Map to webapp format: aiGeneratedProbability (0-100), confidence (Low/Medium/High), explanation
    conf = result['confidence']
    if conf < 0.65:
        confidence_label = 'Low'
    elif conf < 0.85:
        confidence_label = 'Medium'
    else:
        confidence_label = 'High'
    ai_pct = round(result['ai_probability'] * 100)
    if result['is_ai_generated']:
        explanation = f"This image is likely AI-generated ({ai_pct}% probability). Consider verifying the source."
    else:
        explanation = f"This image appears to be real ({100 - ai_pct}% probability)."
    return jsonify({
        'aiGeneratedProbability': ai_pct,
        'confidence': confidence_label,
        'explanation': explanation,
    })


@app.route('/uploads/<path:filename>')
def serve_upload(filename):
    """Serve uploaded image from static/uploads."""
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/api/analyze-text', methods=['POST'])
def api_analyze_text():
    """JSON API for text analysis (for Next.js webapp or other clients)."""
    if not request.is_json:
        return jsonify({'error': 'Content-Type must be application/json'}), 400
    data = request.get_json(silent=True) or {}
    text = (data.get('text') or '').strip()
    if not text:
        return jsonify({'error': 'Missing or empty text'}), 400
    try:
        from utils.text_detector import predict_text
        result = predict_text(text)
    except ImportError as e:
        print(f"[AI-SafeNet] Text detector not available: {e}", file=sys.stderr)
        return jsonify({
            'error': 'Text analysis unavailable. Install: pip install transformers torch'
        }), 503
    except Exception as e:
        print(f"[AI-SafeNet] Text analysis failed: {e}", file=sys.stderr)
        return jsonify({'error': str(e)}), 500
    if result.get('error'):
        return jsonify({'error': result['error']}), 400
    # Map to webapp shape: prediction, confidence, aiProbability, humanProbability, explanation
    pred = result.get('prediction', 'Unknown')
    conf = result.get('confidence', 0.5)
    ai_p = result.get('ai_probability', 0.5)
    human_p = result.get('human_probability', 0.5)
    if pred not in ('Human', 'AI Generated'):
        pred = 'Human'
    explanation = f"This text is likely {pred.lower()} (confidence: {conf:.0%})."
    return jsonify({
        'prediction': pred,
        'confidence': conf,
        'aiProbability': ai_p,
        'humanProbability': human_p,
        'explanation': explanation,
    })


@app.route('/predict_text', methods=['POST'])
def predict_text_route():
    """Predict whether pasted text is AI-generated or human-written."""
    text = request.form.get('text', '').strip()
    if not text:
        return render_template(
            'result_text.html',
            error='Please enter some text to check.',
        )
    try:
        from utils.text_detector import predict_text
        result = predict_text(text)
        if result.get('error'):
            return render_template('result_text.html', error=result['error'])
        # Preview: first 400 chars
        text_preview = text[:400] + ('...' if len(text) > 400 else '')
        return render_template(
            'result_text.html',
            result=result,
            text_preview=text_preview,
        )
    except ImportError as e:
        print(f"[AI-SafeNet] Text detector not available: {e}", file=sys.stderr)
        return render_template(
            'result_text.html',
            error='Text analysis unavailable. Install: pip install transformers torch',
        )
    except Exception as e:
        print(f"[AI-SafeNet] Text analysis failed: {e}", file=sys.stderr)
        return render_template(
            'result_text.html',
            error='Text detection failed: ' + str(e),
        )


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
