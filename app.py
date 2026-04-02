import os
from flask import Flask, request, send_file, render_template_string
import whisper
from better_profanity import profanity
import soundfile as sf
import numpy as np

app = Flask(__name__)

# ------------------ Folders ------------------
UPLOAD_FOLDER = "uploads"
CLEANED_FOLDER = "cleaned"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CLEANED_FOLDER, exist_ok=True)

# ------------------ Load Models ------------------
model = whisper.load_model("small")
profanity.load_censor_words()

# ------------------ Homepage ------------------
@app.route("/", methods=["GET"])
def index():
    return render_template_string("""
    <!doctype html>
    <title>Profanity Removal</title>
    <h1>Upload Audio for Profanity Removal</h1>
    <form method=post enctype=multipart/form-data action="/upload">
      <input type=file name=file required>
      <input type=submit value="Upload & Clean">
    </form>
    """)

# ------------------ Upload & Clean ------------------
@app.route("/upload", methods=["POST"])
def upload_audio():
    file = request.files["file"]
    filename = file.filename
    input_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(input_path)

    # Step 1: Transcribe with word timestamps
    result = model.transcribe(input_path, word_timestamps=True)

    # Step 2: Identify profane words timestamps
    mute_segments = []
    for segment in result["segments"]:
        for word in segment["words"]:
            if profanity.contains_profanity(word["word"]):
                mute_segments.append((word["start"], word["end"]))

    # Step 3: Load audio with soundfile
    data, samplerate = sf.read(input_path)

    # If mono, make it 2D for easier indexing
    if len(data.shape) == 1:
        data = data[:, np.newaxis]

    # Step 4: Mute the profane segments
    for start, end in mute_segments:
        start_idx = int(start * samplerate)
        end_idx = int(end * samplerate)
        data[start_idx:end_idx, :] = 0  # set to silence

    # Step 5: Save cleaned audio
    output_filename = "cleaned_" + os.path.splitext(filename)[0] + ".wav"
    output_path = os.path.join(CLEANED_FOLDER, output_filename)
    sf.write(output_path, data, samplerate)

    return send_file(output_path, as_attachment=True)

# ------------------ Run Flask ------------------
if __name__ == "__main__":
    app.run(debug=True)
