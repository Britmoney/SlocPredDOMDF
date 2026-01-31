import os
import io
import json
import numpy as np
from flask import Flask, request, render_template, jsonify

import FeatureExtraction as fe
import FinalModelTest as fmt


app = Flask(__name__)


_MODEL_CACHE = {
	"mlpc_model": None,
	"keras_model": None,
	"scaler": None,
	"weights": None,
	"model_info": None,
	"cv_metrics": None,
}


def ensure_model_loaded(model_dir: str = "Trained_Models/Final_MLPC_Keras_DEAP_Model"):
	if _MODEL_CACHE["mlpc_model"] is None:
		(
			_MODEL_CACHE["mlpc_model"],
			_MODEL_CACHE["keras_model"],
			_MODEL_CACHE["scaler"],
			_MODEL_CACHE["weights"],
			_MODEL_CACHE["model_info"],
			_MODEL_CACHE["cv_metrics"],
		) = fmt.load_final_model(model_dir)


def fasta_to_list(fasta_text: str):
	"""Convert FASTA text to [(name, seq)] list. Auto-generate names if not provided."""
	sequences = []
	current_name = None
	current_seq = []
	lines = fasta_text.splitlines()
	for line in lines:
		line = line.strip()
		if not line:
			continue
		if line.startswith(">"):
			if current_name is not None:
				sequences.append((current_name, "".join(current_seq)))
			current_name = line[1:] or f"seq_{len(sequences)+1}"
			current_seq = []
		else:
			current_seq.append(line)
	if current_name is not None:
		sequences.append((current_name, "".join(current_seq)))

	if not sequences:
		pure = "".join([l.strip() for l in lines if l.strip()])
		if pure:
			sequences = [("seq_1", pure)]
	return sequences


def sequences_to_embeddings(sequences):
	"""Convert [(name, seq)] sequence list to feature matrix and name array."""
	emb_list = []
	name_list = []
	for name, seq in sequences:
		try:
			emb = fe.get_nt_embeddings(seq)
			emb_list.append(emb)
			name_list.append(name)
		except Exception as e:
			print(f"Sequence {name} failed: {e}")
	if not emb_list:
		raise ValueError("Failed to extract valid features from input. Please check sequence format and content.")
	X = np.array(emb_list)
	X = X.reshape(X.shape[0], -1)
	return X, name_list


@app.route("/", methods=["GET"]) 
def index():
	return render_template("home.html")


@app.route("/contact", methods=["GET"]) 
def contact():
    return render_template("contact.html")


@app.route("/predict", methods=["GET"]) 
def predict_page():
	return render_template("index.html")


@app.route("/predict", methods=["POST"]) 
def predict_submit():
	ensure_model_loaded()

	input_text = request.form.get("sequence_text", "").strip()
	upload = request.files.get("sequence_file")

	content = ""
	if upload and upload.filename:
		content = upload.stream.read().decode("utf-8", errors="ignore")
	elif input_text:
		content = input_text
	else:
		return jsonify({"error": "Please paste a sequence or upload a file"}), 400

	seqs = fasta_to_list(content)
	X, names = sequences_to_embeddings(seqs)
	
	y_pred, ensemble_proba, mlpc_proba, keras_proba = fmt.final_model_predict(
		_MODEL_CACHE["mlpc_model"],
		_MODEL_CACHE["keras_model"],
		_MODEL_CACHE["weights"],
		_MODEL_CACHE["scaler"],
		X,
	)

	results = []
	for i, name in enumerate(names):
		probs = ensemble_proba[i].tolist()
		labels = y_pred[i].tolist()
		best_idx = int(np.argmax(ensemble_proba[i]))
		best_score = float(np.max(ensemble_proba[i]))
		results.append({
			"name": name,
			"labels": labels,
			"probabilities": probs,
			"best_index": best_idx,
			"best_score": best_score,
		})

	return render_template(
		"index.html",
		results=results,
		model_info=_MODEL_CACHE["model_info"],
		cv_metrics=_MODEL_CACHE["cv_metrics"],
	)


if __name__ == "__main__":
	import socket
	def get_local_ip():
		try:
			s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
			s.connect(("8.8.8.8", 80))
			ip = s.getsockname()[0]
			s.close()
			return ip
		except:
			return "127.0.0.1"
	
	port = int(os.environ.get("PORT", 5000))
	debug_mode = os.environ.get("FLASK_DEBUG", "True").lower() == "true"
	local_ip = get_local_ip()
	
	print("\n" + "="*60)
	print("Flask application started!")
	print("="*60)
	print(f"Local access:     http://127.0.0.1:{port}")
	print(f"LAN access:       http://{local_ip}:{port}")
	print(f"Debug mode:       {'enabled' if debug_mode else 'disabled'}")
	print("="*60)
	print("\nTip: Press Ctrl+C to stop the server\n")
	
	app.run(host="0.0.0.0", port=port, debug=debug_mode)
