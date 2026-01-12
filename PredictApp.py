import os
import io
import json
import numpy as np
from flask import Flask, request, render_template, jsonify

# 复用现有脚本中的能力
import FeatureExtraction as fe
import FinalModelTest as fmt


app = Flask(__name__)


# 懒加载：首次请求时加载训练好的最终模型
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
	"""将FASTA文本转换为 [(name, seq)] 列表。若无名称，自动生成。"""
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

	# 若用户仅提供纯序列无">"头，做单条输入兼容
	if not sequences:
		pure = "".join([l.strip() for l in lines if l.strip()])
		if pure:
			sequences = [("seq_1", pure)]
	return sequences


def sequences_to_embeddings(sequences):
	"""将 [(name, seq)] 序列列表转换为特征矩阵和名称数组。"""
	emb_list = []
	name_list = []
	for name, seq in sequences:
		try:
			emb = fe.get_nt_embeddings(seq)
			emb_list.append(emb)
			name_list.append(name)
		except Exception as e:
			# 跳过异常序列
			print(f"Sequence {name} failed: {e}")
	if not emb_list:
		raise ValueError("未能从输入中提取到有效特征，请检查序列格式与内容。")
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
	# 加载模型
	ensure_model_loaded()

	# 解析输入：文本或文件
	input_text = request.form.get("sequence_text", "").strip()
	upload = request.files.get("sequence_file")

	content = ""
	if upload and upload.filename:
		content = upload.stream.read().decode("utf-8", errors="ignore")
	elif input_text:
		content = input_text
	else:
		return jsonify({"error": "请粘贴序列或上传文件"}), 400

	# 将内容解析为序列列表
	seqs = fasta_to_list(content)
	# 特征提取
	X, names = sequences_to_embeddings(seqs)
	
	# 预测
	y_pred, ensemble_proba, mlpc_proba, keras_proba = fmt.final_model_predict(
		_MODEL_CACHE["mlpc_model"],
		_MODEL_CACHE["keras_model"],
		_MODEL_CACHE["weights"],
		_MODEL_CACHE["scaler"],
		X,
	)

	# 组织结果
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

	# 网页渲染
	return render_template(
		"index.html",
		results=results,
		model_info=_MODEL_CACHE["model_info"],
		cv_metrics=_MODEL_CACHE["cv_metrics"],
	)


if __name__ == "__main__":
	import socket
	# 获取本机IP地址
	def get_local_ip():
		try:
			# 连接到一个远程地址来获取本机IP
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
	print("🚀 Flask应用已启动！")
	print("="*60)
	print(f"📍 本地访问:     http://127.0.0.1:{port}")
	print(f"📍 局域网访问:   http://{local_ip}:{port}")
	print(f"📍 调试模式:     {'开启' if debug_mode else '关闭'}")
	print("="*60)
	print("\n💡 提示: 按 Ctrl+C 停止服务器\n")
	
	app.run(host="0.0.0.0", port=port, debug=debug_mode)


