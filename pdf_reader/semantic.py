"""多言語MiniLMで、言い回しが違う文章も意味の近さで探します。

通信するのは利用者がボタンでモデルを追加するときだけです。
PDF・質問・検索用の数値（ベクトル）は外部に送りません。
"""
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.request import urlopen

import numpy as np

FOLDER = Path(__file__).resolve().parent / "models"
MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
WEIGHTS = "onnx/model_quint8_avx2.onnx"
FILES = {
    WEIGHTS: "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f",
    "tokenizer.json": "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8",
}
install_lock = Lock()


def local_path(name):
    return FOLDER / Path(name).name


def ready():
    return all(local_path(name).is_file() for name in FILES)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            value.update(part)
    return value.hexdigest()


def install():
    """途中で中断しても不完全なファイルを使わないよう、照合後に移動します。"""
    with install_lock:
        FOLDER.mkdir(exist_ok=True)
        for name, expected in FILES.items():
            target = local_path(name)
            if target.exists() and digest(target) == expected:
                continue
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with NamedTemporaryFile(dir=FOLDER, delete=False) as tmp:
                temp = Path(tmp.name)
            try:
                with urlopen(url, timeout=120) as response, temp.open("wb") as f:
                    for part in iter(lambda: response.read(1024 * 1024), b""):
                        f.write(part)
                if digest(temp) != expected:
                    raise ValueError("モデルの内容を確認できませんでした。")
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)


class Encoder:
    """同じモデルで資料と質問を384個の数値に変換します。"""
    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        if not all(digest(local_path(k)) == h for k, h in FILES.items()):
            raise ValueError("モデルを再取得してください。")
        self.tokenizer = Tokenizer.from_file(str(local_path("tokenizer.json")))
        self.tokenizer.enable_truncation(max_length=128)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.model = ort.InferenceSession(str(local_path(WEIGHTS)), options,
                                          providers=["CPUExecutionProvider"])

    def encode(self, texts):
        # 長さの近いものをまとめると、短い文に加える空白の計算を減らせます。
        order = sorted(range(len(texts)), key=lambda n: len(texts[n]))
        result = np.empty((len(texts), 384), dtype=np.float32)
        for start in range(0, len(order), 24):
            ids = order[start:start + 24]
            batch = self.tokenizer.encode_batch([texts[i] for i in ids])
            tokens = np.asarray([t.ids for t in batch], dtype=np.int64)
            mask = np.asarray([t.attention_mask for t in batch], dtype=np.int64)
            hidden, = self.model.run(None, {
                "input_ids": tokens, "attention_mask": mask,
                "token_type_ids": np.zeros_like(tokens)
            })
            # 空白を除いて平均し、長さを1にそろえてから内積で比較します。
            vectors = (hidden * mask[:, :, None].astype(np.float32)).sum(axis=1)
            result[ids] = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
        return result


def document_text(chunk):
    return (chunk["title"] + "\n" + chunk["text"]).strip()
