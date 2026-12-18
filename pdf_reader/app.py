"""PDF読み取りアプリの起動と画面操作。

【全体の流れ】
    start.cmd → 実行環境を確認 → このPCのブラウザで index.html を開く
      ↓ 「PDFを選ぶ」
    save_uploaded_pdf が原本のコピーを input に保存
      ↓ 「読み取り開始」
    start_reading が pdf_reader.py の extract_pdf を呼ぶ
      ↓
    画面に進捗を表示 → 結果を output から読み、原文と並べて表示

      ↓ 「資料とチャット」
    chunks.py が質問に関連する抜粋を探し、出典を画面に返す

【このコードで使う用語】
    index    資料を検索するための索引。どの抜粋がどのページにあるかを保持する。
    state    現在選んでいるPDF、処理の進み具合、終了した結果をまとめたもの。
    GET      ページの画像や進捗など、すでにある情報を画面から取りに来る操作。
    POST     PDFを選ぶ、開始する、中止するなど、アプリの状態を変える操作。
    worker   読み取り中も画面を操作できるように、別の処理として実行する関数。

【コードのたどり方】
    起動方法は第6章の main、ボタンから先の流れは第5章の do_POST を参照。
    例として「読み取り開始」は /api/start を通って第3章の start_reading に進む。
"""
from __future__ import annotations

import argparse
import io
import importlib.util
import json
import os
import subprocess
import sys
import venv
import shutil
import secrets
import threading
import webbrowser
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse


# ============================================================
# 1. 基本設定と実行環境の準備
# ============================================================


ROOT = Path(__file__).resolve().parent
MAX_PDF_BYTES = 200 * 1024 * 1024

# 本文、ページ画像、画像の加工、PDFのページ情報、図形の計算に使う。
PACKAGES = [
    'pdfplumber==0.11.10',
    'pypdfium2==5.13.0',
    'Pillow==12.3.0',
    'pypdf==6.18.0',
    'numpy>=1.26,<3',
    'pykakasi>=2.3,<3',
    'onnxruntime>=1.20,<2',
    'tokenizers>=0.21,<0.24',
]


def install_vision_model():
    """start.cmd --setup-vision を実行した場合だけ、画像モデルを取得します。"""
    program = shutil.which("ollama")
    if not program:
        program = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/Ollama/ollama.exe"
        if not program.is_file():
            raise SystemExit("Ollama が見つかりません。インストールしてから再実行してください。")
    print("画像モデル qwen3-vl:2b を取得します（約1.9GB）。PDFは送信されません。")
    if input("ダウンロードを開始するには Y を入力してください。 ").strip().lower() == "y":
        subprocess.run([str(program), "pull", "qwen3-vl:2b"], check=True)
    print("通常の読み取りは start.cmd で起動できます。")


def prepare_runtime():
    """未導入の部品があるときだけ、専用のPython環境を作って起動し直します。"""
    try:
        import pdfplumber, pypdfium2, PIL, pypdf, numpy
        # 推論用のDLLは意味検索を使うときだけ読み込む。
        if all(importlib.util.find_spec(name) for name in ("pykakasi", "onnxruntime", "tokenizers")):
            return
    except ImportError:
        pass

    folder = ROOT / ".venv"
    python = folder / "Scripts" / "python.exe"
    if not python.exists():
        print("このアプリ用の実行環境を準備しています。", flush=True)
        venv.EnvBuilder(with_pip=True).create(folder)
    check = subprocess.run(
        [str(python), "-c", "import pdfplumber, pypdfium2, PIL, pypdf, numpy, importlib.util; "
         "assert all(importlib.util.find_spec(x) for x in ('pykakasi','onnxruntime','tokenizers'))"],
        capture_output=True,
    )
    if check.returncode:
        print("初回の準備で必要な部品をダウンロードします。", flush=True)
        subprocess.run([str(python), "-m", "pip", "install", *PACKAGES], check=True)
    if Path(sys.executable).resolve() == python.resolve():
        raise SystemExit("部品を準備しました。start.cmd からもう一度起動してください。")
    raise SystemExit(subprocess.call([str(python), "-B", str(ROOT / "app.py"), *sys.argv[1:]]))


if __name__ == "__main__":
    if sys.argv[1:] == ["--setup-vision"]:
        install_vision_model()
        raise SystemExit(0)
    prepare_runtime()

# 必要な部品がそろってから、読み取りの処理を読み込みます。
from pdf_reader import WARNING_LABELS, ExtractionCancelled, extract_pdf, file_hash
import semantic
from answers import continue_question
from chunks import METHODS, KeywordIndex, answer_question, json_lines
from images import local_models, render_page, ocr_status, local_vision_models


# ============================================================
# 2. 選択したPDF、進捗、前回の結果を管理する
# ============================================================


class ReviewState:
    """画面と読み取り処理の両方が参照する状態。更新時はロックで順番を守る。"""

    def __init__(self, source=None, result=None):
        """選択PDF・進捗・結果を覚える状態を初期化します。"""
        self.token = secrets.token_urlsafe(32)
        self.source = Path(source).resolve() if source else None
        self.source_name = self.source.name if self.source else ""
        self.result = None
        self.records = {}
        self.index = None
        self.summary = None
        self.status = "idle"
        self.message = "PDFを選んで、読み取りを開始してください。"
        self.done = 0
        self.total = 0
        self.lock = threading.RLock()
        self.stop = threading.Event()
        if result:
            self.load_result(Path(result))

    def load_result(self, result):
        """保存済み結果を読み込み、原本PDFのハッシュを照合して画面の状態を更新します。"""
        summary = json.loads((result / "summary.json").read_text(encoding="utf-8"))
        records = json.loads((result / "pages.json").read_text(encoding="utf-8"))
        if self.source and file_hash(self.source) != summary["source_sha256"]:
            raise ValueError("原文PDFと抽出結果が一致しません。")
        # 過去に保存した資料も、現在の分割ルールで索引を作り直す。
        index = KeywordIndex(records)
        with self.lock:
            self.index = index
            self.result, self.summary = result, summary
            self.records = {r["pdf_page"]: r for r in records}
            self.status = "done"
            self.done = self.total = len(records)
            self.message = f"{len(records)}ページの結果を表示しています。"

    def load_previous(self):
        """同じ内容のPDFについて、最後に完了した読み取り結果を開きます。"""
        if not self.source:
            raise ValueError("先にPDFを選んでください。")
        digest = file_hash(self.source)
        folders = sorted((ROOT / "output").glob("*/summary.json"),
                         key=lambda p: p.stat().st_mtime, reverse=True)
        for summary_file in folders:
            try:
                summary = json.loads(summary_file.read_text(encoding="utf-8"))
                if summary.get("source_sha256") == digest:
                    self.load_result(summary_file.parent)
                    return
            except (OSError, ValueError, KeyError, TypeError):
                continue
        raise ValueError("このPDFの保存結果がありません。初めてのときは「読み取り開始」を押してください。")

    def info(self):
        """画面に伝える進捗やページ一覧を辞書で返します。"""
        with self.lock:
            return {
                "status": self.status,
                "message": self.message,
                "done": self.done,
                "total": self.total,
                "source_name": self.source_name,
                "has_pdf": self.source is not None,
                "pages": list(self.records),
                "summary": self.summary,
                "warning_labels": WARNING_LABELS,
            }


# ============================================================
# 3. PDFのコピーを保存し、読み取りを開始する
# ============================================================


def save_uploaded_pdf(state: ReviewState, body: bytes, raw_name: str) -> None:
    """選んだPDFを専用フォルダーに保存し、前の資料の表示内容をリセットする。"""
    if b"%PDF-" not in body[:1024]:
        raise ValueError("PDFファイルを選んでください。")

    # フォルダー部分と、Windowsのファイル名に使えない文字を取り除く。
    name = Path(unquote(raw_name).replace("\\", "/")).name
    name = (
        "".join(
            c for c in name if c not in '<>:"|?*' and ord(c) >= 32
        ).strip(". ")
        or "document.pdf"
    )
    if not name.lower().endswith(".pdf"):
        name = "document.pdf"
    folder = ROOT / "input" / secrets.token_hex(8)
    folder.mkdir(parents=True)
    source = folder / name
    source.write_bytes(body)
    state.source, state.source_name = source, name
    state.records, state.summary, state.result = {}, None, None
    state.index = None
    state.status, state.message = (
        "idle",
        "PDFを選択しました。読み取りを開始できます。",
    )


def start_reading(state: ReviewState, data: dict) -> None:
    """入力内容を確認し、画面からの中止を受け付けながらPDFを読み取る。"""
    if not state.source:
        raise ValueError("先にPDFを選んでください。")
    source = state.source
    pages = data.get("pages", "all")
    profile = data.get("profile", "standard")
    tables = bool(data.get("tables", True))
    charts = bool(data.get("charts", True))
    vision_model = data.get("vision_model") or None
    if vision_model is not None and (
        not isinstance(vision_model, str) or len(vision_model) > 200
    ):
        raise ValueError("画像AIモデルを確認してください。")
    if not isinstance(pages, str) or len(pages) > 2000:
        raise ValueError("ページ指定を確認してください。")

    # 前回の中止要求や進捗は今回の読み取りに持ち越さない。
    state.stop.clear()
    state.status, state.message = "running", "PDFを確認しています…"
    state.done = state.total = 0
    state.records, state.summary, state.result = {}, None, None
    state.index = None

    def progress(n, total, message):
        """処理済みページ数と表示メッセージを更新します。"""
        with state.lock:
            state.done, state.total, state.message = (
                n,
                total,
                message,
            )

    def worker():
        """画面を止めずに読み取りを実行し、完了・中止・失敗を状態に反映します。"""
        try:
            out, _ = extract_pdf(
                source,
                ROOT / "output",
                pages,
                profile,
                tables,
                progress=progress,
                cancelled=state.stop.is_set,
                charts=charts,
                vision_model=vision_model,
            )
            state.load_result(out)
        except Exception as exc:
            with state.lock:
                state.status = (
                    "cancelled"
                    if isinstance(exc, ExtractionCancelled)
                    else "error"
                )
                state.message = str(exc)

    threading.Thread(target=worker, daemon=True).start()


# ============================================================
# 4. 資料の検索と質問への回答
# ============================================================


def search_chunks(state: ReviewState, data: dict) -> dict:
    """入力が空なら表示中のページの抜粋を、入力があれば資料全体の検索結果を返す。"""
    mode = data.get("method", "C")
    query = data.get("query", "")
    offset = data.get("offset", 0)
    if state.index is None:
        raise ValueError("先にPDFを読み取ってください。")
    if mode not in METHODS or not isinstance(query, str) or len(query) > 200:
        raise ValueError("分割方式またはキーワードを確認してください。")
    if type(offset) is not int or offset < 0:
        raise ValueError("表示位置が正しくありません。")

    page = None if query.strip() else int(data["page"])
    return state.index.find(mode, query, page, offset=offset)


def ask_document(state: ReviewState, data: dict) -> dict:
    """質問を受け取った時点の資料を使う。回答待ちの間も別のページを開ける。"""
    method = data.get("method", "C")
    model = data.get("model", "")
    question = data.get("question", "")
    if method not in METHODS or not isinstance(question, str) or not 1 <= len(question.strip()) <= 400:
        raise ValueError("質問とモデルの指定を確認してください。")
    if not isinstance(model, str) or len(model) > 200:
        raise ValueError("質問とモデルの指定を確認してください。")

    with state.lock:
        index = state.index
    if index is None:
        raise ValueError("先に資料を読み取ってください。")
    previous = data.get("previous", "")
    if not isinstance(previous, str) or len(previous) > 400:
        raise ValueError("直前の質問を確認してください。")
    question = continue_question(previous, question)
    return answer_question(index, method, question, model)


# ============================================================
# 5. ブラウザからの依頼を受け付ける
# ============================================================


def handler_for(state):
    """指定された状態を共有する、画面の依頼受付クラスを作って返します。"""

    class Handler(BaseHTTPRequestHandler):
        """ブラウザからの依頼を、その内容に合った処理に振り分ける。"""

        def log_message(self, *_):
            """標準のアクセスログ出力を抑えます。"""
            pass

        def send_data(
            self,
            data,
            mime="application/json; charset=utf-8",
            status=200,
            download=None,
        ):
            """データの種類と安全用ヘッダーを付けて、画面へ返します。"""
            # 画面ファイル内のスクリプトとスタイルだけを一時的な識別子で許可します。
            nonce = secrets.token_urlsafe(24)
            if mime.startswith("text/html"):
                data = data.replace(b"__APP_NONCE__", nonce.encode("ascii"))
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                f"default-src 'self'; script-src 'nonce-{nonce}'; style-src 'nonce-{nonce}'; img-src 'self' blob:; object-src 'none'; frame-ancestors 'none'",
            )
            if download:
                self.send_header(
                    "Content-Disposition", f'attachment; filename="{download}"'
                )
            try:
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # ページ切り替えや画面を閉じた際、ブラウザが前の画像の受信を中止する場合があります。
                pass

        def json(self, data, status=200):
            """辞書をJSONに変換して画面へ返します。"""
            self.send_data(
                json.dumps(data, ensure_ascii=False).encode("utf-8"), status=status
            )

        def authorized(self):
            """起動時の専用トークンと送信元を確認し、この画面からの操作かを判定します。"""
            supplied = self.headers.get("X-Reader-Token", "")
            if not secrets.compare_digest(supplied, state.token):
                self.json({"error": "起動時の画面から開き直してください。"}, 403)
                return False
            origin = self.headers.get("Origin")
            expected = f"http://127.0.0.1:{self.server.server_port}"
            if origin and origin != expected:
                self.json({"error": "別のサイトからの操作は受け付けません。"}, 403)
                return False
            return True

        def do_GET(self):
            """表示・進捗・ページ画像・ダウンロードなど、取得の依頼を処理します。"""
            parsed = urlparse(self.path)
            route = parsed.path
            if route == "/":
                self.send_data((ROOT / "index.html").read_bytes(), "text/html; charset=utf-8")
                return
            if not self.authorized():
                return
            try:
                params = parse_qs(parsed.query)
                if route == "/api/status":
                    self.json(state.info())
                elif route == "/api/environment":
                    self.json({"ocr": ocr_status(), "vision": local_vision_models()})
                elif route == "/api/search-model":
                    self.json({"ready": semantic.ready()})
                elif route == "/api/text-models":
                    self.json(local_models("completion"))
                elif route == "/api/page":
                    page = int(params.get("page", ["0"])[0])
                    with state.lock:
                        record = state.records.get(page)
                    if record is None:
                        self.json({"error": "対象ページがありません。"}, 404)
                    else:
                        self.json(record)
                elif route == "/api/preview":
                    page = int(params.get("page", ["0"])[0])
                    with state.lock:
                        source = state.source
                        allowed = page in state.records
                    if not source or not allowed:
                        self.json(
                            {"error": "元のPDFを選び、読み取りを実行してください。"},
                            404,
                        )
                        return
                    image = render_page(source, page, 1.6)
                    try:
                        buffer = io.BytesIO()
                        image.save(buffer, format="PNG")
                        data = buffer.getvalue()
                    finally:
                        image.close()
                    self.send_data(data, "image/png")
                elif route == "/api/download":
                    name = params.get("name", [""])[0]
                    index = state.index
                    # 古い結果フォルダーを変更せず、現在の抜粋を保存できるようにする。
                    chunk_files = {f"chunks_{mode}.jsonl": mode for mode in METHODS}
                    if index and name in chunk_files:
                        mode = chunk_files[name]
                        data = json_lines(index.chunks[mode])
                        self.send_data(data, "application/octet-stream", download=name)
                        return
                    if (
                        name
                        not in {
                            "pages.json",
                            "pages.jsonl",
                            "extracted.txt",
                            "summary.json",
                            "charts.csv",
                            "tables.csv",
                            "results.zip",
                        }
                        or state.result is None
                    ):
                        self.json({"error": "ファイルがありません。"}, 404)
                        return
                    if name == "results.zip":
                        buffer = io.BytesIO()
                        with zipfile.ZipFile(
                            buffer, "w", zipfile.ZIP_DEFLATED
                        ) as archive:
                            if index:
                                for filename, mode in chunk_files.items():
                                    archive.writestr(filename, json_lines(index.chunks[mode]))
                            for file in state.result.rglob("*"):
                                if file.name in chunk_files:
                                    continue
                                if file.is_file() and file.suffix in {
                                    ".json",
                                    ".jsonl",
                                    ".txt",
                                    ".csv",
                                    ".png",
                                }:
                                    archive.write(
                                        file, file.relative_to(state.result).as_posix()
                                    )
                        self.send_data(
                            buffer.getvalue(), "application/zip", download=name
                        )
                        return
                    self.send_data(
                        (state.result / name).read_bytes(),
                        "application/octet-stream",
                        download=name,
                    )
                else:
                    self.json({"error": "Not found"}, 404)
            except Exception as exc:
                self.json({"error": str(exc)}, 400)

        def do_POST(self):
            """PDF選択・読み取り開始・中止など、状態を変える依頼を処理します。"""
            if not self.authorized():
                return
            route = urlparse(self.path).path
            try:
                size = int(self.headers.get("Content-Length", "0"))
                limit = MAX_PDF_BYTES if route == "/api/upload" else 8192
                if size <= 0 or size > limit:
                    self.json({"error": "ファイルは200MB以内で選んでください。"}, 413)
                    return
                body = self.rfile.read(size)
                if route == "/api/install-search":
                    # 利用者が画面で選んだときだけ、固定の配布元からモデルを取得する。
                    try:
                        semantic.install()
                        self.json({"ready": True})
                    except Exception:
                        self.json({"error": "モデルを取得できません。空き容量とネット接続を確認してください。文字検索は引き続き使えます。"}, 400)
                    return
                if route == "/api/ask":
                    self.json(ask_document(state, json.loads(body)))
                    return
                with state.lock:
                    if state.status == "running" and route != "/api/cancel":
                        self.json(
                            {
                                "error": "読み取り中です。完了または中止してから操作してください。"
                            },
                            409,
                        )
                        return
                    if route == "/api/chunks":
                        self.json(search_chunks(state, json.loads(body)))
                    elif route == "/api/upload":
                        raw_name = self.headers.get("X-File-Name", "document.pdf")
                        save_uploaded_pdf(state, body, raw_name)
                        self.json(state.info())
                    elif route == "/api/start":
                        start_reading(state, json.loads(body))
                        self.json(state.info())
                    elif route == "/api/cancel":
                        state.stop.set()
                        state.message = "現在のページが終わったら中止します。"
                        self.json(state.info())
                    elif route == "/api/previous":
                        state.load_previous()
                        self.json(state.info())
                    elif route == "/api/quit":
                        if state.status == "running":
                            raise ValueError("読み取りを中止してから終了してください。")
                        self.json({"message": "終了しました。このタブを閉じられます。"})
                        threading.Thread(
                            target=self.server.shutdown, daemon=True
                        ).start()
                    else:
                        self.json({"error": "Not found"}, 404)
            except Exception as exc:
                self.json({"error": str(exc)}, 400)

    return Handler


# ============================================================
# 6. このPCだけで開ける確認画面を起動する
# ============================================================


def main():
    """起動引数を読み取り、ローカル確認画面を開始します。"""
    parser = argparse.ArgumentParser(description="PC内だけで動作するPDF読み取り画面")
    parser.add_argument("--pdf")
    parser.add_argument("--result")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    state = ReviewState(args.pdf, args.result)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(state))
    url = f"http://127.0.0.1:{server.server_port}/#token={state.token}"
    print(f"PDF reader: {url}", flush=True)
    print(
        "終了するときは、画面の「アプリを終了」または Ctrl+C を使います。", flush=True
    )
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        state.stop.set()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
