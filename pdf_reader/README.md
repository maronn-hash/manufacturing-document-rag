# PDF読み取りと資料チャット

Windowsで `start.cmd` を開き、手元のPDFを選んで「読み取り開始」を押します。Python 3.10以上が必要です。初回は不足しているライブラリを取得します。PDF原本と読み取り結果は配布していません。

[起動手順](../docs/PDF_READER_OVERVIEW.md#run-reader) ・ [チャットの使い方](../docs/CHAT_OVERVIEW.md) ・ [回答モデルの設定](../docs/ANSWER_OVERVIEW.md#models)

## 処理とファイルの対応

| 処理 | ファイル |
| --- | --- |
| アプリの起動、ブラウザからの依頼 | [start.cmd](start.cmd) ・ [app.py](app.py) |
| 本文、画像の文字、表とグラフの読み取り | [pdf_reader.py](pdf_reader.py) ・ [images.py](images.py) |
| 見出し・段落・図表ごとの分割と出典の保存 | [chunks.py](chunks.py) |
| 関連箇所の検索、言い換えの確認 | [search.py](search.py) ・ [synonyms.json](synonyms.json) ・ [semantic.py](semantic.py) |
| 期間の聞き返し、回答の作成と照合 | [answers.py](answers.py) |
| チャットと原文の表示 | [index.html](index.html) |

<a id="tests"></a>

## テストを実行する

初回起動後、`pdf_reader` フォルダーでPowerShellを開きます。専用環境が作られた場合は次を実行します。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

既存のPython環境でアプリが動く場合は `python -m unittest discover -s tests -v` を使います。

架空のグラフで期間の聞き返しと出典を確認できます。回答の照合にはテスト用の応答を使います。Ollamaは不要です。

白書全体の確認には「ものづくり白書用」で全340ページを読み取り、`$env:WHITEPAPER_DIR` に `pages.json` があるフォルダーのパスを指定してから同じコマンドを実行します。指定しない場合は `output/whitepaper` を参照します。専用の比較データ（`verification.csv`）や意味検索モデルが必要なテストは、該当するファイルがない場合にスキップします。

[検索のテスト](tests/test_search.py) ・ [回答のテスト](tests/test_answers.py) ・ [白書30問の評価記録](../docs/SEARCH_EVALUATION.md)
