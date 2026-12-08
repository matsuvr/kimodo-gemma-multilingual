---
title: Kimodo Gemma Multilingual
sdk: static
app_file: index.html
license: mit
---
# Kimodo Gemma Multilingual

日本語や多言語の自然文から、Kimodoを使って、キャラクターのモーションを提案する最小構成のCPU推論実装です。KimodoはLlama3をLLM2Vecで使っていたところ、EmbeddingGemma 2を使ってベクトルを生成することで、EmbeddingGemma 2の多言語能力を利用することが出来ます。

```text
自然文 → EmbeddingGemma 2 (GGUF, 768次元)
       → 変換ヘッド (ONNX, 2048次元)
       → Kimodo デノイザー (ONNX) + DDIM
       → SOMA30 のモーション (30 fps)
```

- [公開モデル](https://huggingface.co/matsuxr/kimodo-gemma-multilingual)
- [ブラウザーで試す](https://huggingface.co/spaces/matsuxr/kimodo-gemma-multilingual)

## 実行

Python 3.12 と [llama.cpp b13006](https://github.com/ggml-org/llama.cpp/releases/tag/b13006) のCPU版を用意し、`llama-server` をPATHに追加してください。

```sh
python -m pip install -r requirements.txt
python inference.py "うれしくてつい足取りが弾む" --seconds 4 --steps 100 --output motion.npz
```

初回は固定リビジョンから3つのモデル（合計約1.5GB）を取得します。取得済みなら `--model-dir models` で指定できます。`--llama-server` で実行ファイルの場所、`--seed` で乱数シードを指定できます。llama-server はループバック上で自動起動・終了します。

出力のNPZには各フレームのルート位置・グローバル6D回転・足接地（`pose`, T×187）、基準関節位置（`reference`, 30×3）、復元済みの関節位置（`joints`, T×30×3）、フレームレート、親関節インデックスを収録します。Yが上方向で、長さの単位はメートルです。

## ブラウザーで試す

[Hugging Face Spaces](https://huggingface.co/spaces/matsuxr/kimodo-gemma-multilingual) では、WllamaとONNX Runtime Webを使い、同じGGUF・ONNXモデルをブラウザー内で実行します。骨格アニメーションの再生とモーションデータ（JSON）の保存ができます。サーバー側の推論処理はありません。

初回は約1.5GBのモデルを読み込むため、PC版ChromeまたはEdgeと空きメモリ8GB以上を推奨します。手元でデモを起動する場合は、次のコマンドを実行し、 http://localhost:8000 を開きます。

```sh
python -m http.server 8000 --bind 127.0.0.1
```

デモでは短い試用に20ステップを選べます。品質を重視する場合は100ステップを選んでください。出力は編集前のモーション案であり、足滑りなどが生じる場合があります。

## ライセンス

このリポジトリのコードはMITライセンスです。モデルにはそれぞれのライセンスが適用されます。[第三者の著作権・ライセンス情報](THIRD_PARTY.md)を参照してください。
