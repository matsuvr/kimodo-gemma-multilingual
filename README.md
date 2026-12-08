---
title: Kimodo Gemma Multilingual
sdk: docker
app_port: 7860
license: mit
---
# Kimodo Gemma Multilingual

日本語や多言語の自然文から、キャラクターのモーションを提案する最小構成のCPU推論実装です。学習コードやC#の組み込みコードは含みません。

```text
自然文 → EmbeddingGemma 2 (GGUF, 768次元)
       → 変換ヘッド (ONNX, 2048次元)
       → Kimodo デノイザー (ONNX) + DDIM
       → SOMA30 のモーション (30 fps)
```

- [公開モデル](https://huggingface.co/matsuxr/kimodo-gemma-multilingual)
- [ブラウザーで試す](https://huggingface.co/spaces/matsuxr/kimodo-gemma-multilingual)
- [AvaAvaDance](https://github.com/matsuvr/AvaAvaDance)（C#の組み込み先）

## 実行

Python 3.12 と [llama.cpp b13006](https://github.com/ggml-org/llama.cpp/releases/tag/b13006) のCPU版を用意し、`llama-server` をPATHに追加してください。

```sh
python -m pip install -r requirements.txt
python inference.py "うれしくてつい足取りが弾む" --seconds 4 --steps 100 --output motion.npz
```

初回は固定リビジョンから3つのモデル（合計約1.5GB）を取得します。取得済みなら `--model-dir models` で指定できます。`--llama-server` で実行ファイルの場所、`--seed` で乱数シードを指定できます。llama-server はループバック上で自動起動・終了します。

出力のNPZには各フレームのルート位置・グローバル6D回転・足接地（`pose`, T×187）、基準関節位置（`reference`, 30×3）、復元済みの関節位置（`joints`, T×30×3）、フレームレート、親関節インデックスを収録します。Yが上方向で、長さの単位はメートルです。

## デモ

```sh
docker build -t kimodo-demo .
docker run --rm -p 7860:7860 kimodo-demo
```

ブラウザーで http://localhost:7860 を開くと、自然文の入力、骨格動画の再生、NPZの保存ができます。無料CPU環境のデモでは短い試用に20ステップを選べます。品質を重視する場合は100ステップを選んでください。出力は編集前のモーション案であり、足滑りなどが生じる場合があります。

## ライセンス

このリポジトリのコードはMITライセンスです。モデルにはそれぞれのライセンスが適用されます。[第三者の著作権・ライセンス情報](THIRD_PARTY.md)を参照してください。
