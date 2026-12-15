🍄 Eringi Friendship AI | 仲良しエリンギAI
A browser-based AI application that estimates the perceived friendliness of king oyster mushrooms and collects voluntary human feedback.

English | 日本語
English
Overview
Eringi Friendship AI is a computer vision web application that estimates a playful, subjective “friendliness score” from images of king oyster mushrooms (Eringi). It combines two ONNX models, browser-side inference, and a human feedback interface.

Application version: 0.5 (as indicated in the initial release source code).
Motivation
This project explores how subjective human impressions can be represented through machine learning and how users can contribute feedback to improve an AI system. The score is an estimate of perceived friendliness, not a biological measurement of mushroom relationships.
Features
- Capture a photo or select an existing image.
- Identify whether the image contains Eringi before estimating friendliness.
- Display a friendliness score and inference time.
- Allow users to correct identification errors and provide a five-level rating (0%, 25%, 50%, 75%, 100%).
- Run inference locally in the browser using ONNX Runtime Web.
- Offer voluntary image and feedback submission with explicit user consent and Cloudflare Turnstile integration.
Architecture
```mermaid
flowchart TD
    A[Camera or image selection] --> B[Image preprocessing]
    B --> C[Eringi identification model]
    C -->|Accepted| D[Friendliness estimation model]
    C -->|Rejected| E[User confirmation or correction]
    E -->|Corrected to Eringi| D
    D --> F[Score and user rating]
    E --> G[Optional feedback submission]
    F --> G
    G --> H[Consent and Turnstile]
    H --> I[Cloudflare Worker endpoint]
```
Technical Design
The application uses a two-stage inference pipeline to separate Eringi identification from subjective score estimation. The JavaScript preprocessing pipeline preserves aspect ratio, pads images to 224 × 224 pixels, normalizes RGB channels and constructs a float32 tensor with shape [1, 3, 224, 224]. The identification threshold in the initial release is 0.20; this is an implementation setting, not a measured accuracy.

Both ONNX models run with the WebAssembly execution provider in ONNX Runtime Web. Inference is local to the user's browser; images are submitted externally only through the optional feedback workflow. Feedback collection is intended to support future model improvements and does not imply automatic online retraining.
Technology Stack
Layer	Technology
Frontend	HTML, CSS, JavaScript, p5.js 1.11.3
Inference	ONNX, ONNX Runtime Web 1.22.0, WebAssembly
Feedback integration	Cloudflare Worker endpoint, Cloudflare Turnstile
Version control	Git, GitHub


Dataset & Training
The released repository contains two exported ONNX models. The original training dataset, annotation methodology, model backbone and training configuration are not documented in the initial release and should be added after verification.
Evaluation & Results
The interface displays inference timing. Quantitative model accuracy, score estimation error and independent test-set results are not documented in this release. The displayed friendliness percentage is a predicted score, not model accuracy.
Repository Structure
eringi-ai/
└── web/
    ├── index.html
    ├── style.css
    ├── sketch.js
    └── models/
        ├── eringi.onnx
        └── eringi_detector.onnx
Getting Started
Suggested local setup using Python 3 as a static web server:
git clone https://github.com/TakumiSakaguchi/eringi-ai.git
cd eringi-ai/web
python3 -m http.server 8000
Open http://localhost:8000 in a browser. An internet connection is needed for CDN-hosted libraries. The feedback submission feature depends on the configured external services and may not work on localhost. This setup has not been runtime-tested for this draft.
Limitations & Future Work
- Document the training dataset, labels and model training pipeline.
- Evaluate identification accuracy and agreement between predicted scores and human ratings using held-out data.
- Investigate variation in subjective ratings among users.
- Use consented feedback to develop and evaluate future model versions.
Author
Takumi Sakaguchi
日本語
開発概要
「仲良しエリンギAI」は、エリンギの画像から人が感じる主観的な「仲良し度」を推定する画像認識Webアプリです。2つのONNXモデル、ブラウザ内推論、ユーザーフィードバック機能を組み合わせています。

アプリバージョン：0.5（初回公開時のソースコードに記載）。
開発背景・目的
人間の主観的な印象を機械学習でどのように表現できるか、またユーザーの評価をAIの改善にどう活用できるかを探るプロジェクトです。仲良し度は人が感じる印象の推定値であり、エリンギの生物学的な関係性を測定するものではありません。
主な機能
- カメラでの撮影、または既存画像の選択。
- エリンギかどうかの識別と、その後の仲良し度推定。
- 仲良し度と推論時間の表示。
- AIの誤判定の訂正と、5段階（0%、25%、50%、75%、100%）の主観評価。
- ONNX Runtime Webを用いたブラウザ内推論。
- 明示的な同意に基づく任意の画像・評価データ送信とCloudflare Turnstileとの連携。
システム構成
画像取得 → 前処理 → エリンギ識別モデル → 仲良し度推定モデル → 結果表示・ユーザー評価。識別結果はユーザーが訂正可能で、同意した場合のみフィードバック送信へ進みます。詳細は英語版の構成図を参照してください。
技術設計
エリンギ識別と主観的な仲良し度の推定を分離する2段階の推論構成です。画像はアスペクト比を維持して224 × 224ピクセルにパディングし、RGBを正規化して形状 [1, 3, 224, 224] のfloat32テンソルに変換します。初回公開時の識別閾値は0.20ですが、これは精度ではなく実装上の設定値です。

ONNX Runtime WebのWebAssembly実行プロバイダーを使用し、端末のブラウザ内で推論します。画像の外部送信は任意のフィードバック機能を通じて行います。収集データは将来のモデル改善を目的としたもので、自動的なオンライン再学習を意味しません。
使用技術
区分	技術
フロントエンド	HTML、CSS、JavaScript、p5.js 1.11.3
推論	ONNX、ONNX Runtime Web 1.22.0、WebAssembly
フィードバック連携	Cloudflare Worker、Cloudflare Turnstile
バージョン管理	Git、GitHub


データセット・学習
公開リポジトリには2つのONNXモデルが含まれています。学習用データセット、ラベル付け方法、モデルのバックボーン、学習条件は初回公開版に記載されていないため、確認後に追記します。
評価・結果
アプリでは推論時間を表示します。識別精度、仲良し度の推定誤差、独立したテストデータによる評価結果は未記載です。表示する仲良し度は予測スコアであり、モデルの正解率ではありません。
リポジトリ構成
英語版の Repository Structure を参照してください。
実行方法
Python 3の簡易HTTPサーバーを利用する場合の起動案です。
git clone https://github.com/TakumiSakaguchi/eringi-ai.git
cd eringi-ai/web
python3 -m http.server 8000
ブラウザで http://localhost:8000 を開きます。CDNからライブラリを取得するためインターネット接続が必要です。フィードバック送信は外部サービスの設定に依存し、localhostでは利用できない可能性があります。この下書きでは実際の起動検証は未実施です。
課題・今後の展望
- 学習データ、ラベル付け、学習方法の文書化。
- 独立した評価用データによる識別精度と主観評価の一致度の検証。
- ユーザー間の主観評価のばらつきの分析。
- 同意を得て収集したフィードバックによる将来のモデル改善と評価。
開発者
阪口 巧 (Takumi Sakaguchi)
