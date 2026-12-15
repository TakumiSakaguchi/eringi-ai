# 🍄 Eringi Friendship AI | 仲良しエリンギAI

A browser-based AI application that estimates the perceived friendliness of king oyster mushrooms and collects voluntary human feedback.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Try_the_App-2ea44f?style=for-the-badge)](https://takumisakaguchi.github.io/eringi-ai/web/)

**Try the app / アプリを体験する**

https://takumisakaguchi.github.io/eringi-ai/web/

[English](#english) | [日本語](#日本語)


---

## English

### 1. Overview

Eringi Friendship AI is a computer vision web application that estimates a subjective "friendliness score" from images of king oyster mushrooms (Eringi).

The application combines two AI models, browser-side inference, and a human feedback interface.

**Application Version: 0.5**

### 2. Motivation

This project explores how subjective human impressions can be represented through machine learning.

The objective is to develop an interactive AI system that not only provides predictions but also collects human feedback for future model improvement.

The friendliness score represents a subjective human impression, not a biological measurement of mushroom relationships.

### 3. Features

- Camera capture and image selection
- Eringi identification using an AI model
- Friendliness score estimation using a second AI model
- Inference time measurement
- User correction of AI predictions
- Five-level subjective rating system
- Local inference within the browser
- Consent-based feedback collection
- Cloudflare Turnstile integration

### 4. System Architecture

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
    H --> I[Cloudflare Worker]
```

### 5. Technical Design

#### Two-stage AI inference

Two independent AI models are used to separate Eringi identification from friendliness score estimation.

This architecture allows the application to reject irrelevant images before estimating a friendliness score.

#### Image preprocessing

- Aspect ratio preservation
- Image resizing and padding to 224 x 224 pixels
- RGB normalization
- Float32 tensor conversion
- Shared preprocessing between the two models

#### Browser-side inference

Both models are exported to ONNX format and executed locally using ONNX Runtime Web and WebAssembly.

Image analysis does not require server-side inference.

#### Human-in-the-loop feedback

Users can correct identification errors and provide their own subjective friendliness ratings.

Images and feedback are submitted externally only with explicit user consent.

Collected feedback is intended to support future model improvement rather than automatic online retraining.

### 6. Technology Stack

| Category | Technology |
| --- | --- |
| Frontend | HTML, CSS, JavaScript |
| Graphics | p5.js |
| Machine Learning | Python, Deep Learning |
| Model Format | ONNX |
| Inference | ONNX Runtime Web |
| Execution Provider | WebAssembly |
| Backend Integration | Cloudflare Workers |
| Bot Protection | Cloudflare Turnstile |
| Version Control | Git, GitHub |

### 7. Development Workflow

The project covers the following stages:

1. Image data collection
2. Data cleaning and annotation
3. Dataset preparation
4. Model training
5. Model evaluation
6. ONNX model conversion
7. Web application development
8. Browser-side inference
9. Human feedback collection

### 8. Repository Structure

```text
eringi-ai/
├── README.md
└── web/
    ├── index.html
    ├── style.css
    ├── sketch.js
    └── models/
        ├── eringi.onnx
        └── eringi_detector.onnx
```

This public repository contains the web application and exported inference models.

### 9. Getting Started

Clone the repository:

```bash
git clone https://github.com/TakumiSakaguchi/eringi-ai.git
```

Start a local HTTP server:

```bash
cd eringi-ai/web
python3 -m http.server 8000
```

Open the following URL in your browser:

http://localhost:8000

An internet connection is required to load external libraries.

The feedback submission feature depends on external service configuration and may not be available in a local environment.

### 10. Limitations & Future Work

- Improve Eringi identification accuracy.
- Evaluate agreement between AI predictions and human ratings.
- Investigate individual differences in subjective impressions.
- Expand the training dataset.
- Improve models using consent-based human feedback.
- Optimize browser-side inference performance.

### 11. Author

**Takumi Sakaguchi**

GitHub: https://github.com/TakumiSakaguchi

---

## 日本語

### 1. 開発概要

「仲良しエリンギAI」は、エリンギの画像から、人間が感じる主観的な「仲良し度」を推定する画像認識Webアプリです。

2つのAIモデル、ブラウザ内推論、ユーザーフィードバック機能を組み合わせています。

**アプリバージョン：0.5**

### 2. 開発背景・目的

人間が感じる主観的な印象を、機械学習によってどのように表現できるかを探るプロジェクトです。

AIが一方的に推定結果を提示するだけではなく、人間から評価を得て、将来的なモデル改善につなげる仕組みの構築を目的としています。

なお、仲良し度は人間が感じる主観的な印象の推定値であり、エリンギの生物学的な関係性を測定するものではありません。

### 3. 主な機能

- カメラ撮影・画像選択
- AIによるエリンギの識別
- AIによる仲良し度の推定
- 推論時間の計測
- ユーザーによるAIの誤判定の訂正
- 5段階の主観評価
- ブラウザ内でのAI推論
- ユーザーの同意に基づくフィードバック収集
- Cloudflare Turnstileとの連携

### 4. システム構成

エリンギ識別モデルと仲良し度推定モデルを分離した、2段階のAI推論システムを採用しています。

詳細は英語版の System Architecture を参照してください。

### 5. 技術設計

#### 2段階のAI推論

エリンギかどうかの識別と、仲良し度の推定を別々のAIモデルで行います。

これにより、推定対象ではない画像を事前に識別できます。

#### 画像前処理

- アスペクト比の維持
- 224 x 224ピクセルへのリサイズ・パディング
- RGBの正規化
- Float32テンソルへの変換
- 2つのモデル間での前処理の共通化

#### ブラウザ内推論

学習済みモデルをONNX形式に変換し、ONNX Runtime WebとWebAssemblyを利用してブラウザ内で推論します。

画像解析のためのサーバー側での推論処理は不要です。

#### Human-in-the-loop

ユーザーはAIの識別結果を訂正し、自身が感じた仲良し度を評価できます。

画像や評価データの外部送信は、ユーザーが明示的に同意した場合のみ行います。

収集したデータは将来的なモデル改善を目的としており、自動的なオンライン再学習を行うものではありません。

### 6. 使用技術

| 区分 | 技術 |
| --- | --- |
| フロントエンド | HTML、CSS、JavaScript |
| グラフィックス | p5.js |
| 機械学習 | Python、深層学習 |
| モデル形式 | ONNX |
| 推論エンジン | ONNX Runtime Web |
| 実行環境 | WebAssembly |
| バックエンド連携 | Cloudflare Workers |
| Bot対策 | Cloudflare Turnstile |
| バージョン管理 | Git、GitHub |

### 7. 開発プロセス

1. 画像データの収集
2. データクリーニング・ラベル付け
3. データセットの作成
4. モデルの学習
5. モデルの評価
6. ONNX形式への変換
7. Webアプリの開発
8. ブラウザ内推論の実装
9. ユーザーフィードバック収集機能の実装

### 8. リポジトリ構成

英語版の Repository Structure を参照してください。

本公開リポジトリには、Webアプリと推論用に変換した学習済みモデルを収録しています。

### 9. 実行方法

```bash
git clone https://github.com/TakumiSakaguchi/eringi-ai.git
cd eringi-ai/web
python3 -m http.server 8000
```

ブラウザで以下のURLを開きます。

http://localhost:8000

外部ライブラリの読み込みにはインターネット接続が必要です。

フィードバック送信機能は外部サービスの設定に依存するため、ローカル環境では利用できない場合があります。

### 10. 課題・今後の展望

- エリンギ識別精度の向上
- AIの推定結果と人間の主観評価の一致度の検証
- 主観評価における個人差の分析
- 学習データセットの拡充
- ユーザーフィードバックを活用したモデル改善
- ブラウザ内推論の高速化

### 11. 開発者

**阪口 巧（Takumi Sakaguchi）**

GitHub: https://github.com/TakumiSakaguchi
