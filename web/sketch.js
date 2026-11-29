
// ==============================
// 1. 設定
// ==============================

const IMAGE_SIZE = 224;

const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

const DETECTOR_THRESHOLD = 0.20;

let detectorSession = null;
let friendlinessSession = null;

let preview;
let inputCanvas;

// 現在の診断データ
let currentTensor = null;
let currentDetectorScore = null;
let currentFriendlinessScore = null;
let currentDetectorTime = 0;
let currentDetectorFeedback = null;

let currentFriendlinessFeedback = null;

const MODEL_VERSION = "0.1";
const APP_VERSION = "0.5";

const CONSENT_VERSION = "1.0";

const MAX_UPLOAD_SIZE = 150 * 1024;
const MAX_UPLOAD_EDGE = 512;

let currentImage = null;
let currentDiagnosisId = null;

let feedbackSending = false;
let feedbackSubmitted = false;

// Cloudflare Worker
const FEEDBACK_API_URL =
    "https://eringi-ai-api.t-saka-ts.workers.dev/feedback";

// Cloudflare Turnstile
const TURNSTILE_SITE_KEY =
    "0x4AAAAAAGUJFBjEICkVha2i";

let turnstileWidgetId = null;
let turnstileToken = null;


// ==============================
// 2. 初期設定
// ==============================

function setup() {

    pixelDensity(1);

    preview = createCanvas(360, 270);
    preview.parent("canvas-container");

    background(235, 225, 210);

    fill(150, 125, 100);
    noStroke();
    textAlign(CENTER, CENTER);

    textSize(38);
    text("📷", width / 2, height / 2 - 25);

    textSize(15);
    text(
        "エリンギを撮影してね",
        width / 2,
        height / 2 + 25
    );

    inputCanvas = createGraphics(
        IMAGE_SIZE,
        IMAGE_SIZE
    );

    inputCanvas.pixelDensity(1);

    noLoop();

    document
        .getElementById("camera-input")
        .addEventListener("change", handleFile);

    document
        .getElementById("image-input")
        .addEventListener("change", handleFile);

    document
        .getElementById("camera-button")
        .addEventListener("click", () => {
            document
                .getElementById("camera-input")
                .click();
        });

    document
        .getElementById("gallery-button")
        .addEventListener("click", () => {
            document
                .getElementById("image-input")
                .click();
        });

    document
        .getElementById("confirm-negative")
        .addEventListener(
            "click",
            confirmNegative
        );

    document
        .getElementById("correct-positive")
        .addEventListener(
            "click",
            correctPositive
        );

    // 5段階評価ボタン
	document
		.querySelectorAll(".rating-button")
		.forEach(button => {

			button.addEventListener("click", () => {

				const rating = Number(
					button.dataset.rating
				);

				submitFriendlinessFeedback(rating);
			});
		});

	// エリンギ以外の誤認識を訂正
	document
		.getElementById("report-not-eringi")
		.addEventListener(
			"click",
			reportNotEringi
		);

		document
    .getElementById("feedback-consent")
    .addEventListener("change", () => {

        const consent = document.getElementById(
            "feedback-consent"
        ).checked;

        if (consent) {

            initializeTurnstile();

        } else {

            resetTurnstile();
        }

        updateSubmitButton();
    });

		document
			.getElementById("submit-feedback")
			.addEventListener(
				"click",
				submitFeedback
			);
	
		resetResult();

    loadOnnxModels();
}


// ==============================
// 3. AIモデルの読み込み
// ==============================

async function loadOnnxModels() {

    setControlsEnabled(false);

    try {

        ort.env.wasm.numThreads = 1;

        ort.env.wasm.wasmPaths =
            "https://cdn.jsdelivr.net/npm/" +
            "onnxruntime-web@1.22.0/dist/";

        const options = {
            executionProviders: ["wasm"],
            graphOptimizationLevel: "all"
        };

        setStatus("エリンギ識別AIを準備中...");

        detectorSession =
            await ort.InferenceSession.create(
                "./models/eringi_detector.onnx",
                options
            );

        setStatus("仲良し度AIを準備中...");

        friendlinessSession =
            await ort.InferenceSession.create(
                "./models/eringi.onnx",
                options
            );

        console.log("Detector model loaded");
        console.log(detectorSession.inputNames);
        console.log(detectorSession.outputNames);

        console.log("Friendliness model loaded");
        console.log(friendlinessSession.inputNames);
        console.log(friendlinessSession.outputNames);

        setStatus(
            "● AIモデル準備完了",
            "ready"
        );

        setControlsEnabled(true);

    } catch (error) {

        console.error(error);

        setStatus(
            "AIモデルの読み込みに失敗しました",
            "error"
        );
    }
}


// ==============================
// 4. 画像の取得
// ==============================

async function handleFile(event) {

    const file = event.target.files[0];

    if (
        !file ||
        !detectorSession ||
        !friendlinessSession
    ) {
        return;
    }

    setControlsEnabled(false);

    resetResult();

    const url = URL.createObjectURL(file);

    try {

        setStatus("画像を読み込み中...");

        const img = await new Promise(
            (resolve, reject) => {
                loadImage(url, resolve, reject);
            }
        );

        showPreview(img);

		// 診断画像を保持
		currentImage = img;

		// 診断ごとに固有のIDを発行
		currentDiagnosisId = generateUUID();

        // 前処理は一度だけ
        currentTensor = preprocess(img);

        // エリンギ識別AIを実行
        await predictDetector();

    } catch (error) {

        console.error(error);

        resetResult();

        setStatus(
            "画像の解析に失敗しました",
            "error"
        );

    } finally {

        URL.revokeObjectURL(url);

        event.target.value = "";

        setControlsEnabled(true);
    }
}


// ==============================
// 5. 画像プレビュー
// ==============================

function showPreview(img) {

    background(235, 225, 210);

    const scale = Math.min(
        width / img.width,
        height / img.height
    );

    const w = img.width * scale;
    const h = img.height * scale;

    image(
        img,
        (width - w) / 2,
        (height - h) / 2,
        w,
        h
    );
}


// ==============================
// 6. 共通の画像前処理
// ==============================

function preprocess(img) {

    inputCanvas.background(124, 116, 104);

    let newWidth;
    let newHeight;

    if (img.width >= img.height) {

        newWidth = IMAGE_SIZE;

        newHeight = Math.max(
            1,
            Math.round(
                img.height * IMAGE_SIZE / img.width
            )
        );

    } else {

        newHeight = IMAGE_SIZE;

        newWidth = Math.max(
            1,
            Math.round(
                img.width * IMAGE_SIZE / img.height
            )
        );
    }

    const offsetX = Math.floor(
        (IMAGE_SIZE - newWidth) / 2
    );

    const offsetY = Math.floor(
        (IMAGE_SIZE - newHeight) / 2
    );

    inputCanvas.image(
        img,
        offsetX,
        offsetY,
        newWidth,
        newHeight
    );

    inputCanvas.loadPixels();

    const pixelCount =
        IMAGE_SIZE * IMAGE_SIZE;

    const tensorData =
        new Float32Array(3 * pixelCount);

    for (let i = 0; i < pixelCount; i++) {

        const r = inputCanvas.pixels[i * 4] / 255;
        const g = inputCanvas.pixels[i * 4 + 1] / 255;
        const b = inputCanvas.pixels[i * 4 + 2] / 255;

        tensorData[i] =
            (r - MEAN[0]) / STD[0];

        tensorData[pixelCount + i] =
            (g - MEAN[1]) / STD[1];

        tensorData[2 * pixelCount + i] =
            (b - MEAN[2]) / STD[2];
    }

    return new ort.Tensor(
        "float32",
        tensorData,
        [1, 3, IMAGE_SIZE, IMAGE_SIZE]
    );
}


// ==============================
// 7. エリンギ識別AI
// ==============================

async function predictDetector() {

    setStatus("エリンギかどうか確認中...");

    const start = performance.now();

    const results = await detectorSession.run({
        image: currentTensor
    });

    currentDetectorTime =
        performance.now() - start;

    currentDetectorScore =
        results.eringi_probability.data[0];

    if (!Number.isFinite(currentDetectorScore)) {
        throw new Error("Invalid detector output");
    }

    console.log(
        "Detector score:",
        currentDetectorScore
    );

    console.log(
        "Detector inference:",
        currentDetectorTime.toFixed(2),
        "ms"
    );

    if (
        currentDetectorScore >= DETECTOR_THRESHOLD
    ) {

        // エリンギと判定
        await predictFriendliness();

    } else {

        // 診断対象外と判定
        showDetectorResult();
    }
}


// ==============================
// 8. 診断対象外の表示
// ==============================

function showDetectorResult() {

    document.getElementById(
        "result"
    ).hidden = true;

    document.getElementById(
        "detector-result"
    ).hidden = false;

    document.getElementById(
        "detector-actions"
    ).hidden = false;

    document.getElementById(
        "detector-message"
    ).textContent =
        "AIの判定は合っていますか？";

    setStatus("エリンギかどうか確認してください");
}


// ==============================
// 9. ユーザーが負例を確認
// ==============================

function confirmNegative() {

    currentDetectorFeedback = 0;

    console.log(
		"Detector feedback:",
		buildFeedbackData()
	);

    document.getElementById(
        "detector-actions"
    ).hidden = true;

    document.getElementById(
        "detector-message"
    ).textContent =
        "教えてくれてありがとう！";

    currentTensor = null;

    setStatus("● 確認完了", "ready");

	showSubmissionSection();
}


// ==============================
// 10. ユーザーが正例に訂正
// ==============================

async function correctPositive() {

    if (!currentTensor) {
        return;
    }

    currentDetectorFeedback = 1;

	console.log(
		"Detector feedback:",
		buildFeedbackData()
	);

    setControlsEnabled(false);

    document.getElementById(
        "detector-result"
    ).hidden = true;

    try {

        // 識別AIを再実行せず、
        // 仲良し度AIへ進む
        await predictFriendliness();

    } catch (error) {

        console.error(error);

        showDetectorResult();

        setStatus(
            "仲良し度の診断に失敗しました",
            "error"
        );

    } finally {

        setControlsEnabled(true);
    }
}


// ==============================
// 11. 仲良し度AI
// ==============================

async function predictFriendliness() {

    setStatus("仲良し度を診断中...");

    const start = performance.now();

    const results =
        await friendlinessSession.run({
            image: currentTensor
        });

    const elapsed =
        performance.now() - start;

    currentFriendlinessScore =
        results.friendliness.data[0];

    if (!Number.isFinite(currentFriendlinessScore)) {
        throw new Error("Invalid friendliness output");
    }

    console.log(
        "Friendliness score:",
        currentFriendlinessScore
    );

    console.log(
        "Friendliness inference:",
        elapsed.toFixed(2),
        "ms"
    );

    showResult(
        currentFriendlinessScore,
        elapsed
    );

    setStatus("● 診断完了", "ready");
}


// ==============================
// 12. 仲良し度の表示
// ==============================

function showResult(score, elapsed) {

	document.getElementById(
		"detector-result"
	).querySelector("h2").textContent =
		"エリンギじゃなさそうですね。";

    const percentage = Math.round(
        Math.max(0, Math.min(1, score)) * 100
    );

    document.getElementById(
        "detector-result"
    ).hidden = true;

    document.getElementById(
        "result"
    ).hidden = false;

    document.getElementById(
        "score"
    ).textContent = percentage + "%";

    document.getElementById(
        "score-bar"
    ).style.width = percentage + "%";

    let comment;

    if (percentage >= 90) {

        comment = "運命のエリンギ！";

    } else if (percentage >= 70) {

        comment = "とっても仲良し！";

    } else if (percentage >= 50) {

        comment = "なかなかいい関係";

    } else if (percentage >= 30) {

        comment = "まだ少しよそよそしい";

    } else {

        comment = "それぞれの道を歩みたい";
    }

    document.getElementById(
        "comment"
    ).textContent = comment;

    const totalTime =
        currentDetectorTime + elapsed;

    document.getElementById(
        "inference-time"
    ).textContent =
        "推論時間: " +
        totalTime.toFixed(2) +
        " ms";
	
	// ユーザー評価欄を表示
	document.getElementById(
		"feedback-section"
	).hidden = false;
}


// ==============================
// 13. 診断結果のリセット
// ==============================

function resetResult() {
	resetTurnstile();

    currentTensor = null;
    currentDetectorScore = null;
    currentFriendlinessScore = null;
    currentDetectorTime = 0;
    currentDetectorFeedback = null;

    document.getElementById(
        "result"
    ).hidden = true;

    document.getElementById(
        "detector-result"
    ).hidden = true;

    document.getElementById(
        "score"
    ).textContent = "--%";

    document.getElementById(
        "score-bar"
    ).style.width = "0%";

    document.getElementById(
        "comment"
    ).textContent = "";

    document.getElementById(
        "inference-time"
    ).textContent = "";

	// ユーザー評価のリセット
	currentFriendlinessFeedback = null;

	document.getElementById(
		"feedback-section"
	).hidden = true;

	document.getElementById(
		"feedback-message"
	).textContent = "";

	document
		.querySelectorAll(".rating-button")
		.forEach(button => {
			button.classList.remove("selected");
		});

	currentImage = null;
	currentDiagnosisId = null;

	feedbackSending = false;
	feedbackSubmitted = false;

	document.getElementById(
		"submission-section"
	).hidden = true;

	document.getElementById(
		"feedback-consent"
	).checked = false;

	document.getElementById(
		"feedback-consent"
	).disabled = false;

	document.getElementById(
		"submission-message"
	).textContent = "";

	document.getElementById(
		"submission-message"
	).dataset.state = "";

	document
		.querySelectorAll(".rating-button")
		.forEach(button => {
			button.disabled = false;
		});

	document.getElementById(
		"report-not-eringi"
	).disabled = false;

	updateSubmitButton();
}


// ==============================
// 14. 操作ボタンの制御
// ==============================

function setControlsEnabled(enabled) {

    const ids = [
        "camera-button",
        "gallery-button",
        "camera-input",
        "image-input"
    ];

    for (const id of ids) {

        document.getElementById(
            id
        ).disabled = !enabled;
    }
}


// ==============================
// 15. ステータス表示
// ==============================

function setStatus(message, state = "") {

    const status =
        document.getElementById("status");

    status.textContent = message;
    status.dataset.state = state;
}


// ==============================
// 16. 仲良し度のユーザー評価
// ==============================

function submitFriendlinessFeedback(rating) {

    if (currentFriendlinessScore === null) {
        return;
    }

    const validRatings = [
        0, 0.25, 0.5, 0.75, 1
    ];

    if (!validRatings.includes(rating)) {
        return;
    }

    currentFriendlinessFeedback = rating;

    // エリンギであることも確認されたと扱う
    currentDetectorFeedback = 1;

    // 選択したボタンを強調
    document
        .querySelectorAll(".rating-button")
        .forEach(button => {

            const selected =
                Number(button.dataset.rating)
                === rating;

            button.classList.toggle(
                "selected",
                selected
            );
        });

    const percentage = Math.round(
        rating * 100
    );

    document.getElementById(
        "feedback-message"
    ).textContent =
        "あなたの評価：" +
        percentage + "%";

    // 評価データの確認
    console.log(
        "Friendliness feedback:",
        buildFeedbackData()
    );

	showSubmissionSection();
}


// ==============================
// 17. エリンギ以外の誤認識を訂正
// ==============================

function reportNotEringi() {

    if (currentDetectorScore === null) {
        return;
    }

    // 識別AIへの訂正
    currentDetectorFeedback = 0;

    // 仲良し度の評価は無効にする
    currentFriendlinessFeedback = null;

    console.log(
        "Detector correction:",
        buildFeedbackData()
    );

    document.getElementById(
        "result"
    ).hidden = true;

    document.getElementById(
        "feedback-section"
    ).hidden = true;

    document.getElementById(
        "detector-result"
    ).hidden = false;

    document.getElementById(
        "detector-result"
    ).querySelector("h2").textContent =
        "エリンギじゃなかったんだね！";

    document.getElementById(
        "detector-message"
    ).textContent =
        "教えてくれてありがとう！";

    document.getElementById(
        "detector-actions"
    ).hidden = true;

    currentTensor = null;

    setStatus(
        "● 確認完了",
        "ready"
    );

	showSubmissionSection();
}


// ==============================
// 18. フィードバックデータの生成
// ==============================

function buildFeedbackData() {

    return {

        timestamp:
            new Date().toISOString(),

        app_version:
            APP_VERSION,

        model_version:
            MODEL_VERSION,

        detector_score:
            currentDetectorScore,

        detector_threshold:
            DETECTOR_THRESHOLD,

        detector_prediction:
            currentDetectorScore === null
                ? null
                : Number(
                    currentDetectorScore
                    >= DETECTOR_THRESHOLD
                ),

        detector_feedback:
            currentDetectorFeedback,

        friendliness_score:
            currentFriendlinessScore,

        friendliness_feedback:
            currentFriendlinessFeedback,

        rating_type:
            currentFriendlinessFeedback === null
                ? null
                : "five_level"
    };
}


// ==============================
// 19. UUIDの生成
// ==============================

function generateUUID() {

    if (typeof crypto.randomUUID === "function") {
        return crypto.randomUUID();
    }

    // ローカルHTTP環境への対応
    const bytes = crypto.getRandomValues(
        new Uint8Array(16)
    );

    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;

    const hex = Array.from(
        bytes,
        b => b.toString(16).padStart(2, "0")
    ).join("");

    return [
        hex.slice(0, 8),
        hex.slice(8, 12),
        hex.slice(12, 16),
        hex.slice(16, 20),
        hex.slice(20)
    ].join("-");
}


// ==============================
// 20. 匿名ユーザーID
// ==============================

let anonymousUserId = null;

function getUserId() {

    if (anonymousUserId) {
        return anonymousUserId;
    }

    const key = "eringi_user_id";

    try {

        anonymousUserId =
            localStorage.getItem(key);

        if (!anonymousUserId) {

            anonymousUserId = generateUUID();

            localStorage.setItem(
                key,
                anonymousUserId
            );
        }

    } catch (error) {

        // localStorageが利用できない場合
        anonymousUserId = generateUUID();
    }

    return anonymousUserId;
}


// ==============================
// 21. 送信欄の表示
// ==============================

function showSubmissionSection() {

    if (feedbackSubmitted) {
        return;
    }

    document.getElementById(
        "submission-section"
    ).hidden = false;

    updateSubmitButton();
}


// ==============================
// 22. 送信可能か確認
// ==============================

function updateSubmitButton() {

    const consent =
        document.getElementById(
            "feedback-consent"
        ).checked;

    const validFeedback =

        currentDetectorFeedback === 0 ||

        (
            currentDetectorFeedback === 1 &&
            currentFriendlinessFeedback !== null
        );

    const enabled =

		consent &&
		validFeedback &&
		currentImage !== null &&
		currentDiagnosisId !== null &&
		turnstileToken !== null &&
		!feedbackSending &&
		!feedbackSubmitted;

    document.getElementById(
        "submit-feedback"
    ).disabled = !enabled;
}


// ==============================
// 23. 送信用画像の生成
// ==============================

async function createUploadImage(img) {

    const canvas =
        document.createElement("canvas");

    const scale = Math.min(
        1,
        MAX_UPLOAD_EDGE /
        Math.max(img.width, img.height)
    );

    canvas.width = Math.max(
        1,
        Math.round(img.width * scale)
    );

    canvas.height = Math.max(
        1,
        Math.round(img.height * scale)
    );

    const ctx = canvas.getContext("2d");

    // 透過画像の場合の背景色
    ctx.fillStyle = "#ffffff";

    ctx.fillRect(
        0, 0,
        canvas.width,
        canvas.height
    );

    ctx.drawImage(
        img.canvas,
        0, 0,
        canvas.width,
        canvas.height
    );

    // JPEGの品質を段階的に調整
    const qualities = [
        0.85, 0.75, 0.65, 0.55, 0.45
    ];

    for (const quality of qualities) {

        const blob = await new Promise(
            resolve => {

                canvas.toBlob(
                    resolve,
                    "image/jpeg",
                    quality
                );
            }
        );

        if (
            blob &&
            blob.size <= MAX_UPLOAD_SIZE
        ) {

            return blob;
        }
    }

    throw new Error(
        "画像を規定容量まで縮小できませんでした"
    );
}


// ==============================
// 24. Base64への変換
// ==============================

function blobToBase64(blob) {

    return new Promise(
        (resolve, reject) => {

            const reader = new FileReader();

            reader.onload = () => {

                const result = reader.result;

                resolve(
                    result.split(",")[1]
                );
            };

            reader.onerror = reject;

            reader.readAsDataURL(blob);
        }
    );
}


// ==============================
// 25. 評価操作のロック
// ==============================

function lockFeedbackControls(locked) {

    document
        .querySelectorAll(".rating-button")
        .forEach(button => {
            button.disabled = locked;
        });

    document.getElementById(
        "report-not-eringi"
    ).disabled = locked;

    document.getElementById(
        "feedback-consent"
    ).disabled = locked;
}


// ==============================
// 26. フィードバック送信
// ==============================

async function submitFeedback() {

    updateSubmitButton();

    if (
        document.getElementById(
            "submit-feedback"
        ).disabled
    ) {
        return;
    }

    feedbackSending = true;

    updateSubmitButton();

    setControlsEnabled(false);

    lockFeedbackControls(true);

    const message = document.getElementById(
        "submission-message"
    );

    message.dataset.state = "";

    message.textContent =
        "送信データを準備しています...";

    try {

        // 画像をJPEGに再変換
        const blob = await createUploadImage(
            currentImage
        );

        const base64 = await blobToBase64(
            blob
        );

        // 既存の評価データを利用
        const payload = {

            ...buildFeedbackData(),

            diagnosis_id:
                currentDiagnosisId,

            user_id:
                getUserId(),

            consent:
                true,

            consent_version:
                CONSENT_VERSION,

            image_type:
                "image/jpeg",

            image_bytes:
                blob.size,

            image_base64:
                base64
        };

        // ==========================
		// Cloudflare Workerへの送信
		// ==========================

		message.textContent =
			"評価データを送信しています...";

		const response = await fetch(
			FEEDBACK_API_URL,
			{
				method: "POST",

				headers: {
					"Content-Type": "application/json"
				},

				body: JSON.stringify({

					turnstile_token: turnstileToken,

					payload: payload
				})
			}
		);

		const result = await response.json();

		if (
			!response.ok ||
			result.success !== true ||
			result.diagnosis_id !== currentDiagnosisId
		) {

			throw new Error(
				result.error_code || "SUBMISSION_FAILED"
			);
		}

		feedbackSubmitted = true;

		message.dataset.state = "success";

		message.textContent =
			"ご協力ありがとうございます！" +
			"あなたの評価がAIの成長につながります。";
    } catch (error) {

		console.error(error);

		message.dataset.state = "error";

		if (error.message === "RATE_LIMIT_EXCEEDED") {

			message.textContent =
				"送信回数が多すぎます。" +
				"少し時間をおいてください。";

		} else {

			message.textContent =
				"送信結果を確認できませんでした。" +
				"時間をおいて再度お試しください。";
		}

	} finally {

		feedbackSending = false;

		resetTurnstile();

		setControlsEnabled(true);

		lockFeedbackControls(feedbackSubmitted);

		if (!feedbackSubmitted) {

			initializeTurnstile();
		}

		updateSubmitButton();
	}
}

// ==============================
// 27. Turnstile認証
// ==============================

function initializeTurnstile() {

    if (turnstileWidgetId !== null) {
        return;
    }

    if (typeof window.turnstile === "undefined") {

        document.getElementById(
            "submission-message"
        ).textContent =
            "認証機能を読み込めませんでした。";

        return;
    }

    turnstileWidgetId = window.turnstile.render(
        "#turnstile-container",
        {
            sitekey: TURNSTILE_SITE_KEY,

            action: "submit_feedback",

            theme: "light",

            size: "flexible",

            callback: function (token) {

                turnstileToken = token;

                updateSubmitButton();
            },

            "expired-callback": function () {

                turnstileToken = null;

                updateSubmitButton();
            },

            "error-callback": function () {

                turnstileToken = null;

                updateSubmitButton();

                document.getElementById(
                    "submission-message"
                ).textContent =
                    "認証に失敗しました。";
            }
        }
    );
}


function resetTurnstile() {

    turnstileToken = null;

    if (turnstileWidgetId !== null) {

        window.turnstile.remove(
            turnstileWidgetId
        );

        turnstileWidgetId = null;
    }
}