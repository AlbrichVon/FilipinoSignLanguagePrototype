import * as ort from 'onnxruntime-web';

import {
    FilesetResolver,
    HandLandmarker,
    DrawingUtils
} from "@mediapipe/tasks-vision";

// Drawing variables
const canvas = document.getElementById("skeletonCanvas");
const ctx = canvas.getContext("2d");

let drawingUtils;

// Classification labels
const classes = ["A", "B", "C"];

// DOM elements
const camera = document.getElementById("camera");
const startButton = document.getElementById("startButton");
const stopButton = document.getElementById("stopButton");
const result = document.getElementById("result");
const progress = document.getElementById("progress");
const confidenceScore = document.getElementById("confidenceScore");
const selectedGesture = document.getElementById("selectedGesture");
const selectedGestureDisplay = document.getElementById("selectedGestureDisplay");
const predictedClass = document.getElementById("predictedClass");

// Reset Button
const resetButton = document.getElementById("resetButton");
resetButton.addEventListener("click", () => {
    startTime = null;
    previousWrist = null;
    completed = false;
    resetButton.disabled = true;
    sessionConfidenceScoreLetPush = true;
    sessionConfidenceScore = [];
    confidenceScore.textContent = `Average Accuracy: ___`;
})

// Model instances
let session = null;
let handLandmarker = null;
let cameraStream = null;

// Gesture selection
let REQUIRED_GESTURE = selectedGesture.value;
selectedGestureDisplay.textContent = `Selected Gesture: ${REQUIRED_GESTURE}`;

selectedGesture.addEventListener("change", () => {
    REQUIRED_GESTURE = selectedGesture.value;
    selectedGestureDisplay.textContent = `Selected Gesture: ${REQUIRED_GESTURE}`;
})

// Verification settings
const REQUIRED_DURATION = 5000;
const SAMPLE_INTERVAL = 1000;

// Verification state
let startTime = null;
let previousWrist = null;
let timerActive = false;
let completed = false;

// Average Confidence Score
let sessionConfidenceScoreLetPush = true;
let sessionConfidenceScore = [];

// ----------------------------------
// Load ONNX CNN
// ----------------------------------

async function loadModel() {

    session = await ort.InferenceSession.create(
        "/models/FSL.onnx"
    );

    console.log("CNN loaded!");
    console.log("Inputs:", session.inputNames);
    console.log("Outputs:", session.outputNames);
}

// ----------------------------------
// Drawing Function
// ----------------------------------

function drawHandSkeleton(landmarks) {

    canvas.width = camera.videoWidth;
    canvas.height = camera.videoHeight;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!landmarks) {
        return;
    }

    drawingUtils.drawConnectors(
        landmarks,
        HandLandmarker.HAND_CONNECTIONS,
        {
            color: "#00FF00",
            lineWidth: 4
        }
    );

    drawingUtils.drawLandmarks(
        landmarks,
        {
            color: "#FF0000",
            lineWidth: 2,
            radius: 5
        }
    );
}

// ----------------------------------
// Load MediaPipe
// ----------------------------------

async function loadHandLandmarker() {

    const vision = await FilesetResolver.forVisionTasks(
        "/wasm"
    );

    handLandmarker = await HandLandmarker.createFromOptions(
        vision,
        {
            baseOptions: {
                modelAssetPath: "/models/hand_landmarker.task"
            },

            runningMode: "VIDEO",
            numHands: 1
        }
    );

    drawingUtils = new DrawingUtils(ctx);
}


// ----------------------------------
// Preprocess camera frame
// ----------------------------------

function preprocessImage(image) {

    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");

    canvas.width = 300;
    canvas.height = 300;

    ctx.drawImage(image, 0, 0, 300, 300);

    const imageData = ctx.getImageData(
        0, 0, 300, 300
    ).data;

    const tensorData = new Float32Array(
        3 * 300 * 300
    );

    for (let i = 0; i < 300 * 300; i++) {

        const r = imageData[i * 4];
        const g = imageData[i * 4 + 1];
        const b = imageData[i * 4 + 2];

        tensorData[i] = r / 255.0;
        tensorData[i + 300 * 300] = g / 255.0;
        tensorData[i + 2 * 300 * 300] = b / 255.0;
    }

    return new ort.Tensor(
        "float32",
        tensorData,
        [1, 3, 300, 300]
    );
}

// ----------------------------------
// Soft Max
// ----------------------------------

function softmax(logits, selectedIndex = null) {
    const max = Math.max(...logits);

    const expValues = logits.map(
        value => Math.exp(value - max)
    );

    const sum = expValues.reduce(
        (a, b) => a + b, 0
    );

    const probabilities = expValues.map(
        value => value / sum
    );

    if (selectedIndex !== null) {
        return probabilities[selectedIndex];
    }

    return probabilities;
}

// ----------------------------------
// CNN inference
// ----------------------------------

async function predict(image) {

    const inputTensor = preprocessImage(image);

    const feeds = {
        [session.inputNames[0]]: inputTensor
    };

    const outputs = await session.run(feeds);
    const outputTensor = outputs[session.outputNames[0]];

    const logits = outputTensor.data;

    let score = softmax(logits, classes.indexOf(REQUIRED_GESTURE));
    
    if (sessionConfidenceScoreLetPush) {
        sessionConfidenceScore.push(score)
    }
    
    let maxIndex = 0;

    for (let i = 1; i < logits.length; i++) {

        if (logits[i] > logits[maxIndex]) {
            maxIndex = i;
        }
    }

    return classes[maxIndex];
}


// ----------------------------------
// Check hand detection and stability
// ----------------------------------

function checkHand() {

    const detection = handLandmarker.detectForVideo(
        camera,
        performance.now()
    );

    const landmarks = detection.landmarks[0];

    if (landmarks) {
        drawHandSkeleton(landmarks);
    } else {
        drawHandSkeleton(null);
    }

    if (!detection.landmarks || detection.landmarks.length === 0) {

        previousWrist = null;

        return {
            detected: false,
            stable: false
        };
    }

    // Landmark 0 is the wrist.
    const wrist = detection.landmarks[0][0];

    let stable = false;

    if (previousWrist !== null) {

        const dx = wrist.x - previousWrist.x;
        const dy = wrist.y - previousWrist.y;

        const distance = Math.sqrt(
            dx * dx + dy * dy
        );

        // Maximum allowed wrist movement between samples.
        stable = distance <= 0.04;
    }

    previousWrist = {
        x: wrist.x,
        y: wrist.y
    };

    return {
        detected: true,
        stable: stable
    };
}


// ----------------------------------
// Verify gesture and duration
// ----------------------------------

function verifyGesture(
    detectedGesture,
    handStatus
) {

    predictedClass.textContent = 
        `Classification: ${detectedGesture}`;

    if (completed) {
        resetButton.disabled = false;

        sessionConfidenceScoreLetPush = false;
        let sessionConfidenceScoreSum = sessionConfidenceScore.reduce((a, b) => a + b, 0);
        let sessionConfidenceScoreLength = sessionConfidenceScore.length;
        

        confidenceScore.textContent = `Average Accuracy: ${
            (sessionConfidenceScoreSum/sessionConfidenceScoreLength * 100).toFixed(2)
        }%`;

        return;
    }

    const validFrame =
        detectedGesture === REQUIRED_GESTURE &&
        handStatus.detected &&
        handStatus.stable;

    if (!validFrame) {

        startTime = null;

        sessionConfidenceScore = []
        confidenceScore.textContent = `Average Accuracy: ___`;

        progress.textContent = "Progress: 0/5 seconds";

        if (!handStatus.detected) {
            result.textContent = "No hand detected.";
        }
        else if (!handStatus.stable) {
            result.textContent = "Keep your hand steady.";
        }

        return;
    }

    // Start timer on first valid sample.
    if (startTime === null) {
        startTime = Date.now();
    }

    const elapsed = Date.now() - startTime;

    const seconds = Math.min(
        elapsed / 1000,
        REQUIRED_DURATION / 1000
    );

    progress.textContent =
        `Progress: ${seconds.toFixed(1)}/5 seconds`;

    result.textContent =
        `Correct gesture! Hold it steady.`;

    if (elapsed >= REQUIRED_DURATION) {

        completed = true;

        result.textContent =
            "Gesture successfully confirmed!";

        progress.textContent = "Completed!";
    }
}


// ----------------------------------
// Camera processing loop
// ----------------------------------

let processing = false;

async function processFrame() {

    if (!processing) {
        return;
    }

    try {

        // Check hand position using MediaPipe.
        const handStatus = checkHand();

        // Classify frame using your existing CNN.
        const detectedGesture = await predict(camera);

        console.log({
            gesture: detectedGesture,
            handDetected: handStatus.detected,
            handStable: handStatus.stable
        });

        verifyGesture(
            detectedGesture,
            handStatus
        );

    } catch (error) {

        console.error("Processing error:", error);

        result.textContent = "Frame processing failed.";
    }

    if (processing) {

        setTimeout(
            processFrame,
            SAMPLE_INTERVAL
        );
    }
}


// ----------------------------------
// Start camera
// ----------------------------------

async function startCamera() {

    if (!session || !handLandmarker) {

        result.textContent = "Models are still loading.";
        return;
    }

    try {

        cameraStream =
            await navigator.mediaDevices.getUserMedia({
                video: true,
                audio: false
            });

        camera.srcObject = cameraStream;

        await camera.play();

        startTime = null;
        previousWrist = null;
        completed = false;

        processing = true;

        result.textContent = "Camera started.";

        processFrame();

    } catch (error) {

        console.error("Camera error:", error);

        result.textContent = "Unable to access camera.";
    }
}

// ----------------------------------
// Stop camera
// ----------------------------------

function stopCamera() {

    processing = false;

    if (cameraStream) {

        cameraStream.getTracks().forEach(
            track => track.stop()
        );

        cameraStream = null;
    }

    camera.srcObject = null;

    startTime = null;
    previousWrist = null;
    completed = false;

    progress.textContent = "Progress: 0/5 seconds";
    result.textContent = "Camera stopped.";
}


// ----------------------------------
// Event listeners
// ----------------------------------

startButton.addEventListener(
    "click",
    startCamera
);

stopButton.addEventListener(
    "click",
    stopCamera
);


// ----------------------------------
// Initialize models
// ----------------------------------

async function initialize() {

    try {

        await Promise.all([
            loadModel(),
            loadHandLandmarker()
        ]);

        result.textContent = "Models ready. Start camera.";

    } catch (error) {

        console.error("Initialization failed:", error);

        result.textContent = "Failed to load models.";
    }
}

initialize();