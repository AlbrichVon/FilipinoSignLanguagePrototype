
import * as ort from 'onnxruntime-web';

// Classification labels
const classes = [
    "A",
    "B",
    "C"
];

// DOM elements
const imageInput = document.getElementById("imageInput");
const preview = document.getElementById("preview");
const predictButton = document.getElementById("predictButton");
const result = document.getElementById("result");

let session = null;

// Load model
async function loadModel() {
    session = await ort.InferenceSession.create(
        "FSL.onnx"
    );

    console.log("Model loaded!");
    console.log("Inputs:", session.inputNames);
    console.log("Outputs:", session.outputNames);
}

// Load selected image
imageInput.addEventListener("change", () => {
    const file = imageInput.files[0];

    if (file) {
        preview.src = URL.createObjectURL(file);
    }
});

// Convert image into ONNX tensor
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

        // Convert NHWC RGBA to NCHW RGB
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

// Run inference
async function predict() {

    if (!session) {
        result.textContent = "Model not loaded!";
        return;
    }

    if (!preview.complete || !preview.naturalWidth) {
        result.textContent = "Please select an image first.";
        return;
    }

    // Preprocessing
    const inputTensor = preprocessImage(preview);

    // Model input
    const feeds = {
        [session.inputNames[0]]: inputTensor
    };

    // Inference
    const outputs = await session.run(feeds);

    // Get logits
    const logits = outputs[session.outputNames[0]].data;

    // Find highest-scoring class
    let maxIndex = 0;

    for (let i = 1; i < logits.length; i++) {
        if (logits[i] > logits[maxIndex]) {
            maxIndex = i;
        }
    }

    result.textContent = `Prediction: ${classes[maxIndex]}`;

    console.log("Logits:", logits);
}

// Button event
predictButton.addEventListener("click", predict);

// Initialize
loadModel().catch(error => {
    console.error("Model loading failed:", error);
    result.textContent = "Failed to load model.";
});
