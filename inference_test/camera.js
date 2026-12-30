let camera = document.getElementById("camera");
let camera_message = document.getElementById("camera_message");
let media_stream = null;

async function openCamera(){
    try {
        media_stream = await navigator.mediaDevices.getUserMedia({video : true})
        camera.srcObject = media_stream;
    } catch (error) {
        camera_message.innerHTML = "Error: please fix your camera and refresh the page."
    }
}

openCamera()