import './style.css'
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/Addons.js';

// Scene
const scene = new THREE.Scene();


// Renderer
const renderer = new THREE.WebGLRenderer();
const container = document.getElementById("scene-container");
const width = container.clientWidth;
const height = container.clientHeight;


// Camera
const camera = new THREE.PerspectiveCamera(
    75,
    width / height,
    0.1,
    1000
);
camera.position.set(0, 30, 25);
camera.lookAt(0, 0, 0);

renderer.setSize(width, height);
renderer.setPixelRatio(window.devicePixelRatio);
container.appendChild(renderer.domElement);


// Lighting
const ambientLight = new THREE.AmbientLight(0xffffff, 0.7);
scene.add(ambientLight);

const sunLight = new THREE.DirectionalLight(0xffffff, 1);
sunLight.position.set(10, 20, 10);
scene.add(sunLight);

// controls
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.05;
controls.target.set(0, 0, 0);


// GLOBAL STATE
let isPlaying = false;
let currentLandscape = "bowl";
let showTrails = true;

const defaultStart = { x: 5, y: 5 };
let startPosition = { ...defaultStart };

let optimizers = [];

let rideTarget = null;
let rideLocked = false;


function createOptimizer(type) {
    return {
        type,
        x: startPosition.x,
        y: startPosition.y,
        vx: 0,
        vy: 0,
        sx: 0,
        sy: 0,
        t: 0,
        lr: 0.05,
        beta1: 0.9,
        beta2: 0.999,
        active: true,
        trailPoints: [],
        trailLine: null
    };
}

optimizers.push(createOptimizer("gd"));
optimizers.push(createOptimizer("momentum"));
optimizers.push(createOptimizer("nag"));
optimizers.push(createOptimizer("adagrad"));
optimizers.push(createOptimizer("rmsprop"));
optimizers.push(createOptimizer("adam"));



// LOSS FUNCTIONS
function loss(x, y) {
    if (currentLandscape === "bowl") {
        return 0.1 * (x * x + y * y);
    }
    if (currentLandscape === "ravine") {
        return 0.005 * x * x + 0.12 * y * y;
    }
    if (currentLandscape === "multi") {
        const bowl = 0.05 * (x * x + y * y);

        const r1 = (x - 2) * (x - 2) + (y - 1) * (y - 1);
        const well1 = 2 * Math.exp(-r1 / 0.5);

        const r2 = (x + 2) * (x + 2) + (y + 1) * (y + 1);
        const well2 = 4 * Math.exp(-r2 / 3);

        return bowl - well1 - well2;
    }
    if (currentLandscape === "saddle") {
        return 0.1 * (x * x - y * y);
    }
    if (currentLandscape === "hills") {
        return Math.sin(x) + Math.cos(y);
    }
    if (currentLandscape === "plateau") {
        return 2 * Math.tanh(0.5 * x) + 2 * Math.tanh(0.5 * y);
    }
    if (currentLandscape === "plateau2") {
        const scale = 0.8;
        const spacing = 4;

        const terracesX =
            Math.tanh(scale * (x + spacing)) +
            Math.tanh(scale * x) +
            Math.tanh(scale * (x - spacing));

        const terracesY =
            Math.tanh(scale * (y + spacing)) +
            Math.tanh(scale * y) +
            Math.tanh(scale * (y - spacing));

        return 2 * terracesX + 2 * terracesY;
    }
}



// GRADIENT FUNCTIONS
function gradient(x, y) {
    if (currentLandscape === "bowl") {
        return {
            dx: 0.2 * x,
            dy: 0.2 * y
        };
    }

    if (currentLandscape === "ravine") {
        return {
            dx: 0.01 * x,
            dy: 0.24 * y
        };
    }

    if (currentLandscape === "multi") {
        const bowl_dx = 0.1 * x;
        const bowl_dy = 0.1 * y;

        const r1 = (x - 2) * (x - 2) + (y - 1) * (y - 1);
        const e1 = Math.exp(-r1 / 0.5);

        const well1_dx = 2 * e1 * (-2 * (x - 2) / 0.5);
        const well1_dy = 2 * e1 * (-2 * (y - 1) / 0.5);

        const r2 = (x + 2) * (x + 2) + (y + 1) * (y + 1);
        const e2 = Math.exp(-r2 / 3);

        const well2_dx = 4 * e2 * (-2 * (x + 2) / 3);
        const well2_dy = 4 * e2 * (-2 * (y + 1) / 3);

        return {
            dx: bowl_dx - well1_dx - well2_dx,
            dy: bowl_dy - well1_dy - well2_dy
        };
    }
    if (currentLandscape === "saddle") {
        return {
            dx: 0.2 * x,
            dy: -0.2 * y
        };
    }
    if (currentLandscape === "hills") {
        return {
            dx: Math.cos(x),
            dy: -Math.sin(y)
        };
    }
    if (currentLandscape === "plateau") {
        const dx = 2 * 0.5 * (1 - Math.pow(Math.tanh(0.5 * x), 2));
        const dy = 2 * 0.5 * (1 - Math.pow(Math.tanh(0.5 * y), 2));

        return { dx, dy };
    }
    if (currentLandscape === "plateau2") {
        const scale = 0.8;
        const spacing = 4;

        const dx =
            2 * scale * (
                (1 - Math.pow(Math.tanh(scale * (x + spacing)), 2)) +
                (1 - Math.pow(Math.tanh(scale * x), 2)) +
                (1 - Math.pow(Math.tanh(scale * (x - spacing)), 2))
            );

        const dy =
            2 * scale * (
                (1 - Math.pow(Math.tanh(scale * (y + spacing)), 2)) +
                (1 - Math.pow(Math.tanh(scale * y), 2)) +
                (1 - Math.pow(Math.tanh(scale * (y - spacing)), 2))
            );

        return { dx, dy };
    }

}


// Landscape creation
let landscapeMesh;

function buildLandscape() {

    if (landscapeMesh) {
        scene.remove(landscapeMesh);
    }

    const geometry = new THREE.PlaneGeometry(20, 20, 150, 150);
    const position = geometry.attributes.position;

    let minHeight = Infinity;
    let maxHeight = -Infinity;

    for (let i = 0; i < position.count; i++) {

        const x = position.getX(i);
        const y = position.getY(i);

        const z = loss(x, y);

        position.setZ(i, z);

        if (z < minHeight) minHeight = z;
        if (z > maxHeight) maxHeight = z;
    }

    const colors = [];

    const lowColor = new THREE.Color(0x313695);
    const midColor = new THREE.Color(0xffffff);
    const highColor = new THREE.Color(0xa50026);

    for (let i = 0; i < position.count; i++) {

        const z = position.getZ(i);

        // Normalize height between 0 and 1
        const t = (z - minHeight) / (maxHeight - minHeight);

        const color = new THREE.Color();

        if (t < 0.5) {
            // Blue → White
            color.copy(lowColor).lerp(midColor, t * 2);
        } else {
            // White → Red
            color.copy(midColor).lerp(highColor, (t - 0.5) * 2);
        }

        colors.push(color.r, color.g, color.b);
    }

    geometry.setAttribute(
        'color',
        new THREE.Float32BufferAttribute(colors, 3)
    );

    geometry.computeVertexNormals();

    const material = new THREE.MeshStandardMaterial({
        vertexColors: true,
        roughness: 0.5,
        metalness: 0.05
    });

    landscapeMesh = new THREE.Mesh(geometry, material);
    landscapeMesh.rotation.x = -Math.PI / 2;

    scene.add(landscapeMesh);
}

buildLandscape();



function updateOptimizers() {
    for (let opt of optimizers) {
        if (!opt.active) continue;
        const grad = gradient(opt.x, opt.y);
        if (opt.type === "gd") {
            const lr = opt.lr
            opt.x -= lr * grad.dx;
            opt.y -= lr * grad.dy;
        }

        if (opt.type === "momentum") {
            const beta = opt.beta1;
            const lr = opt.lr;
            opt.vx = beta * opt.vx + grad.dx;
            opt.vy = beta * opt.vy + grad.dy;

            opt.x -= lr * opt.vx;
            opt.y -= lr * opt.vy;
        }

        if (opt.type === "nag") {
            const beta = opt.beta1;
            const lr = opt.lr;

            const lookX = opt.x - beta * opt.vx;
            const lookY = opt.y - beta * opt.vy;

            const lookGrad = gradient(lookX, lookY);

            opt.vx = beta * opt.vx + lookGrad.dx;
            opt.vy = beta * opt.vy + lookGrad.dy;

            opt.x -= lr * opt.vx;
            opt.y -= lr * opt.vy;
        }

        if (opt.type === "adagrad") {
            const epsilon = 1e-8;
            const lr = opt.lr;

            opt.sx += grad.dx * grad.dx;
            opt.sy += grad.dy * grad.dy;

            opt.x -= (lr * grad.dx) / (Math.sqrt(opt.sx) + epsilon);
            opt.y -= (lr * grad.dy) / (Math.sqrt(opt.sy) + epsilon);
        }


        if (opt.type === "rmsprop") {
            const beta = opt.beta2;
            const epsilon = 1e-8;
            const lr = opt.lr;

            opt.sx = beta * opt.sx + (1 - beta) * (grad.dx * grad.dx);
            opt.sy = beta * opt.sy + (1 - beta) * (grad.dy * grad.dy);

            opt.x -= (lr * grad.dx) / (Math.sqrt(opt.sx) + epsilon);
            opt.y -= (lr * grad.dy) / (Math.sqrt(opt.sy) + epsilon);
        }

        if (opt.type === "adam") {
            const beta1 = opt.beta1;   // momentum decay
            const beta2 = opt.beta2; // RMS decay
            const epsilon = 1e-8;
            const lr = opt.lr;

            opt.t += 1;

            opt.vx = beta1 * opt.vx + (1 - beta1) * grad.dx;
            opt.vy = beta1 * opt.vy + (1 - beta1) * grad.dy;

            opt.sx = beta2 * opt.sx + (1 - beta2) * (grad.dx * grad.dx);
            opt.sy = beta2 * opt.sy + (1 - beta2) * (grad.dy * grad.dy);

            const mHatX = opt.vx / (1 - Math.pow(beta1, opt.t));
            const mHatY = opt.vy / (1 - Math.pow(beta1, opt.t));

            const vHatX = opt.sx / (1 - Math.pow(beta2, opt.t));
            const vHatY = opt.sy / (1 - Math.pow(beta2, opt.t));

            opt.x -= (lr * mHatX) / (Math.sqrt(vHatX) + epsilon);
            opt.y -= (lr * mHatY) / (Math.sqrt(vHatY) + epsilon);
        }

        opt.x = THREE.MathUtils.clamp(opt.x, -10, 10);
        opt.y = THREE.MathUtils.clamp(opt.y, -10, 10);
    }

}

// Create ball function
function createBall(color) {
    return new THREE.Mesh(
        new THREE.SphereGeometry(0.4, 32, 32),
        new THREE.MeshStandardMaterial({ color })
    );
}

for (let opt of optimizers) {
    let color;
    if (opt.type === "gd") color = 0xff0000;
    if (opt.type === "momentum") color = 0x00ff00;
    if (opt.type === "nag") color = 0x0000ff;
    if (opt.type === "adagrad") color = 0xffd700;
    if (opt.type === "rmsprop") color = 0x00ffff;
    if (opt.type === "adam") color = 0xff00ff;
    opt.mesh = createBall(color);
    scene.add(opt.mesh);
    const trailMaterial = new THREE.LineBasicMaterial({ color });

    const trailGeometry = new THREE.BufferGeometry();
    trailGeometry.setAttribute(
        'position',
        new THREE.Float32BufferAttribute([], 3)
    );

    opt.trailLine = new THREE.Line(trailGeometry, trailMaterial);
    scene.add(opt.trailLine);
}


function renderState() {
    for (let opt of optimizers) {
        opt.mesh.visible = opt.active;
        if (!opt.active) continue;
        const height = loss(opt.x, opt.y);
        opt.mesh.position.set(
            opt.x,
            height,
            -opt.y
        );

        if (showTrails) {
            // Add current position to trail
            opt.trailPoints.push(
                opt.x,
                height,
                -opt.y
            );

            // Limit trail length (optional)
            if (opt.trailPoints.length > 3000) {
                opt.trailPoints.splice(0, 3);
            }

            // Update geometry
            opt.trailLine.geometry.setAttribute(
                'position',
                new THREE.Float32BufferAttribute(opt.trailPoints, 3)
            );
        }
    }
}



const raycaster = new THREE.Raycaster();
const mouse = new THREE.Vector2();

window.addEventListener("pointerdown", (event) => {
    if (isPlaying) return; //only allow when paused
    const rect = renderer.domElement.getBoundingClientRect();

    mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    // cast ray
    raycaster.setFromCamera(mouse, camera);

    const intersects = raycaster.intersectObject(landscapeMesh);
    if (intersects.length > 0) {
        const point = intersects[0].point;
        const newX = point.x;
        const newY = -point.z;

        // reset optimizer
        startPosition.x = newX;
        startPosition.y = newY;

        for (let opt of optimizers) {
            opt.x = newX;
            opt.y = newY;
            opt.vx = 0;
            opt.vy = 0;
            opt.sx = 0;
            opt.sy = 0;
            opt.t = 0;
            opt.trailPoints = [];
            opt.trailLine.geometry.setAttribute(
                'position',
                new THREE.Float32BufferAttribute([], 3)
            );
        }

        renderState();
    }
});

function resizeRenderer() {
    const width = container.clientWidth;
    const height = container.clientHeight;

    renderer.setSize(width, height);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
}

window.addEventListener("resize", resizeRenderer);
resizeRenderer();


// Animation Loop
function animate() {
    requestAnimationFrame(animate);
    if (isPlaying) {
        updateOptimizers();
    }
    renderState();
    if (rideTarget && rideLocked) {

        const height = loss(rideTarget.x, rideTarget.y);

        const targetPosition = new THREE.Vector3(
            rideTarget.x,
            height + 4,
            -rideTarget.y
        );

        camera.position.lerp(targetPosition, 0.1);

        camera.lookAt(
            rideTarget.x,
            height,
            -rideTarget.y
        );

    } else {
        controls.update();
    }
    renderer.render(scene, camera);
}

animate();

// Toggle buttons
function setOptimizerActive(type, value) {
    for (let opt of optimizers) {
        if (opt.type === type) {
            opt.active = value;
        }
    }
}

document.getElementById("gdToggle").addEventListener("change", (e) => {
    setOptimizerActive("gd", e.target.checked);
});

document.getElementById("momentumToggle").addEventListener("change", (e) => {
    setOptimizerActive("momentum", e.target.checked);
});

document.getElementById("nagToggle").addEventListener("change", (e) => {
    setOptimizerActive("nag", e.target.checked);
});

document.getElementById("AdaToggle").addEventListener("change", (e) => {
    setOptimizerActive("adagrad", e.target.checked);
});

document.getElementById("rmsToggle").addEventListener("change", (e) => {
    setOptimizerActive("rmsprop", e.target.checked);
});

document.getElementById("adamToggle").addEventListener("change", (e) => {
    setOptimizerActive("adam", e.target.checked);
});


// Play/Pause control
const btn = document.getElementById("playBtn");
btn.addEventListener("click", () => {
    isPlaying = !isPlaying;

    if (isPlaying && rideTarget) {
        rideLocked = true;
    }

    if (!isPlaying) {
        rideLocked = false;
    }

    btn.textContent = isPlaying ? "Pause" : "Play";
});


// Reset control
function resetSimulation() {
    isPlaying = false;

    for (let opt of optimizers) {
        opt.x = startPosition.x;
        opt.y = startPosition.y;
        opt.vx = 0;
        opt.vy = 0;
        opt.sx = 0;
        opt.sy = 0;
        opt.t = 0;
        opt.trailPoints = [];
        opt.trailLine.geometry.setAttribute(
            'position',
            new THREE.Float32BufferAttribute([], 3)
        );
    }

    renderState();
    document.getElementById("playBtn").textContent = "Play";
}

document.getElementById("resetBtn").addEventListener("click", resetSimulation);


// landscape selection
const landscapeSelect = document.getElementById("landscapeSelect");
landscapeSelect.addEventListener("change", (e) => {
    if (isPlaying) return;
    currentLandscape = e.target.value;

    buildLandscape();
    resetSimulation();
})


// Optimizer hyperparameters
const gd = optimizers.find(o => o.type === "gd");
const momentum = optimizers.find(o => o.type === "momentum");
const nag = optimizers.find(o => o.type === "nag");
const adagrad = optimizers.find(o => o.type === "adagrad");
const rms = optimizers.find(o => o.type === "rmsprop");
const adam = optimizers.find(o => o.type === "adam");


document.getElementById("gd-lr").addEventListener("input", e => {
    gd.lr = parseFloat(e.target.value);
});

document.getElementById("mom-lr").addEventListener("input", e => {
    momentum.lr = parseFloat(e.target.value);
});

document.getElementById("mom-beta").addEventListener("input", e => {
    momentum.beta1 = parseFloat(e.target.value);
});

document.getElementById("nag-lr").addEventListener("input", e => {
    nag.lr = parseFloat(e.target.value);
});

document.getElementById("nag-beta").addEventListener("input", e => {
    nag.beta1 = parseFloat(e.target.value);
});

document.getElementById("ada-lr").addEventListener("input", e => {
    adagrad.lr = parseFloat(e.target.value);
});

document.getElementById("rms-lr").addEventListener("input", e => {
    rms.lr = parseFloat(e.target.value);
});

document.getElementById("rms-beta").addEventListener("input", e => {
    rms.beta2 = parseFloat(e.target.value);
});

document.getElementById("adam-lr").addEventListener("input", e => {
    adam.lr = parseFloat(e.target.value);
});

document.getElementById("adam-b1").addEventListener("input", e => {
    adam.beta1 = parseFloat(e.target.value);
});

document.getElementById("adam-b2").addEventListener("input", e => {
    adam.beta2 = parseFloat(e.target.value);
});

document.getElementById("trailToggle").addEventListener("change", (e) => {
    showTrails = e.target.checked;

    if (!showTrails) {
        for (let opt of optimizers) {
            opt.trailPoints = [];
            opt.trailLine.geometry.setAttribute(
                'position',
                new THREE.Float32BufferAttribute([], 3)
            );
        }
    }
});


// Parameter value display
function bindSlider(sliderId, valueId, callback, decimals = 3) {
    const slider = document.getElementById(sliderId);
    const valueSpan = document.getElementById(valueId);

    valueSpan.textContent = slider.value;

    slider.addEventListener("input", (e) => {
        const value = parseFloat(e.target.value);
        valueSpan.textContent = value.toFixed(decimals);
        callback(value);
    });
}

// Bind All Sliders
bindSlider("gd-lr", "gd-lr-value", v => gd.lr = v);

bindSlider("mom-lr", "mom-lr-value", v => momentum.lr = v);
bindSlider("mom-beta", "mom-beta-value", v => momentum.beta1 = v);

bindSlider("nag-lr", "nag-lr-value", v => nag.lr = v);
bindSlider("nag-beta", "nag-beta-value", v => nag.beta1 = v);

bindSlider("ada-lr", "ada-lr-value", v => adagrad.lr = v);

bindSlider("rms-lr", "rms-lr-value", v => rms.lr = v);
bindSlider("rms-beta", "rms-beta-value", v => rms.beta2 = v);

bindSlider("adam-lr", "adam-lr-value", v => adam.lr = v);
bindSlider("adam-b1", "adam-b1-value", v => adam.beta1 = v);
bindSlider("adam-b2", "adam-b2-value", v => adam.beta2 = v);

function updateCardState(toggleId, cardId) {
    const toggle = document.getElementById(toggleId);
    const card = document.getElementById(cardId);

    toggle.addEventListener("change", () => {
        card.classList.toggle("inactive", !toggle.checked);
    });
}

updateCardState("gdToggle", "gd-card");
updateCardState("momentumToggle", "momentum-card");
updateCardState("nagToggle", "nag-card");
updateCardState("AdaToggle", "adagrad-card");
updateCardState("rmsToggle", "rms-card");
updateCardState("adamToggle", "adam-card");


// Select optimizer to ride
const rideSelect = document.getElementById("rideSelect");

rideSelect.addEventListener("change", (e) => {

    if (isPlaying) {
        rideSelect.value = rideTarget ? rideTarget.type : "none";
        return;
    }

    const value = e.target.value;

    if (value === "none") {
        rideTarget = null;
        return;
    }

    rideTarget = optimizers.find(o => o.type === value);

    const height = loss(rideTarget.x, rideTarget.y);

    camera.position.set(
        rideTarget.x + 2,
        height + 4,
        -rideTarget.y + 2
    );

    camera.lookAt(
        rideTarget.x,
        height,
        -rideTarget.y
    );

});



