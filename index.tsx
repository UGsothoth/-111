import * as THREE from 'three';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';

// --- GLOBAL STATE ---
type Mode = 'TREE' | 'SCATTER' | 'FOCUS';

interface AppState {
    mode: Mode;
    focusedTarget: THREE.Object3D | null;
    handInteraction: { 
        x: number; 
        y: number; 
        targetX: number;
        targetY: number;
        active: boolean; 
        influence: number;
    };
}

const STATE: AppState = {
    mode: 'TREE',
    focusedTarget: null,
    handInteraction: { x: 0, y: 0, targetX: 0, targetY: 0, active: false, influence: 0 }
};

// --- CONSTANTS ---
const PARTICLE_COUNT = 3200; // High count for density
const DUST_COUNT = 2000;
const TREE_HEIGHT = 50;
const TREE_RADIUS_BASE = 18;

// --- CLASS: Particle (Manages individual logic) ---
class Particle {
    mesh: THREE.Object3D;
    type: string;
    treePos: THREE.Vector3;
    scatterPos: THREE.Vector3;
    textPos: THREE.Vector3 | null; // Target position for Text mode
    baseScale: THREE.Vector3;
    rotVelocity: THREE.Vector3;

    constructor(mesh: THREE.Object3D, type = 'DECOR') {
        this.mesh = mesh;
        this.type = type; // DECOR, PHOTO, DUST, STAR
        
        // Position logic
        this.treePos = new THREE.Vector3();
        this.scatterPos = new THREE.Vector3();
        this.textPos = null;
        this.baseScale = mesh.scale.clone();
        
        // Random scatter
        const theta = Math.random() * Math.PI * 2;
        const phi = Math.acos((Math.random() * 2) - 1);
        const r = 15 + Math.random() * 25; // Wider scatter
        this.scatterPos.set(
            r * Math.sin(phi) * Math.cos(theta),
            r * Math.sin(phi) * Math.sin(theta),
            r * Math.cos(phi)
        );

        // Rotation velocity for Scatter mode
        this.rotVelocity = new THREE.Vector3(
            (Math.random() - 0.5) * 0.05,
            (Math.random() - 0.5) * 0.05,
            (Math.random() - 0.5) * 0.05
        );
    }

    update(targetPos: THREE.Vector3, dt: number) {
        // Lerp Position
        // The star (last added) follows strictly, others have some ease variation
        const lerpSpeed = this.type === 'STAR' ? 0.1 : 0.05;

        // Special handling for Scatter Mode with Text
        if (STATE.mode === 'SCATTER' && this.textPos) {
            this.mesh.position.lerp(this.textPos, 0.04);
            
            // Reduce rotation so text is readable, face camera
            this.mesh.rotation.x *= 0.9;
            this.mesh.rotation.y *= 0.9;
            this.mesh.rotation.z *= 0.9;
            this.mesh.lookAt(0, 0, 100); // Look towards front
            
            // Critical: Reduce scale significantly to act like high-res pixels
            // Star keeps its size relatively
            const targetScale = this.type === 'STAR' ? this.baseScale : this.baseScale.clone().multiplyScalar(0.4);
            this.mesh.scale.lerp(targetScale, 0.1);
            return;
        }

        this.mesh.position.lerp(targetPos, lerpSpeed);

        // Mode specific logic
        if (STATE.mode === 'SCATTER') {
            // Free floating particles (not part of text)
            this.mesh.rotation.x += this.rotVelocity.x;
            this.mesh.rotation.y += this.rotVelocity.y;
            this.mesh.rotation.z += this.rotVelocity.z;
            // Reset scale
            this.mesh.scale.lerp(this.baseScale, 0.1);
        } 
        else if (STATE.mode === 'FOCUS') {
            if (this.mesh === STATE.focusedTarget) {
                // Focus target logic handled in main loop for precision
            } else {
                 this.mesh.scale.lerp(this.baseScale, 0.1);
                 // Look at center to reset chaotic rotations slightly
                 if (this.type !== 'STAR') this.mesh.lookAt(0,0,0);
            }
        }
        else {
            // Tree Mode
            if (this.type === 'STAR') {
                this.mesh.rotation.y += 0.02; // Star spins nicely
                this.mesh.rotation.x = 0;
                this.mesh.rotation.z = 0;
            } else {
                this.mesh.rotation.y += 0.005; // Gentle spin for ornaments
                this.mesh.rotation.x += 0.002;
            }
            this.mesh.scale.lerp(this.baseScale, 0.1);
        }
    }
}

// --- MAIN APP ---
class App {
    container: HTMLElement;
    particles: Particle[];
    dustParticles: any[];
    mainGroup: THREE.Group;
    photoMeshes: Particle[];
    renderer!: THREE.WebGLRenderer;
    scene!: THREE.Scene;
    camera!: THREE.PerspectiveCamera;
    composer!: EffectComposer;
    handLandmarker: any;

    constructor() {
        this.container = document.body;
        this.particles = [];
        this.dustParticles = [];
        this.mainGroup = new THREE.Group();
        this.photoMeshes = [];

        this.initThree();
        this.initPostProcessing();
        this.initContent();
        this.initListeners();
        
        // Start Vision asynchronously
        this.initVision().then(() => {
            const el = document.getElementById('gesture-status');
            if (el) el.innerText = "Vision Ready: Show Hand";
        });

        // Start Loop
        this.animate();

        // Remove Loader
        setTimeout(() => {
            const loader = document.getElementById('loader');
            if (loader) {
                loader.style.opacity = '0';
                setTimeout(() => loader.remove(), 1000);
            }
        }, 1500);
    }

    initThree() {
        // Renderer
        this.renderer = new THREE.WebGLRenderer({ antialias: true });
        this.renderer.setSize(window.innerWidth, window.innerHeight);
        this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
        this.renderer.toneMapping = THREE.ReinhardToneMapping;
        this.renderer.toneMappingExposure = 2.0;
        this.container.appendChild(this.renderer.domElement);

        // Scene & Camera
        this.scene = new THREE.Scene();
        this.camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.1, 1000);
        this.camera.position.set(0, 5, 60);

        // Environment
        const pmremGenerator = new THREE.PMREMGenerator(this.renderer);
        this.scene.environment = pmremGenerator.fromScene(new RoomEnvironment(), 0.04).texture;

        // Lighting
        const ambient = new THREE.AmbientLight(0xffffff, 0.4);
        this.scene.add(ambient);

        const innerLight = new THREE.PointLight(0xffaa00, 2, 40);
        this.scene.add(innerLight);

        // Main warm highlight
        const spotGold = new THREE.SpotLight(0xffeebb, 1000);
        spotGold.position.set(30, 40, 40);
        spotGold.angle = Math.PI / 4;
        spotGold.penumbra = 0.5;
        this.scene.add(spotGold);

        // Cool rim light
        const spotBlue = new THREE.SpotLight(0x4455ff, 500);
        spotBlue.position.set(-30, 10, -30);
        this.scene.add(spotBlue);

        this.scene.add(this.mainGroup);
    }

    initPostProcessing() {
        this.composer = new EffectComposer(this.renderer);
        const renderPass = new RenderPass(this.scene, this.camera);
        this.composer.addPass(renderPass);

        const bloomPass = new UnrealBloomPass(
            new THREE.Vector2(window.innerWidth, window.innerHeight),
            0.4, // strength - reduced from 0.6 for better amplitude
            0.5,  // radius
            0.8   // threshold
        );
        this.composer.addPass(bloomPass);
    }

    createStarGeometry() {
        const shape = new THREE.Shape();
        const points = 5;
        const outerRadius = 3.5;
        const innerRadius = 1.4;
        
        // Start from top
        const startAngle = -Math.PI / 2;

        for (let i = 0; i < points * 2; i++) {
            const angle = startAngle + (i * Math.PI) / points;
            const radius = i % 2 === 0 ? outerRadius : innerRadius;
            const x = Math.cos(angle) * radius;
            const y = Math.sin(angle) * radius; // y is flipped in Shape usually, but we extrude z
            if (i === 0) shape.moveTo(x, y);
            else shape.lineTo(x, y);
        }
        shape.closePath();

        const extrudeSettings = { 
            depth: 0.8, 
            bevelEnabled: true, 
            bevelSegments: 2, 
            steps: 2, 
            bevelSize: 0.2, 
            bevelThickness: 0.2 
        };
        const geo = new THREE.ExtrudeGeometry(shape, extrudeSettings);
        // Center the geometry
        geo.computeBoundingBox();
        const centerOffset = - 0.5 * ( geo.boundingBox!.max.z - geo.boundingBox!.min.z );
        geo.translate( 0, 0, centerOffset );
        
        return geo;
    }

    createDefaultPhotoTexture() {
        const canvas = document.createElement('canvas');
        canvas.width = 512;
        canvas.height = 512;
        const ctx = canvas.getContext('2d');
        if (!ctx) return new THREE.Texture();
        
        // Background
        ctx.fillStyle = '#fceea7';
        ctx.fillRect(0,0,512,512);
        
        // Border
        ctx.strokeStyle = '#d4af37';
        ctx.lineWidth = 20;
        ctx.strokeRect(10,10,492,492);
        
        // Heart Drawing
        ctx.translate(256, 256);
        const s = 12;
        ctx.scale(s, s);
        ctx.translate(0, -15); // Adjust vertical center
        
        ctx.beginPath();
        // Standard Heart Shape Bezier
        ctx.moveTo(0, 0);
        ctx.bezierCurveTo(-15, -15, -30, 0, -30, 15);
        ctx.bezierCurveTo(-30, 35, 0, 55, 0, 55);
        ctx.bezierCurveTo(0, 55, 30, 35, 30, 15);
        ctx.bezierCurveTo(30, 0, 15, -15, 0, 0);
        
        ctx.fillStyle = '#aa0000'; // Dark Red like ornaments
        ctx.fill();
        
        ctx.strokeStyle = '#d4af37'; // Gold Outline
        ctx.lineWidth = 1.5;
        ctx.stroke();

        const tex = new THREE.CanvasTexture(canvas);
        tex.colorSpace = THREE.SRGBColorSpace;
        return tex;
    }

    // New Helper: Generate 3D positions from text on canvas
    generateTextPositions(count: number): THREE.Vector3[] {
        const width = 2048;
        const height = 1024;
        const canvas = document.createElement('canvas');
        canvas.width = width;
        canvas.height = height;
        const ctx = canvas.getContext('2d');
        if (!ctx) return [];

        // 1. Draw Text
        ctx.fillStyle = '#000000'; // bg
        ctx.fillRect(0, 0, width, height);
        
        ctx.fillStyle = '#ffffff'; // text color for scanning
        
        // --- TEXT LAYOUT ---
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';

        // Part 1: "Merry Christmas"
        const mainText = 'Merry Christmas';
        ctx.font = 'bold 200px "Cinzel", serif';
        ctx.fillText(mainText, width / 2 - 100, height / 2 - 60);

        // Part 2: The "~" Tilde
        // Manually place it to right of text with larger size
        ctx.font = 'bold 300px "Cinzel", serif'; // Larger amplitude
        ctx.fillText('~', width / 2 + 800, height / 2 - 80); // Offset X to create space

        // Part 3: Signature
        ctx.font = 'bold 150px "Cinzel", serif'; // Larger visibility (was 100, max 200)
        ctx.textAlign = 'right';
        ctx.fillText('From: WEI', width - 250, height - 150);

        // 2. Sample Pixels
        const imageData = ctx.getImageData(0, 0, width, height);
        const data = imageData.data;
        const validPixels: number[] = []; // Store indices

        // Scan with a smaller step to ensure we get enough points for dense letters
        const step = 2; 
        for (let y = 0; y < height; y += step) {
            for (let x = 0; x < width; x += step) {
                const index = (y * width + x) * 4;
                if (data[index] > 128) { // Red channel check (white text)
                    validPixels.push(x, y);
                }
            }
        }

        // 3. Shuffle indices to randomly assign particles to text parts
        for (let i = validPixels.length / 2 - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            // Swap X
            const tempX = validPixels[i * 2];
            validPixels[i * 2] = validPixels[j * 2];
            validPixels[j * 2] = tempX;
            // Swap Y
            const tempY = validPixels[i * 2 + 1];
            validPixels[i * 2 + 1] = validPixels[j * 2 + 1];
            validPixels[j * 2 + 1] = tempY;
        }

        // 4. Map to 3D Space
        // Canvas covers e.g., 60 units width
        const positions: THREE.Vector3[] = [];
        const scaleX = 70 / width;
        const scaleY = 35 / height;

        const limit = Math.min(validPixels.length / 2, count);

        for (let i = 0; i < limit; i++) {
            const px = validPixels[i * 2];
            const py = validPixels[i * 2 + 1];
            
            // Map 0..width to -35..35
            const x = (px - width / 2) * scaleX;
            // Map 0..height to 17.5..-17.5 (Flip Y)
            const y = -(py - height / 2) * scaleY;
            
            positions.push(new THREE.Vector3(x, y, 0));
        }

        return positions;
    }

    initContent() {
        // --- Materials from Reference ---
        // 1. Matte/Rough Gold (Yellowish blocks)
        const matGold = new THREE.MeshStandardMaterial({ 
            color: 0xffcc00, 
            roughness: 0.3, 
            metalness: 0.6 
        });
        
        // 2. Glossy Dark Green
        const matGreen = new THREE.MeshPhysicalMaterial({ 
            color: 0x053305, 
            roughness: 0.2, 
            metalness: 0.1,
            clearcoat: 0.8 
        });
        
        // 3. Glowing White (The lights in the tree)
        const matWhiteGlow = new THREE.MeshStandardMaterial({ 
            color: 0xffffff,
            emissive: 0xffffee,
            emissiveIntensity: 0.8, // Reduced brightness (was 1.2)
            roughness: 0.1
        });

        // 4. Shiny Red (Ornaments)
        const matRed = new THREE.MeshPhysicalMaterial({ 
            color: 0xaa0000, 
            metalness: 0.2, 
            roughness: 0.1, 
            clearcoat: 1.0 
        });

        // 5. Star Material (Bright Gold)
        const matStar = new THREE.MeshStandardMaterial({
            color: 0xffd700,
            emissive: 0x443300,
            roughness: 0.2,
            metalness: 1.0
        });

        // Geometries
        // Reference has chunky cubes and spheres
        const geoBox = new THREE.BoxGeometry(1.2, 1.2, 1.2); 
        const geoSphere = new THREE.SphereGeometry(0.7, 32, 32);

        // Pre-calculate Text Positions
        const textPositions = this.generateTextPositions(PARTICLE_COUNT);

        // --- 1. Decor Particles ---
        for (let i = 0; i < PARTICLE_COUNT; i++) {
            const t = i / PARTICLE_COUNT;
            
            // Modified Spiral Logic for Volume
            // Adding noise to radius to make it "chunky" and not a thin surface
            const angle = t * 65 * Math.PI; // More rotations for density
            const radiusNoise = (Math.random() - 0.5) * 4.0;
            const radius = Math.max(0, (TREE_RADIUS_BASE * (1 - t)) + radiusNoise);
            const y = (t * TREE_HEIGHT) - (TREE_HEIGHT / 2);
            
            const treePos = new THREE.Vector3(
                radius * Math.cos(angle),
                y,
                radius * Math.sin(angle)
            );

            let mesh;
            const rand = Math.random();
            
            // Distribution based on visual reference: 
            // Lots of cubes (Gold, White, Green), some spheres (Green, Red, Gold)
            
            if (rand < 0.60) {
                // Cubes (60%)
                const subRand = Math.random();
                let mat;
                if (subRand < 0.4) mat = matGold;
                else if (subRand < 0.7) mat = matGreen;
                else mat = matWhiteGlow; // 30% of cubes are glowing lights
                
                mesh = new THREE.Mesh(geoBox, mat);
            } else {
                // Spheres (40%)
                const subRand = Math.random();
                let mat;
                if (subRand < 0.5) mat = matGreen;
                else if (subRand < 0.8) mat = matRed;
                else mat = matGold;

                mesh = new THREE.Mesh(geoSphere, mat);
            }

            mesh.position.copy(treePos);
            // Random rotation for that "piled up" look
            mesh.rotation.set(Math.random()*Math.PI, Math.random()*Math.PI, Math.random()*Math.PI);
            
            // Vary scale slightly
            const scaleVar = 0.8 + Math.random() * 0.6;
            mesh.scale.setScalar(scaleVar);

            const particle = new Particle(mesh, 'DECOR');
            particle.treePos.copy(treePos);
            
            // Assign Text Position if available
            if (i < textPositions.length) {
                particle.textPos = textPositions[i];
            }

            this.mainGroup.add(mesh);
            this.particles.push(particle);
        }

        // --- 2. THE STAR ---
        const starGeo = this.createStarGeometry();
        const starMesh = new THREE.Mesh(starGeo, matStar);
        const starY = (TREE_HEIGHT / 2) + 2.5;
        const starPos = new THREE.Vector3(0, starY, 0);
        
        starMesh.position.copy(starPos);
        starMesh.rotation.z = Math.PI; // Correct orientation if needed
        
        const starParticle = new Particle(starMesh, 'STAR');
        starParticle.treePos.copy(starPos);
        // Explicitly set text position for Star to be at Top-Left of 'M'
        // 'M' is roughly around x = -30
        starParticle.textPos = new THREE.Vector3(-32, 7, 0);
        
        this.mainGroup.add(starMesh);
        this.particles.push(starParticle);


        // --- 3. Dust Particles (Magical Atmosphere) ---
        const dustGeo = new THREE.BufferGeometry();
        const dustPos = [];
        for(let i=0; i<DUST_COUNT; i++) {
            const r = Math.random() * 30;
            const theta = Math.random() * Math.PI * 2;
            const phi = Math.acos((Math.random() * 2) - 1);
            dustPos.push(r * Math.sin(phi) * Math.cos(theta));
            dustPos.push(r * Math.sin(phi) * Math.sin(theta));
            dustPos.push(r * Math.cos(phi));
        }
        dustGeo.setAttribute('position', new THREE.Float32BufferAttribute(dustPos, 3));
        const dustMat = new THREE.PointsMaterial({ color: 0xfffee0, size: 0.15, transparent: true, opacity: 0.4, blending: THREE.AdditiveBlending });
        const dustSystem = new THREE.Points(dustGeo, dustMat);
        this.mainGroup.add(dustSystem);

        // --- 4. Default Photo ---
        this.addPhotoToScene(this.createDefaultPhotoTexture());
    }

    addPhotoToScene(texture: THREE.Texture) {
        // Photo Frame
        const frameGeo = new THREE.BoxGeometry(3.2, 3.2, 0.2);
        const frameMat = new THREE.MeshStandardMaterial({ color: 0xd4af37, roughness: 0.2, metalness: 0.9 });
        const photoGeo = new THREE.PlaneGeometry(3, 3);
        const photoMat = new THREE.MeshBasicMaterial({ map: texture });

        const group = new THREE.Group();
        const frame = new THREE.Mesh(frameGeo, frameMat);
        const photo = new THREE.Mesh(photoGeo, photoMat);
        photo.position.z = 0.11;
        group.add(frame);
        group.add(photo);

        // Find a spot in the tree
        const t = 0.4;
        const angle = Math.PI * 0.2; 
        const radius = (TREE_RADIUS_BASE * (1 - t)) + 2.0; 
        const y = (t * TREE_HEIGHT) - (TREE_HEIGHT / 2);

        group.position.set(radius * Math.cos(angle), y, radius * Math.sin(angle));
        group.lookAt(0, y, 0);

        const particle = new Particle(group, 'PHOTO');
        particle.treePos.copy(group.position);
        
        this.mainGroup.add(group);
        this.particles.push(particle);
        this.photoMeshes.push(particle); // Keep track for FOCUS mode
    }

    initListeners() {
        // Window Resize
        window.addEventListener('resize', () => {
            this.camera.aspect = window.innerWidth / window.innerHeight;
            this.camera.updateProjectionMatrix();
            this.renderer.setSize(window.innerWidth, window.innerHeight);
            this.composer.setSize(window.innerWidth, window.innerHeight);
        });

        // H Key to hide UI
        window.addEventListener('keydown', (e) => {
            if (e.key.toLowerCase() === 'h') {
                const ui = document.getElementById('ui-container');
                if (ui) ui.classList.toggle('ui-hidden');
            }
        });

        // File Upload
        const input = document.getElementById('imageUpload') as HTMLInputElement;
        if (input) {
            input.addEventListener('change', (e: any) => {
                const f = e.target.files[0];
                if(!f) return;
                const reader = new FileReader();
                reader.onload = (ev: any) => {
                    new THREE.TextureLoader().load(ev.target.result, (t) => {
                        t.colorSpace = THREE.SRGBColorSpace;
                        this.addPhotoToScene(t);
                    });
                }
                reader.readAsDataURL(f);
            });
        }
    }

    // --- MEDIA PIPE / COMPUTER VISION ---
    async initVision() {
        const vision = await FilesetResolver.forVisionTasks(
            "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
        );
        this.handLandmarker = await HandLandmarker.createFromOptions(vision, {
            baseOptions: {
                modelAssetPath: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
                delegate: "GPU"
            },
            runningMode: "VIDEO",
            numHands: 1
        });
        this.startWebcam();
    }

    startWebcam() {
        const video = document.getElementById('webcam') as HTMLVideoElement;
        const constraints = { video: true };
        
        if (navigator.mediaDevices && navigator.mediaDevices.getUserMedia) {
            navigator.mediaDevices.getUserMedia(constraints).then((stream) => {
                video.srcObject = stream;
                video.addEventListener('loadeddata', () => {
                    this.predictWebcam();
                });
            });
        }
    }

    predictWebcam() {
        const video = document.getElementById('webcam') as HTMLVideoElement;
        let lastVideoTime = -1;

        const predict = async () => {
            if (video.currentTime !== lastVideoTime) {
                lastVideoTime = video.currentTime;
                if (this.handLandmarker) {
                    const result = this.handLandmarker.detectForVideo(video, performance.now());
                    this.processGestures(result);
                }
            }
            requestAnimationFrame(predict);
        };
        predict();
    }

    processGestures(result: any) {
        if (!result.landmarks || result.landmarks.length === 0) {
            STATE.handInteraction.active = false;
            return;
        }

        const lm = result.landmarks[0]; // First hand
        STATE.handInteraction.active = true;

        // 1. Interaction Mapping (Palm Center index 9)
        // Map 0..1 to -PI..PI (Approx) for rotation influence
        // Set target instead of direct x/y to allow smoothing in animate
        STATE.handInteraction.targetX = (lm[9].x - 0.5) * 2; 
        STATE.handInteraction.targetY = (lm[9].y - 0.5) * 2;

        // 2. Gesture Recognition
        const thumb = new THREE.Vector3(lm[4].x, lm[4].y, lm[4].z);
        const index = new THREE.Vector3(lm[8].x, lm[8].y, lm[8].z);
        const wrist = new THREE.Vector3(lm[0].x, lm[0].y, lm[0].z);
        
        // Pinch (Focus)
        const pinchDist = thumb.distanceTo(index);
        
        // Average distance of finger tips to wrist
        const tips = [12, 16, 20];
        let totalDist = 0;
        tips.forEach(idx => {
            const tip = new THREE.Vector3(lm[idx].x, lm[idx].y, lm[idx].z);
            totalDist += tip.distanceTo(wrist);
        });
        const avgOpenness = totalDist / 3;

        const statusEl = document.getElementById('gesture-status');

        if (pinchDist < 0.05) {
            if (STATE.mode !== 'FOCUS') {
                STATE.mode = 'FOCUS';
                // Select random photo
                if (this.photoMeshes.length > 0) {
                    STATE.focusedTarget = this.photoMeshes[Math.floor(Math.random() * this.photoMeshes.length)].mesh;
                }
                if (statusEl) statusEl.innerText = "Mode: FOCUS (Pinch)";
            }
        } else if (avgOpenness < 0.25) {
            if (STATE.mode !== 'TREE') {
                STATE.mode = 'TREE';
                if (statusEl) statusEl.innerText = "Mode: TREE (Fist)";
            }
        } else if (avgOpenness > 0.4) {
            if (STATE.mode !== 'SCATTER') {
                STATE.mode = 'SCATTER';
                if (statusEl) statusEl.innerText = "Mode: SCATTER (Open)";
            }
        }
    }

    // --- ANIMATION LOOP ---
    animate() {
        requestAnimationFrame(this.animate.bind(this));
        
        const dt = 0.016; 

        // --- Interaction Smoothing ---
        // 1. Smooth Hand Coordinates (Simple Low-Pass Filter)
        STATE.handInteraction.x += (STATE.handInteraction.targetX - STATE.handInteraction.x) * 0.1;
        STATE.handInteraction.y += (STATE.handInteraction.targetY - STATE.handInteraction.y) * 0.1;

        // 2. Smooth Influence (Fade in/out effect when hand appears/disappears)
        const targetInfluence = STATE.handInteraction.active ? 1.0 : 0.0;
        STATE.handInteraction.influence += (targetInfluence - STATE.handInteraction.influence) * 0.05;


        // --- Rotation Logic ---
        let targetRotY = Date.now() * 0.0005; // Auto rotate base
        let targetRotX = 0;

        if (STATE.mode !== 'FOCUS') {
            // Apply smoothed hand interaction scaled by influence
            targetRotY += STATE.handInteraction.x * 2.0 * STATE.handInteraction.influence;
            targetRotX = STATE.handInteraction.y * 1.0 * STATE.handInteraction.influence;
        }

        // Smoothly interpolate group rotation
        // In SCATTER (Text) mode, we might want less global rotation to make text readable
        const rotDamping = STATE.mode === 'SCATTER' ? 0.02 : 0.05;
        
        // In SCATTER mode, let's stabilize rotation to 0 for better readability unless interacted
        // Use influence to determine if we should snap to 0 or follow hand
        let desiredRotY = targetRotY;
        if (STATE.mode === 'SCATTER' && STATE.handInteraction.influence < 0.1) {
             desiredRotY = 0;
        }

        this.mainGroup.rotation.y += (desiredRotY - this.mainGroup.rotation.y) * rotDamping;
        this.mainGroup.rotation.x += (targetRotX - this.mainGroup.rotation.x) * rotDamping;

        // Particle Updates
        const focusPos = new THREE.Vector3(0, 2, 35); // Close to camera

        this.particles.forEach(p => {
            let target;
            
            if (STATE.mode === 'TREE') {
                target = p.treePos;
            } else if (STATE.mode === 'SCATTER') {
                // Handled internally in Particle.update for split behavior (Text vs Random)
                target = p.scatterPos; 
            } else if (STATE.mode === 'FOCUS') {
                if (p.mesh === STATE.focusedTarget) {
                    // Target flies to front
                    target = focusPos;
                    p.mesh.lookAt(this.camera.position);
                    p.mesh.scale.lerp(new THREE.Vector3(4.5, 4.5, 4.5), 0.1);
                } else {
                    target = p.scatterPos;
                }
            } else {
                target = p.treePos;
            }

            p.update(target, dt);
        });

        this.composer.render();
    }
}

new App();