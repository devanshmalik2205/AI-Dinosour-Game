import React, { useEffect, useRef, useState, useCallback } from 'react';
import { HandLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';

/* -------------------------------------------------------------------------- */
/* CONSTANTS & ASSETS                                                         */
/* -------------------------------------------------------------------------- */
const ASSET_PATHS = {
  DINO_RUN1: '/assets/Dino/DinoRun1.png',
  DINO_RUN2: '/assets/Dino/DinoRun2.png',
  DINO_JUMP: '/assets/Dino/DinoJump.png',
  DINO_DUCK1: '/assets/Dino/DinoDuck1.png', 
  DINO_DUCK2: '/assets/Dino/DinoDuck2.png',
  CACTUS_S1: '/assets/Cactus/SmallCactus1.png',
  CACTUS_S2: '/assets/Cactus/SmallCactus2.png',
  CACTUS_S3: '/assets/Cactus/SmallCactus3.png',
  CACTUS_L1: '/assets/Cactus/LargeCactus1.png',
  CACTUS_L2: '/assets/Cactus/LargeCactus2.png',
  CACTUS_L3: '/assets/Cactus/LargeCactus3.png',
  BIRD_1: '/assets/Bird/Bird1.png',
  BIRD_2: '/assets/Bird/Bird2.png',
  CLOUD: '/assets/Other/Cloud.png',
  TRACK: '/assets/Other/Track.png',
};

const SCREEN_WIDTH = 1100;
const SCREEN_HEIGHT = 600;

const CONFIG = {
  AI: {
    FPS_CAP: 30, 
    SMOOTHING_FRAMES: 3
  }
};

/* STREAMING_CHUNK:AI Gesture Detection Logic */
class GestureDetector {
  static history = [];

  static detect(landmarks) {
    if (!landmarks || landmarks.length !== 21) return 'NONE';

    const indexBase = landmarks[5];
    const indexTip = landmarks[8];
    const middleBase = landmarks[9];
    const middleTip = landmarks[12];
    const ringBase = landmarks[13];
    const ringTip = landmarks[16];
    const pinkyBase = landmarks[17];
    const pinkyTip = landmarks[20];

    const isFolded = (tip, base) => tip.y > base.y;
    const fingersFolded = [
      isFolded(indexTip, indexBase),
      isFolded(middleTip, middleBase),
      isFolded(ringTip, ringBase),
      isFolded(pinkyTip, pinkyBase)
    ];

    const allFingersFolded = fingersFolded.every(Boolean);
    const allFingersOpen = fingersFolded.every(f => !f);
    
    let rawGesture = 'RUN';

    if (allFingersFolded) {
      rawGesture = 'JUMP';
    } else if (allFingersOpen) {
      rawGesture = 'RUN'; 
    }

    return this.smoothGesture(rawGesture);
  }

  static smoothGesture(newGesture) {
    this.history.push(newGesture);
    if (this.history.length > CONFIG.AI.SMOOTHING_FRAMES) {
      this.history.shift();
    }
    const counts = this.history.reduce((acc, curr) => {
      acc[curr] = (acc[curr] || 0) + 1;
      return acc;
    }, {});

    let maxGesture = 'RUN';
    let maxCount = 0;
    for (const [gest, count] of Object.entries(counts)) {
      if (count > maxCount) { maxCount = count; maxGesture = gest; }
    }
    return maxGesture;
  }
}

/* STREAMING_CHUNK:AI Camera Hook */
const useHandTracking = (overlayCanvasRef) => {
  const videoRef = useRef(null);
  const [isAiReady, setIsAiReady] = useState(false);
  const [error, setError] = useState(null);
  const [gesture, setGesture] = useState('NONE');
  const [bootMessage, setBootMessage] = useState("Loading AI Core...");
  
  const landmarkerRef = useRef(null);
  const streamRef = useRef(null);
  const animationRef = useRef();
  
  const lastVideoTimeRef = useRef(-1);
  const lastAiProcessTime = useRef(0);
  const lastGestureRef = useRef('NONE'); 

  const initAIAndCamera = useCallback(async () => {
    try {
      setBootMessage("Loading Vision API...");
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
      );
      
      setBootMessage("Loading Hand Model...");
      landmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          delegate: "GPU"
        },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: 0.6,
        minHandPresenceConfidence: 0.6,
        minTrackingConfidence: 0.6
      });

      setBootMessage("Starting Camera...");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480, facingMode: "user" }
      });
      streamRef.current = stream;
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = async () => {
          try {
            await videoRef.current.play();
            setIsAiReady(true);
          } catch(e) {
            setError("Auto-play prevented by browser.");
          }
        };
      }
    } catch (err) {
      setError(err.message || "Failed to load camera/AI.");
    }
  }, []);

  const drawOverlay = (landmarks) => {
    if (!overlayCanvasRef.current) return;
    const canvas = overlayCanvasRef.current;
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    if (!landmarks || landmarks.length === 0) return;
    
    ctx.fillStyle = 'rgba(0, 255, 0, 0.7)';
    landmarks.forEach(p => {
      ctx.beginPath();
      ctx.arc((1 - p.x) * canvas.width, p.y * canvas.height, 4, 0, 2 * Math.PI);
      ctx.fill();
    });
  };

  const processVideo = useCallback(() => {
    if (!videoRef.current || !landmarkerRef.current || !isAiReady) return;

    const now = performance.now();
    if (now - lastAiProcessTime.current >= (1000 / CONFIG.AI.FPS_CAP)) {
      lastAiProcessTime.current = now;

      if (videoRef.current.readyState >= 2) { 
        if (videoRef.current.currentTime !== lastVideoTimeRef.current) {
          lastVideoTimeRef.current = videoRef.current.currentTime;
          try {
            const results = landmarkerRef.current.detectForVideo(videoRef.current, now);
            if (results.landmarks && results.landmarks.length > 0) {
              const currentLandmarks = results.landmarks[0];
              const newGesture = GestureDetector.detect(currentLandmarks);
              
              if (newGesture !== lastGestureRef.current) {
                lastGestureRef.current = newGesture;
                setGesture(newGesture);
              }
              drawOverlay(currentLandmarks);
            } else {
              if (lastGestureRef.current !== 'RUN') {
                lastGestureRef.current = 'RUN';
                setGesture('RUN');
              }
              drawOverlay([]);
            }
          } catch (e) {}
        }
      }
    }
    
    animationRef.current = requestAnimationFrame(processVideo);
  }, [isAiReady, overlayCanvasRef]);

  useEffect(() => {
    initAIAndCamera();
    return () => {
      if (animationRef.current) cancelAnimationFrame(animationRef.current);
      if (landmarkerRef.current) landmarkerRef.current.close();
      if (streamRef.current) streamRef.current.getTracks().forEach(t => t.stop());
    };
  }, [initAIAndCamera]);

  useEffect(() => {
    if (isAiReady && !error) animationRef.current = requestAnimationFrame(processVideo);
  }, [isAiReady, error, processVideo]);

  return { videoRef, isAiReady, error, gesture, bootMessage };
};

/* STREAMING_CHUNK:Chrome Dino Game Engine */
class GameEngine {
  constructor(canvas, images, onGameOver, getInputs, baseSpeed, jumpVelocity, gravity, heightScale) {
    this.ctx = canvas.getContext('2d', { alpha: false }); 
    this.images = images;
    this.onGameOver = onGameOver;
    this.getInputs = getInputs;
    
    this.baseSpeed = baseSpeed;
    this.game_speed = this.baseSpeed;
    this.baseJumpVelocity = jumpVelocity;
    this.gravity = gravity;
    this.heightScale = heightScale; 
    
    this.x_pos_bg = 0;
    this.y_pos_bg = 380;
    this.points = 0;
    this.obstacles = [];
    this.clouds = [];
    
    this.isActive = false;
    this.animationId = 0;
    
    this.lastTime = 0;
    this.accumulator = 0;
    this.fixedStep = 1000 / 60; 
    
    this.canJump = true; 

    this.player = this.initPlayer();
  }

  initPlayer() {
    return {
      X_POS: 80,
      Y_POS: 310,
      JUMP_VEL: this.baseJumpVelocity,
      jump_vel: this.baseJumpVelocity,
      dino_run: true,
      dino_jump: false,
      step_index: 0,
      image: this.images.DINO_RUN1,
      rect: { x: 80, y: 310, width: 0, height: 0 }
    };
  }

  start() {
    if (this.isActive) return;
    this.isActive = true;
    this.points = 0;
    this.game_speed = this.baseSpeed;
    this.obstacles = [];
    this.clouds = [];
    this.player = this.initPlayer();
    this.canJump = true;
    
    this.clouds.push(this.createCloud());
    
    cancelAnimationFrame(this.animationId);
    this.lastTime = performance.now();
    this.accumulator = 0;
    this.animationId = requestAnimationFrame(this.loop);
  }

  stop() {
    this.isActive = false;
    cancelAnimationFrame(this.animationId);
  }

  createCloud() {
    return {
      x: SCREEN_WIDTH + Math.floor(Math.random() * 200) + 800,
      y: Math.floor(Math.random() * 50) + 50,
      image: this.images.CLOUD,
      width: this.images.CLOUD.width
    };
  }

  spawnObstacle() {
    const typeInt = Math.floor(Math.random() * 3);
    let obs = { x: SCREEN_WIDTH };

    if (typeInt === 0) {
      const types = [this.images.CACTUS_S1, this.images.CACTUS_S2, this.images.CACTUS_S3];
      obs.image = types[Math.floor(Math.random() * 3)];
      obs.y = 325;
      obs.type = 'CACTUS';
    } else if (typeInt === 1) {
      const types = [this.images.CACTUS_L1, this.images.CACTUS_L2, this.images.CACTUS_L3];
      obs.image = types[Math.floor(Math.random() * 3)];
      obs.y = 300;
      obs.type = 'CACTUS';
    } else {
      obs.images = [this.images.BIRD_1, this.images.BIRD_2];
      obs.image = obs.images[0];
      const heights = [290, 210]; 
      obs.y = heights[Math.floor(Math.random() * heights.length)];
      obs.type = 'BIRD';
      obs.step_index = 0;
    }
    
    obs.width = obs.image.width;
    obs.height = obs.image.height;
    this.obstacles.push(obs);
  }

  updatePlayer() {
    const p = this.player;
    const { gesture, keys } = this.getInputs();
    const isJumpInputActive = gesture === 'JUMP' || keys.up;

    if (!isJumpInputActive) {
      this.canJump = true;
    }
    
    const wantsToJump = isJumpInputActive && this.canJump;

    if (p.dino_run) {
      p.step_index++;
      p.image = Math.floor(p.step_index / 5) % 2 === 0 ? this.images.DINO_RUN1 : this.images.DINO_RUN2;
      p.rect.y = p.Y_POS;
    }
    
    if (p.dino_jump) {
      p.image = this.images.DINO_JUMP;
      p.rect.y -= (p.jump_vel * this.heightScale);
      p.jump_vel -= this.gravity;
      
      if (p.jump_vel < -p.JUMP_VEL) {
        p.dino_jump = false;
        p.jump_vel = p.JUMP_VEL;
        p.rect.y = p.Y_POS; 
      }
    }

    if (p.step_index >= 10) p.step_index = 0;

    if (wantsToJump && !p.dino_jump) {
      p.dino_run = false;
      p.dino_jump = true;
      this.canJump = false; 
    } else if (!p.dino_jump) {
      p.dino_run = true;
      p.dino_jump = false;
    }

    p.rect.width = p.image.width;
    p.rect.height = p.image.height;
  }

  update() {
    if (!this.isActive) return;
    this.points += 1; 

    if (Math.floor(this.points) % 500 === 0) { 
      this.game_speed += 0.25; 
    }

    this.updatePlayer();

    const bgWidth = this.images.TRACK.width;
    this.x_pos_bg -= this.game_speed;
    
    if (this.x_pos_bg <= -bgWidth) {
      this.x_pos_bg += bgWidth; 
    }

    this.clouds.forEach(cloud => {
      cloud.x -= this.game_speed * 0.3;
      if (cloud.x < -cloud.width) {
        cloud.x = SCREEN_WIDTH + Math.floor(Math.random() * 500) + 1500;
        cloud.y = Math.floor(Math.random() * 50) + 50;
      }
    });

    const lastObs = this.obstacles[this.obstacles.length - 1];
    let shouldSpawn = false;
    
    if (!lastObs) {
      shouldSpawn = true;
    } else {
      const gap = SCREEN_WIDTH - lastObs.x;
      if (gap > 450 && Math.random() < 0.02) {
        shouldSpawn = true;
      } else if (gap > 800) {
        shouldSpawn = true; 
      }
    }

    if (shouldSpawn) {
      this.spawnObstacle();
    }

    for (let i = this.obstacles.length - 1; i >= 0; i--) {
      let obs = this.obstacles[i];
      obs.x -= this.game_speed;
      
      if (obs.type === 'BIRD') {
        obs.step_index++;
        if (obs.step_index >= 20) obs.step_index = 0;
        obs.image = obs.images[Math.floor(obs.step_index / 10)];
      }

      const pRect = { 
        left: this.player.rect.x + 10, 
        right: this.player.rect.x + this.player.rect.width - 10,
        top: this.player.rect.y + 10,
        bottom: this.player.rect.y + this.player.rect.height - 10
      };
      
      const oRect = {
        left: obs.x + 10,
        right: obs.x + obs.width - 10,
        top: obs.y + 10,
        bottom: obs.y + obs.height - 10
      };

      if (
        pRect.left < oRect.right && 
        pRect.right > oRect.left && 
        pRect.top < oRect.bottom && 
        pRect.bottom > oRect.top
      ) {
        this.stop(); 
        this.onGameOver(Math.floor(this.points));
        return;
      }

      if (obs.x < -obs.width) {
        this.obstacles.splice(i, 1);
      }
    }
  }

  draw() {
    this.ctx.fillStyle = "#FFFFFF";
    this.ctx.fillRect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT);

    const bgX = Math.floor(this.x_pos_bg);
    this.ctx.drawImage(this.images.TRACK, bgX, this.y_pos_bg);
    this.ctx.drawImage(this.images.TRACK, bgX + this.images.TRACK.width, this.y_pos_bg);

    this.clouds.forEach(cloud => {
      this.ctx.drawImage(cloud.image, Math.floor(cloud.x), Math.floor(cloud.y));
    });

    this.obstacles.forEach(obs => {
      this.ctx.drawImage(obs.image, Math.floor(obs.x), Math.floor(obs.y));
    });

    this.ctx.drawImage(this.player.image, Math.floor(this.player.rect.x), Math.floor(this.player.rect.y));

    this.ctx.fillStyle = "#000000";
    this.ctx.font = "bold 20px 'Courier New', Courier, monospace"; 
    this.ctx.textAlign = "right";
    
    const scoreText = `${Math.floor(this.points).toString().padStart(5, '0')}`;
    this.ctx.fillText(scoreText, SCREEN_WIDTH - 20, 40);
  }

  loop = (timestamp) => {
    if (!this.isActive) return;
    
    if (!this.lastTime) this.lastTime = timestamp;
    let deltaTime = timestamp - this.lastTime;
    this.lastTime = timestamp;

    if (deltaTime > 250) deltaTime = this.fixedStep;

    this.accumulator += deltaTime;

    while (this.accumulator >= this.fixedStep) {
      this.update();
      this.accumulator -= this.fixedStep;
      if (!this.isActive) break; 
    }

    if (this.isActive) {
      this.draw();
      this.animationId = requestAnimationFrame(this.loop);
    }
  }
}

/* STREAMING_CHUNK:Camera UI Overlay */
const CameraOverlay = ({ videoRef, overlayCanvasRef, isReady }) => {
  return (
    <div className="relative w-full h-full bg-black flex items-center justify-center">
      <video ref={videoRef} autoPlay playsInline muted className="absolute inset-0 w-full h-full object-cover transform scale-x-[-1] opacity-50" />
      <canvas ref={overlayCanvasRef} className="absolute inset-0 w-full h-full pointer-events-none" />
      {!isReady && <div className="absolute inset-0 flex items-center justify-center text-white text-xs font-bold text-center bg-black/80 z-10">Loading AI...</div>}
    </div>
  );
};

/* STREAMING_CHUNK:Main React Application */
export default function App() {
  const [appState, setAppState] = useState('LOADING_ASSETS');
  const [score, setScore] = useState(0);
  const [images, setImages] = useState({});
  const [playerName, setPlayerName] = useState('');
  const [leaderboard, setLeaderboard] = useState([]);

  // Settings Modal State
  const [showSettingsModal, setShowSettingsModal] = useState(false);
  const [adminPassword, setAdminPassword] = useState('');
  const [adminError, setAdminError] = useState('');

  // Loaded Settings
  const [baseSpeed, setBaseSpeed] = useState(() => Number(localStorage.getItem('dino_cfg_speed')) || 4); 
  const [jumpVelocity, setJumpVelocity] = useState(() => Number(localStorage.getItem('dino_cfg_jump')) || 11); 
  const [gravity, setGravity] = useState(() => Number(localStorage.getItem('dino_cfg_grav')) || 0.38); 
  const [heightScale, setHeightScale] = useState(() => Number(localStorage.getItem('dino_cfg_hscale')) || 1.5); 
  const [configSaved, setConfigSaved] = useState(false);

  // Screensaver Tracking
  const [isScreensaver, setIsScreensaver] = useState(false);
  
  const canvasRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const engineRef = useRef(null);
  
  const gestureRef = useRef('NONE');
  const keysRef = useRef({ up: false });
  const getInputs = useCallback(() => ({ gesture: gestureRef.current, keys: keysRef.current }), []);
  
  const playerNameRef = useRef(playerName);
  const appStateRef = useRef(appState);
  const isScreensaverRef = useRef(isScreensaver);
  
  const lastActiveTime = useRef(Date.now());

  useEffect(() => { playerNameRef.current = playerName; }, [playerName]);
  useEffect(() => { appStateRef.current = appState; }, [appState]);
  useEffect(() => { isScreensaverRef.current = isScreensaver; }, [isScreensaver]);

  // Unified activity pinger
  const pingActivity = useCallback(() => {
    lastActiveTime.current = Date.now();
    if (isScreensaverRef.current) setIsScreensaver(false);
  }, []);

  // Strict Polling timer for Screensaver
  useEffect(() => {
    const interval = setInterval(() => {
      const state = appStateRef.current;
      if (state === 'IDLE' || state === 'GAME_OVER' || state === 'PAUSED') {
        if (Date.now() - lastActiveTime.current > 30000) {
          if (!isScreensaverRef.current) setIsScreensaver(true);
        }
      }
    }, 1000);
    return () => clearInterval(interval);
  }, []);

  // Listen for physical events to wake up screensaver
  useEffect(() => {
    const events = ['mousemove', 'mousedown', 'keydown', 'touchstart'];
    events.forEach(e => window.addEventListener(e, pingActivity));
    return () => events.forEach(e => window.removeEventListener(e, pingActivity));
  }, [pingActivity]);

  const saveConfig = () => {
    localStorage.setItem('dino_cfg_speed', baseSpeed);
    localStorage.setItem('dino_cfg_jump', jumpVelocity);
    localStorage.setItem('dino_cfg_grav', gravity);
    localStorage.setItem('dino_cfg_hscale', heightScale);
    setConfigSaved(true);
    setTimeout(() => setConfigSaved(false), 2000);
  };

  const handleClearLeaderboard = () => {
    if (adminPassword === 'sata_bmu_123') {
      setLeaderboard([]);
      localStorage.removeItem('dino_leaderboard');
      setAdminPassword('');
      setAdminError('Leaderboard Cleared Successfully!');
      setTimeout(() => setAdminError(''), 3000);
    } else {
      setAdminError('Incorrect Password');
    }
  };

  useEffect(() => {
    if (!document.getElementById('tailwind-cdn')) {
      const script = document.createElement('script');
      script.id = 'tailwind-cdn';
      script.src = 'https://cdn.tailwindcss.com';
      document.head.appendChild(script);
    }
  }, []);

  useEffect(() => {
    let loadedCount = 0;
    const totalAssets = Object.keys(ASSET_PATHS).length;
    const loadedImages = {};

    Object.entries(ASSET_PATHS).forEach(([key, src]) => {
      const img = new Image();
      img.onload = () => {
        loadedCount++;
        loadedImages[key] = img;
        if (loadedCount === totalAssets) {
          setImages(loadedImages);
          setAppState('BOOTING');
        }
      };
      img.onerror = () => {
        console.error("Failed to load asset:", src);
        loadedCount++; 
        if (loadedCount === totalAssets) setAppState('BOOTING');
      };
      img.src = src;
    });

    const savedBoard = localStorage.getItem('dino_leaderboard');
    if (savedBoard) setLeaderboard(JSON.parse(savedBoard));
  }, []);

  const { videoRef, isAiReady, error: cameraError, gesture, bootMessage } = useHandTracking(overlayCanvasRef);

  useEffect(() => {
    if (appState === 'LOADING_ASSETS') return;
    if (cameraError) {
      setAppState('ERROR');
    } else if (isAiReady && appState === 'BOOTING') {
      setAppState('IDLE');
    }
  }, [isAiReady, cameraError, appState]);

  useEffect(() => { gestureRef.current = gesture; }, [gesture]);

  useEffect(() => {
    const handleKeyDown = (e) => {
      if (document.activeElement.tagName === 'INPUT') return;
      if (e.key === 'ArrowUp' || e.key === ' ') keysRef.current.up = true;
    };
    const handleKeyUp = (e) => {
      if (document.activeElement.tagName === 'INPUT') return;
      if (e.key === 'ArrowUp' || e.key === ' ') keysRef.current.up = false;
    };
    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('keyup', handleKeyUp);
    return () => {
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('keyup', handleKeyUp);
    };
  }, []);

  useEffect(() => {
    if (canvasRef.current && !engineRef.current && appState !== 'LOADING_ASSETS' && appState !== 'BOOTING' && appState !== 'ERROR') {
      engineRef.current = new GameEngine(canvasRef.current, images, handleGameOver, getInputs, baseSpeed, jumpVelocity, gravity, heightScale);
      
      const ctx = canvasRef.current.getContext('2d', { alpha: false });
      ctx.fillStyle = "#FFFFFF";
      ctx.fillRect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT);
      if (images.TRACK) ctx.drawImage(images.TRACK, 0, 380);
      if (images.DINO_RUN1) ctx.drawImage(images.DINO_RUN1, 80, 310);
    }
  }, [appState, images, getInputs]); 

  useEffect(() => {
    if (engineRef.current) {
      engineRef.current.baseSpeed = baseSpeed;
      if (appState === 'IDLE') engineRef.current.game_speed = baseSpeed;
    }
  }, [baseSpeed, appState]);

  useEffect(() => {
    if (engineRef.current) {
      engineRef.current.player.JUMP_VEL = jumpVelocity;
      if (!engineRef.current.player.dino_jump) engineRef.current.player.jump_vel = jumpVelocity;
    }
  }, [jumpVelocity]);

  useEffect(() => {
    if (engineRef.current) engineRef.current.gravity = gravity;
  }, [gravity]);

  useEffect(() => {
    if (engineRef.current) engineRef.current.heightScale = heightScale;
  }, [heightScale]);

  useEffect(() => {
    if (!isAiReady) return;
    
    if (gesture === 'JUMP' || gesture === 'OPEN_PALM') pingActivity(); 
    if (isScreensaver) return; 

    // Removed gesture-based start logic to enforce mandatory name button click
    if (gesture === 'OPEN_PALM' && appState === 'PAUSED') {
      resumeGame();
    }
  }, [gesture, appState, isAiReady, isScreensaver, pingActivity]);

  const startGame = () => { 
    if (!playerNameRef.current.trim()) return; 
    setAppState('PLAYING'); 
    engineRef.current?.start(); 
  };
  
  const pauseGame = () => {
    setAppState('PAUSED');
    engineRef.current?.stop();
  };

  const resumeGame = () => {
    setAppState('PLAYING');
    engineRef.current?.start(); 
  };

  const resetGame = () => { 
    if (!playerNameRef.current.trim()) return;
    setAppState('PLAYING'); 
    engineRef.current?.start(); 
  };

  const handleGameOver = useCallback((finalScore) => {
    setAppState('GAME_OVER');
    setScore(finalScore);
    
    setLeaderboard(prev => {
      const currentName = playerNameRef.current.trim();
      if (!currentName) return prev;

      const existing = prev.find(p => p.name.toLowerCase() === currentName.toLowerCase());
      let updated;
      
      if (existing) {
        if (finalScore > existing.score) {
          updated = prev.map(p => p.name.toLowerCase() === currentName.toLowerCase() ? { ...p, score: finalScore } : p);
        } else {
          updated = [...prev];
        }
      } else {
        updated = [...prev, { name: currentName, score: finalScore }];
      }
      
      updated.sort((a, b) => b.score - a.score);
      const top10 = updated.slice(0, 10);
      localStorage.setItem('dino_leaderboard', JSON.stringify(top10));
      return top10;
    });

    setTimeout(() => {
      if(!canvasRef.current) return;
      const ctx = canvasRef.current.getContext('2d');
      ctx.fillStyle = "#000000";
      ctx.font = "bold 40px 'Press Start 2P', monospace";
      ctx.textAlign = "center";
      ctx.fillText("G A M E  O V E R", SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2 - 40);
    }, 100);
  }, []); 

  const ControlsGuide = () => (
    <div className="flex justify-center gap-12 text-center bg-gray-100 p-4 rounded-xl border border-gray-300 w-full mx-auto shadow-inner">
      <div>
        <div className="text-3xl mb-1 drop-shadow-sm">✊</div>
        <div className="text-sm font-bold text-gray-800">Closed Fist</div>
        <div className="text-xs text-blue-600 uppercase tracking-wider font-black mt-1">Jump</div>
      </div>
      <div>
        <div className="text-3xl mb-1 drop-shadow-sm">🖐️</div>
        <div className="text-sm font-bold text-gray-800">Open Palm</div>
        <div className="text-xs text-green-600 uppercase tracking-wider font-black mt-1">Normal Run</div>
      </div>
    </div>
  );

  return (
    <>
      <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Press+Start+2P&display=swap');
        body, html, #root { margin: 0; padding: 0; width: 100%; height: 100%; background-color: #f3f4f6; }
        .pixel-font { font-family: 'Press Start 2P', monospace; }
      `}</style>

      {/* SCREENSAVER OVERLAY */}
      <div className={`fixed inset-0 z-[200] bg-white flex flex-col items-center justify-center transition-opacity duration-1000 ${isScreensaver ? 'opacity-100 pointer-events-auto' : 'opacity-0 pointer-events-none'}`}>
        <img src="/assets/transparent_bg.png" alt="SATA Logo" className="w-64 md:w-96 mb-12 drop-shadow-2xl animate-pulse" />
        <h1 className="text-4xl md:text-6xl font-black tracking-widest text-black uppercase text-center drop-shadow-sm pixel-font leading-relaxed">
          Play classic<br/>dino game
        </h1>
        <p className="mt-12 text-gray-500 font-bold uppercase tracking-widest animate-bounce">
          Move mouse or show hand to start
        </p>
      </div>

      <div className="fixed inset-0 w-full h-full flex flex-col items-center justify-center font-mono overflow-hidden bg-gray-100 px-4 py-8">
        
        {/* Header Setup */}
        <div className="w-full max-w-[1400px] mb-4 flex items-center justify-center relative">
          <h1 className="text-2xl md:text-3xl font-black text-black uppercase drop-shadow-sm pixel-font text-center">
            SATA DINO
          </h1>
          <button 
            onClick={() => setShowSettingsModal(true)} 
            className="text-gray-400 hover:text-black transition-transform hover:rotate-90 cursor-pointer p-2 absolute right-0"
            title="Settings & Calibration"
          >
            <svg xmlns="http://www.w3.org/2000/svg" className="h-8 w-8" fill="none" viewBox="0 0 24 24" stroke="currentColor">
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z" />
              <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M15 12a3 3 0 11-6 0 3 3 0 016 0z" />
            </svg>
          </button>
        </div>

        {/* Main Application Layout */}
        <div className="w-full max-w-[1400px] flex flex-col lg:flex-row gap-6 items-stretch">
          
          {/* Game Canvas Container */}
          <div className="relative flex-1 shadow-2xl rounded-xl border-4 border-white bg-white overflow-hidden aspect-[1100/600]">
            <canvas 
              ref={canvasRef} 
              width={SCREEN_WIDTH} 
              height={SCREEN_HEIGHT}
              className="w-full h-full bg-white block rendering-pixelated" 
            />
            
            {appState === 'LOADING_ASSETS' && (
              <div className="absolute inset-0 bg-white flex flex-col items-center justify-center z-10">
                <h1 className="text-3xl font-bold mb-4">Loading Assets...</h1>
                <p className="text-gray-500 font-bold">Checking public/assets/...</p>
              </div>
            )}

            {appState === 'BOOTING' && (
              <div className="absolute inset-0 bg-white flex flex-col items-center justify-center z-10">
                <h1 className="text-3xl font-bold mb-4">Initializing AI</h1>
                <p className="text-gray-500 font-bold mb-2">{bootMessage}</p>
                <div className="w-8 h-8 border-4 border-gray-300 border-t-black rounded-full animate-spin mt-4"></div>
              </div>
            )}

            {appState === 'ERROR' && (
              <div className="absolute inset-0 bg-white flex flex-col items-center justify-center z-10 p-8 text-center">
                <h1 className="text-3xl font-bold text-red-600 mb-4">Setup Error</h1>
                <p className="text-gray-700 font-bold">{cameraError || "Make sure camera permissions are granted."}</p>
              </div>
            )}

            {appState === 'IDLE' && (
              <div className="absolute inset-0 flex flex-col items-center justify-center z-10 bg-white/90 backdrop-blur-sm">
                 <div className="mb-6">
                   <img src="/assets/Dino/DinoRun1.png" alt="Dino" className="w-20 mx-auto mb-4 grayscale opacity-80" />
                   <p className="text-center text-gray-500 mt-2 text-sm uppercase tracking-widest font-black">Hand Gesture Interactive Game</p>
                 </div>

                 <ControlsGuide />

                 <div className="mt-8 flex flex-col items-center gap-4">
                   <input 
                     type="text" 
                     placeholder="Enter your Name..." 
                     value={playerName}
                     onChange={(e) => setPlayerName(e.target.value)}
                     className="px-6 py-3 border-2 border-gray-300 rounded-xl text-center text-xl font-bold outline-none focus:border-black transition-colors w-80 shadow-inner placeholder-gray-400"
                     maxLength={15}
                   />
                   <button 
                     onClick={startGame}
                     disabled={!playerName.trim()}
                     className={`px-10 py-4 text-white font-bold rounded-xl text-xl transition-all w-80 shadow-lg ${playerName.trim() ? 'bg-black hover:bg-gray-800 hover:-translate-y-1 cursor-pointer' : 'bg-gray-300 cursor-not-allowed opacity-50'}`}
                   >
                     START GAME
                   </button>
                 </div>
              </div>
            )}

            {appState === 'PAUSED' && (
              <div className="absolute inset-0 flex flex-col items-center justify-center z-10 bg-white/70 backdrop-blur-sm">
                 <div className="bg-white px-10 py-6 rounded-2xl shadow-2xl border-4 border-black text-center">
                   <h2 className="text-4xl font-black tracking-widest mb-4">PAUSED</h2>
                   <p className="text-gray-600 font-bold mb-6">Show <span className="bg-gray-200 px-2 py-1 rounded text-black shadow-sm border border-gray-300">OPEN PALM 🖐️</span> to resume</p>
                   <button onClick={resumeGame} className="px-8 py-3 bg-black text-white font-bold rounded hover:bg-gray-800 cursor-pointer">RESUME NOW</button>
                 </div>
              </div>
            )}

            {appState === 'GAME_OVER' && (
              <div className="absolute inset-0 flex flex-col items-center justify-center z-10 bg-white/70 backdrop-blur-sm pt-20">
                 <ControlsGuide />
                 <div className="mt-6 flex flex-col items-center gap-4">
                   <div className="text-sm font-bold text-gray-600 uppercase tracking-widest">Playing As</div>
                   <input 
                     type="text" 
                     value={playerName}
                     onChange={(e) => setPlayerName(e.target.value)}
                     className="px-6 py-3 border-2 border-gray-300 rounded-xl text-center text-xl font-bold outline-none focus:border-black transition-colors w-80 shadow-inner bg-white"
                     maxLength={15}
                   />
                   <button 
                     onClick={resetGame}
                     disabled={!playerName.trim()}
                     className={`px-10 py-4 text-white font-bold rounded-xl text-xl transition-all w-80 shadow-lg mt-1 flex items-center justify-center gap-2 ${playerName.trim() ? 'bg-black hover:bg-gray-800 hover:-translate-y-1 cursor-pointer' : 'bg-gray-400 cursor-not-allowed opacity-50'}`}
                   >
                     RESTART
                   </button>
                 </div>
              </div>
            )}
          </div>
          
          {/* Right Sidebar: Leaderboard & Camera Layout */}
          <div className="w-full lg:w-64 flex flex-col gap-6 flex-shrink-0">
             
             {/* Leaderboard Panel */}
             <div className="flex-1 bg-white shadow-2xl rounded-xl border border-gray-200 flex flex-col overflow-hidden min-h-[300px]">
               <div className="bg-black text-white p-5 text-center shadow-md z-10 relative">
                 <h2 className="text-lg font-black tracking-widest uppercase">Leaderboard</h2>
               </div>
               
               <div className="flex-1 overflow-y-auto bg-gray-50 p-3">
                  {leaderboard.length === 0 ? (
                    <div className="text-center text-gray-400 mt-10 font-bold text-sm">No scores yet.</div>
                  ) : (
                    <div className="space-y-2">
                      {leaderboard.map((entry, idx) => (
                        <div key={idx} className={`flex items-center justify-between p-2 rounded-lg border-2 ${idx === 0 ? 'bg-yellow-50 border-yellow-400 text-yellow-900 shadow-sm' : idx === 1 ? 'bg-gray-100 border-gray-300' : idx === 2 ? 'bg-orange-50 border-orange-200' : 'bg-white border-transparent'}`}>
                          <div className="flex items-center gap-2 overflow-hidden">
                            <span className={`font-black w-4 text-center text-sm ${idx === 0 ? 'text-yellow-600' : 'text-gray-400'}`}>{idx + 1}.</span>
                            <span className="font-bold truncate text-sm" title={entry.name}>{entry.name}</span>
                          </div>
                          <span className="font-bold">{entry.score}</span>
                        </div>
                      ))}
                    </div>
                  )}
               </div>
             </div>

             {/* Camera Feed Panel matching Leaderboard width */}
             <div className={`bg-black shadow-2xl rounded-xl border-4 border-white overflow-hidden relative transition-opacity duration-300 ${['LOADING_ASSETS', 'BOOTING', 'ERROR'].includes(appState) ? 'opacity-0 z-0' : 'opacity-100 z-50'} aspect-[4/3] lg:h-48 lg:aspect-auto`}>
               <CameraOverlay videoRef={videoRef} overlayCanvasRef={overlayCanvasRef} isReady={isAiReady} />
             </div>

          </div>
          
        </div>
        
        {/* Settings Modal */}
        {showSettingsModal && (
          <div className="fixed inset-0 z-[300] flex items-center justify-center bg-black/60 backdrop-blur-sm">
            <div className="bg-white p-6 rounded-2xl shadow-2xl w-96 border-2 border-gray-300">
              
              <div className="flex justify-between items-center mb-6">
                <h3 className="text-2xl font-black uppercase tracking-wider text-black">Settings</h3>
                <button onClick={() => setShowSettingsModal(false)} className="text-gray-500 hover:text-black font-bold text-xl cursor-pointer">✕</button>
              </div>
              
              <div className="space-y-4 mb-6">
                 <div className="flex flex-col gap-1">
                   <div className="flex justify-between items-end"><span className="text-sm font-bold text-gray-700">Base Speed</span><span className="font-bold text-gray-500">{baseSpeed}</span></div>
                   <input type="range" min="4" max="25" step="1" value={baseSpeed} onChange={(e) => setBaseSpeed(Number(e.target.value))} className="w-full accent-gray-800 cursor-pointer"/>
                 </div>
                 
                 <div className="flex flex-col gap-1">
                   <div className="flex justify-between items-end"><span className="text-sm font-bold text-gray-700">Jump Power</span><span className="font-bold text-blue-600">{jumpVelocity}</span></div>
                   <input type="range" min="6" max="14" step="0.5" value={jumpVelocity} onChange={(e) => setJumpVelocity(Number(e.target.value))} className="w-full accent-blue-600 cursor-pointer"/>
                 </div>

                 <div className="flex flex-col gap-1">
                   <div className="flex justify-between items-end"><span className="text-sm font-bold text-gray-700">Gravity</span><span className="font-bold text-purple-600">{gravity}</span></div>
                   <input type="range" min="0.3" max="1.5" step="0.02" value={gravity} onChange={(e) => setGravity(Number(e.target.value))} className="w-full accent-purple-600 cursor-pointer"/>
                 </div>

                 <div className="flex flex-col gap-1">
                   <div className="flex justify-between items-end"><span className="text-sm font-bold text-gray-700">Height Arc</span><span className="font-bold text-green-600">{heightScale}</span></div>
                   <input type="range" min="1" max="6" step="0.1" value={heightScale} onChange={(e) => setHeightScale(Number(e.target.value))} className="w-full accent-green-600 cursor-pointer"/>
                 </div>

                 <button onClick={saveConfig} className={`w-full py-3 font-bold rounded-lg transition-colors cursor-pointer mt-2 shadow-sm ${configSaved ? 'bg-green-500 text-white' : 'bg-black text-white hover:bg-gray-800'}`}>
                   {configSaved ? "SAVED SUCCESSFULLY!" : "SAVE CONFIGURATION"}
                 </button>
              </div>

              <hr className="border-gray-200 mb-6" />

              <div className="bg-red-50 p-4 rounded-xl border border-red-100">
                 <h4 className="text-red-700 font-bold mb-3 uppercase text-sm tracking-wider flex items-center justify-between">
                   Danger Zone
                   <svg xmlns="http://www.w3.org/2000/svg" className="h-5 w-5 text-red-500" viewBox="0 0 20 20" fill="currentColor">
                      <path fillRule="evenodd" d="M8.257 3.099c.765-1.36 2.722-1.36 3.486 0l5.58 9.92c.75 1.334-.213 2.98-1.742 2.98H4.42c-1.53 0-2.493-1.646-1.743-2.98l5.58-9.92zM11 13a1 1 0 11-2 0 1 1 0 012 0zm-1-8a1 1 0 00-1 1v3a1 1 0 002 0V6a1 1 0 00-1-1z" clipRule="evenodd" />
                   </svg>
                 </h4>
                 
                 <input 
                   type="password" 
                   placeholder="Admin Password" 
                   value={adminPassword} 
                   onChange={(e) => {setAdminPassword(e.target.value); setAdminError('');}} 
                   className="w-full px-3 py-2 border border-red-300 rounded focus:border-red-500 outline-none mb-2 font-bold shadow-inner" 
                 />
                 
                 {adminError && <p className={`text-xs font-bold mb-2 ${adminError === 'Leaderboard Cleared Successfully!' ? 'text-green-600' : 'text-red-500'}`}>{adminError}</p>}
                 
                 <button onClick={handleClearLeaderboard} className="w-full py-2.5 bg-red-600 text-white font-bold rounded hover:bg-red-700 transition-colors shadow-sm cursor-pointer">
                   Clear Leaderboard Data
                 </button>
              </div>

            </div>
          </div>
        )}
        
      </div>
    </>
  );
}