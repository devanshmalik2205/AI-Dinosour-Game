import React, { useEffect, useRef, useState, useCallback } from 'react';
import { HandLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import { supabase } from './supabaseClient';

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

const LEADERBOARD_STORAGE_KEY = 'dino_leaderboard_v2';
const DEFAULT_PHYSICS = {
  BASE_SPEED: 4,
  JUMP_VELOCITY: 11,
  GRAVITY: 0.38,
  HEIGHT_SCALE: 1.5,
};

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
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setError("Camera access requires HTTPS (or localhost) on mobile browsers.");
        return;
      }

      setBootMessage("Loading Vision API...");
      const vision = await FilesetResolver.forVisionTasks(
        "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.3/wasm"
      );
      
      setBootMessage("Loading Hand Model...");
      const modelOptions = {
        baseOptions: {
          modelAssetPath: "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          delegate: "GPU"
        },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: 0.6,
        minHandPresenceConfidence: 0.6,
        minTrackingConfidence: 0.6
      };

      try {
        landmarkerRef.current = await HandLandmarker.createFromOptions(vision, modelOptions);
      } catch {
        // Fallback to CPU delegate for mobile devices without compatible WebGL GPU support
        landmarkerRef.current = await HandLandmarker.createFromOptions(vision, {
          ...modelOptions,
          baseOptions: { ...modelOptions.baseOptions, delegate: "CPU" }
        });
      }

      setBootMessage("Starting Camera...");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: "user"
        },
        audio: false
      });
      streamRef.current = stream;
      
      if (videoRef.current) {
        videoRef.current.setAttribute('playsinline', '');
        videoRef.current.muted = true;
        videoRef.current.srcObject = stream;
        videoRef.current.onloadedmetadata = async () => {
          try {
            if (overlayCanvasRef.current && videoRef.current.videoWidth && videoRef.current.videoHeight) {
              overlayCanvasRef.current.width = videoRef.current.videoWidth;
              overlayCanvasRef.current.height = videoRef.current.videoHeight;
            }
            await videoRef.current.play();
            setIsAiReady(true);
          } catch {
            setError("Auto-play prevented by browser.");
          }
        };
      }
    } catch (err) {
      setError(err.message || "Failed to load camera/AI.");
    }
  }, [overlayCanvasRef]);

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
const CameraOverlay = ({ videoRef, overlayCanvasRef, isReady, gesture }) => {
  return (
    <div className="relative w-full h-full bg-black flex items-center justify-center">
      <video ref={videoRef} autoPlay playsInline muted className="absolute inset-0 w-full h-full object-cover transform scale-x-[-1] opacity-60" />
      <canvas ref={overlayCanvasRef} width={320} height={240} className="absolute inset-0 w-full h-full object-cover pointer-events-none" />
      {!isReady ? (
        <div className="absolute inset-0 flex items-center justify-center text-white text-xs font-bold text-center bg-black/80 z-10 p-2">Loading AI...</div>
      ) : (
        <div className="absolute bottom-2 left-2 z-10 px-2 py-0.5 rounded-full bg-black/75 text-white text-[11px] font-bold tracking-wide pointer-events-none">
          {gesture === 'JUMP' ? '✊ JUMP' : gesture === 'RUN' ? '🖐️ RUN' : 'Show Hand'}
        </div>
      )}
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

  // Mobile Leaderboard Modal State
  const [showLeaderboardModal, setShowLeaderboardModal] = useState(false);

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

    // Clear legacy localStorage leaderboard data
    localStorage.removeItem('dino_leaderboard');
    localStorage.removeItem(LEADERBOARD_STORAGE_KEY);
  }, []);

  const fetchLeaderboard = useCallback(async () => {
    if (!supabase) return;
    const { data, error } = await supabase
      .from('leaderboard')
      .select('name, score')
      .order('score', { ascending: false })
      .order('updated_at', { ascending: true })
      .limit(10);

    if (!error && data) {
      setLeaderboard(data);
    }
  }, []);

  useEffect(() => {
    fetchLeaderboard();
    if (!supabase) return;

    const channel = supabase
      .channel('public-leaderboard')
      .on(
        'postgres_changes',
        { event: '*', schema: 'public', table: 'leaderboard' },
        () => {
          fetchLeaderboard();
        }
      )
      .subscribe();

    return () => {
      supabase.removeChannel(channel);
    };
  }, [fetchLeaderboard]);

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
      engineRef.current = new GameEngine(
        canvasRef.current,
        images,
        handleGameOver,
        getInputs,
        DEFAULT_PHYSICS.BASE_SPEED,
        DEFAULT_PHYSICS.JUMP_VELOCITY,
        DEFAULT_PHYSICS.GRAVITY,
        DEFAULT_PHYSICS.HEIGHT_SCALE
      );
      
      const ctx = canvasRef.current.getContext('2d', { alpha: false });
      ctx.fillStyle = "#FFFFFF";
      ctx.fillRect(0, 0, SCREEN_WIDTH, SCREEN_HEIGHT);
      if (images.TRACK) ctx.drawImage(images.TRACK, 0, 380);
      if (images.DINO_RUN1) ctx.drawImage(images.DINO_RUN1, 80, 310);
    }
  }, [appState, images, getInputs]); 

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
    
    const currentName = playerNameRef.current.trim();
    if (currentName) {
      // Optimistic local update for immediate feedback
      setLeaderboard(prev => {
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
        return updated.slice(0, 10);
      });

      // Persist score to live Supabase leaderboard
      if (supabase) {
        supabase
          .from('leaderboard')
          .upsert({ name: currentName, score: finalScore }, { onConflict: 'name_normalized' })
          .then(({ error }) => {
            if (error) console.error('Failed to save score:', error.message);
            fetchLeaderboard();
          });
      }
    }

    setTimeout(() => {
      if(!canvasRef.current) return;
      const ctx = canvasRef.current.getContext('2d');
      ctx.fillStyle = "#000000";
      ctx.font = "bold 40px 'Press Start 2P', monospace";
      ctx.textAlign = "center";
      ctx.fillText("G A M E  O V E R", SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2 - 40);
    }, 100);
  }, [fetchLeaderboard]); 

  const ControlsGuide = () => (
    <div className="stage-controls-guide text-center bg-gray-100 rounded-xl border border-gray-300 w-full mx-auto shadow-inner">
      <div>
        <div className="stage-controls-emoji mb-0.5 drop-shadow-sm">✊</div>
        <div className="stage-controls-title font-bold text-gray-800">Closed Fist</div>
        <div className="stage-controls-action text-blue-600 uppercase tracking-wider font-black mt-0.5">Jump</div>
      </div>
      <div>
        <div className="stage-controls-emoji mb-0.5 drop-shadow-sm">🖐️</div>
        <div className="stage-controls-title font-bold text-gray-800">Open Palm</div>
        <div className="stage-controls-action text-green-600 uppercase tracking-wider font-black mt-0.5">Normal Run</div>
      </div>
    </div>
  );

  const LeaderboardList = () => (
    leaderboard.length === 0 ? (
      <div className="text-center text-gray-400 my-6 font-bold text-xs sm:text-sm">No scores yet.</div>
    ) : (
      <div className="space-y-2">
        {leaderboard.map((entry, idx) => (
          <div key={idx} className={`flex items-center justify-between p-2 rounded-lg border-2 ${idx === 0 ? 'bg-yellow-50 border-yellow-400 text-yellow-900 shadow-sm' : idx === 1 ? 'bg-gray-100 border-gray-300' : idx === 2 ? 'bg-orange-50 border-orange-200' : 'bg-white border-transparent'}`}>
            <div className="flex items-center gap-2 overflow-hidden min-w-0">
              <span className={`font-black w-4 text-center text-xs sm:text-sm shrink-0 ${idx === 0 ? 'text-yellow-600' : 'text-gray-400'}`}>{idx + 1}.</span>
              <span className="font-bold truncate text-xs sm:text-sm" title={entry.name}>{entry.name}</span>
            </div>
            <span className="font-bold text-xs sm:text-sm ml-2 shrink-0">{entry.score}</span>
          </div>
        ))}
      </div>
    )
  );

  return (
    <>
      {/* SCREENSAVER OVERLAY */}
      <div className={`fixed inset-0 z-[200] bg-white flex flex-col items-center justify-center p-6 transition-opacity duration-1000 ${isScreensaver ? 'opacity-100 pointer-events-auto' : 'opacity-0 pointer-events-none'}`}>
        <h1 className="text-[clamp(1.25rem,3.5vw+0.5rem,3rem)] font-black tracking-widest text-black uppercase text-center drop-shadow-sm pixel-font leading-relaxed max-w-full">
          AI Gesture<br/>Dinosaur Game
        </h1>
        <p className="mt-6 sm:mt-10 text-xs sm:text-base text-gray-500 font-bold uppercase tracking-widest animate-bounce text-center">
          Move mouse or show hand to start
        </p>
      </div>

      <div className="min-h-[100dvh] w-full flex flex-col items-center justify-center font-mono bg-gray-100 app-shell">
        
        {/* Responsive Arena Shell: scales smoothly to fit both width and height on laptops/desktops, stacks cleanly on smaller screens */}
        <div className="arena-shell flex flex-col">

          {/* Header Setup */}
          <div className="w-full mb-2 sm:mb-3 lg:mb-4 flex items-center justify-between gap-2 min-h-[2.75rem]">
            <button
              type="button"
              onClick={() => setShowLeaderboardModal(true)}
              className="lg:hidden relative z-20 shrink-0 flex items-center gap-1.5 px-3 py-2 rounded-lg bg-black text-white text-xs font-bold shadow-sm active:scale-95 hover:bg-gray-800 cursor-pointer"
              title="Open Leaderboard"
              aria-label="Open Leaderboard"
            >
              <span aria-hidden="true">🏆</span>
              <span>Board</span>
            </button>
            <h1 className="flex-1 text-[clamp(0.75rem,1.8vw+0.35rem,1.5rem)] font-black text-black uppercase drop-shadow-sm pixel-font text-center leading-snug">
              AI Gesture Dinosaur Game
            </h1>
            <div className="lg:hidden w-[4.75rem] shrink-0" aria-hidden="true" />
          </div>

          {/* Main Application Layout */}
          <div className="mobile-landscape-row w-full flex flex-col lg:flex-row gap-3 sm:gap-4 lg:gap-5 items-stretch">
            
            {/* Game Canvas Container */}
            <div className={`game-stage relative flex-1 min-w-0 shadow-2xl rounded-xl border-4 border-white bg-white overflow-hidden aspect-[1100/600] ${appState !== 'PLAYING' ? 'min-h-[300px] sm:min-h-0' : ''}`}>
              <canvas 
                ref={canvasRef} 
                width={SCREEN_WIDTH} 
                height={SCREEN_HEIGHT}
                className="w-full h-full bg-white block rendering-pixelated" 
              />

              {appState === 'PLAYING' && (
                <button
                  type="button"
                  onClick={pauseGame}
                  className="absolute top-2 left-2 z-20 px-2.5 py-1.5 rounded-lg bg-black/75 text-white text-xs font-bold hover:bg-black cursor-pointer"
                  aria-label="Pause game"
                >
                  ⏸ Pause
                </button>
              )}
              
              {appState === 'LOADING_ASSETS' && (
                <div className="absolute inset-0 bg-white flex flex-col items-center justify-center z-10 p-4 text-center">
                  <h1 className="text-[clamp(1.1rem,2.5vw+0.4rem,1.875rem)] font-bold mb-2 sm:mb-4">Loading Assets...</h1>
                  <p className="text-xs sm:text-base text-gray-500 font-bold">Checking public/assets/...</p>
                </div>
              )}

              {appState === 'BOOTING' && (
                <div className="absolute inset-0 bg-white flex flex-col items-center justify-center z-10 p-4 text-center">
                  <h1 className="text-[clamp(1.1rem,2.5vw+0.4rem,1.875rem)] font-bold mb-2 sm:mb-4">Initializing AI</h1>
                  <p className="text-xs sm:text-base text-gray-500 font-bold mb-2">{bootMessage}</p>
                  <div className="w-7 h-7 sm:w-8 sm:h-8 border-4 border-gray-300 border-t-black rounded-full animate-spin mt-2 sm:mt-4"></div>
                </div>
              )}

              {appState === 'ERROR' && (
                <div className="absolute inset-0 bg-white flex flex-col items-center justify-center z-10 p-4 sm:p-8 text-center overflow-y-auto">
                  <h1 className="text-[clamp(1.1rem,2.5vw+0.4rem,1.875rem)] font-bold text-red-600 mb-2 sm:mb-4">Setup Error</h1>
                  <p className="text-xs sm:text-base text-gray-700 font-bold max-w-md">{cameraError || "Make sure camera permissions are granted."}</p>
                </div>
              )}

              {appState === 'IDLE' && (
                <div className="absolute inset-0 flex flex-col items-center z-10 bg-white/90 backdrop-blur-sm overflow-y-auto p-3 sm:p-5">
                  <div className="stage-overlay-inner my-auto">
                    <div className="text-center">
                      <img src="/assets/Dino/DinoRun1.png" alt="Dino" className="stage-dino-icon mx-auto mb-1.5 grayscale opacity-80" />
                      <p className="stage-subtitle text-center text-gray-500 uppercase tracking-widest font-black">Hand Gesture Interactive Game</p>
                    </div>

                    <ControlsGuide />

                    <div className="flex flex-col items-center gap-2.5 sm:gap-3 w-full">
                      <input 
                        type="text" 
                        placeholder="Enter your Name..." 
                        value={playerName}
                        onChange={(e) => setPlayerName(e.target.value)}
                        className="stage-input border-2 border-gray-300 rounded-xl text-center font-bold outline-none focus:border-black transition-colors shadow-inner placeholder-gray-400 bg-white"
                        maxLength={15}
                      />
                      <button 
                        onClick={startGame}
                        disabled={!playerName.trim()}
                        className={`stage-btn text-white font-bold rounded-xl transition-all shadow-lg ${playerName.trim() ? 'bg-black hover:bg-gray-800 hover:-translate-y-0.5 cursor-pointer' : 'bg-gray-300 cursor-not-allowed opacity-50'}`}
                      >
                        START GAME
                      </button>
                    </div>
                  </div>
                </div>
              )}

              {appState === 'PAUSED' && (
                <div className="absolute inset-0 flex flex-col items-center justify-center z-10 bg-white/70 backdrop-blur-sm p-3 overflow-y-auto">
                  <div className="bg-white px-5 py-4 sm:px-8 sm:py-6 rounded-2xl shadow-2xl border-4 border-black text-center max-w-full my-auto">
                    <h2 className="text-[clamp(1.25rem,3vw+0.4rem,2.25rem)] font-black tracking-widest mb-2 sm:mb-4">PAUSED</h2>
                    <p className="text-xs sm:text-base text-gray-600 font-bold mb-4 sm:mb-6">Show <span className="bg-gray-200 px-2 py-1 rounded text-black shadow-sm border border-gray-300">OPEN PALM 🖐️</span> to resume</p>
                    <button onClick={resumeGame} className="px-6 py-2.5 sm:px-8 sm:py-3 bg-black text-white text-sm sm:text-base font-bold rounded-lg hover:bg-gray-800 cursor-pointer">RESUME NOW</button>
                  </div>
                </div>
              )}

              {appState === 'GAME_OVER' && (
                <div className="absolute inset-0 flex flex-col items-center z-10 bg-white/75 backdrop-blur-sm overflow-y-auto p-3 sm:p-5">
                  <div className="stage-overlay-inner my-auto pt-2 sm:pt-8 lg:pt-14">
                    <ControlsGuide />
                    <div className="flex flex-col items-center gap-2 sm:gap-3 w-full">
                      <div className="text-xs sm:text-sm font-bold text-gray-600 uppercase tracking-widest">Playing As</div>
                      <input 
                        type="text" 
                        value={playerName}
                        onChange={(e) => setPlayerName(e.target.value)}
                        className="stage-input border-2 border-gray-300 rounded-xl text-center font-bold outline-none focus:border-black transition-colors shadow-inner bg-white"
                        maxLength={15}
                      />
                      <button 
                        onClick={resetGame}
                        disabled={!playerName.trim()}
                        className={`stage-btn text-white font-bold rounded-xl transition-all shadow-lg flex items-center justify-center gap-2 ${playerName.trim() ? 'bg-black hover:bg-gray-800 hover:-translate-y-0.5 cursor-pointer' : 'bg-gray-400 cursor-not-allowed opacity-50'}`}
                      >
                        RESTART
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </div>
            
            {/* Right Sidebar: Leaderboard (desktop only; enclosed modal on mobile) & Camera Feed */}
            <div className="mobile-landscape-sidebar w-full lg:w-60 xl:w-64 flex-shrink-0 lg:relative">
              <div className="mobile-landscape-sidebar-inner w-full flex flex-col gap-3 sm:gap-4 lg:gap-5 lg:absolute lg:inset-0">
                 
                 {/* Desktop Leaderboard Panel (enclosed behind header button on mobile/tablet) */}
                 <div className="hidden lg:flex bg-white shadow-2xl rounded-xl border border-gray-200 flex-col overflow-hidden min-h-0 flex-1">
                   <div className="bg-black text-white px-4 py-4 text-center shadow-md z-10 relative shrink-0">
                     <h2 className="text-lg font-black tracking-widest uppercase">Leaderboard</h2>
                   </div>
                   
                   <div className="flex-1 min-h-0 overflow-y-auto bg-gray-50 p-3">
                      <LeaderboardList />
                   </div>
                 </div>

                 {/* Camera Feed Panel */}
                 <div className={`bg-black shadow-2xl rounded-xl border-4 border-white overflow-hidden relative transition-opacity duration-300 ${['LOADING_ASSETS', 'BOOTING', 'ERROR'].includes(appState) ? 'opacity-0 z-0' : 'opacity-100 z-50'} aspect-[4/3] max-h-48 sm:max-h-56 lg:max-h-none w-full max-w-xs mx-auto lg:max-w-none shrink-0`}>
                   <CameraOverlay videoRef={videoRef} overlayCanvasRef={overlayCanvasRef} isReady={isAiReady} gesture={gesture} />
                 </div>

              </div>
            </div>
            
          </div>

        </div>
        
        {/* Mobile Enclosed Leaderboard Modal */}
        {showLeaderboardModal && (
          <div
            className="fixed inset-0 z-[999] flex items-center justify-center bg-black/60 backdrop-blur-sm p-4"
            onClick={() => setShowLeaderboardModal(false)}
          >
            <div
              className="bg-white rounded-2xl shadow-2xl w-[min(24rem,100%)] max-h-[80dvh] flex flex-col overflow-hidden border-2 border-gray-300"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="bg-black text-white px-5 py-4 flex items-center justify-between shrink-0">
                <h3 className="text-lg font-black uppercase tracking-widest">🏆 Leaderboard</h3>
                <button
                  type="button"
                  onClick={() => setShowLeaderboardModal(false)}
                  className="text-gray-300 hover:text-white font-bold text-xl cursor-pointer px-2 py-1"
                  aria-label="Close leaderboard"
                >
                  ✕
                </button>
              </div>
              <div className="flex-1 min-h-0 overflow-y-auto bg-gray-50 p-4">
                <LeaderboardList />
              </div>
            </div>
          </div>
        )}
        
      </div>
    </>
  );
}