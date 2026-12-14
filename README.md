# 🦖 AI Gesture Dinosaur Game

A browser-based endless runner inspired by the classic Chrome Dinosaur game, controlled in real time using **AI hand gesture recognition** through your webcam, with a **live global leaderboard** powered by Supabase.

## ✨ Features

- **Real-Time Hand Gesture Controls:** Uses Google MediaPipe's `HandLandmarker` right in the browser (no backend ML server required).
  - ✊ **Closed Fist** — Jump
  - 🖐️ **Open Palm** — Normal Run / Resume
  - ⌨️ **Keyboard Fallback** — `Space` or `Up Arrow` to jump
- **Live Global Leaderboard:** Real-time Top 10 leaderboard synced across all players via **Supabase Realtime** (scores can only increase and cannot be deleted by players).
- **Responsive Across All Devices:** Adapts to large monitors, compact laptops, tablets, and mobile phones (portrait & landscape), with an enclosed leaderboard modal on smaller screens.
- **Idle Screensaver:** Automatically enters a clean screensaver mode after 30 seconds of inactivity and wakes on movement or hand detection.

## 🛠️ Tech Stack

- **Frontend:** React, Vite, HTML5 Canvas, Tailwind CSS
- **AI / Computer Vision:** `@mediapipe/tasks-vision` (Hand Landmarker)
- **Database & Realtime:** Supabase (PostgreSQL + Row Level Security + Realtime)

## 🚀 Running Locally

1. **Clone the repository**
   ```bash
   https://github.com/devanshmalik2205/AI-Dinosour-Game.git
   cd AI-Dinosour-Game
   ```

2. **Install dependencies**
   ```bash
   npm install
   ```

3. **Configure environment variables**  
   Copy `.env.example` to `.env.local` and add your Supabase project credentials:
   ```env
   VITE_SUPABASE_URL=https://your-project-ref.supabase.co
   VITE_SUPABASE_PUBLISHABLE_KEY=your_publishable_key
   ```

4. **Start the development server**
   ```bash
   npm run dev
   ```

> **Note:** Camera access requires **HTTPS** in production (or `localhost` during local development).

## 🎮 How to Play

1. Allow camera permissions when prompted.
2. Enter your name and click **START GAME**.
3. Make a **Closed Fist (✊)** to jump over cacti and birds, and keep an **Open Palm (🖐️)** to keep running.
4. Beat the high score and climb the live Top 10 leaderboard!
