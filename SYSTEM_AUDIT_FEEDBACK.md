# AlignMate CSU — System Audit & Feedback

**Audit Date:** December 23, 2026  
**Scope:** Full workspace scan (configuration, dependencies, TypeScript/ESLint, architecture, mobile/Capacitor setup, assets, and Supabase integration)

---

## Executive Summary

**What’s Working Well**
- **TypeScript compiles cleanly:** `tsc -b --noEmit` passes with exit code `0`.
- **Strong domain foundation:** Well-designed posture evaluation for *Attention*, *Salutation*, and *Marching* drills, including temporal smoothing, multi-view templates, and real-time body-part correction feedback.
- **Modern stack:** React 19, Vite 7, Tailwind CSS v4, Supabase, and Capacitor Android.

**Key Areas to Address**
- Capacitor major-version mismatches and missing plugin dependencies.
- Offline mode currently depends on a remote CDN for ONNX WASM files.
- Hardcoded Supabase credentials and SQL schema/RLS drift.
- Large monoliths (`Camera.tsx`, `localPoseDetection.ts`) coexisting with un-wired refactored modules.
- Heavy bundle/APK footprint (~60 MB in `public/` plus unused ML/routing packages) and 40 ESLint errors.

---

## 1. Critical Issues (Config, Offline Support & Security)

### 1.1 Capacitor Version Mismatch & Missing Plugins
- `package.json` mixes **Capacitor v8** and **Capacitor v7**:
  - `@capacitor/android`: `^8.3.4`
  - `@capacitor/cli`: `^7.4.4`
  - `@capacitor/filesystem`: `^7.1.4`
- `@capacitor/core` is imported in `src/services/capacitorModelLoader.ts`, and `@capacitor/camera` / `@capacitor/network` are referenced in `capacitor.config.ts` (`includePlugins`), but **none of those three packages are listed in `package.json`**.
- **Recommendation:** Align all `@capacitor/*` packages to the same major version (all v7 or all v8) and ensure every plugin listed in `capacitor.config.ts` is installed.

### 1.2 ONNX Runtime Is Not Truly Offline-Capable
- `src/services/localPoseDetection.ts` (lines 10–11) configures:
  ```ts
  ort.env.wasm.wasmPaths =
    "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/";
  ```
- When a device has no internet connection, ONNX Runtime Web fails to fetch its `.wasm` binaries.
- **Recommendation:** Copy the required `onnxruntime-web` `.wasm` files into `public/ort/` (or via a build step) and point `ort.env.wasm.wasmPaths` to `"/ort/"`.

### 1.3 Hardcoded Supabase Credentials & Schema / RLS Drift
- `src/supabase.ts` and `api/keep-alive.js` hardcode the Supabase project URL and anon key instead of requiring environment variables (`import.meta.env.VITE_SUPABASE_URL` and `import.meta.env.VITE_SUPABASE_ANON_KEY`).
- `supabase-setup.sql` defines `profiles` with `username`, `full_name`, and `avatar_url`, plus a public policy (`FOR SELECT USING (true)`). However, `src/pages/Auth.tsx` and `src/hooks/useUserData.ts` query and insert `first_name`, `last_name`, `email`, `id_number`, `age`, and `avatar`.
- **Recommendation:**
  - Move Supabase keys to `.env` (and ensure `.env` is in `.gitignore`).
  - Update SQL setup files to match the live schema.
  - Verify live RLS policies restrict `SELECT` on `profiles` to `auth.uid() = id` so user PII (`email`, `id_number`, `age`) is not publicly readable.

### 1.4 Broken Retry Handler & Conflicting Backend URLs
- `src/pages/Home.tsx` (lines 84–86): `handleRetry` is an empty function, so the **"Try Again"** button does nothing on error. Wire it to `refreshAll()` from `useUserData()`.
- Conflicting Railway URLs exist in the codebase:
  - `src/pages/Camera.tsx` (line 151): `https://model-cloud-production.up.railway.app`
  - `src/services/postureApiService.ts` (line 245): `https://function-bun-production-c998.up.railway.app`

---

## 2. Architecture & Maintainability

### 2.1 Incomplete Refactor & Dead Code
Two large monoliths still carry all active logic:
- `src/pages/Camera.tsx` — **4,145 lines**
- `src/services/localPoseDetection.ts` — **2,150 lines**

Meanwhile, the following extracted modules have **0 imports** across `src/`:
- `src/drills/attentionDrill.ts`
- `src/drills/marchingDrill.ts`
- `src/drills/salutingDrill.ts`
- `src/drills/temporalSmoothing.ts`
- `src/services/localDrills/localAttentionScorer.ts`
- `src/services/localDrills/localMarchingScorer.ts`
- `src/services/localDrills/localSalutingScorer.ts`
- `src/services/capacitorModelLoader.ts`
- `src/services/postureApiService.ts`
- `src/config/idealKeypoints.ts`
- `src/utils/keypointUtils.ts`
- `src/utils/skeletonRenderer.ts`
- `src/hooks/useScanHistory.ts`
- `src/components/StatsOverview.tsx`

- **Recommendation:** Either complete the refactor by wiring these modules into `Camera.tsx` and `localPoseDetection.ts`, or remove the unused copies to prevent logic drift.

### 2.2 Dual Pose-Detection Engines Running Simultaneously
- `src/pages/Camera.tsx` initializes **both** TensorFlow.js MoveNet (for live skeleton overlay) **and** ONNX Runtime Web YOLOv8-pose (via `hybridPostureService`).
- Running two ML runtimes concurrently significantly increases memory usage, startup time, and battery drain on mobile devices.
- **Recommendation:** Standardize on a single pose-estimation engine (either MoveNet or YOLOv8n-pose) for both skeleton rendering and scoring.

---

## 3. Performance, Bundle & APK Size

### 3.1 Large Model Footprint in `public/models/` (~57 MB)
- `public/models/yolov8n-pose.onnx`: **12.64 MB**
- `public/models/yolov8s-pose.onnx`: **44.40 MB**
- Total `public/` size is **~60.2 MB**, all of which is copied into `dist/` and packaged into the Android APK. Since `hybridPostureService.initialize("nano")` defaults to `nano`, removing `yolov8s-pose.onnx` (if unused) immediately saves ~44 MB.

### 3.2 Duplicated Static Assets
- Avatar PNGs are duplicated in `public/avatars/` and `src/assets/avatar_images/`.
- Audio files (`bgmusic.mp3`, `sfx.mp3`) are duplicated in `public/assets/` and `src/assets/`.

### 3.3 Unused Dependencies in `package.json`
- `@mediapipe/tasks-vision` — 0 imports.
- `router` (`^2.2.0`, Express router) — 0 imports (`react-router` is already used).
- `@tanstack/react-query` — `QueryClientProvider` is mounted in `src/main.tsx`, but no `useQuery` or `useMutation` hooks are used anywhere in `src/`.

---

## 4. Tooling, Linting & Repository Hygiene

### 4.1 ESLint Failures (40 Errors, 7 Warnings)
- `eslint.config.js` only ignores `dist`, causing `npm run lint` to scan generated Android build artifacts (`android/app/build/...`) and root scratch files (`enhanced_index.tsx`).
- Remaining lint issues include:
  - `@typescript-eslint/no-explicit-any` in `src/pages/Camera.tsx`, `src/utils/keypointUtils.ts`, and `src/services/hybridPostureService.ts`.
  - Unused variables in `localPoseDetection.ts`, `postureApiService.ts`, `marchingDrill.ts`, and `salutingDrill.ts`.
  - Missing `useEffect` dependencies in `src/pages/Camera.tsx` and `src/contexts/AudioContext.tsx`.
  - `react-refresh/only-export-components` in context files (`AudioContext.tsx`, `AuthContext.tsx`, `LoadingContext.tsx`).

### 4.2 Testing & Operations
- **No automated tests:** Adding a lightweight `vitest` test suite for the pure geometry/angle/scoring functions (`attention`, `salutation`, `marching`) will help prevent regressions when tuning thresholds.
- **Duplicate keep-alive schedules:** Both `vercel.json` and `.github/workflows/keep-alive.yml` run a weekly Sunday 02:00 UTC keep-alive job. Keep one and remove the duplicate.
- **Root directory clutter:** Legacy/scratch files (`enhanced_index.tsx`, `script.js`, and 10+ overlapping markdown docs) should be archived or cleaned up.

---

## 5. Prioritized Action Plan

- [x] **P0 — Mobile & Offline Stability:** Align all `@capacitor/*` versions, clean `capacitor.config.ts`, and bundle ONNX `.wasm` binary locally (`public/ort/`).
- [x] **P0 — Security:** Move Supabase credentials to `.env`, add `.env` to `.gitignore`, and replace outdated SQL with RLS-enabled `supabase-setup.sql`.
- [x] **P1 — Complete Refactor & Slim Down:** Wire extracted modules (`useScanHistory`, `idealKeypoints`, `keypointUtils`, `skeletonRenderer`, `src/drills/*`, `src/services/localDrills/*`) into `Camera.tsx` / `localPoseDetection.ts`, remove `yolov8s-pose.onnx`, deduplicate assets, and uninstall unused npm packages.
- [x] **P2 — Quality & Maintainability:** Ignore `android/` in `eslint.config.js`, resolve all ESLint errors (0 errors), fix `Home.tsx`'s `handleRetry`, remove duplicate keep-alive cron, and add `vitest` unit tests (11/11 passing) for drill scoring.
