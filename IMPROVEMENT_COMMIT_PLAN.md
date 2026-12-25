# AlignMate CSU — Incremental Improvement & Commit Plan

This roadmap breaks the remaining items from `SYSTEM_AUDIT_FEEDBACK.md` into **15 small, atomic Git commits** with PowerShell-ready commands. Each commit targets one clean change so your GitHub commit history stays organized, reviewable, and easy to roll back if needed.

---

## Phase 1: Quick Cleanup & Bundle Size (5 Commits)

### Commit 1 — Ignore Android build artifacts in ESLint
- **Files:** `eslint.config.js`
- **Task:** Add `'android'` to `globalIgnores` so `npm run lint` stops scanning generated Android build files.
```powershell
git add eslint.config.js
git commit -m "chore(lint): ignore android build artifacts in eslint config"
git push
```

### Commit 2 — Remove unused root scratch files
- **Files:** `enhanced_index.tsx`, `script.js`
- **Task:** Delete legacy scratch files left in the repository root.
```powershell
git rm enhanced_index.tsx script.js
git commit -m "chore: remove unused root scratch files"
git push
```

### Commit 3 — Remove unused `yolov8s-pose.onnx` model (~44 MB savings)
- **Files:** `public/models/yolov8s-pose.onnx`, `src/services/localPoseDetection.ts`, `src/services/hybridPostureService.ts`
- **Task:** Remove the 44.4 MB `yolov8s-pose.onnx` model and reference only `yolov8n-pose.onnx` (`nano`).
```powershell
git rm public/models/yolov8s-pose.onnx
git add src/services/localPoseDetection.ts src/services/hybridPostureService.ts
git commit -m "perf(models): remove unused yolov8s-pose model to reduce bundle size"
git push
```

### Commit 4 — Remove unused npm dependencies
- **Files:** `package.json`, `package-lock.json`, `src/main.tsx`
- **Task:** Uninstall `@mediapipe/tasks-vision`, `router`, and `@tanstack/react-query`, and remove the unused `QueryClientProvider` wrapper in `src/main.tsx`.
```powershell
npm uninstall @mediapipe/tasks-vision router @tanstack/react-query
git add package.json package-lock.json src/main.tsx
git commit -m "chore(deps): remove unused mediapipe, router, and react-query packages"
git push
```

### Commit 5 — Deduplicate static assets (avatars & audio)
- **Files:** `src/assets/avatar_images/`, `src/assets/bgmusic.mp3`, `src/assets/sfx.mp3`
    - **Task:** Remove duplicate images and audio files in `src/assets/` (after confirming `public/avatars/` and `public/assets/` are the copies referenced by the app).
    ```powershell
    git rm -r src/assets/avatar_images src/assets/bgmusic.mp3 src/assets/sfx.mp3
    git commit -m "chore(assets): remove duplicated avatar images and audio files"
git push
```

---

### Phase 2: Mobile & Offline Stability (3 Commits)

### Commit 6 — Align Capacitor versions & plugin config
- **Files:** `package.json`, `package-lock.json`, `capacitor.config.ts`
- **Task:** Align all `@capacitor/*` packages to the same major version and clean up `includePlugins` in `capacitor.config.ts`.
```powershell
git add package.json package-lock.json capacitor.config.ts
git commit -m "fix(mobile): align Capacitor package versions and plugin config"
git push
```

### Commit 7 — Bundle ONNX Runtime WASM files locally for offline mode
- **Files:** `public/ort/*`, `src/services/localPoseDetection.ts`
- **Task:** Copy required `onnxruntime-web` `.wasm` files into `public/ort/` and set `ort.env.wasm.wasmPaths = "/ort/"` instead of `cdn.jsdelivr.net`.
```powershell
git add public/ort src/services/localPoseDetection.ts
git commit -m "feat(offline): serve ONNX Runtime WASM files locally instead of CDN"
git push
```

### Commit 8 — Remove unused/conflicting Railway API references
- **Files:** `src/services/postureApiService.ts`, `src/pages/Camera.tsx`
- **Task:** Delete unused `postureApiService.ts` and remove stale `RAILWAY_API_URL` fallback code from `Camera.tsx`.
```powershell
git rm src/services/postureApiService.ts
git add src/pages/Camera.tsx
git commit -m "refactor(api): remove unused Railway posture API references"
git push
```

---

## Phase 3: Modular Refactoring (4 Commits)

### Commit 9 — Wire `useScanHistory` hook into `Camera.tsx`
- **Files:** `src/pages/Camera.tsx`, `src/hooks/useScanHistory.ts`
- **Task:** Replace inline Supabase scan history and weekly progress functions in `Camera.tsx` with `useScanHistory()`.
```powershell
git add src/pages/Camera.tsx src/hooks/useScanHistory.ts
git commit -m "refactor(camera): use extracted useScanHistory hook"
git push
```

### Commit 10 — Wire shared keypoint & skeleton modules into `Camera.tsx`
- **Files:** `src/pages/Camera.tsx`, `src/config/idealKeypoints.ts`, `src/utils/keypointUtils.ts`, `src/utils/skeletonRenderer.ts`
- **Task:** Replace duplicated ideal keypoint definitions, mapping helpers, and canvas skeleton drawing in `Camera.tsx` with the extracted modules.
```powershell
git add src/pages/Camera.tsx src/config/idealKeypoints.ts src/utils/keypointUtils.ts src/utils/skeletonRenderer.ts
git commit -m "refactor(camera): use shared keypoint and skeleton renderer modules"
git push
```

### Commit 11 — Wire extracted drill scorers
- **Files:** `src/pages/Camera.tsx`, `src/drills/*`, `src/services/localPoseDetection.ts`, `src/services/localDrills/*`
- **Task:** Connect `attentionDrill`, `salutingDrill`, `marchingDrill`, and `localDrills` into `Camera.tsx` and `localPoseDetection.ts` to eliminate duplicated scoring logic.
```powershell
git add src/pages/Camera.tsx src/drills src/services/localPoseDetection.ts src/services/localDrills
git commit -m "refactor(drills): wire extracted attention, saluting, and marching scorers"
git push
```

### Commit 12 — Remove remaining unused components & services
- **Files:** `src/components/StatsOverview.tsx`, `src/services/capacitorModelLoader.ts`
- **Task:** Remove dead files that are no longer referenced anywhere in `src/`.
```powershell
git rm src/components/StatsOverview.tsx src/services/capacitorModelLoader.ts
git commit -m "chore: remove unused StatsOverview component and model loader"
git push
```

---

## Phase 4: Code Quality, Tests & Docs (3 Commits)

### Commit 13 — Fix remaining ESLint & TypeScript `any` errors
- **Files:** `src/**`
- **Task:** Replace explicit `any` types, fix unused variables, `prefer-const`, and `useEffect` dependencies so `npm run lint` passes with `0` errors.
```powershell
git add src
git commit -m "fix(lint): resolve ESLint errors and replace explicit any types"
git push
```

### Commit 14 — Add unit tests for drill scoring math
- **Files:** `package.json`, `package-lock.json`, `src/drills/*.test.ts`
- **Task:** Install `vitest`, add `"test": "vitest run"` to `package.json`, and write unit tests for Attention, Salutation, and Marching scoring thresholds.
```powershell
git add package.json package-lock.json src
git commit -m "test(drills): add vitest unit tests for posture scoring logic"
git push
```

### Commit 15 — Consolidate SQL schema & update audit docs
- **Files:** `supabase-setup.sql`, `final-cleanup.sql`, `weekly-progress-setup.sql`, `SYSTEM_AUDIT_FEEDBACK.md`
- **Task:** Replace outdated SQL files with the clean RLS-enabled schema and check off completed items in `SYSTEM_AUDIT_FEEDBACK.md`.
```powershell
git add -A
git commit -m "docs: consolidate Supabase SQL schema and update audit checklist"
git push
```

---

## Progress Tracker

- [x] Commit 1 — Ignore Android build artifacts in ESLint
- [x] Commit 2 — Remove unused root scratch files
- [x] Commit 3 — Remove unused `yolov8s-pose.onnx` model
- [x] Commit 4 — Remove unused npm dependencies
- [ ] Commit 5 — Deduplicate static assets
- [x] Commit 6 — Align Capacitor versions & plugin config
- [x] Commit 7 — Bundle ONNX Runtime WASM locally
- [x] Commit 8 — Remove unused/conflicting Railway API references
- [x] Commit 9 — Wire `useScanHistory` hook into `Camera.tsx`
- [x] Commit 10 — Wire shared keypoint & skeleton modules
- [x] Commit 11 — Wire extracted drill scorers
- [x] Commit 12 — Remove remaining unused components & services
- [x] Commit 13 — Fix remaining ESLint & TypeScript `any` errors
- [ ] Commit 14 — Add unit tests for drill scoring math
- [ ] Commit 15 — Consolidate SQL schema & update audit docs
